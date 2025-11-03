"""Registered evaluation methods for AFMo (src/afmo/evaluators.py).

This module standardizes the 4 canonical evaluation methods and exposes
them via the central :data:`EVALUATORS` registry using :func:`register_evaluator`.

**Only here** do the method labels live. Everywhere else uses the registry.
"""

from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd

from .core.registry import PREDICTORS, register_predictor as register
from .core.registry import FC_METRICS_SCORES
from .core.registry import FEATURES
from afmo.features import get_feature_values
from afmo.fc_metrics_scores import get_metric_value
from afmo.fc_models import get_fcmodel_values
from afmo.split import split_windows
from afmo.helpers import find_nearest_series_euclidean

def compute_preds(name, **kwargs):
    """Compute features for a single series and return a dict.

    Parameters
    ----------
    y : pd.Series
        The *univariate* time series.
    features : list[str] | None
        Optional subset of feature names to compute. If ``None``, **all**
        registered features are computed.

    Returns
    -------
    dict
        Mapping from feature name to value (or ``None`` if not defined).
    """
    func = PREDICTORS.get(name)
    try:
        return func(**kwargs)
    except Exception:
        return {}, {}

def get_pred_values(name, **kwargs):
    """Compute **all registered time-series features** for a series.

    Returns a mapping ``{feature_name: value_or_None}``. The list of features
    is discovered dynamically from the central registry in :mod:`afmo.features`,
    so adding/removing features only requires edits in ``features.py``.
    """
    try:
        return compute_preds(name, **kwargs)
    except Exception:
        # Very defensive fallback: empty dict on failure
        return {}, {}

@register
def insample(y: pd.Series, model_name: str, model_params: dict, fc_horizon: int, **kwargs):
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
    dict_res = {}
    # do forecast
    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})
    df_fc = get_fcmodel_values(name=model_name, y=y, steps=fc_horizon, **model_params)["forecast"]
    y_is = df_fc['is'].dropna().copy()
    y_is_low = df_fc['is_lower'].dropna().copy()
    y_is_high = df_fc['is_upper'].dropna().copy()
    # iterate metrics
    for name in names_fc_metric_scores:
        dict_val = get_metric_value(name, y_true=y, y_pred=y_is, y_past=y, y_low=y_is_low, y_high=y_is_high)
        for subname in list(dict_val.keys()):
            df_val = pd.DataFrame([[dict_val[subname], dict_val[subname], dict_val[subname]]], columns=["mean", "lower", "upper"])
            dict_res[subname] = np.around(df_val, 4)
    return dict_res, {}
insample.name = "In-sample fit"

@register
def backtest_k(y: pd.Series, model_name: str, model_params: dict, fc_horizon: int, **kwargs):
    """Backtest(k): refit and forecast on k-step last windows, averaged over n windows of length W."""
    # do forecast for backtest
    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})
    y_to_fc = y.iloc[:-fc_horizon].copy()
    y_true = y.iloc[-fc_horizon:].copy()
    df_fc = get_fcmodel_values(name=model_name, y=y_to_fc, steps=fc_horizon, **model_params)["forecast"]
    y_pred = df_fc["mean"].dropna().copy()
    y_low = df_fc["lower"].dropna().copy()
    y_high = df_fc["upper"].dropna().copy()

    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
    dict_res = {}
    for name in names_fc_metric_scores:
        dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_to_fc, y_low=y_low, y_high=y_high)
        for subname in list(dict_val.keys()):
            df_val = pd.DataFrame([[dict_val[subname], dict_val[subname], dict_val[subname]]], columns=["mean", "lower", "upper"])
            dict_res[subname] = np.around(df_val, 4)
    if any(d.isna().any().any() for d in dict_res.values()):
        raise Exception('preds are nan ', y_to_fc, y_pred, y_true)
    return dict_res, {}
backtest_k.name = "Backtest"

@register
def rolling_cv(y: pd.Series, model_name: str, model_params: dict, fc_horizon: int, **kwargs):
    """RollingCV: fixed-length rolling origin with horizon h over last W samples, averaged over n windows."""
    n = 5

    # Build (y_true, y_pred) pairs from split_windows; rely on column order (__win_0, __win_1, ...)
    H = int(fc_horizon)
    df_win = split_windows(y.to_frame(name=y.name or "y"), n=int(n), fc_horizon=H, sep="__win_")

    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    y_sets = []
    if not df_win.empty and len(df_win) > H:
        cols = list(df_win.columns)  # already in window order
        for col in cols:
            s = df_win[col]
            # Train on the window's history and validate on the last H points
            y_train = s.iloc[:-H]
            y_true  = s.iloc[-H:]
            if len(y_train) == 0 or len(y_true) != H:
                continue
            df_fc = get_fcmodel_values(
                name=model_name, y=y_train, steps=H, **model_params
            )["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == H:
                y_sets.append((y_true, y_pred, y_train, y_low, y_high))

    # Evaluate metrics using the cached forecasts
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
    dict_res = {}
    for name in names_fc_metric_scores:
        for y_true, y_pred, y_past, y_low, y_high in y_sets:
            dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
            for subname in list(dict_val.keys()):
                df_val = pd.DataFrame([[np.mean(dict_val[subname]), np.quantile(dict_val[subname], 0.025), np.quantile(dict_val[subname], 0.975)]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)

    if any(d.isna().any().any() for d in dict_res.values()):
        raise Exception('preds are nan ', df_win, df_win.sum(), y_sets)

    return dict_res, {}
rolling_cv.name = "RollingCV"

@register
def sim_cv(df: pd.DataFrame, y: pd.Series, model_name: str, model_params: dict, fc_horizon: int, *, df_split=None, X=None, fc_split=None, **kwargs):
    """SimCV."""
    n = 5
    # Load side-channel payload, if present

    # Split model_params into meta (payload etc.) and user (real hyperparams)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # 1) Load side-channel payload (path is inside meta)
    import os
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_split / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if df_split is None and "df_split" in bundle:
                df_split = bundle["df_split"]
            if X is None and "X" in bundle:
                X = bundle["X"]
            if fc_split is None:
                if "fc_split" in bundle:
                    fc_split = bundle["fc_split"]
                elif "list_fc" in bundle:
                    fc_split = bundle["list_fc"]

    # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames!)
    if df_split is None:
        v = kwargs.get("df_split")
        if v is None:
            v = kwargs.get("split")
        df_split = v

    if X is None:
        v = kwargs.get("X")
        if v is None:
            v = kwargs.get("x")
        if v is None:
            v = kwargs.get("features")
        X = v

    if fc_split is None:
        v = kwargs.get("fc_split")
        if v is None:
            v = kwargs.get("list_fc")
        fc_split = v

    # Ensure expected type for fc_split (list)
    if fc_split is not None and not isinstance(fc_split, list):
        try:
            fc_split = list(fc_split)   # works for tuples/arrays/iterables
        except TypeError:
            fc_split = [fc_split]       # fallback: wrap single object
    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    if df_split is None:
        df_split = split_windows(df.iloc[:-fc_horizon].copy(), n, fc_horizon)
    if X is None:
        X = df_split.iloc[:-fc_horizon].apply(lambda s: pd.Series(get_feature_values(s)), axis=0).T
    # get features of y
    dict_features_y = get_feature_values(y)
    # nearest series
    nearest_ts = find_nearest_series_euclidean(X, dict_features_y, k=int(min(np.ceil(len(df.columns)*0.1), 10)))
    # fc results
    y_sets = []# already in window order
    for ts in list(nearest_ts.index):
        s = df_split[ts]
        # Train on the window's history and validate on the last H points
        y_train = s.iloc[:-fc_horizon]
        y_true  = s.iloc[-fc_horizon:]
        if len(y_train) == 0 or len(y_true) != fc_horizon:
            continue
        df_fc = get_fcmodel_values(
            name=model_name, y=y_train, steps=fc_horizon, **model_params
        )["forecast"]
        y_pred = df_fc["mean"].dropna()
        y_low = df_fc["lower"].dropna()
        y_high = df_fc["upper"].dropna()
        if len(y_pred) == fc_horizon:
            y_sets.append((y_true, y_pred, y_train, y_low, y_high))

    # Evaluate metrics using the cached forecasts
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
    dict_res = {}
    for name in names_fc_metric_scores:
        for y_true, y_pred, y_past, y_low, y_high in y_sets:
            dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
            for subname in list(dict_val.keys()):
                df_val = pd.DataFrame([[np.mean(dict_val[subname]), np.quantile(dict_val[subname], 0.025), np.quantile(dict_val[subname], 0.975)]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)

    if any(d.isna().any().any() for d in dict_res.values()):
        raise Exception('preds are nan ', df_split, df_split.sum(), fc_split, y_sets)

    return dict_res, {'nearest_ts': nearest_ts}
sim_cv.name = "SimCV"

@register
def cl_kmeans_cv(df: pd.DataFrame, y: pd.Series, model_name: str, model_params: dict, fc_horizon: int, *, df_split=None, X=None, fc_split=None, **kwargs):
    """ClKMeansCV."""
    n = 5

    # Split model_params into meta (payload etc.) and user (real hyperparams)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # 1) Load side-channel payload (path is inside meta)
    import os
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_split / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if df_split is None and "df_split" in bundle:
                df_split = bundle["df_split"]
            if X is None and "X" in bundle:
                X = bundle["X"]
            if fc_split is None:
                if "fc_split" in bundle:
                    fc_split = bundle["fc_split"]
                elif "list_fc" in bundle:
                    fc_split = bundle["list_fc"]

    # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames!)
    if df_split is None:
        v = kwargs.get("df_split")
        if v is None:
            v = kwargs.get("split")
        df_split = v

    if X is None:
        v = kwargs.get("X")
        if v is None:
            v = kwargs.get("x")
        if v is None:
            v = kwargs.get("features")
        X = v

    if fc_split is None:
        v = kwargs.get("fc_split")
        if v is None:
            v = kwargs.get("list_fc")
        fc_split = v

    # Ensure expected type for fc_split (list)
    if fc_split is not None and not isinstance(fc_split, list):
        try:
            fc_split = list(fc_split)   # works for tuples/arrays/iterables
        except TypeError:
            fc_split = [fc_split]       # fallback: wrap single object
    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    if df_split is None:
        df_split = split_windows(df.iloc[:-fc_horizon].copy(), n, fc_horizon)
    if X is None:
        X = df_split.iloc[:-fc_horizon].apply(lambda s: pd.Series(get_feature_values(s)), axis=0).T
    # get features of y
    dict_features_y = get_feature_values(y)

    #clustering
    from tslearn.clustering import TimeSeriesKMeans
    # n_cluster_centers
    n_clusters = max(min(int(np.ceil(len(X.index)/3)), 10), 2)
    # number of predicted values
    k = int(min(np.ceil(len(df_split.columns)*0.1), 10))
    # build the research using parameters # TODO this must be done once and shutted into model_params as well
    model = TimeSeriesKMeans(n_clusters=n_clusters, metric='euclidean')
    # fit research with the train data
    model.fit(X)
    # predict labels of new input time series data
    labels_train = model.predict(X)
    # put into df
    df_train = pd.DataFrame(index=X.index, data=labels_train)
    # predict val labels
    labels_val = model.predict(pd.Series(dict_features_y, name="y").to_frame().T)
    # get train series of that cluster
    list_cluster_ts = list(df_train.where(df_train == labels_val.squeeze()).index)
    # if too many ts in cluster, size down by simCV approach
    if len(list_cluster_ts) > k:
        from typing import List

        def top_k_subset(list_cluster_ts: List[str], list_nn_ts: List[str], k: int = 30) -> List[str]:
            set_cluster = set(list_cluster_ts)
            seen = set()
            result = []
            for label in list_nn_ts:
                if label in set_cluster and label not in seen:
                    result.append(label)
                    seen.add(label)
                    if len(result) == k:
                        break
            return result

        list_cluster_ts = top_k_subset(list_cluster_ts, list(find_nearest_series_euclidean(X, dict_features_y, k=k).index), k=k)

    nearest_ts = pd.Series(index=list_cluster_ts, data=np.zeros(len(list_cluster_ts)), name=y.name)

    # fc results
    y_sets = []# already in window order
    for ts in list(nearest_ts.index):
        s = df_split[ts]
        # Train on the window's history and validate on the last H points
        y_train = s.iloc[:-fc_horizon]
        y_true  = s.iloc[-fc_horizon:]
        if len(y_train) == 0 or len(y_true) != fc_horizon:
            continue
        df_fc = get_fcmodel_values(
            name=model_name, y=y_train, steps=fc_horizon, **model_params
        )["forecast"]
        y_pred = df_fc["mean"].dropna()
        y_low = df_fc["lower"].dropna()
        y_high = df_fc["upper"].dropna()
        if len(y_pred) == fc_horizon:
            y_sets.append((y_true, y_pred, y_train, y_low, y_high))

    # Evaluate metrics using the cached forecasts
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
    dict_res = {}
    for name in names_fc_metric_scores:
        for y_true, y_pred, y_past, y_low, y_high in y_sets:
            dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
            for subname in list(dict_val.keys()):
                df_val = pd.DataFrame([[np.mean(dict_val[subname]), np.quantile(dict_val[subname], 0.025), np.quantile(dict_val[subname], 0.975)]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)

    if any(d.isna().any().any() for d in dict_res.values()):
        print('ZZZ preds are nan ', df_split, df_split.sum(), fc_split, y_sets)
        raise Exception('preds are nan ', df_split, df_split.sum(), fc_split, y_sets)

    return dict_res, {'nearest_ts': nearest_ts}
cl_kmeans_cv.name = "ClKMeansCV"

@register
def cl_hier_cv(df: pd.DataFrame, y: pd.Series, model_name: str, model_params: dict, fc_horizon: int, *, df_split=None, X=None, fc_split=None, **kwargs):
    """ClHierCV."""
    n = 5

    # Split model_params into meta (payload etc.) and user (real hyperparams)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # 1) Load side-channel payload (path is inside meta)
    import os
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_split / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if df_split is None and "df_split" in bundle:
                df_split = bundle["df_split"]
            if X is None and "X" in bundle:
                X = bundle["X"]
            if fc_split is None:
                if "fc_split" in bundle:
                    fc_split = bundle["fc_split"]
                elif "list_fc" in bundle:
                    fc_split = bundle["list_fc"]

    # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames!)
    if df_split is None:
        v = kwargs.get("df_split")
        if v is None:
            v = kwargs.get("split")
        df_split = v

    if X is None:
        v = kwargs.get("X")
        if v is None:
            v = kwargs.get("x")
        if v is None:
            v = kwargs.get("features")
        X = v

    if fc_split is None:
        v = kwargs.get("fc_split")
        if v is None:
            v = kwargs.get("list_fc")
        fc_split = v

    # Ensure expected type for fc_split (list)
    if fc_split is not None and not isinstance(fc_split, list):
        try:
            fc_split = list(fc_split)   # works for tuples/arrays/iterables
        except TypeError:
            fc_split = [fc_split]       # fallback: wrap single object
    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    if df_split is None:
        df_split = split_windows(df.iloc[:-fc_horizon].copy(), n, fc_horizon)
    if X is None:
        X = df_split.iloc[:-fc_horizon].apply(lambda s: pd.Series(get_feature_values(s)), axis=0).T
    # get features of y
    dict_features_y = get_feature_values(y)

    # clustering
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics.pairwise import euclidean_distances
    y_nonan = pd.Series(dict_features_y, name="y").to_frame().T.dropna(axis=1, how='all').copy()
    X_nonan = X.dropna(axis=1, how='all').dropna(axis=0, how='any')[y_nonan.columns].copy()
    # n_cluster_centers
    n_clusters = max(min(int(np.ceil(len(X.index)/3)), 10), 2)
    # number of predicted values
    k = int(min(np.ceil(len(df_split.columns)*0.1), 10))
    # initiate research
    model = AgglomerativeClustering(n_clusters=n_clusters)
    # fit on train data
    labels_train = model.fit_predict(X_nonan)
    # put into df
    df_train = pd.DataFrame(index=X_nonan.index, data=labels_train)
    # min_dist is a list of size len(indices) with min_dist[i] = the index of data[not_indices,:] minimizes distanz
    distances = euclidean_distances(X=X_nonan, Y=y_nonan)
    min_dist = np.argmin(distances, axis=1) # outputs ndarray with shape (X, Y)
    # dereference the min_dist to get the lable of the closes datum that was clustered.
    labels_val = df_train[df_train.columns[0]].values[min_dist][0]
     
    # get train series of that cluster
    list_cluster_ts = list(df_train.where(df_train == labels_val).index)
    # if too many ts in cluster, size down by simCV approach
    if len(list_cluster_ts) > k:
        from typing import List

        def top_k_subset(list_cluster_ts: List[str], list_nn_ts: List[str], k: int = 30) -> List[str]:
            set_cluster = set(list_cluster_ts)
            seen = set()
            result = []
            for label in list_nn_ts:
                if label in set_cluster and label not in seen:
                    result.append(label)
                    seen.add(label)
                    if len(result) == k:
                        break
            return result

        list_cluster_ts = top_k_subset(list_cluster_ts, list(find_nearest_series_euclidean(X, dict_features_y, k=k).index), k=k)

    nearest_ts = pd.Series(index=list_cluster_ts, data=np.zeros(len(list_cluster_ts)), name=y.name)

    # fc results
    y_sets = []# already in window order
    for ts in list(nearest_ts.index):
        s = df_split[ts]
        # Train on the window's history and validate on the last H points
        y_train = s.iloc[:-fc_horizon]
        y_true  = s.iloc[-fc_horizon:]
        if len(y_train) == 0 or len(y_true) != fc_horizon:
            continue
        df_fc = get_fcmodel_values(
            name=model_name, y=y_train, steps=fc_horizon, **model_params
        )["forecast"]
        y_pred = df_fc["mean"].dropna()
        y_low = df_fc["lower"].dropna()
        y_high = df_fc["upper"].dropna()
        if len(y_pred) == fc_horizon:
            y_sets.append((y_true, y_pred, y_train, y_low, y_high))

    # Evaluate metrics using the cached forecasts
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
    dict_res = {}
    for name in names_fc_metric_scores:
        for y_true, y_pred, y_past, y_low, y_high in y_sets:
            dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
            for subname in list(dict_val.keys()):
                df_val = pd.DataFrame([[np.mean(dict_val[subname]), np.quantile(dict_val[subname], 0.025), np.quantile(dict_val[subname], 0.975)]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)

    if any(d.isna().any().any() for d in dict_res.values()):
        print('ZZZ preds are nan ', df_split, df_split.sum(), fc_split, y_sets)
        raise Exception('preds are nan ', df_split, df_split.sum(), fc_split, y_sets)

    return dict_res, {'nearest_ts': nearest_ts}
cl_hier_cv.name = "ClHierCV"

@register
def cl_density_cv(df: pd.DataFrame, y: pd.Series, model_name: str, model_params: dict, fc_horizon: int, *, df_split=None, X=None, fc_split=None, **kwargs):
    """ClDensityCV."""
    n = 5

    # Split model_params into meta (payload etc.) and user (real hyperparams)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # 1) Load side-channel payload (path is inside meta)
    import os
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_split / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if df_split is None and "df_split" in bundle:
                df_split = bundle["df_split"]
            if X is None and "X" in bundle:
                X = bundle["X"]
            if fc_split is None:
                if "fc_split" in bundle:
                    fc_split = bundle["fc_split"]
                elif "list_fc" in bundle:
                    fc_split = bundle["list_fc"]

    # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames!)
    if df_split is None:
        v = kwargs.get("df_split")
        if v is None:
            v = kwargs.get("split")
        df_split = v

    if X is None:
        v = kwargs.get("X")
        if v is None:
            v = kwargs.get("x")
        if v is None:
            v = kwargs.get("features")
        X = v

    if fc_split is None:
        v = kwargs.get("fc_split")
        if v is None:
            v = kwargs.get("list_fc")
        fc_split = v

    # Ensure expected type for fc_split (list)
    if fc_split is not None and not isinstance(fc_split, list):
        try:
            fc_split = list(fc_split)   # works for tuples/arrays/iterables
        except TypeError:
            fc_split = [fc_split]       # fallback: wrap single object
    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    if df_split is None:
        df_split = split_windows(df.iloc[:-fc_horizon].copy(), n, fc_horizon)
    if X is None:
        X = df_split.iloc[:-fc_horizon].apply(lambda s: pd.Series(get_feature_values(s)), axis=0).T
    # get features of y
    dict_features_y = get_feature_values(y)

    from sklearn.cluster import DBSCAN
    from sklearn.metrics.pairwise import euclidean_distances
    # n_cluster_centers
    n_clusters = max(min(int(np.ceil(len(X.index)/3)), 10), 2)
    # number of predicted values
    k = int(min(np.ceil(len(df_split.columns)*0.1), 10))
    # feature matrices without nans
    y_nonan = pd.Series(dict_features_y, name="y").to_frame().T.dropna(axis=1, how='all').copy()
    X_nonan = X.dropna(axis=1, how='all').dropna(axis=0, how='any')[y_nonan.columns].copy()
    # parameters for DBSCAN
    # Coerce to numeric; non-numeric values become NaN and will be dropped
    X_num = X_nonan.apply(pd.to_numeric, errors='coerce')

    from sklearn.preprocessing import StandardScaler
    # Scale features so eps has a meaningful scale (recommended for DBSCAN)
    X_arr = StandardScaler().fit_transform(X_num.to_numpy(dtype=float))

    # --- DBSCAN search targeting n_clusters ---
    eps = 0.1
    min_samples = 5
    step_eps = 0.01
    tolerance = 1

    best = {"gap": float("inf"), "eps": None, "min_samples": None, "labels": None}
    for i in range(1000):
        # Clip parameters before fitting
        eps = max(float(eps), 1e-6)
        min_samples = max(int(min_samples), 2)

        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(X_arr)
        labels = clustering.labels_

        # Count clusters ignoring noise (-1)
        unique = set(labels)
        num_clusters = len(unique) - (1 if -1 in unique else 0)

        gap = abs(num_clusters - n_clusters)
        if gap < best["gap"]:
            best["gap"] = gap
            best["eps"] = eps
            best["min_samples"] = min_samples
            best["labels"] = labels

        if gap <= tolerance:
            break

        # Heuristic parameter update
        if num_clusters < n_clusters:
            eps -= step_eps
            if i > 30:
                min_samples -= 1
        else:
            eps += step_eps / 2.0
            if i > 30:
                min_samples += 1

        # Gradually relax tolerance
        if i != 0 and i % 30 == 0:
            tolerance = min(tolerance + 1, 5)
    # --- Final output: only the best labels ---
    labels_train = best["labels"]  # 1D numpy array of labels (noise = -1)
    # labels begin with -1 so convert them to positive values
    labels_train += np.abs(min(labels_train))
    # put into df
    df_train = pd.DataFrame(index=X_nonan.index, data=labels_train)

    # min_dist is a list of size len(indices) with min_dist[i] = the index of data[not_indices,:] minimizes distanz
    distances = euclidean_distances(X=X_nonan, Y=y_nonan)
    min_dist = np.argmin(distances, axis=1)  # outputs ndarray with shape (X, Y)
    # dereference the min_dist to get the lable of the closes datum that was clustered.
    labels_val = df_train[df_train.columns[0]].values[min_dist][0]

    # get train series of that cluster
    list_cluster_ts = list(df_train.where(df_train == labels_val).index)
    # if too many ts in cluster, size down by simCV approach
    if len(list_cluster_ts) > k:
        from typing import List

        def top_k_subset(list_cluster_ts: List[str], list_nn_ts: List[str], k: int = 30) -> List[str]:
            set_cluster = set(list_cluster_ts)
            seen = set()
            result = []
            for label in list_nn_ts:
                if label in set_cluster and label not in seen:
                    result.append(label)
                    seen.add(label)
                    if len(result) == k:
                        break
            return result

        list_cluster_ts = top_k_subset(list_cluster_ts, list(find_nearest_series_euclidean(X, dict_features_y, k=k).index), k=k)

    nearest_ts = pd.Series(index=list_cluster_ts, data=np.zeros(len(list_cluster_ts)), name=y.name)

    # fc results
    y_sets = []# already in window order
    for ts in list(nearest_ts.index):
        s = df_split[ts]
        # Train on the window's history and validate on the last H points
        y_train = s.iloc[:-fc_horizon]
        y_true  = s.iloc[-fc_horizon:]
        if len(y_train) == 0 or len(y_true) != fc_horizon:
            continue
        df_fc = get_fcmodel_values(
            name=model_name, y=y_train, steps=fc_horizon, **model_params
        )["forecast"]
        y_pred = df_fc["mean"].dropna()
        y_low = df_fc["lower"].dropna()
        y_high = df_fc["upper"].dropna()
        if len(y_pred) == fc_horizon:
            y_sets.append((y_true, y_pred, y_train, y_low, y_high))

    # Evaluate metrics using the cached forecasts
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
    dict_res = {}
    for name in names_fc_metric_scores:
        for y_true, y_pred, y_past, y_low, y_high in y_sets:
            dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
            for subname in list(dict_val.keys()):
                df_val = pd.DataFrame([[np.mean(dict_val[subname]), np.quantile(dict_val[subname], 0.025), np.quantile(dict_val[subname], 0.975)]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)

    if any(d.isna().any().any() for d in dict_res.values()):
        print('ZZZ preds are nan ', df_split, df_split.sum(), fc_split, y_sets)
        raise Exception('preds are nan ', df_split, df_split.sum(), fc_split, y_sets)

    return dict_res, {'nearest_ts': nearest_ts}
cl_density_cv.name = "ClDensityCV"

@register
def best_method(df: pd.DataFrame, y: pd.Series, model_name: str, model_params: dict, fc_horizon: int, n=5, **kwargs):
    """Determine Best Method based on features of the whole data set."""
    df_split = split_windows(df.iloc[:-fc_horizon].copy(), n, fc_horizon)
    # Apply per column for feature matrix X
    X = df_split.iloc[:-fc_horizon].apply(lambda s: pd.Series(get_feature_values(s)), axis=0).T
    # get features of y
    dict_features_y = get_feature_values(y)
    # nearest series
    nearest_ts = find_nearest_series_euclidean(X, dict_features_y, k=int(min(np.ceil(len(df.columns)*0.1), 10)))
    # fc results
    y_sets = []# already in window order
    for ts in list(nearest_ts.index):
        s = df_split[ts]
        # Train on the window's history and validate on the last H points
        y_train = s.iloc[:-fc_horizon]
        y_true  = s.iloc[-fc_horizon:]
        if len(y_train) == 0 or len(y_true) != fc_horizon:
            continue
        df_fc = get_fcmodel_values(
            name=model_name, y=y_train, steps=fc_horizon, **model_params
        )["forecast"]
        y_pred = df_fc["mean"].dropna()
        y_low = df_fc["lower"].dropna()
        y_high = df_fc["upper"].dropna()
        if len(y_pred) == fc_horizon:
            y_sets.append((y_true, y_pred, y_train, y_low, y_high))

    # Evaluate metrics using the cached forecasts
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_F_SCORES.items()]
    dict_res = {}
    for name in names_fc_metric_scores:
        for y_true, y_pred, y_past, y_low, y_high in y_sets:
            dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
            for subname in list(dict_val.keys()):
                df_val = pd.DataFrame([[np.mean(dict_val[subname]), np.quantile(dict_val[subname], 0.025), np.quantile(dict_val[subname], 0.975)]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)

    SCORE_KEY_MEAN, SCORE_KEY_LOWER, SCORE_KEY_UPPER = "mean", "lower", "upper"
    INTERVAL_AGG = "mean"      # "mean" or "max"

    # Build predictions per evaluator × ts
    evaluator_names = [getattr(f, "name", k) for k, f in PREDICTORS.items()]
    dict_preds = {e: {} for e in evaluator_names[:-1]}
    ts_list = list(nearest_ts.index)

    # get evaluations from each evaluator for splitted df
    for count, e in enumerate(evaluator_names[:-1]):
        for i, ts in enumerate(ts_list):
            dict_preds[e][ts], _ = get_pred_values(
                name=list(PREDICTORS.items())[count][0],
                df=df_split.iloc[:-fc_horizon],
                y=df_split[ts].iloc[:-fc_horizon],
                model_name=model_name,
                model_params=model_params,
                fc_horizon=int(fc_horizon),
            )

    # Extract the actual summary for each metric into a plain dictionary for easy access
    actual_summary = {}
    for m in names_fc_metric_scores:
        if m in dict_res and isinstance(dict_res[m], pd.DataFrame) and len(dict_res[m]) > 0:
            row = dict_res[m].iloc[0]
            actual_summary[m] = {
                SCORE_KEY_MEAN: float(row.get(SCORE_KEY_MEAN, np.nan)),
                SCORE_KEY_LOWER: float(row.get(SCORE_KEY_LOWER, np.nan)),
                SCORE_KEY_UPPER: float(row.get(SCORE_KEY_UPPER, np.nan)),
            }

    # Helper to coerce an arbitrary container (DataFrame/Series/dict/tuple) into a (mean, lower, upper) triplet
    def _triplet(x):
        if x is None:
            return (np.nan, np.nan, np.nan)
        try:
            if isinstance(x, pd.DataFrame):
                r = x.iloc[0]
                return (float(r.get(SCORE_KEY_MEAN, np.nan)),
                        float(r.get(SCORE_KEY_LOWER, np.nan)),
                        float(r.get(SCORE_KEY_UPPER, np.nan)))
            if isinstance(x, pd.Series):
                return (float(x.get(SCORE_KEY_MEAN, np.nan)),
                        float(x.get(SCORE_KEY_LOWER, np.nan)),
                        float(x.get(SCORE_KEY_UPPER, np.nan)))
            if isinstance(x, dict):
                return (float(x.get(SCORE_KEY_MEAN, np.nan)),
                        float(x.get(SCORE_KEY_LOWER, np.nan)),
                        float(x.get(SCORE_KEY_UPPER, np.nan)))
            if isinstance(x, (list, tuple)) and len(x) >= 3:
                return (float(x[0]), float(x[1]), float(x[2]))
        except Exception as _:
            pass
        return (np.nan, np.nan, np.nan)

    # Aggregate each evaluator's predicted summaries across the nearest time series
    # The result is a per-evaluator, per-metric dictionary of mean/lower/upper values
    pred_summary = {e: {} for e in dict_preds.keys()}
    for e, ts_dict in dict_preds.items():
        for m in names_fc_metric_scores:
            mean_vals, lower_vals, upper_vals = [], [], []
            for ts in ts_list:
                entry = ts_dict.get(ts, None)
                # Expected shape is {metric_name: DataFrame with 'mean','lower','upper'}
                metric_pred = entry.get(m, None) if isinstance(entry, dict) else entry
                pm, pl, pu = _triplet(metric_pred)
                mean_vals.append(pm)
                lower_vals.append(pl)
                upper_vals.append(pu)
            pm = float(np.nanmean(mean_vals)) if len(mean_vals) else np.nan
            pl = float(np.nanmean(lower_vals)) if len(lower_vals) else np.nan
            pu = float(np.nanmean(upper_vals)) if len(upper_vals) else np.nan
            pred_summary[e][m] = {SCORE_KEY_MEAN: pm, SCORE_KEY_LOWER: pl, SCORE_KEY_UPPER: pu}

    # Evaluate means via absolute deviation; evaluate intervals via coverage (inside = 0 error, outside = 1)
    mean_err_agg = {}
    int_err_agg = {}
    for e in pred_summary.keys():
        mean_errs, interval_misses = [], []
        for m in names_fc_metric_scores:
            a = actual_summary.get(m)
            p = pred_summary[e].get(m)
            if not a or not p:
                continue

            # predicted mean vs actual mean
            mean_errs.append(abs(p[SCORE_KEY_MEAN] - a[SCORE_KEY_MEAN]))

            # coverage: does actual metric mean fall inside predicted [lower, upper]?
            l, u = p[SCORE_KEY_LOWER], p[SCORE_KEY_UPPER]
            if np.isnan(l) or np.isnan(u) or np.isnan(a[SCORE_KEY_MEAN]):
                interval_misses.append(1.0)  # treat missing info as a miss
            else:
                if l > u:
                    l, u = u, l
                interval_misses.append(0.0 if (l <= a[SCORE_KEY_MEAN] <= u) else 1.0)

        mean_err_agg[e] = float(np.nanmean(mean_errs)) if mean_errs else np.inf
        int_err_agg[e]  = float(np.nanmean(interval_misses)) if interval_misses else np.inf

    # Rank both criteria (lower is better in both), blend 50/50, and pick the best
    rank_mean = pd.Series(mean_err_agg).rank(ascending=True, method="average")
    rank_int  = pd.Series(int_err_agg).rank(ascending=True, method="average")
    combined_rank = 0.5 * rank_mean + 0.5 * rank_int
    best_evaluator = combined_rank.idxmin()

    # Compact ranking table for logging/inspection
    ranking_df = pd.DataFrame({
        "mean_error": pd.Series(mean_err_agg),
        "interval_miss_rate": pd.Series(int_err_agg),
        "rank_mean": rank_mean,
        "rank_interval": rank_int,
        "combined_rank": combined_rank
    }).sort_values("combined_rank")

    dict_res_best, _ = get_pred_values(
            name=next((f.__name__ for f in PREDICTORS.values()
                  if getattr(f, "name", None) == best_evaluator), None),
            df=df,
            y=y,
            model_name=model_name,
            model_params=model_params,
            fc_horizon=int(fc_horizon),
        )

    # # winner per ts
    # winners_per_ts = (
    #     df_scores.sort_values(["ts", "rank_combo"])
    #     .groupby("ts", as_index=False).first()[["ts", "evaluator", "rank_combo"]]
    # )

    return dict_res_best, {}
best_method.name = "BestMethod"


@register
def meta_learning_regressor(y: pd.Series, model_path: Optional[str] = None, model_params: Optional[dict] = None,
                            fc_horizon: Optional[int] = None,
                            **kwargs):
    """Meta-Learning (Pretrained): estimate metrics using a fitted regressor bundle.

    Expects `model_path` to point to a pickle created by `train_meta_metric_model`.
    The bundle must store per-metric estimators and the feature pipeline metadata.
    """
    import pickle
    from pathlib import Path

    final_model_path = model_path
    if final_model_path is None and model_params:
        final_model_path = (model_params.get("__meta__", {}) or {}).get("meta_model_path")

    if not final_model_path:
        return {}, {"error": "No meta-model path was provided or found in model_params."}

    try:
        with open(Path(final_model_path), "rb") as f:
            models = pickle.load(f)
    except FileNotFoundError:
        return {}, {"error": f"Meta-model file not found at: {final_model_path}"}
    except Exception as e:
        return {}, {"error": f"Failed to load meta-model: {e}"}

    # 3. Featurize the target series (Rest der Logik bleibt identisch)
    feats = get_feature_values(y)
    feature_df = pd.DataFrame([feats])

    meta = models.get("__meta__", {})
    feature_names = meta.get("feature_names", list(feature_df.columns))
    scaler = meta.get("scaler", None)

    # 3) Align columns and handle missing features
    for col in feature_names:
        if col not in feature_df.columns:
            feature_df[col] = np.nan
    feature_df = feature_df[feature_names].astype(float)
    feature_df = feature_df.fillna(feature_df.mean(numeric_only=True))

    if scaler is not None:
        feature_df = pd.DataFrame(scaler.transform(feature_df), columns=feature_names)

    # 4) Predict each registered metric
    dict_res = {}
    for metric_name in FC_METRICS_SCORES.keys():
        pipeline = models.get(metric_name)
        if pipeline is None:
            continue
        pred = float(pipeline.predict(feature_df)[0])
        dfm = pd.DataFrame([[pred, np.nan, np.nan]], columns=["mean", "lower", "upper"])
        dict_res[metric_name] = np.around(dfm, 4)

    return dict_res, {"model_path": str(model_path)}


meta_learning_regressor.name = "Meta-Learning (Pretrained)"
