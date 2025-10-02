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
from .core.registry import METRICS
from .core.registry import FEATURES
from afmo.features import get_feature_values
from afmo.eval_metrics import get_metric_values, get_metric_value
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
def insample(y_pred: pd.Series, y: pd.Series, **kwargs):
    metric_names = [getattr(f, "name", k) for k, f in METRICS.items()]
    dict_res = {}
    for name in metric_names:
        val = get_metric_value(name, y, y_pred)
        df = pd.DataFrame([[val, val, val]], columns=["mean", "lower", "upper"])
        dict_res[name] = np.around(df, 4)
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
    print('testfa', model_name, model_params, y_to_fc, fc_horizon)
    y_pred = get_fcmodel_values(name=model_name, y=y_to_fc, steps=fc_horizon, **model_params)["forecast"]["mean"].dropna().copy()
    print('testaf ', y_pred)

    metric_names = [getattr(f, "name", k) for k, f in METRICS.items()]
    dict_res = {}
    for name in metric_names:
        val = get_metric_value(name, y_true, y_pred)
        df = pd.DataFrame([[val, val, val]], columns=["mean", "lower", "upper"])
        dict_res[name] = np.around(df, 4)
    if any(d.isna().any().any() for d in dict_res.values()):
        print('ZZZ preds are nan ', y_to_fc, y_pred, y_true)
        raise Exception('preds are nan ', y_to_fc, y_pred, y_true)
    return dict_res, {}
backtest_k.name = "Backtest"

@register
def rolling_cv(y: pd.Series, model_name: str, model_params: dict, fc_horizon: int, **kwargs):
    """RollingCV: fixed-length rolling origin with horizon h over last W samples, averaged over n windows."""
    # if y.name == '32' or y.name == 32:
    #     print('TEST1 ', y.sum())
    n = 5

    # Build (y_true, y_pred) pairs from split_windows; rely on column order (__win_0, __win_1, ...)
    H = int(fc_horizon)
    df_win = split_windows(y.to_frame(name=y.name or "y"), n=int(n), fc_horizon=H, sep="__win_")

    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    # if y.name == '32' or y.name == 32:
    #     print('TEST2 ', y.sum())
    y_pairs = []
    if not df_win.empty and len(df_win) > H:
        cols = list(df_win.columns)  # already in window order
        for col in cols:
            s = df_win[col]
            # Train on the window's history and validate on the last H points
            y_train = s.iloc[:-H]
            y_true  = s.iloc[-H:]
            if len(y_train) == 0 or len(y_true) != H:
                continue
            # if y.name == '32' or y.name == 32:
            #     print('TEST3 ', y_train, y_true, y_train.sum(), y_true.sum())
            fc = get_fcmodel_values(
                name=model_name, y=y_train, steps=H, **model_params
            )["forecast"]["mean"].dropna()
            if len(fc) == H:
                y_pairs.append((y_true, fc))

    # if y.name == '32' or y.name == 32:
    #     print('TEST4 ', y_pairs)

    metric_names = [getattr(f, "name", k) for k, f in METRICS.items()]

    # Evaluate metrics using the cached forecasts
    dict_res = {
        m: (lambda vals: pd.DataFrame(
                [[np.mean(vals), np.quantile(vals, 0.025), np.quantile(vals, 0.975)]],
                columns=["mean", "lower", "upper"]
            ))([get_metric_value(m, y_true, y_pred) for y_true, y_pred in y_pairs])
        for m in metric_names
    }

    if any(d.isna().any().any() for d in dict_res.values()):
        print('ZZZ preds are nan ', df_win, df_win.sum(), y_pairs)
        raise Exception('preds are nan ', df_win, df_win.sum(), y_pairs)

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
    # if fc_split is None:
    #     print('c')
    #     fc_split = df_split.iloc[-fc_horizon:].copy()
    # get features of y
    dict_features_y = get_feature_values(y)
    # nearest series
    nearest_ts = find_nearest_series_euclidean(X, dict_features_y, k=int(min(np.ceil(len(df.columns)*0.1), 10)))
    # fc results
    y_pairs = [
        # (ground-truth horizon for this split, forecast made from preceding data)
        (df_split[ts].iloc[-fc_horizon:],
        get_fcmodel_values(
            name=model_name, y=df_split[ts].iloc[:-fc_horizon], steps=fc_horizon, **model_params
        )["forecast"]["mean"].dropna().copy() if fc_split is None else fc_split[list(df_split.columns).index(ts)]["forecast"]["mean"].dropna().copy())
        for ts in list(nearest_ts.index)
    ]

    metric_names = [getattr(f, "name", k) for k, f in METRICS.items()]

    # Evaluate metrics using the cached forecasts
    dict_res = {
        m: (lambda vals: pd.DataFrame(
                [[np.mean(vals), np.quantile(vals, 0.025), np.quantile(vals, 0.975)]],
                columns=["mean", "lower", "upper"]
            ))([get_metric_value(m, y_true, y_pred) for y_true, y_pred in y_pairs])
        for m in metric_names
    }

    if any(d.isna().any().any() for d in dict_res.values()):
        print('ZZZ preds are nan ', df_split, df_split.sum(), fc_split, y_pairs)
        raise Exception('preds are nan ', df_split, df_split.sum(), fc_split, y_pairs)

    return dict_res, {'nearest_ts': nearest_ts}
sim_cv.name = "SimCV"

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
    # pairs of y_true (y) and y_pred for splitted df
    y_pairs = [
        # (ground-truth horizon for this split, forecast made from preceding data)
        (df_split[ts].iloc[-fc_horizon:],
        get_fcmodel_values(
            name=model_name, y=df_split[ts].iloc[:-fc_horizon], steps=fc_horizon, **model_params
        )["forecast"]["mean"].dropna().copy())
        for ts in list(nearest_ts.index)
    ]

    metric_names = [getattr(f, "name", k) for k, f in METRICS.items()]

    # Get actual metrics using the cached forecasts
    dict_res = {
        m: (lambda vals: pd.DataFrame(
                [[np.mean(vals), np.quantile(vals, 0.025), np.quantile(vals, 0.975)]],
                columns=["mean", "lower", "upper"]
            ))([get_metric_value(m, y_true, y_pred) for y_true, y_pred in y_pairs])
        for m in metric_names
    }

    GREATER_IS_BETTER = False  # set True if larger = better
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
                y_pred=y_pairs[i][-1],
                model_name=model_name,
                model_params=model_params,
                fc_horizon=int(fc_horizon),
            )

    # Extract the actual summary for each metric into a plain dictionary for easy access
    actual_summary = {}
    for m in metric_names:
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
        for m in metric_names:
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
        for m in metric_names:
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
            y_pred=get_fcmodel_values(
                name=model_name, y=y, steps=fc_horizon, **model_params
                )["forecast"]["is"].dropna().copy(),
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
