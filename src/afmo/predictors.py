"""Registered evaluation methods for AFMo (src/afmo/evaluators.py).
"""

from __future__ import annotations
from typing import Optional
from functools import lru_cache
import pickle
from pathlib import Path
import re
import json
import hashlib
from itertools import product
import numpy as np
import pandas as pd
import os
from joblib import Parallel, delayed

from .core.registry import PREDICTORS, register_predictor as register
from .core.registry import FC_METRICS_SCORES
from .core.registry import FEATURES
from afmo.features import get_feature_values
from afmo.fc_metrics_scores import get_metric_value
from afmo.predictor_metrics import get_pred_metric_value
from afmo.fc_models import get_fc_result, get_fc_results
from afmo.split import split_windows, cut_last_non_na
from afmo.split import split_windows, cut_last_non_na
from afmo.helpers import find_nearest_series_euclidean, select_best_k

os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"

@lru_cache(maxsize=8)
def _load_meta_model_cached(path: str) -> dict:
    """
    Load meta-model from disk with LRU caching.
    
    This prevents repeated disk I/O when the same model is used
    multiple times in a session.
    
    Parameters
    ----------
    path : str
        Path to the pickled meta-model file.
        
    Returns
    -------
    dict
        The loaded model bundle.
    """
    with open(Path(path), "rb") as f:
        return pickle.load(f)


def clear_meta_model_cache():
    """Clear the meta-model cache (useful for testing or memory management)."""
    _load_meta_model_cached.cache_clear()

def compute_pred(name, y, **kwargs):
    func = PREDICTORS.get(name)
    try:
        a, b = func(Y_to_pred=y.dropna().to_frame(), **kwargs)
        if not b:
            return a[y.name], {}
        else:
            return a[y.name], b
    except Exception:
        return {}, {}

def get_pred_value(name, y, **kwargs):
    try:
        return compute_pred(name, y, **kwargs)
    except Exception:
        # Very defensive fallback: empty dict on failure
        return {}, {}

def compute_preds(name, **kwargs):
    func = PREDICTORS.get(name)
    try:
        return func(**kwargs)
    except:
        return {}, {}

def get_pred_values(name, **kwargs):
    try:
        return compute_preds(name, **kwargs)
    except Exception:
        # Very defensive fallback: empty dict on failure
        return {}, {}

#@register
def insample(Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, fc_train=None, fc_eval=None, **kwargs):
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())

    # Split model_params into meta (payload etc.) and user (real hyperparams)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # Load side-channel payload (path is inside meta)
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_train / list_fc
    if payload_path and os.path.exists(payload_path):
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)
        if isinstance(bundle, dict):
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]
    if fc_train is None:
        v = kwargs.get("fc_train")
        if v is None:
            v = kwargs.get("list_fc")
        fc_train = v
    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    # CI/Bootstrap settings from kwargs
    n_boot = int(kwargs.get("n_boot", 500))          # number of bootstrap resamples
    ci_level = float(kwargs.get("ci_level", 0.95))   # confidence level, e.g., 0.95
    block_size = kwargs.get("block_size", None)      # moving-block size; None => i.i.d. bootstrap
    random_state = kwargs.get("random_state", 42)    # RNG seed for reproducibility
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - ci_level) / 2.0

    if fc_train is None:
        # fc for each window
        dict_fc = get_fc_results(Y=Y_to_pred, name=model_name, steps=int(fc_horizon), **model_params)
    else:
        dict_fc = get_fc_results(name=model_name, Y=Y_to_pred, steps=fc_horizon, **model_params, pretrained=fc_train[list(fc_train.keys())[0]]['model'])

    def get_pred_y(y):
        dict_res = {}
        df_fc = dict_fc[y.name]['forecast']

        # in-sample predictions
        y_is = df_fc['is'].dropna().copy()
        y_is_low = df_fc.get('is_lower', pd.Series(index=y.index, dtype=float)).copy()
        y_is_high = df_fc.get('is_upper', pd.Series(index=y.index, dtype=float)).copy()
        # in-sample predictions
        y_is = df_fc['is'].dropna().copy()
        y_is_low = df_fc.get('is_lower', pd.Series(index=y.index, dtype=float)).copy()
        y_is_high = df_fc.get('is_upper', pd.Series(index=y.index, dtype=float)).copy()

        # Align all series to a common index to avoid misalignment in metrics
        common_idx = y.index.intersection(y_is.index)
        y_true = y.loc[common_idx]
        y_pred = y_is.loc[common_idx]
        y_low = y_is_low.reindex(common_idx)
        y_high = y_is_high.reindex(common_idx)
        # Align all series to a common index to avoid misalignment in metrics
        common_idx = y.index.intersection(y_is.index)
        y_true = y.loc[common_idx]
        y_pred = y_is.loc[common_idx]
        y_low = y_is_low.reindex(common_idx)
        y_high = y_is_high.reindex(common_idx)

        # Flags for optional bounds
        has_low = not y_low.isna().all()
        has_high = not y_high.isna().all()
        # Flags for optional bounds
        has_low = not y_low.isna().all()
        has_high = not y_high.isna().all()

        # draw bootstrap indices (i.i.d. or moving-block)
        def _draw_indices(n: int) -> np.ndarray:
            """Return a length-n index sample with replacement. If block_size is set, use moving-block bootstrap."""
            if block_size is None or int(block_size) <= 1 or int(block_size) > n:
                # i.i.d. bootstrap (fast; ignores autocorrelation)
                return rng.integers(0, n, size=n)
            b = int(block_size)
            n_blocks = int(np.ceil(n / b))
            starts = rng.integers(0, n - b + 1, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + b) for s in starts])[:n]
            return idx
        # draw bootstrap indices (i.i.d. or moving-block)
        def _draw_indices(n: int) -> np.ndarray:
            """Return a length-n index sample with replacement. If block_size is set, use moving-block bootstrap."""
            if block_size is None or int(block_size) <= 1 or int(block_size) > n:
                # i.i.d. bootstrap (fast; ignores autocorrelation)
                return rng.integers(0, n, size=n)
            b = int(block_size)
            n_blocks = int(np.ceil(n / b))
            starts = rng.integers(0, n - b + 1, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + b) for s in starts])[:n]
            return idx

        n = len(common_idx)
        # iterate metrics
        for name in names_fc_metric_scores:
            # point estimate on full aligned data
            dict_val = get_metric_value(
                name,
                y_true=y_true,
                y_pred=y_pred,
                y_past=y_true,
                y_low=(y_low if has_low else None),
                y_high=(y_high if has_high else None),
            )
        # iterate metrics
        for name in names_fc_metric_scores:
            # point estimate on full aligned data
            dict_val = get_metric_value(
                name,
                y_true=y_true,
                y_pred=y_pred,
                y_past=y_true,
                y_low=(y_low if has_low else None),
                y_high=(y_high if has_high else None),
            )

            # if no bootstrap (few points or n_boot==0), keep mean=lower=upper as before
            if n_boot <= 0 or n < 4:
                for subname, v in dict_val.items():
                    df_val = pd.DataFrame([[v, v, v]], columns=["mean", "lower", "upper"])
                    dict_res[subname] = np.around(df_val, 4)
                continue

            # bootstrap distribution per sub-metric
            boot_vals = {k: [] for k in dict_val.keys()}

            for _ in range(n_boot):
                idx = _draw_indices(n)
                yt = y_true.iloc[idx]
                yp = y_pred.iloc[idx]
                yl = (y_low.iloc[idx] if has_low else None)
                yh = (y_high.iloc[idx] if has_high else None)

                sub = get_metric_value(
                    name,
                    y_true=yt,
                    y_pred=yp,
                    y_past=yt,
                    y_low=yl,
                    y_high=yh,
                )
                for k, v in sub.items():
                    boot_vals[k].append(v)

            # turn point estimate + quantiles into output frame
            for subname, point in dict_val.items():
                arr = np.asarray(boot_vals[subname], dtype=float)
                lo, hi = np.quantile(arr, [alpha, 1 - alpha])
                df_val = pd.DataFrame([[point, lo, hi]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)
        return dict_res
    def _safe_call(func, y):
        try:
            out = func(y)
            if out is None:
                return {}
            return out
        except Exception:
            return {}
    list_dict_res = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_dict_res[count] for count, y_name in enumerate(Y_to_pred.columns)}

    return out, {}
insample.name = "In-sample fit"

#@register
def backtest_k(Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, fc_train=None, fc_eval=None, **kwargs):
    """Backtest(k): refit and forecast on k-step last windows, averaged over n windows of length W."""

    # Split model_params into meta (payload etc.) and user (real hyperparams)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # Load side-channel payload (path is inside meta)
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_train / list_fc
    if payload_path and os.path.exists(payload_path):
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)
        if isinstance(bundle, dict):
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]
    if fc_train is None:
        v = kwargs.get("fc_train")
        if v is None:
            v = kwargs.get("list_fc")
        fc_train = v
    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    # CI/Bootstrap settings from kwargs
    n_boot = int(kwargs.get("n_boot", 500))          # number of bootstrap resamples
    ci_level = float(kwargs.get("ci_level", 0.95))   # confidence level, e.g., 0.95
    block_size = kwargs.get("block_size", None)      # moving-block size; None => i.i.d. bootstrap
    random_state = kwargs.get("random_state", 42)    # RNG seed for reproducibility
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - ci_level) / 2.0

    Y_to_pred_cut = cut_last_non_na(Y_to_pred, fc_horizon).copy()
    diff = len(Y_to_pred_cut[Y_to_pred_cut.columns[0]].dropna(axis=0)) - 2*model_params['m'] - 5
    if diff <= 0:
        fc_horizon -= abs(diff)
        fc_horizon = max(1, fc_horizon)

    if fc_train is None:
        # fc for each window
        dict_fc = get_fc_results(Y=cut_last_non_na(Y_to_pred, fc_horizon), name=model_name, steps=int(fc_horizon), **model_params)
    else:
        dict_fc = get_fc_results(name=model_name, Y=cut_last_non_na(Y_to_pred, fc_horizon), steps=fc_horizon, **model_params, pretrained=fc_train[list(fc_train.keys())[0]]['model'])

    def get_pred_y(y):
        dict_res = {}
        # do forecast for backtest
        y_to_fc = y.iloc[:-fc_horizon].copy()
        y_true = y.iloc[-fc_horizon:].copy()
        df_fc = dict_fc[y.name]['forecast']

        # align predictions to the forecast horizon index (avoid misalignment)
        y_pred = df_fc.get("mean", pd.Series(index=y_true.index, dtype=float)).reindex(y_true.index)
        y_low = df_fc.get("lower", pd.Series(index=y_true.index, dtype=float)).reindex(y_true.index)
        y_high = df_fc.get("upper", pd.Series(index=y_true.index, dtype=float)).reindex(y_true.index)
        # align predictions to the forecast horizon index (avoid misalignment)
        y_pred = df_fc.get("mean", pd.Series(index=y_true.index, dtype=float)).reindex(y_true.index)
        y_low = df_fc.get("lower", pd.Series(index=y_true.index, dtype=float)).reindex(y_true.index)
        y_high = df_fc.get("upper", pd.Series(index=y_true.index, dtype=float)).reindex(y_true.index)

        # drop positions where y_pred is NA and align y_true / bounds accordingly
        common_idx = y_true.index.intersection(y_pred.dropna().index)
        y_true = y_true.loc[common_idx]
        y_pred = y_pred.loc[common_idx]
        y_low = y_low.loc[common_idx]
        y_high = y_high.loc[common_idx]
        # drop positions where y_pred is NA and align y_true / bounds accordingly
        common_idx = y_true.index.intersection(y_pred.dropna().index)
        y_true = y_true.loc[common_idx]
        y_pred = y_pred.loc[common_idx]
        y_low = y_low.loc[common_idx]
        y_high = y_high.loc[common_idx]

        # flags for optional bounds
        has_low = not y_low.isna().all()
        has_high = not y_high.isna().all()
        # flags for optional bounds
        has_low = not y_low.isna().all()
        has_high = not y_high.isna().all()

        # tiny helper: draw bootstrap indices (i.i.d. or moving-block)
        def _draw_indices(n: int) -> np.ndarray:
            """Return a length-n index sample with replacement. If block_size is set, use moving-block bootstrap."""
            if block_size is None or int(block_size) <= 1 or int(block_size) > n:
                # i.i.d. bootstrap (fast; ignores autocorrelation)
                return rng.integers(0, n, size=n)
            b = int(block_size)
            n_blocks = int(np.ceil(n / b))
            starts = rng.integers(0, n - b + 1, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + b) for s in starts])[:n]
            return idx
        # tiny helper: draw bootstrap indices (i.i.d. or moving-block)
        def _draw_indices(n: int) -> np.ndarray:
            """Return a length-n index sample with replacement. If block_size is set, use moving-block bootstrap."""
            if block_size is None or int(block_size) <= 1 or int(block_size) > n:
                # i.i.d. bootstrap (fast; ignores autocorrelation)
                return rng.integers(0, n, size=n)
            b = int(block_size)
            n_blocks = int(np.ceil(n / b))
            starts = rng.integers(0, n - b + 1, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + b) for s in starts])[:n]
            return idx

        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
        dict_res = {}

        n = len(y_true)

        for name in names_fc_metric_scores:
            # point estimate on full aligned data (y_past=y_to_fc)

            dict_val = get_metric_value(
                name,
                y_true=y_true,
                y_pred=y_pred,
                y_past=y_to_fc,
                y_low=(y_low if has_low else None),
                y_high=(y_high if has_high else None),
            )

            # if no bootstrap (few points or n_boot==0), keep mean=lower=upper as before
            if n_boot <= 0 or n < 4:
                for subname, v in dict_val.items():
                    df_val = pd.DataFrame([[v, v, v]], columns=["mean", "lower", "upper"])
                    dict_res[subname] = np.around(df_val, 4)
                continue

            # bootstrap distribution per sub-metric
            boot_vals = {k: [] for k in dict_val.keys()}

            for _ in range(n_boot):
                idx = _draw_indices(n)
                yt = y_true.iloc[idx]
                yp = y_pred.iloc[idx]
                yl = (y_low.iloc[idx] if has_low else None)
                yh = (y_high.iloc[idx] if has_high else None)

                sub = get_metric_value(
                    name,
                    y_true=yt,
                    y_pred=yp,
                    y_past=y_to_fc,  # keep scaling context constant (e.g., for MASE-like metrics)
                    y_low=yl,
                    y_high=yh,
                )
                for k, v in sub.items():
                    boot_vals[k].append(v)

            # quantiles -> CI
            for subname, point in dict_val.items():
                arr = np.asarray(boot_vals[subname], dtype=float)
                lo, hi = np.quantile(arr, [alpha, 1 - alpha])
                df_val = pd.DataFrame([[point, lo, hi]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)

        if any(d.isna().any().any() for d in dict_res.values()):
            raise Exception('preds are nan ', y_to_fc, y_pred, y_true)
        return dict_res
    def _safe_call(func, y):
        try:
            out = func(y)
            if out is None:# or not isinstance(out, (tuple, list)) or len(out) != 2:
                return {}
            return out
        except Exception:
            return {}
    list_dict_res = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_dict_res[count] for count, y_name in enumerate(Y_to_pred.columns)}
    return out, {}
backtest_k.name = "Backtest"

@register
def sim_cv_global_quantiles(
    Y: pd.DataFrame,
    Y_to_pred: pd.DataFrame,
    model_name: str,
    model_params: dict,
    fc_horizon: int,
    *,
    Y_train=None,
    X_raw_train=None,
    X_reduced_train=None,
    pca_pipe_train=None,
    meta=None,
    X_train=None,
    X_target=None,
    fc_train=None,
    fc_eval=None,
    **kwargs,
):
    """SimCV-based baseline using global metric distribution over all training series."""

    n = 10
    # Split model_params into meta (payload, etc.) and user (real hyperparameters)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})

    # Load side-channel payload, if present (same pattern as in sim_cv)
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    if payload_path and os.path.exists(payload_path):

        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if X_train is None and "X_train" in bundle:
                X_train = bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target = bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]
            if fc_eval is None and "fc_eval" in bundle:
                fc_eval = bundle["fc_eval"]

    # Accept synonyms forwarded via kwargs (no boolean "or" on DataFrames!)
    if X_train is None:
        v = kwargs.get("X_train")
        if v is None:
            v = kwargs.get("x_train")
        if v is None:
            v = kwargs.get("features")
        X_train = v
    if X_raw_train is None:
        v = kwargs.get("X_raw_train")
        if v is None:
            v = kwargs.get("x_raw_train")
        X_raw_train = v
    if X_reduced_train is None:
        v = kwargs.get("X_reduced_train")
        if v is None:
            v = kwargs.get("x_reduced_train")
        X_reduced_train = v
    if pca_pipe_train is None:
        v = kwargs.get("pca_pipe_train")
        if v is None:
            v = kwargs.get("pca_pipe_train")
        pca_pipe_train = v
    if meta is None:
        v = kwargs.get("meta")
        if v is None:
            v = kwargs.get("meta")
        meta = v
    if X_target is None:
        v = kwargs.get("X_target")
        X_target = v
    if fc_train is None:
        v = kwargs.get("fc_train")
        if v is None:
            v = kwargs.get("list_fc")
        fc_train = v
    if fc_eval is None:
        v = kwargs.get("fc_eval")
        if v is None:
            v = kwargs.get("list_fc_eval")
        fc_eval = v

    # Use only user parameters from here on, consistent with other predictors
    if "__user__" in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    # Construct Y_train in the same way as sim_cv if not provided
    if Y_train is None:
        Y_train = split_windows(
            Y,
            n,
            int(model_params["m"] * 2 + 2 * fc_horizon * (fc_horizon / model_params["m"])),
            sep="_feat_",
        )

    # Prepare features if needed (keeps interface identical to sim_cv)
    if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
        from .helpers import prep_X

        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(
            cut_last_non_na(Y_train, fc_horizon)
        )
    if X_target is None:
        from .helpers import prep_x

        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

    # Compute (or reuse) forecasts for all training windows
    if fc_train is None:
        dict_df_fc = {}
        for window in range(n):
            cols_win = Y_train.columns.str.contains(f"_feat_{window}")
            Y_win = Y_train.loc[:, cols_win]
            if Y_win.empty:
                continue
            Y_win_cut = cut_last_non_na(Y_win, fc_horizon)
            dict_df_fc.update(
                get_fc_results(
                    Y=Y_win_cut,
                    name=model_name,
                    steps=int(fc_horizon),
                    **model_params,
                )
            )
    else:
        # Use a pretrained model from the bundle if available
        Y_train_cut = cut_last_non_na(Y_train, fc_horizon)
        dict_df_fc = get_fc_results(
            name=model_name,
            Y=Y_train_cut,
            steps=fc_horizon,
            **model_params,
            pretrained=fc_train[list(fc_train.keys())[0]]["model"],
        )

    # Aggregate metric values over all training time series
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
    # submetric_name -> list of values over all training series
    agg_values = {}

    for ts in Y_train.columns:
        s = Y_train[ts].dropna()
        if len(s) <= fc_horizon:
            continue

        y_train_ts = s.iloc[:-fc_horizon]
        y_true = s.iloc[-fc_horizon:]

        # Retrieve forecast for this training series
        try:
            df_fc = dict_df_fc[ts]["forecast"]
        except Exception:
            from .helpers import make_df_fc_meanfill

            df_fc = make_df_fc_meanfill(y_train_ts, fc_horizon)["forecast"]

        y_pred = df_fc["mean"].dropna()
        y_low = df_fc["lower"].dropna()
        y_high = df_fc["upper"].dropna()

        if len(y_pred) != fc_horizon:
            continue

        # Evaluate all forecast metrics for this series
        for name in names_fc_metric_scores:
            dict_val = get_metric_value(
                name,
                y_true=y_true,
                y_pred=y_pred,
                y_past=y_train_ts,
                y_low=y_low,
                y_high=y_high,
            )
            for subname, v in dict_val.items():
                agg_values.setdefault(subname, []).append(float(v))

    # Turn aggregated values into mean / 2.5% / 97.5% quantiles
    dict_res_global = {}
    global_stats = {}

    for subname, vals in agg_values.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            df_val = pd.DataFrame(
                [[np.nan, np.nan, np.nan]],
                columns=["mean", "lower", "upper"],
            )
            stats = {"mean": np.nan, "lower": np.nan, "upper": np.nan}
        else:
            mean_val = float(np.nanmean(arr))
            q_low, q_up = np.quantile(arr, [0.05, 0.95])
            df_val = pd.DataFrame(
                [[mean_val, q_low, q_up]],
                columns=["mean", "lower", "upper"],
            )
            stats = {"mean": mean_val, "lower": float(q_low), "upper": float(q_up)}
        dict_res_global[subname] = np.around(df_val, 4)
        global_stats[subname] = stats

    # Very defensive fallback if no metrics could be computed at all
    if not dict_res_global:
        df_val = pd.DataFrame(
            [[np.nan, np.nan, np.nan]],
            columns=["mean", "lower", "upper"],
        )
        dict_res_global = {"dummy": np.around(df_val, 4)}
        global_stats = {"dummy": {"mean": np.nan, "lower": np.nan, "upper": np.nan}}

    # For every target series, return the same global metric distribution
    out = {y_name: dict_res_global for y_name in Y_to_pred.columns}

    # Info dictionary, compatible with sim_cv structure
    dict_info = {
        "X_train": X_train,
        "X_target": X_target,
        "n_train_ts": len(Y_train.columns),
        "train_ts": list(Y_train.columns),
        "global_stats": global_stats,
    }
    dict_info["per_ts"] = {
        y_name: {"used_train_ts": list(Y_train.columns)}
        for y_name in Y_to_pred.columns
    }

    return out, dict_info
sim_cv_global_quantiles.name = "Baseline"


@register
def rolling_cv(
    Y_to_pred: pd.DataFrame,
    model_name: str,
    model_params: dict,
    fc_horizon: int,
    *,
    fc_train=None,
    fc_eval=None,
    **kwargs
):
    """RollingCV: fixed-length rolling origin with horizon h over last S_roll samples.
    Point prediction: median over construction windows.
    Interval prediction: raw 90% quantile interval over construction windows, then conformal widening
    using the last two rolling windows as calibration windows pooled across all series.
    """
    # number of rolling splits/windows ---
    S_roll = 15
    S_cal = 2
    alpha = 0.10  # 90% PI

    # Split model_params into meta (payload etc.) and user (real hyperparams)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})

    # Load side-channel payload (path is inside meta)
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_train / list_fc
    if payload_path and os.path.exists(payload_path):
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)
        if isinstance(bundle, dict):
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]
            if fc_eval is None:
                if "fc_eval" in bundle:
                    fc_eval = bundle["fc_eval"]
                elif "list_fc_eval" in bundle:
                    fc_eval = bundle["list_fc_eval"]

    if fc_train is None:
        v = kwargs.get("fc_train")
        if v is None:
            v = kwargs.get("list_fc")
        fc_train = v
    if fc_eval is None:
        v = kwargs.get("fc_eval")
        if v is None:
            v = kwargs.get("list_fc_eval")
        fc_eval = v

    if "__user__" in (model_params or {}):
        model_params = (model_params or {}).get("__user__", model_params or {})

    # window construction
    df_win = split_windows(
        Y_to_pred,
        n=int(S_roll),
        window_length=int(model_params["m"] * 2 + fc_horizon * 2),
        fallback_length=int(model_params["m"] * 2 + fc_horizon + int(S_roll)),
        sep="__rol_",
    )

    df_win_cut = cut_last_non_na(df_win, fc_horizon).copy()
    diff = len(df_win_cut[df_win_cut.columns[0]].dropna(axis=0)) - 2 * model_params["m"] - 5
    if diff <= 0:
        fc_horizon -= abs(diff)
        fc_horizon = max(1, fc_horizon)

    # forecasts for each window
    if fc_train is None:
        dict_fc = {}
        for window in range(S_roll):
            dict_fc.update(
                get_fc_results(
                    Y=cut_last_non_na(
                        df_win.loc[:, df_win.columns.str.contains(f"__rol_{window}")], fc_horizon
                    ),
                    name=model_name,
                    steps=int(fc_horizon),
                    **model_params,
                )
            )
    else:
        dict_fc = {}
        for window in range(S_roll):
            dict_fc.update(
                get_fc_results(
                    Y=cut_last_non_na(
                        df_win.loc[:, df_win.columns.str.contains(f"__rol_{window}")], fc_horizon
                    ),
                    name=model_name,
                    steps=int(fc_horizon),
                    **model_params,
                    pretrained=fc_train[list(fc_train.keys())[0]]["model"],
                )
            )

    def get_pred_y(y: pd.Series):
        """
        Returns:
          pred_dict[submetric] -> 1x3 DataFrame with columns ["mean","lower","upper"] (raw, uncalibrated)
          viol_dict[submetric] -> list of nonconformity scores from calibration windows (may be empty)
        """
        dict_res = {}
        dict_viol = {}

        H = int(fc_horizon)
        y_sets = []

        if not df_win.empty and len(df_win) > H:
            cols = list(df_win.loc[:, df_win.columns.str.contains(y.name)].columns)  # window order
            for col in cols:
                s = df_win[col].dropna()
                y_train = s.iloc[:-H]
                y_true = s.iloc[-H:]
                if len(y_train) == 0 or len(y_true) != H:
                    continue

                df_fc = dict_fc[col]["forecast"]
                y_pred = df_fc["mean"].dropna()
                y_low = df_fc["lower"].dropna()
                y_high = df_fc["upper"].dropna()
                if len(y_pred) == H:
                    y_sets.append((y_true, y_pred, y_train, y_low, y_high))

        if len(y_sets) == 0:
            return {}, {}

        # Evaluate metrics using the cached forecasts
        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
        # determine available submetrics using the first window
        first_keys = get_metric_value(
            name=names_fc_metric_scores[0],
            y_true=y_sets[0][0],
            y_pred=y_sets[0][1],
            y_past=y_sets[0][2],
            y_low=y_sets[0][3],
            y_high=y_sets[0][4],
        ).keys()

        subnames_fc_metrics = [
            list(
                get_metric_value(
                    name=name,
                    y_true=y_sets[0][0],
                    y_pred=y_sets[0][1],
                    y_past=y_sets[0][2],
                    y_low=y_sets[0][3],
                    y_high=y_sets[0][4],
                ).keys()
            )
            for name in names_fc_metric_scores
        ]

        for count_name, name in enumerate(names_fc_metric_scores):
            df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
            for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
                dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for key in dict_val.keys():
                    df_res.at[count, key] = float(dict_val[key])

            # rolling-window split into construction vs calibration part
            n_total = len(df_res)
            n_cal = S_cal if n_total >= (S_cal + 1) else 0  # need at least 1 construction window
            n_fit = n_total - n_cal if n_cal > 0 else n_total

            for subname in subnames_fc_metrics[count_name]:
                vals = pd.to_numeric(df_res[subname], errors="coerce").to_numpy(dtype=float)

                fit_vals = vals[:n_fit]
                cal_vals = vals[n_fit:] if n_cal > 0 else np.array([], dtype=float)

                # point prediction: median on construction windows
                m_hat = float(np.nanmedian(fit_vals)) if len(fit_vals) else np.nan

                # raw 90% interval on construction windows
                m_low = float(np.nanquantile(fit_vals, 0.05)) if len(fit_vals) else np.nan
                m_up = float(np.nanquantile(fit_vals, 0.95)) if len(fit_vals) else np.nan

                # collect nonconformity scores on calibration windows (raw violation)
                viols = []
                if len(cal_vals):
                    for m in cal_vals:
                        if np.isnan(m) or np.isnan(m_low) or np.isnan(m_up):
                            continue
                        viols.append(float(max(m_low - m, m - m_up, 0.0)))
                dict_viol[subname] = viols

                df_val = pd.DataFrame([[m_hat, m_low, m_up]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)

        # fail fast if all predictions are NaN
        if any(d.isna().any().any() for d in dict_res.values()):
            raise Exception("preds are nan ", df_win, df_win.sum(), y_sets)

        return dict_res, dict_viol

    def _safe_call(func, y):
        try:
            out = func(y)
            if out is None:
                return {}, {}
            return out
        except Exception:
            return {}, {}

    # parallel per series
    results = Parallel(n_jobs=-1)(
        delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items()
    )
    list_pred = [r[0] for r in results]
    list_viol = [r[1] for r in results]

    # assemble predictions per series
    out = {y_name: list_pred[count] for count, y_name in enumerate(Y_to_pred.columns)}

    # conformal calibration: pool violations across all series for each submetric
    viol_pool = {}
    for vd in list_viol:
        for subname, viols in (vd or {}).items():
            if viols is None or len(viols) == 0:
                continue
            viol_pool.setdefault(subname, []).extend([float(v) for v in viols if not np.isnan(v)])

    # conformal quantile (alpha=0.10) per submetric; if no violations -> qhat=0
    qhat = {}
    for subname, s_list in viol_pool.items():
        s_arr = np.asarray(s_list, dtype=float)
        s_arr = s_arr[~np.isnan(s_arr)]
        if len(s_arr) == 0:
            qhat[subname] = 0.0
            continue
        s_sorted = np.sort(s_arr)
        n = len(s_sorted)
        k = int(np.ceil((n + 1) * (1 - alpha)))  # conformal index (1-based)
        k = min(max(k, 1), n)
        qhat[subname] = float(s_sorted[k - 1])

    # apply widening and clip to [0,1] (metric scale)
    for y_name, pred_dict in out.items():
        if not pred_dict:
            continue
        for subname, df_val in pred_dict.items():
            if df_val is None or df_val.empty:
                continue
            q = float(qhat.get(subname, 0.0))
            lower_raw = float(df_val.loc[df_val.index[0], "lower"])
            upper_raw = float(df_val.loc[df_val.index[0], "upper"])

            lower_cal = max(0.0, min(1.0, lower_raw - q))
            upper_cal = max(0.0, min(1.0, upper_raw + q))

            df_val.loc[df_val.index[0], "lower"] = lower_cal
            df_val.loc[df_val.index[0], "upper"] = upper_cal
            pred_dict[subname] = np.around(df_val, 4)

    return out, {}

rolling_cv.name = "RollingCV"

_TUNED_PREDICTOR_CACHE = {
    "sim_cv": {},
    "cl_kmeans_cv": {},
    "cl_hier_cv": {},
    "cl_density_cv": {},
    "meta_lightgbm": {},
}

def _safe_float(x):
    try:
        v = float(x)
    except Exception:
        return np.nan
    return v if np.isfinite(v) else np.nan

def _parse_split_idx(name) -> int | None:
    s = str(name)
    patterns = [
        r"_feat_(\d+)$",
        r"_split(\d+)$",
        r"_window_(\d+)$",
        r"_(\d+)$",
    ]
    for pat in patterns:
        m = re.search(pat, s)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                continue
    return None

def _split_train_opt_keys(keys, train_frac: float = 2.0 / 3.0):
    key_list = [str(k) for k in list(keys)]
    parsed = [(k, _parse_split_idx(k)) for k in key_list]
    idx_vals = [i for _k, i in parsed if i is not None]

    if not idx_vals:
        n = len(key_list)
        if n <= 1:
            return key_list, []
        cut = max(1, int(np.floor(n * train_frac)))
        cut = min(cut, n - 1)
        return key_list[:cut], key_list[cut:]

    unique_idx = sorted(set(idx_vals))
    if len(unique_idx) <= 1:
        return key_list, []

    cut_count = int(np.floor(len(unique_idx) * train_frac))
    cut_count = max(1, min(cut_count, len(unique_idx) - 1))

    train_idx = set(unique_idx[:cut_count])
    opt_idx = set(unique_idx[cut_count:])

    train = [k for k, i in parsed if i in train_idx]
    opt = [k for k, i in parsed if i in opt_idx]

    if not train or not opt:
        n = len(key_list)
        if n <= 1:
            return key_list, []
        cut = max(1, int(np.floor(n * train_frac)))
        cut = min(cut, n - 1)
        return key_list[:cut], key_list[cut:]

    return train, opt

def _cache_key(predictor_name: str, Y_train: pd.DataFrame, fc_horizon: int, model_name: str, model_params: dict):
    payload = {
        "predictor": str(predictor_name),
        "columns": [str(c) for c in list(Y_train.columns)],
        "shape": [int(Y_train.shape[0]), int(Y_train.shape[1])],
        "fc_horizon": int(fc_horizon),
        "model_name": str(model_name),
        "model_params": model_params,
    }
    digest = hashlib.md5(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return digest

def _sanitize_feature_df(X: pd.DataFrame) -> pd.DataFrame:
    Xn = X.copy()
    for c in Xn.columns:
        Xn[c] = pd.to_numeric(Xn[c], errors="coerce")
    Xn = Xn.replace([np.inf, -np.inf], np.nan)
    med = Xn.median(axis=0, numeric_only=True)
    med = med.fillna(0.0)
    Xn = Xn.fillna(med)
    return Xn

def _extract_neighbor_names(neigh_obj):
    if neigh_obj is None:
        return []

    if isinstance(neigh_obj, pd.DataFrame):
        if neigh_obj.empty:
            return []
        if len(neigh_obj.index) > 0:
            return [str(k) for k in list(neigh_obj.index)]
        if neigh_obj.shape[1] > 0:
            return [str(v) for v in neigh_obj.iloc[:, 0].tolist()]
        return []

    if isinstance(neigh_obj, pd.Series):
        return [str(k) for k in list(neigh_obj.index)]

    if isinstance(neigh_obj, dict):
        return [str(k) for k in neigh_obj.keys()]

    if isinstance(neigh_obj, (list, tuple, np.ndarray, pd.Index)):
        out = []
        for it in list(neigh_obj):
            if isinstance(it, dict):
                key = it.get("ts") or it.get("series") or it.get("name") or it.get("key") or it.get("id")
                if key is not None:
                    out.append(str(key))
                continue
            if isinstance(it, (list, tuple)) and len(it) >= 1:
                out.append(str(it[0]))
            else:
                out.append(str(it))
        return out

    return [str(neigh_obj)]

def _empty_cluster_target(index_like):
    return pd.DataFrame(index=list(index_like), columns=["label"], dtype=float)

def _compute_train_fc_dict(*, Y_train: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, fc_train, n_windows: int = 10):
    if fc_train is None:
        dict_df_fc = {}
        for window in range(int(n_windows)):
            part = Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")]
            if part.empty:
                continue
            dict_df_fc.update(
                get_fc_results(
                    Y=cut_last_non_na(part, fc_horizon),
                    name=model_name,
                    steps=int(fc_horizon),
                    **model_params,
                )
            )
        return dict_df_fc

    pretrained = None
    try:
        first_key = list(fc_train.keys())[0]
        if isinstance(fc_train[first_key], dict):
            pretrained = fc_train[first_key].get("model")
    except Exception:
        pretrained = None

    if pretrained is not None:
        return get_fc_results(
            name=model_name,
            Y=cut_last_non_na(Y_train, fc_horizon),
            steps=fc_horizon,
            **model_params,
            pretrained=pretrained,
        )

    return get_fc_results(
        Y=cut_last_non_na(Y_train, fc_horizon),
        name=model_name,
        steps=int(fc_horizon),
        **model_params,
    )

def _ensure_forecast_df(df_fc_candidate, y_past, fc_horizon):
    df_fc = None
    try:
        if isinstance(df_fc_candidate, dict) and "forecast" in df_fc_candidate:
            df_fc = df_fc_candidate["forecast"]
        elif isinstance(df_fc_candidate, pd.DataFrame):
            df_fc = df_fc_candidate
    except Exception:
        df_fc = None

    if df_fc is None:
        from .helpers import make_df_fc_meanfill
        fallback = make_df_fc_meanfill(y_past, fc_horizon)
        if isinstance(fallback, dict) and "forecast" in fallback:
            return fallback["forecast"]
        if isinstance(fallback, pd.DataFrame):
            return fallback
        return None

    return df_fc

def _series_metric_profile(ts_name: str, Y_train: pd.DataFrame, dict_df_fc: dict, fc_horizon: int, metric_names: list[str]):
    if ts_name not in Y_train.columns:
        return None
    s = Y_train[ts_name].dropna()
    if len(s) <= fc_horizon:
        return None

    y_past = s.iloc[:-fc_horizon]
    y_true = s.iloc[-fc_horizon:]
    if len(y_past) == 0 or len(y_true) != fc_horizon:
        return None

    df_fc_raw = dict_df_fc.get(ts_name)
    df_fc = _ensure_forecast_df(df_fc_raw, y_past, fc_horizon)
    if df_fc is None or "mean" not in df_fc.columns:
        return None

    y_pred = pd.to_numeric(df_fc["mean"], errors="coerce").iloc[-fc_horizon:]
    if len(y_pred) != fc_horizon or y_pred.isna().all():
        return None

    if "lower" in df_fc.columns:
        y_low = pd.to_numeric(df_fc["lower"], errors="coerce").iloc[-fc_horizon:]
    else:
        y_low = y_pred.copy()

    if "upper" in df_fc.columns:
        y_high = pd.to_numeric(df_fc["upper"], errors="coerce").iloc[-fc_horizon:]
    else:
        y_high = y_pred.copy()

    out = {}
    for mname in metric_names:
        try:
            d = get_metric_value(mname, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
        except Exception:
            continue
        for subname, val in (d or {}).items():
            fv = _safe_float(val)
            if np.isfinite(fv):
                out[str(subname)] = fv
    return out if out else None

def _build_profiles(Y_train: pd.DataFrame, dict_df_fc: dict, fc_horizon: int):
    metric_names = list(FC_METRICS_SCORES.keys())
    profiles = {}
    for ts in Y_train.columns:
        p = _series_metric_profile(ts, Y_train, dict_df_fc, fc_horizon, metric_names)
        if p:
            profiles[str(ts)] = p
    return profiles

def _aggregate_profiles_to_pred(profile_map: dict, series_names: list[str]):
    vals = {}
    for ts in series_names:
        p = profile_map.get(str(ts))
        if not p:
            continue
        for subname, v in p.items():
            fv = _safe_float(v)
            if np.isfinite(fv):
                vals.setdefault(str(subname), []).append(fv)

    out = {}
    for subname, arr in vals.items():
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            continue
        df_val = pd.DataFrame(
            [[float(np.nanmean(a)), float(np.nanquantile(a, 0.05)), float(np.nanquantile(a, 0.95))]],
            columns=["mean", "lower", "upper"],
        )
        out[subname] = np.around(df_val, 4)
    return out

def _profile_triples(pred_obj: dict):
    triples = {}
    for subname, val in (pred_obj or {}).items():
        if isinstance(val, pd.DataFrame) and not val.empty:
            row = val.iloc[0]
            m = _safe_float(row.get("mean"))
            l = _safe_float(row.get("lower"))
            u = _safe_float(row.get("upper"))
            if np.isfinite(m):
                if not np.isfinite(l):
                    l = m
                if not np.isfinite(u):
                    u = m
                if l > u:
                    l, u = u, l
                triples[str(subname)] = (m, l, u)
    return triples

def _metric_scale_map(true_profiles: dict):
    by_metric = {}
    for _ts, mp in (true_profiles or {}).items():
        for subname, v in (mp or {}).items():
            fv = _safe_float(v)
            if np.isfinite(fv):
                by_metric.setdefault(str(subname), []).append(fv)

    out = {}
    for subname, arr in by_metric.items():
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            out[subname] = (0.0, 1.0)
            continue
        lo = float(np.nanmin(a))
        hi = float(np.nanmax(a))
        if not np.isfinite(lo) or not np.isfinite(hi):
            out[subname] = (0.0, 1.0)
        elif hi <= lo:
            out[subname] = (lo - 1.0, hi + 1.0)
        else:
            out[subname] = (lo, hi)
    return out

def _evaluate_candidate(pred_by_ts: dict, true_profiles: dict, scale_map: dict):
    abs_vals = []
    mis_vals = []
    for ts, pred_obj in (pred_by_ts or {}).items():
        true_map = (true_profiles or {}).get(str(ts))
        if not true_map:
            continue
        triples = _profile_triples(pred_obj)
        for subname, (m, l, u) in triples.items():
            x_true = _safe_float(true_map.get(subname))
            if not np.isfinite(x_true):
                continue

            ae = get_pred_metric_value("abs_diff", x_true=x_true, x_pred=m)
            ae = _safe_float(ae)
            if np.isfinite(ae):
                abs_vals.append(ae)

            scale = scale_map.get(subname, (0.0, 1.0))
            mis = get_pred_metric_value("mis", x_true=x_true, x_interval=(l, u), x_scale=scale)
            mis = _safe_float(mis)
            if np.isfinite(mis):
                mis_vals.append(mis)

    abs_mean = float(np.nanmean(abs_vals)) if len(abs_vals) else np.inf
    mis_mean = float(np.nanmean(mis_vals)) if len(mis_vals) else np.inf
    return abs_mean, mis_mean

def _rank_values(values: dict):
    items = [(k, v) for k, v in values.items() if np.isfinite(v)]
    if not items:
        return {k: np.inf for k in values.keys()}

    items.sort(key=lambda kv: (kv[1], str(kv[0])))
    ranks = {}
    i = 0
    n = len(items)
    while i < n:
        j = i
        while j + 1 < n and items[j + 1][1] == items[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[items[k][0]] = float(avg_rank)
        i = j + 1

    fallback = float(len(items) + 1)
    for k in values.keys():
        ranks.setdefault(k, fallback)
    return ranks

def _select_best_by_rank(candidate_scores: dict):
    if not candidate_scores:
        return None

    abs_dict = {k: float(v.get("abs", np.inf)) for k, v in candidate_scores.items()}
    mis_dict = {k: float(v.get("mis", np.inf)) for k, v in candidate_scores.items()}

    abs_ranks = _rank_values(abs_dict)
    finite_mis = any(np.isfinite(v) for v in mis_dict.values())
    mis_ranks = _rank_values(mis_dict) if finite_mis else {k: 0.0 for k in mis_dict.keys()}

    best_key = None
    best_tuple = None
    for k in candidate_scores.keys():
        score = (abs_ranks[k] + mis_ranks[k]) / (2.0 if finite_mis else 1.0)

        if finite_mis:
            tie_tuple = (score, mis_dict[k], str(k))
        else:
            tie_tuple = (score, abs_dict[k], str(k))

        if best_tuple is None or tie_tuple < best_tuple:
            best_tuple = tie_tuple
            best_key = k

    return best_key

def _fit_dbscan_target_clusters(X_arr: np.ndarray, target_clusters: int):
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors

    n = int(X_arr.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=int)

    min_samples = max(2, min(5, n))
    nn = NearestNeighbors(n_neighbors=min_samples, metric="euclidean").fit(X_arr)
    dists, _ = nn.kneighbors(X_arr)
    kdist = np.sort(dists[:, -1])

    eps = float(np.quantile(kdist, 0.90))
    eps = max(eps, 1e-6)

    best_labels = None
    best_diff = np.inf

    for _ in range(80):
        labels = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit_predict(X_arr)
        unique = np.unique(labels)
        n_clusters = int(np.sum(unique != -1))
        diff = abs(n_clusters - int(target_clusters))

        if n_clusters > 0 and diff < best_diff:
            best_diff = diff
            best_labels = labels.copy()

        if n_clusters < int(target_clusters):
            eps *= 0.90
        elif n_clusters > int(target_clusters):
            eps *= 1.10
        else:
            break

    if best_labels is None:
        best_labels = np.zeros(n, dtype=int)
    return best_labels

def _predict_with_cluster_state(y_name: str, X_target: pd.DataFrame, X_fit: pd.DataFrame, df_labels: pd.DataFrame, profile_map: dict):
    from sklearn.metrics.pairwise import euclidean_distances

    if y_name not in X_target.index or X_fit.empty or df_labels.empty:
        return {}, {"nearest_ts": pd.Series(dtype=float), "label": np.nan}

    x_row = pd.to_numeric(X_target.loc[y_name], errors="coerce")
    x_row = x_row.reindex(X_fit.columns).fillna(X_fit.median(axis=0, numeric_only=True).fillna(0.0))

    dist = euclidean_distances(X_fit.to_numpy(dtype=float), x_row.to_numpy(dtype=float).reshape(1, -1))
    idx = int(np.argmin(dist[:, 0]))
    lbl = df_labels.iloc[idx, 0]

    members = df_labels.index[df_labels["label"].eq(lbl)].tolist()
    members = [str(m) for m in members if str(m) in profile_map]

    if not members:
        fallback = [str(df_labels.index[idx])]
        members = [m for m in fallback if m in profile_map]

    pred = _aggregate_profiles_to_pred(profile_map, members)
    nearest_ts = pd.Series(index=members, data=np.zeros(len(members)), name=y_name)
    return pred, {"nearest_ts": nearest_ts, "label": lbl}

def _resolve_payload_inputs(
    *,
    model_params: dict,
    kwargs: dict,
    Y_train,
    X_raw_train,
    X_reduced_train,
    pca_pipe_train,
    meta,
    X_train,
    X_target,
    fc_train,
    fc_eval
):
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})

    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    if payload_path and os.path.exists(payload_path):
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)
        if isinstance(bundle, dict):
            if Y_train is None and "Y_train" in bundle:
                Y_train = bundle["Y_train"]
            if X_train is None and "X_train" in bundle:
                X_train = bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target = bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]
            if fc_eval is None:
                if "fc_eval" in bundle:
                    fc_eval = bundle["fc_eval"]
                elif "list_fc_eval" in bundle:
                    fc_eval = bundle["list_fc_eval"]

    if X_train is None:
        X_train = kwargs.get("X_train") or kwargs.get("x_train") or kwargs.get("features")
    if X_raw_train is None:
        X_raw_train = kwargs.get("X_raw_train") or kwargs.get("x_raw_train")
    if X_reduced_train is None:
        X_reduced_train = kwargs.get("X_reduced_train") or kwargs.get("x_reduced_train")
    if pca_pipe_train is None:
        pca_pipe_train = kwargs.get("pca_pipe_train", pca_pipe_train)
    if meta is None:
        meta = kwargs.get("meta", meta)
    if X_target is None:
        X_target = kwargs.get("X_target", X_target)
    if fc_train is None:
        fc_train = kwargs.get("fc_train") or kwargs.get("list_fc")
    if fc_eval is None:
        fc_eval = kwargs.get("fc_eval") or kwargs.get("list_fc_eval")

    return user, _mp_meta, Y_train, X_raw_train, X_reduced_train, pca_pipe_train, meta, X_train, X_target, fc_train, fc_eval

@register
def sim_cv(
    Y: pd.DataFrame,
    Y_to_pred: pd.DataFrame,
    model_name: str,
    model_params: dict,
    fc_horizon: int,
    *,
    Y_train=None,
    X_raw_train=None,
    X_reduced_train=None,
    pca_pipe_train=None,
    meta=None,
    X_train=None,
    X_target=None,
    fc_train=None,
    fc_eval=None,
    **kwargs
):
    """SimCV (Nearest Neighbour predictor) with optional conformal interval calibration
    using the last two splits of Y_train (if split indices can be detected).
    """
    import re
    # original n kept
    n = 10
    # Load side-channel payload, if present
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})

    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    if payload_path and os.path.exists(payload_path):
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if X_train is None and "X_train" in bundle:
                X_train = bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target = bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]
            if fc_eval is None:
                if "fc_eval" in bundle:
                    fc_eval = bundle["fc_eval"]

    # Accept synonyms forwarded via kwargs
    if X_train is None:
        v = kwargs.get("X_train")
        if v is None:
            v = kwargs.get("x_train")
        if v is None:
            v = kwargs.get("features")
        X_train = v
    if X_raw_train is None:
        v = kwargs.get("X_raw_train")
        if v is None:
            v = kwargs.get("x_raw_train")
        X_raw_train = v
    if X_reduced_train is None:
        v = kwargs.get("X_reduced_train")
        if v is None:
            v = kwargs.get("x_reduced_train")
        X_reduced_train = v
    if pca_pipe_train is None:
        v = kwargs.get("pca_pipe_train")
        pca_pipe_train = v
    if meta is None:
        v = kwargs.get("meta")
        meta = v
    if X_target is None:
        v = kwargs.get("X_target")
        X_target = v
    if fc_train is None:
        v = kwargs.get("fc_train")
        if v is None:
            v = kwargs.get("list_fc")
        fc_train = v
    if fc_eval is None:
        v = kwargs.get("fc_eval")
        if v is None:
            v = kwargs.get("list_fc_eval")
        fc_eval = v

    if "__user__" in (model_params or {}):
        model_params = (model_params or {}).get("__user__", model_params or {})

    # get Y_train
    if Y_train is None:
        Y_train = split_windows(
            Y,
            n,
            int(model_params["m"] * 2 + 2 * fc_horizon * (fc_horizon / model_params["m"])),
            sep="_feat_",
        )

    # prepare features
    if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
        from .helpers import prep_X
        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))

    if X_target is None:
        from .helpers import prep_x
        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

    dict_info = {"X_train": X_train, "X_target": X_target}

    # Forecasts for each training series/window
    if fc_train is None:
        dict_df_fc = {}
        for window in range(n):
            dict_df_fc.update(
                get_fc_results(
                    Y=cut_last_non_na(
                        Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")], fc_horizon
                    ),
                    name=model_name,
                    steps=int(fc_horizon),
                    **model_params,
                )
            )
    else:
        dict_df_fc = get_fc_results(
            name=model_name,
            Y=cut_last_non_na(Y_train, fc_horizon),
            steps=fc_horizon,
            **model_params,
            pretrained=fc_train[list(fc_train.keys())[0]]["model"],
        )

    # detect last 2 splits in Y_train and compute conformal qhat
    alpha = 0.10  # 90% PI

    def _extract_split_idx(colname: str):
        """Try to extract split index from column name (supports _feat_{i}, _split{i}, __rol_{i})."""
        if not isinstance(colname, str):
            return None
        m = re.search(r"(?:_feat_|_split|__rol_)(\d+)$", colname)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                return None
        return None

    # map each column to a split index (if detectable)
    col_to_idx = {c: _extract_split_idx(c) for c in Y_train.columns}
    idxs = sorted({i for i in col_to_idx.values() if i is not None})

    # default: no calibration
    cols_fit = list(Y_train.columns)
    cols_cal = []
    X_fit = X_train
    qhat = {}  # per submetric

    # if at least 2 distinct indices -> reserve last two indices for calibration
    if len(idxs) >= 2:
        cal_idxs = idxs[-2:]
        cols_cal = [c for c, i in col_to_idx.items() if i in cal_idxs]
        cols_fit = [c for c in Y_train.columns if c not in cols_cal]

        # guard: need non-empty fit pool
        if len(cols_fit) > 0 and len(cols_cal) > 0:
            # restrict neighbour pool to fit columns only
            try:
                X_fit = X_train.loc[cols_fit]
            except Exception:
                X_fit = X_train  # fallback (skip restriction if indexing differs)
                cols_fit = list(X_fit.index)

            # helper: compute "true" metric values for a given training series/window column
            def _true_metrics_for_col(ts_col: str):
                s = Y_train[ts_col].dropna()
                y_past = s.iloc[:-fc_horizon]
                y_true = s.iloc[-fc_horizon:]
                if len(y_past) == 0 or len(y_true) != fc_horizon:
                    return None
                try:
                    df_fc = dict_df_fc[ts_col]["forecast"]
                except Exception:
                    return None
                y_pred = df_fc["mean"].dropna()
                y_low = df_fc["lower"].dropna()
                y_high = df_fc["upper"].dropna()
                if len(y_pred) != fc_horizon:
                    return None

                # compute all metrics/submetrics
                out = {}
                for name in list(FC_METRICS_SCORES.keys()):
                    d = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                    for k_, v_ in d.items():
                        out[k_] = float(v_)
                return out

            # helper: compute raw (median, q05, q95) prediction for a pseudo-target feature vector
            def _raw_pred_from_neighbours(dict_features_y):
                # k heuristic (fixed behaviour)
                k = max(4, min(30, int(np.ceil(len(Y_train.columns) * 0.1))))

                nearest_ts = find_nearest_series_euclidean(X_fit, dict_features_y, k)

                # collect per-neighbour metric values
                per_neigh = []
                for ts in list(nearest_ts.index):
                    tm = _true_metrics_for_col(ts)
                    if tm is not None:
                        per_neigh.append(tm)

                if len(per_neigh) == 0:
                    return None, nearest_ts

                dfm = pd.DataFrame(per_neigh)  # rows = neighbours, cols = submetrics
                raw = {}
                for subname in dfm.columns:
                    vals = pd.to_numeric(dfm[subname], errors="coerce").to_numpy(dtype=float)
                    vals = vals[~np.isnan(vals)]
                    if len(vals) == 0:
                        continue
                    m_hat = float(np.nanmedian(vals))
                    m_lo = float(np.nanquantile(vals, 0.05))
                    m_hi = float(np.nanquantile(vals, 0.95))
                    raw[subname] = (m_hat, m_lo, m_hi)
                return raw, nearest_ts

            # build violation pool across calibration columns
            viol_pool = {}

            for ts_cal in cols_cal:
                # need features for this calibration instance
                try:
                    row = X_train.loc[ts_cal]
                except Exception:
                    continue
                dict_features_cal = {f: row[f] for f in X_target.columns if f in row.index}

                raw_pred, _ = _raw_pred_from_neighbours(dict_features_cal)
                true_m = _true_metrics_for_col(ts_cal)

                if raw_pred is None or true_m is None:
                    continue

                for subname, (_, lo, hi) in raw_pred.items():
                    if subname not in true_m:
                        continue
                    m = float(true_m[subname])
                    s_violation = float(max(lo - m, m - hi, 0.0))
                    viol_pool.setdefault(subname, []).append(s_violation)

            # compute conformal qhat per submetric
            for subname, s_list in viol_pool.items():
                s_arr = np.asarray(s_list, dtype=float)
                s_arr = s_arr[~np.isnan(s_arr)]
                if len(s_arr) == 0:
                    qhat[subname] = 0.0
                    continue
                s_sorted = np.sort(s_arr)
                ncal = len(s_sorted)
                k_idx = int(np.ceil((ncal + 1) * (1 - alpha)))  # 1-based
                k_idx = min(max(k_idx, 1), ncal)
                qhat[subname] = float(s_sorted[k_idx - 1])

    # Prediction on Y_to_pred (with calibrated intervals if qhat exists)
    def get_pred_y(y):
        dict_res = {}

        # transform to dict
        dict_features_y = {feature: X_target.loc[y.name][feature].squeeze() for feature in X_target.columns}

        # k heuristic (fixed behaviour)
        k = max(4, min(30, int(np.ceil(len(Y_train.columns) * 0.1))))

        # nearest series (restrict to fit pool if available)
        nearest_ts = find_nearest_series_euclidean(X_fit, dict_features_y, k)

        # fc results of neighbours
        y_sets = []
        for ts in list(nearest_ts.index):
            s = Y_train[ts].dropna()
            y_train = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_train) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except Exception:
                from .helpers import make_df_fc_meanfill
                df_fc = make_df_fc_meanfill(y_train, fc_horizon)["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_train, y_low, y_high))

        if len(y_sets) == 0:
            return {}, {"nearest_ts": nearest_ts}

        # Evaluate metrics using the cached forecasts
        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
        subnames_fc_metrics = [
            list(
                get_metric_value(
                    name=name,
                    y_true=y_sets[0][0],
                    y_pred=y_sets[0][1],
                    y_past=y_sets[0][2],
                    y_low=y_sets[0][3],
                    y_high=y_sets[0][4],
                ).keys()
            )
            for name in names_fc_metric_scores
        ]

        for count_name, name in enumerate(names_fc_metric_scores):
            df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
            for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
                dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for key in dict_val.keys():
                    df_res.at[count, key] = float(dict_val[key])

            for subname in subnames_fc_metrics[count_name]:
                vals = pd.to_numeric(df_res[subname], errors="coerce").to_numpy(dtype=float)
                vals = vals[~np.isnan(vals)]
                if len(vals) == 0:
                    continue

                # median + 90% (raw)
                m_hat = float(np.nanmedian(vals))
                m_low = float(np.nanquantile(vals, 0.05))
                m_up = float(np.nanquantile(vals, 0.95))

                # conformal widening (if qhat available)
                q = float(qhat.get(subname, 0.0))
                m_low_cal = max(0.0, min(1.0, m_low - q))
                m_up_cal = max(0.0, min(1.0, m_up + q))

                df_val = pd.DataFrame([[m_hat, m_low_cal, m_up_cal]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)

        if any(d.isna().any().any() for d in dict_res.values()):
            raise Exception("preds are nan ", Y_train, Y_train.sum(), fc_train, y_sets)

        return dict_res, {"nearest_ts": nearest_ts}

    def _safe_call(func, y):
        try:
            a, b = func(y)
            if a is None:
                return {}, {}
            return a, b
        except Exception:
            return {}, {}

    list_results = Parallel(n_jobs=-1)(
        delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items()
    )
    out = {y_name: list_results[count][0] for count, y_name in enumerate(Y_to_pred.columns)}
    dict_info["per_ts"] = {y_name: list_results[count][1] for count, y_name in enumerate(Y_to_pred.columns)}

    # expose calibration info (minimal; won't break callers)
    dict_info["interval_calibration"] = {
        "used": bool(len(cols_cal) > 0 and len(qhat) > 0),
        "alpha": alpha,
        "n_cal_cols": len(cols_cal),
        "cal_cols_example": cols_cal[:5],
        "qhat_per_submetric": qhat,
    }

    return out, dict_info
sim_cv.name = "Nearest Neighbour"

def _align_fill_like(df_like: pd.DataFrame, cols_like: pd.Index) -> pd.DataFrame:
    """Align df_like to cols_like and fill NaNs with column medians (robust) or 0."""
    df2 = df_like.reindex(columns=cols_like)
    meds = df2.median(axis=0, numeric_only=True)
    df2 = df2.fillna(meds)
    df2 = df2.fillna(0.0)
    return df2

def _split_cols_by_last_two(colnames):
    """Return (fit_cols, cal_cols) where cal_cols belong to the last 2 split indices.

    Works with names ending in e.g. '_feat_0' (split_windows) or '_split1' (split_df_train_val_test).
    """
    pat = re.compile(r"(?:_feat_|_split|__rol_)(\d+)$")
    idxs = {}
    for c in colnames:
        m = pat.search(str(c))
        if m:
            idxs[c] = int(m.group(1))
    if not idxs:
        return list(colnames), []

    uniq = sorted(set(idxs.values()))
    if len(uniq) < 3:
        # Not enough distinct splits to hold out 2 for calibration
        return list(colnames), []

    cal_ids = set(uniq[-2:])
    fit_cols = [c for c, i in idxs.items() if i not in cal_ids]
    cal_cols = [c for c, i in idxs.items() if i in cal_ids]

    # Keep original order
    fit_cols = [c for c in colnames if c in set(fit_cols)]
    cal_cols = [c for c in colnames if c in set(cal_cols)]

    return fit_cols, cal_cols

def _conformal_qhat_map(
    *,
    cols_cal: list,
    predict_interval_for_ts,  # callable(ts_key)->dict(metric->(m,l,u))
    profiles_true: dict,      # ts_key->dict(metric->float)
    alpha: float = 0.10,
):
    """Compute per-metric widening constant q_hat from calibration splits."""
    from math import ceil

    if not cols_cal:
        return {}

    # collect nonconformity scores per metric
    scores = {}
    n_used = 0

    for ts_key in cols_cal:
        if ts_key not in profiles_true:
            continue
        pred = predict_interval_for_ts(ts_key)
        true_prof = profiles_true[ts_key]
        if not pred:
            continue

        # pred: metric -> (m,l,u)
        for met, (m_hat, l_hat, u_hat) in pred.items():
            if met not in true_prof:
                continue
            y = true_prof[met]
            if y is None or not np.isfinite(y):
                continue
            s = max(l_hat - y, y - u_hat, 0.0)
            scores.setdefault(met, []).append(float(s))
        n_used += 1

    if n_used == 0:
        return {}

    q_hat = {}
    for met, arr in scores.items():
        if not arr:
            continue
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        gamma = ceil((arr.size + 1) * (1 - alpha)) / arr.size
        gamma = min(max(gamma, 0.0), 1.0)
        q_hat[met] = float(np.quantile(arr, gamma))

    return q_hat

def _apply_widening(dict_res: dict, q_hat_map: dict, clip01: bool = True) -> dict:
    """Apply q_hat widening in-place style to dict_res (metric->DataFrame mean/lower/upper)."""
    if not q_hat_map:
        return dict_res
    for met, df_out in dict_res.items():
        if met not in q_hat_map:
            continue
        q = float(q_hat_map[met])
        try:
            m = float(df_out["mean"].iloc[0])
            l = float(df_out["lower"].iloc[0]) - q
            u = float(df_out["upper"].iloc[0]) + q
            if clip01:
                l = max(0.0, l)
                u = min(1.0, u)
            if l > u:
                l, u = u, l
            dict_res[met] = np.around(pd.DataFrame([[m, l, u]], columns=["mean", "lower", "upper"]), 4)
        except Exception:
            continue
    return dict_res

def _reindex_labels_to_X(df_labels: pd.DataFrame, X_ref: pd.DataFrame) -> pd.DataFrame:
    """Return df_labels aligned to X_ref.index (same order)."""
    if df_labels is None or not hasattr(df_labels, "reindex"):
        return pd.DataFrame(index=X_ref.index, data={"label": np.zeros(len(X_ref.index), dtype=int)})

    out = df_labels.copy()
    if "label" not in out.columns:
        # allow single-column frames
        if out.shape[1] == 1:
            out.columns = ["label"]
        else:
            out["label"] = -1

    out = out.reindex(X_ref.index)
    out["label"] = pd.to_numeric(out["label"], errors="coerce").fillna(-1).astype(int)
    return out

def _nearest_label_from_X(
    X_ref: pd.DataFrame,
    df_labels_ref: pd.DataFrame,
    y_row: pd.DataFrame,
    *,
    euclidean_distances,
) -> tuple[int, str]:
    """Compute nearest training row in X_ref to y_row and return (label, closest_key)."""
    if X_ref is None or X_ref.empty:
        return 0, ""

    df_labels_ref = _reindex_labels_to_X(df_labels_ref, X_ref)

    # align / fill y to X_ref columns
    y_aligned = _align_fill_like(y_row, X_ref.columns)

    dist = euclidean_distances(
        X_ref.to_numpy(dtype=float),
        y_aligned.to_numpy(dtype=float),
    )  # (n_train, 1)

    idx_closest = int(np.argmin(dist[:, 0]))
    closest_key = str(X_ref.index[idx_closest])

    # index-safe label lookup
    try:
        label = int(df_labels_ref.loc[closest_key, "label"])
    except Exception:
        # last resort (should not happen if reindexing succeeded)
        label = int(df_labels_ref.iloc[idx_closest]["label"])

    return label, closest_key

@register
def cl_kmeans_cv(
    Y: pd.DataFrame,
    Y_to_pred: pd.DataFrame,
    model_name: str,
    model_params: dict,
    fc_horizon: int,
    *,
    Y_train=None,
    X_raw_train=None,
    X_reduced_train=None,
    pca_pipe_train=None,
    meta=None,
    X_train=None,
    X_target=None,
    fc_train=None,
    fc_eval=None,
    df_cluster_train=None,
    **kwargs,
):
    """ClKMeansCV with split-held-out conformal interval calibration on the last 2 splits.
    """
    n = 10
    # payload resolve
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})

    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    if payload_path and os.path.exists(payload_path):

        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if X_train is None and "X_train" in bundle:
                X_train = bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target = bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]
            if fc_eval is None:
                if "fc_eval" in bundle:
                    fc_eval = bundle["fc_eval"]
                elif "list_fc_eval" in bundle:
                    fc_eval = bundle["list_fc_eval"]

    if X_train is None:
        v = kwargs.get("X_train") or kwargs.get("x_train") or kwargs.get("features")
        X_train = v
    if X_raw_train is None:
        v = kwargs.get("X_raw_train") or kwargs.get("x_raw_train")
        X_raw_train = v
    if X_reduced_train is None:
        v = kwargs.get("X_reduced_train") or kwargs.get("x_reduced_train")
        X_reduced_train = v
    if pca_pipe_train is None:
        v = kwargs.get("pca_pipe_train")
        pca_pipe_train = v
    if meta is None:
        v = kwargs.get("meta")
        meta = v
    if X_target is None:
        v = kwargs.get("X_target")
        X_target = v
    if fc_train is None:
        v = kwargs.get("fc_train")
        if v is None:
            v = kwargs.get("list_fc")
        fc_train = v
    if fc_eval is None:
        v = kwargs.get("fc_eval")
        if v is None:
            v = kwargs.get("list_fc_eval")
        fc_eval = v

    if "__user__" in (model_params or {}):
        model_params = (model_params or {}).get("__user__", model_params or {})

    # build windows / features
    if Y_train is None:
        Y_train = split_windows(
            Y,
            n,
            int(model_params["m"] * 2 + 2 * fc_horizon * (fc_horizon / model_params["m"])),
            sep="_feat_",
        )

    if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
        from .helpers import prep_X

        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))

    if X_target is None:
        from .helpers import prep_x

        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

    # split keys into fit vs cal (last 2 splits reserved for calibration)
    all_cols = list(Y_train.columns)
    cols_fit, cols_cal = _split_cols_by_last_two(all_cols)

    # one consistent feature matrix for clustering and for y->cluster assignment
    X_nonan_all = X_train.dropna(axis=1, how="all").dropna(axis=0, how="any").copy()
    X_cluster = X_nonan_all.loc[cols_fit].copy() if cols_cal else X_nonan_all.copy()
    if X_cluster.empty:
        X_cluster = X_nonan_all.copy()

    # clustering
    from tslearn.clustering import TimeSeriesKMeans
    if df_cluster_train is None:
        n_samples = len(X_cluster.index)
        if n_samples < 3:
            df_cluster_train = pd.DataFrame({"label": np.zeros(n_samples, dtype=int)}, index=X_cluster.index)
        else:
            if n_samples < 30:
                range_cluster = np.arange(2, max(2, n_samples - 1))
            else:
                lo = max(2, int(np.ceil(n_samples / 100)))
                hi = max(lo + 1, int(np.ceil(n_samples / 10)))
                hi = min(hi, n_samples - 1)
                range_cluster = np.arange(lo, hi)

            list_res = []
            for n_clusters in range_cluster:
                import warnings

                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning, module=r"^tslearn(\.|$)")
                    model = TimeSeriesKMeans(n_clusters=int(n_clusters), metric="euclidean", random_state=42)
                    model.fit(X_cluster)
                    labels_train = model.predict(X_cluster)

                df_tmp = pd.DataFrame({"label": labels_train}, index=X_cluster.index)
                list_res.append(df_tmp)

            _k, df_cluster_train = select_best_k(X_cluster, list_res)

    # Ensure df_cluster_train is aligned to X_cluster in the same order
    df_cluster_train = _reindex_labels_to_X(df_cluster_train, X_cluster)

    # forecasts on all windows
    if fc_train is None:
        dict_df_fc = {}
        for window in range(n):
            dict_df_fc.update(
                get_fc_results(
                    Y=cut_last_non_na(Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")], fc_horizon),
                    name=model_name,
                    steps=int(fc_horizon),
                    **model_params,
                )
            )
    else:
        dict_df_fc = get_fc_results(
            name=model_name,
            Y=cut_last_non_na(Y_train, fc_horizon),
            steps=fc_horizon,
            **model_params,
            pretrained=fc_train[list(fc_train.keys())[0]]["model"],
        )

    from sklearn.metrics.pairwise import euclidean_distances

    def _members_for_ts_key(ts_key: str):
        if ts_key not in X_nonan_all.index:
            return []
        y_row = X_nonan_all.loc[[ts_key]]
        label, _closest = _nearest_label_from_X(X_cluster, df_cluster_train, y_row, euclidean_distances=euclidean_distances)
        return df_cluster_train.index[df_cluster_train["label"].eq(label)].tolist()

    def _predict_interval_for_one_series(ts_key: str):
        members = [m for m in _members_for_ts_key(ts_key) if m != ts_key]
        if not members:
            return {}

        y_sets = []
        for ts in members:
            if ts not in Y_train.columns:
                continue
            s = Y_train[ts].dropna()
            y_past = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_past) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except Exception:
                from .helpers import make_df_fc_meanfill

                df_fc = make_df_fc_meanfill(y_past, fc_horizon)["forecast"]

            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_past, y_low, y_high))

        if not y_sets:
            return {}

        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
        subnames_fc_metrics = [
            list(
                get_metric_value(
                    name=name,
                    y_true=y_sets[0][0],
                    y_pred=y_sets[0][1],
                    y_past=y_sets[0][2],
                    y_low=y_sets[0][3],
                    y_high=y_sets[0][4],
                ).keys()
            )
            for name in names_fc_metric_scores
        ]

        raw = {}
        for count_name, name in enumerate(names_fc_metric_scores):
            df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
            for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
                dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for key in dict_val.keys():
                    df_res.at[count, key] = float(dict_val[key])
            for subname in subnames_fc_metrics[count_name]:
                vals = pd.to_numeric(df_res[subname], errors="coerce").to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue
                m_hat = float(np.nanmean(vals))
                l_hat = float(np.quantile(vals, 0.025))
                u_hat = float(np.quantile(vals, 0.975))
                if l_hat > u_hat:
                    l_hat, u_hat = u_hat, l_hat
                raw[subname] = (m_hat, l_hat, u_hat)
        return raw

    # true profiles for calibration splits
    profiles = {}
    if cols_cal:
        for ts_key in cols_cal:
            if ts_key not in Y_train.columns or ts_key not in dict_df_fc:
                continue
            s = Y_train[ts_key].dropna()
            y_past = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_past) == 0 or len(y_true) != fc_horizon:
                continue
            df_fc = dict_df_fc[ts_key]["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) != fc_horizon:
                continue
            prof = {}
            for name in list(FC_METRICS_SCORES.keys()):
                d = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for k2, v2 in d.items():
                    try:
                        prof[k2] = float(v2)
                    except Exception:
                        pass
            profiles[ts_key] = prof

    q_hat_map = {}
    if cols_cal and profiles:
        q_hat_map = _conformal_qhat_map(
            cols_cal=cols_cal,
            predict_interval_for_ts=_predict_interval_for_one_series,
            profiles_true=profiles,
            alpha=0.10,
        )

    # Use clustering fitted on fit splits only for prediction
    df_cluster_train_fit = _reindex_labels_to_X(df_cluster_train, X_cluster)

    def get_pred_y(y):
        dict_res = {}

        dict_features_y = {feature: X_target.loc[y.name][feature].squeeze() for feature in X_target.columns}
        y_row = pd.Series(dict_features_y, name="y").to_frame().T
        y_row = y_row.dropna(axis=1, how="all")

        labels_val, _closest_key = _nearest_label_from_X(
            X_cluster,
            df_cluster_train_fit,
            y_row,
            euclidean_distances=euclidean_distances,
        )

        list_cluster_ts = df_cluster_train_fit.index[df_cluster_train_fit["label"].eq(labels_val)].tolist()
        nearest_ts = pd.Series(index=list_cluster_ts, data=np.zeros(len(list_cluster_ts)), name=y.name)

        y_sets = []
        for ts in list(nearest_ts.index):
            if ts not in Y_train.columns:
                continue
            s = Y_train[ts].dropna()
            y_past = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_past) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except Exception:
                from .helpers import make_df_fc_meanfill

                df_fc = make_df_fc_meanfill(y_past, fc_horizon)["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_past, y_low, y_high))

        if not y_sets:
            return {}, {"nearest_ts": nearest_ts, "label": labels_val, "q_hat_map": q_hat_map}

        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
        subnames_fc_metrics = [
            list(
                get_metric_value(
                    name=name,
                    y_true=y_sets[0][0],
                    y_pred=y_sets[0][1],
                    y_past=y_sets[0][2],
                    y_low=y_sets[0][3],
                    y_high=y_sets[0][4],
                ).keys()
            )
            for name in names_fc_metric_scores
        ]

        for count_name, name in enumerate(names_fc_metric_scores):
            df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
            for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
                dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for key in dict_val.keys():
                    df_res.at[count, key] = float(dict_val[key])
            for subname in subnames_fc_metrics[count_name]:
                df_val = pd.DataFrame(
                    [[np.nanmean(df_res[subname]), np.quantile(df_res[subname], 0.025), np.quantile(df_res[subname], 0.975)]],
                    columns=["mean", "lower", "upper"],
                )
                dict_res[subname] = np.around(df_val, 4)

        dict_res = _apply_widening(dict_res, q_hat_map, clip01=True)

        if any(d.isna().any().any() for d in dict_res.values()):
            raise Exception("preds are nan", Y_train, Y_train.sum(), fc_train, y_sets)

        return dict_res, {"nearest_ts": nearest_ts, "label": labels_val, "q_hat_map": q_hat_map}

    def _safe_call(func, y):
        try:
            a, b = func(y)
            if a is None:
                return {}, {}
            return a, b
        except Exception:
            return {}, {}

    list_results = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_results[count][0] for count, y_name in enumerate(Y_to_pred.columns)}

    # labels for ALL training splits (fit + calibration) for diagnostics
    df_cluster_train_all = pd.DataFrame(index=X_train.index, columns=["label"], dtype=float)
    if df_cluster_train is not None and not df_cluster_train.empty:
        df_cluster_train_all.loc[df_cluster_train.index, "label"] = df_cluster_train["label"].to_numpy(dtype=float)
        miss = df_cluster_train_all["label"].isna()
        if miss.any():
            X_fit_arr = X_cluster.to_numpy(dtype=float)
            df_fit = _reindex_labels_to_X(df_cluster_train, X_cluster)
            for idx in df_cluster_train_all.index[miss]:
                if idx not in X_train.index:
                    continue
                y_vec = _align_fill_like(X_train.loc[[idx]], X_cluster.columns).to_numpy(dtype=float)
                d = euclidean_distances(X_fit_arr, y_vec)
                nn = int(np.argmin(d[:, 0]))
                closest_key = str(X_cluster.index[nn])
                df_cluster_train_all.at[idx, "label"] = int(df_fit.loc[closest_key, "label"])
        df_cluster_train_all["label"] = df_cluster_train_all["label"].astype(int)
    else:
        df_cluster_train_all = pd.DataFrame(index=X_train.index, data={"label": np.zeros(len(X_train.index), dtype=int)})

    dict_info = {
        "X_train": X_train,
        "X_target": X_target,
        "df_cluster_train": df_cluster_train_all,
        "df_cluster_train_fit": df_cluster_train_fit,
        "df_cluster_train_all": df_cluster_train_all,
        "split_fit_cols": cols_fit,
        "split_cal_cols": cols_cal,
        "q_hat_map": q_hat_map,
        "per_ts": {y_name: list_results[count][1] for count, y_name in enumerate(Y_to_pred.columns)},
    }

    df_cluster_target = pd.DataFrame(columns=["label"], index=Y_to_pred.columns)
    for (y_name, _), (_, info) in zip(Y_to_pred.items(), list_results):
        if "label" in info:
            df_cluster_target.at[y_name, "label"] = info["label"]
    dict_info["df_cluster_target"] = df_cluster_target

    return out, dict_info
cl_kmeans_cv.name = "KMeans"

@register
def cl_hier_cv(
    Y: pd.DataFrame,
    Y_to_pred: pd.DataFrame,
    model_name: str,
    model_params: dict,
    fc_horizon: int,
    *,
    Y_train=None,
    X_raw_train=None,
    X_reduced_train=None,
    pca_pipe_train=None,
    meta=None,
    X_train=None,
    X_target=None,
    fc_train=None,
    fc_eval=None,
    df_cluster_train=None,
    **kwargs,
):
    """ClHierCV with split-held-out conformal interval calibration on the last 2 splits.
    """
    n = 10
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})

    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    if payload_path and os.path.exists(payload_path):

        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if X_train is None and "X_train" in bundle:
                X_train = bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target = bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]
            if fc_eval is None:
                if "fc_eval" in bundle:
                    fc_eval = bundle["fc_eval"]
                elif "list_fc_eval" in bundle:
                    fc_eval = bundle["list_fc_eval"]

    if X_train is None:
        v = kwargs.get("X_train") or kwargs.get("x_train") or kwargs.get("features")
        X_train = v
    if X_raw_train is None:
        v = kwargs.get("X_raw_train") or kwargs.get("x_raw_train")
        X_raw_train = v
    if X_reduced_train is None:
        v = kwargs.get("X_reduced_train") or kwargs.get("x_reduced_train")
        X_reduced_train = v
    if pca_pipe_train is None:
        v = kwargs.get("pca_pipe_train")
        pca_pipe_train = v
    if meta is None:
        v = kwargs.get("meta")
        meta = v
    if X_target is None:
        v = kwargs.get("X_target")
        X_target = v
    if fc_train is None:
        v = kwargs.get("fc_train")
        if v is None:
            v = kwargs.get("list_fc")
        fc_train = v
    if fc_eval is None:
        v = kwargs.get("fc_eval")
        if v is None:
            v = kwargs.get("list_fc_eval")
        fc_eval = v

    if "__user__" in (model_params or {}):
        model_params = (model_params or {}).get("__user__", model_params or {})

    if Y_train is None:
        Y_train = split_windows(
            Y,
            n,
            int(model_params["m"] * 2 + 2 * fc_horizon * (fc_horizon / model_params["m"])),
            sep="_feat_",
        )

    if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
        from .helpers import prep_X

        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))

    if X_target is None:
        from .helpers import prep_x

        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

    all_cols = list(Y_train.columns)
    cols_fit, cols_cal = _split_cols_by_last_two(all_cols)

    X_nonan_all = X_train.dropna(axis=1, how="all").dropna(axis=0, how="any").copy()
    X_cluster = X_nonan_all.loc[cols_fit].copy() if cols_cal else X_nonan_all.copy()
    if X_cluster.empty:
        X_cluster = X_nonan_all.copy()

    from sklearn.cluster import AgglomerativeClustering

    if df_cluster_train is None:
        n_samples = len(X_cluster.index)
        if n_samples < 3:
            df_cluster_train = pd.DataFrame({"label": np.zeros(n_samples, dtype=int)}, index=X_cluster.index)
        else:
            if n_samples < 30:
                range_cluster = np.arange(2, max(2, n_samples - 1))
            else:
                lo = max(2, int(np.ceil(n_samples / 100)))
                hi = max(lo + 1, int(np.ceil(n_samples / 10)))
                hi = min(hi, n_samples - 1)
                range_cluster = np.arange(lo, hi)

            list_res = []
            for n_clusters in range_cluster:
                model = AgglomerativeClustering(n_clusters=int(n_clusters))
                labels_train = model.fit_predict(X_cluster)
                df_tmp = pd.DataFrame({"label": labels_train}, index=X_cluster.index)
                list_res.append(df_tmp)
            _k, df_cluster_train = select_best_k(X_cluster, list_res)

    df_cluster_train = _reindex_labels_to_X(df_cluster_train, X_cluster)

    # forecasts
    if fc_train is None:
        dict_df_fc = {}
        for window in range(n):
            dict_df_fc.update(
                get_fc_results(
                    Y=cut_last_non_na(Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")], fc_horizon),
                    name=model_name,
                    steps=int(fc_horizon),
                    **model_params,
                )
            )
    else:
        dict_df_fc = get_fc_results(
            name=model_name,
            Y=cut_last_non_na(Y_train, fc_horizon),
            steps=fc_horizon,
            **model_params,
            pretrained=fc_train[list(fc_train.keys())[0]]["model"],
        )

    from sklearn.metrics.pairwise import euclidean_distances

    def _members_for_ts_key(ts_key: str):
        if ts_key not in X_nonan_all.index:
            return []
        y_row = X_nonan_all.loc[[ts_key]]
        label, _closest = _nearest_label_from_X(X_cluster, df_cluster_train, y_row, euclidean_distances=euclidean_distances)
        return df_cluster_train.index[df_cluster_train["label"].eq(label)].tolist()

    def _predict_interval_for_one_series(ts_key: str):
        members = [m for m in _members_for_ts_key(ts_key) if m != ts_key]
        if not members:
            return {}
        y_sets = []
        for ts in members:
            if ts not in Y_train.columns:
                continue
            s = Y_train[ts].dropna()
            y_past = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_past) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except Exception:
                from .helpers import make_df_fc_meanfill

                df_fc = make_df_fc_meanfill(y_past, fc_horizon)["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_past, y_low, y_high))
        if not y_sets:
            return {}

        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
        subnames_fc_metrics = [
            list(
                get_metric_value(
                    name=name,
                    y_true=y_sets[0][0],
                    y_pred=y_sets[0][1],
                    y_past=y_sets[0][2],
                    y_low=y_sets[0][3],
                    y_high=y_sets[0][4],
                ).keys()
            )
            for name in names_fc_metric_scores
        ]
        raw = {}
        for count_name, name in enumerate(names_fc_metric_scores):
            df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
            for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
                dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for key in dict_val.keys():
                    df_res.at[count, key] = float(dict_val[key])
            for subname in subnames_fc_metrics[count_name]:
                vals = pd.to_numeric(df_res[subname], errors="coerce").to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue
                m_hat = float(np.nanmean(vals))
                l_hat = float(np.quantile(vals, 0.025))
                u_hat = float(np.quantile(vals, 0.975))
                if l_hat > u_hat:
                    l_hat, u_hat = u_hat, l_hat
                raw[subname] = (m_hat, l_hat, u_hat)
        return raw

    profiles = {}
    if cols_cal:
        for ts_key in cols_cal:
            if ts_key not in Y_train.columns or ts_key not in dict_df_fc:
                continue
            s = Y_train[ts_key].dropna()
            y_past = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_past) == 0 or len(y_true) != fc_horizon:
                continue
            df_fc = dict_df_fc[ts_key]["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) != fc_horizon:
                continue
            prof = {}
            for name in list(FC_METRICS_SCORES.keys()):
                d = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for k2, v2 in d.items():
                    try:
                        prof[k2] = float(v2)
                    except Exception:
                        pass
            profiles[ts_key] = prof

    q_hat_map = {}
    if cols_cal and profiles:
        q_hat_map = _conformal_qhat_map(
            cols_cal=cols_cal,
            predict_interval_for_ts=_predict_interval_for_one_series,
            profiles_true=profiles,
            alpha=0.10,
        )

    df_cluster_train_fit = _reindex_labels_to_X(df_cluster_train, X_cluster)

    def get_pred_y(y):
        dict_res = {}
        dict_features_y = {feature: X_target.loc[y.name][feature].squeeze() for feature in X_target.columns}
        y_row = pd.Series(dict_features_y, name="y").to_frame().T
        y_row = y_row.dropna(axis=1, how="all")

        labels_val, _closest_key = _nearest_label_from_X(
            X_cluster,
            df_cluster_train_fit,
            y_row,
            euclidean_distances=euclidean_distances,
        )

        list_cluster_ts = df_cluster_train_fit.index[df_cluster_train_fit["label"].eq(labels_val)].tolist()
        nearest_ts = pd.Series(index=list_cluster_ts, data=np.zeros(len(list_cluster_ts)), name=y.name)

        y_sets = []
        for ts in list(nearest_ts.index):
            if ts not in Y_train.columns:
                continue
            s = Y_train[ts].dropna()
            y_past = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_past) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except Exception:
                from .helpers import make_df_fc_meanfill

                df_fc = make_df_fc_meanfill(y_past, fc_horizon)["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_past, y_low, y_high))

        if not y_sets:
            return {}, {"nearest_ts": nearest_ts, "label": labels_val, "q_hat_map": q_hat_map}

        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
        subnames_fc_metrics = [
            list(
                get_metric_value(
                    name=name,
                    y_true=y_sets[0][0],
                    y_pred=y_sets[0][1],
                    y_past=y_sets[0][2],
                    y_low=y_sets[0][3],
                    y_high=y_sets[0][4],
                ).keys()
            )
            for name in names_fc_metric_scores
        ]

        for count_name, name in enumerate(names_fc_metric_scores):
            df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
            for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
                dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for key in dict_val.keys():
                    df_res.at[count, key] = float(dict_val[key])
            for subname in subnames_fc_metrics[count_name]:
                df_val = pd.DataFrame(
                    [[np.nanmean(df_res[subname]), np.quantile(df_res[subname], 0.025), np.quantile(df_res[subname], 0.975)]],
                    columns=["mean", "lower", "upper"],
                )
                dict_res[subname] = np.around(df_val, 4)

        dict_res = _apply_widening(dict_res, q_hat_map, clip01=True)

        if any(d.isna().any().any() for d in dict_res.values()):
            raise Exception("preds are nan", Y_train, Y_train.sum(), fc_train, y_sets)

        return dict_res, {"nearest_ts": nearest_ts, "label": labels_val, "q_hat_map": q_hat_map}

    def _safe_call(func, y):
        try:
            a, b = func(y)
            if a is None:
                return {}, {}
            return a, b
        except Exception:
            return {}, {}

    list_results = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_results[count][0] for count, y_name in enumerate(Y_to_pred.columns)}

    # labels for diagnostics
    df_cluster_train_all = pd.DataFrame(index=X_train.index, columns=["label"], dtype=float)
    if df_cluster_train is not None and not df_cluster_train.empty:
        df_cluster_train_all.loc[df_cluster_train.index, "label"] = df_cluster_train["label"].to_numpy(dtype=float)
        miss = df_cluster_train_all["label"].isna()
        if miss.any():
            X_fit_arr = X_cluster.to_numpy(dtype=float)
            df_fit = _reindex_labels_to_X(df_cluster_train, X_cluster)
            for idx in df_cluster_train_all.index[miss]:
                if idx not in X_train.index:
                    continue
                y_vec = _align_fill_like(X_train.loc[[idx]], X_cluster.columns).to_numpy(dtype=float)
                d = euclidean_distances(X_fit_arr, y_vec)
                nn = int(np.argmin(d[:, 0]))
                closest_key = str(X_cluster.index[nn])
                df_cluster_train_all.at[idx, "label"] = int(df_fit.loc[closest_key, "label"])
        df_cluster_train_all["label"] = df_cluster_train_all["label"].astype(int)
    else:
        df_cluster_train_all = pd.DataFrame(index=X_train.index, data={"label": np.zeros(len(X_train.index), dtype=int)})

    dict_info = {
        "X_train": X_train,
        "X_target": X_target,
        "df_cluster_train": df_cluster_train_all,
        "df_cluster_train_fit": df_cluster_train_fit,
        "df_cluster_train_all": df_cluster_train_all,
        "split_fit_cols": cols_fit,
        "split_cal_cols": cols_cal,
        "q_hat_map": q_hat_map,
        "per_ts": {y_name: list_results[count][1] for count, y_name in enumerate(Y_to_pred.columns)},
    }

    df_cluster_target = pd.DataFrame(columns=["label"], index=Y_to_pred.columns)
    for (y_name, _), (_, info) in zip(Y_to_pred.items(), list_results):
        if "label" in info:
            df_cluster_target.at[y_name, "label"] = info["label"]
    dict_info["df_cluster_target"] = df_cluster_target

    return out, dict_info
cl_hier_cv.name = "Agglomerative"

@register
def cl_density_cv(
    Y: pd.DataFrame,
    Y_to_pred: pd.DataFrame,
    model_name: str,
    model_params: dict,
    fc_horizon: int,
    *,
    Y_train=None,
    X_raw_train=None,
    X_reduced_train=None,
    pca_pipe_train=None,
    meta=None,
    X_train=None,
    X_target=None,
    fc_train=None,
    fc_eval=None,
    df_cluster_train=None,
    **kwargs,
):
    """ClDensityCV (DBSCAN) with split-held-out conformal interval calibration on the last 2 splits.
    """
    n = 10
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})

    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    if payload_path and os.path.exists(payload_path):

        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if X_train is None and "X_train" in bundle:
                X_train = bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target = bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]
            if fc_eval is None:
                if "fc_eval" in bundle:
                    fc_eval = bundle["fc_eval"]
                elif "list_fc_eval" in bundle:
                    fc_eval = bundle["list_fc_eval"]

    if X_train is None:
        v = kwargs.get("X_train") or kwargs.get("x_train") or kwargs.get("features")
        X_train = v
    if X_raw_train is None:
        v = kwargs.get("X_raw_train") or kwargs.get("x_raw_train")
        X_raw_train = v
    if X_reduced_train is None:
        v = kwargs.get("X_reduced_train") or kwargs.get("x_reduced_train")
        X_reduced_train = v
    if pca_pipe_train is None:
        v = kwargs.get("pca_pipe_train")
        pca_pipe_train = v
    if meta is None:
        v = kwargs.get("meta")
        meta = v
    if X_target is None:
        v = kwargs.get("X_target")
        X_target = v
    if fc_train is None:
        v = kwargs.get("fc_train")
        if v is None:
            v = kwargs.get("list_fc")
        fc_train = v
    if fc_eval is None:
        v = kwargs.get("fc_eval")
        if v is None:
            v = kwargs.get("list_fc_eval")
        fc_eval = v

    if "__user__" in (model_params or {}):
        model_params = (model_params or {}).get("__user__", model_params or {})

    if Y_train is None:
        Y_train = split_windows(
            Y,
            n,
            int(model_params["m"] * 2 + 2 * fc_horizon * (fc_horizon / model_params["m"])),
            sep="_feat_",
        )

    if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
        from .helpers import prep_X

        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))

    if X_target is None:
        from .helpers import prep_x

        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

    all_cols = list(Y_train.columns)
    cols_fit, cols_cal = _split_cols_by_last_two(all_cols)

    X_nonan_all = X_train.dropna(axis=1, how="all").dropna(axis=0, how="any").copy()
    X_cluster = X_nonan_all.loc[cols_fit].copy() if cols_cal else X_nonan_all.copy()
    if X_cluster.empty:
        X_cluster = X_nonan_all.copy()

    from sklearn.cluster import DBSCAN
    from sklearn.metrics.pairwise import euclidean_distances
    from sklearn.neighbors import NearestNeighbors

    X_arr = X_cluster.to_numpy(dtype=float)

    if df_cluster_train is None:
        n_samples = X_arr.shape[0]
        if n_samples < 3:
            df_cluster_train = pd.DataFrame({"label": np.zeros(n_samples, dtype=int)}, index=X_cluster.index)
        else:
            if n_samples < 30:
                range_cluster = np.arange(2, max(2, n_samples - 1))
            else:
                lo = max(2, int(np.ceil(n_samples / 100)))
                hi = max(lo + 1, int(np.ceil(n_samples / 10)))
                hi = min(hi, n_samples - 1)
                range_cluster = np.arange(lo, hi, 2)

            ms = max(2, min(5, n_samples))
            nbrs = NearestNeighbors(n_neighbors=ms, metric="euclidean").fit(X_arr)
            dists, _ = nbrs.kneighbors(X_arr)
            kdist = np.sort(dists[:, -1])
            eps0 = float(np.quantile(kdist, 0.90))
            eps0 = max(eps0, 1e-6)

            list_res = []
            for target_clusters in range_cluster:
                eps = eps0
                min_samples = ms

                best_pos = {"diff": float("inf"), "eps": None, "min_samples": None, "labels": None}
                best_neg = {"diff": float("inf"), "eps": None, "min_samples": None, "labels": None}

                tolerance_max = int(np.ceil(int(target_clusters) * 0.3))

                for i in range(120):
                    eps = max(float(eps), 1e-6)
                    labels = DBSCAN(eps=float(eps), min_samples=int(min_samples), metric="euclidean").fit(X_arr).labels_
                    unique = np.unique(labels)
                    num_clusters = int(np.sum(unique != -1))

                    diff = num_clusters - int(target_clusters)
                    absdiff = abs(diff)

                    if diff >= 0:
                        if diff < best_pos["diff"]:
                            best_pos = {"diff": diff, "eps": float(eps), "min_samples": int(min_samples), "labels": labels}
                    else:
                        if absdiff < best_neg["diff"]:
                            best_neg = {"diff": absdiff, "eps": float(eps), "min_samples": int(min_samples), "labels": labels}

                    if diff >= 0 and diff < tolerance_max and num_clusters > 1:
                        break

                    if num_clusters < 1:
                        eps = eps * 0.7
                        if i > 30 and min_samples > 2:
                            min_samples -= 1
                    elif num_clusters < int(target_clusters):
                        eps = eps * 0.81
                        if i > 60 and min_samples > 2:
                            min_samples -= 1
                    else:
                        eps = eps * 1.2
                        if i > 60:
                            min_samples += 1

                labels_train = best_pos["labels"] if best_pos["labels"] is not None else best_neg["labels"]
                if labels_train is None:
                    continue

                df_tmp = pd.DataFrame({"label": labels_train}, index=X_cluster.index)
                list_res.append(df_tmp)

            if not list_res:
                df_cluster_train = pd.DataFrame({"label": np.zeros(n_samples, dtype=int)}, index=X_cluster.index)
            else:
                _k, df_cluster_train = select_best_k(X_cluster, list_res)

    df_cluster_train = _reindex_labels_to_X(df_cluster_train, X_cluster)

    # forecasts
    if fc_train is None:
        dict_df_fc = {}
        for window in range(n):
            dict_df_fc.update(
                get_fc_results(
                    Y=cut_last_non_na(Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")], fc_horizon),
                    name=model_name,
                    steps=int(fc_horizon),
                    **model_params,
                )
            )
    else:
        dict_df_fc = get_fc_results(
            name=model_name,
            Y=cut_last_non_na(Y_train, fc_horizon),
            steps=fc_horizon,
            **model_params,
            pretrained=fc_train[list(fc_train.keys())[0]]["model"],
        )

    def _members_for_ts_key(ts_key: str):
        if ts_key not in X_nonan_all.index:
            return []
        y_row = X_nonan_all.loc[[ts_key]]
        label, _closest = _nearest_label_from_X(X_cluster, df_cluster_train, y_row, euclidean_distances=euclidean_distances)
        return df_cluster_train.index[df_cluster_train["label"].eq(label)].tolist()

    def _predict_interval_for_one_series(ts_key: str):
        members = [m for m in _members_for_ts_key(ts_key) if m != ts_key]
        if not members:
            return {}
        y_sets = []
        for ts in members:
            if ts not in Y_train.columns:
                continue
            s = Y_train[ts].dropna()
            y_past = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_past) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except Exception:
                from .helpers import make_df_fc_meanfill

                df_fc = make_df_fc_meanfill(y_past, fc_horizon)["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_past, y_low, y_high))
        if not y_sets:
            return {}

        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
        subnames_fc_metrics = [
            list(
                get_metric_value(
                    name=name,
                    y_true=y_sets[0][0],
                    y_pred=y_sets[0][1],
                    y_past=y_sets[0][2],
                    y_low=y_sets[0][3],
                    y_high=y_sets[0][4],
                ).keys()
            )
            for name in names_fc_metric_scores
        ]
        raw = {}
        for count_name, name in enumerate(names_fc_metric_scores):
            df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
            for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
                dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for key in dict_val.keys():
                    df_res.at[count, key] = float(dict_val[key])
            for subname in subnames_fc_metrics[count_name]:
                vals = pd.to_numeric(df_res[subname], errors="coerce").to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue
                m_hat = float(np.nanmean(vals))
                l_hat = float(np.quantile(vals, 0.025))
                u_hat = float(np.quantile(vals, 0.975))
                if l_hat > u_hat:
                    l_hat, u_hat = u_hat, l_hat
                raw[subname] = (m_hat, l_hat, u_hat)
        return raw

    profiles = {}
    if cols_cal:
        for ts_key in cols_cal:
            if ts_key not in Y_train.columns or ts_key not in dict_df_fc:
                continue
            s = Y_train[ts_key].dropna()
            y_past = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_past) == 0 or len(y_true) != fc_horizon:
                continue
            df_fc = dict_df_fc[ts_key]["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) != fc_horizon:
                continue
            prof = {}
            for name in list(FC_METRICS_SCORES.keys()):
                d = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for k2, v2 in d.items():
                    try:
                        prof[k2] = float(v2)
                    except Exception:
                        pass
            profiles[ts_key] = prof

    q_hat_map = {}
    if cols_cal and profiles:
        q_hat_map = _conformal_qhat_map(
            cols_cal=cols_cal,
            predict_interval_for_ts=_predict_interval_for_one_series,
            profiles_true=profiles,
            alpha=0.10,
        )

    df_cluster_train_fit = _reindex_labels_to_X(df_cluster_train, X_cluster)

    def get_pred_y(y):
        dict_res = {}
        dict_features_y = {feature: X_target.loc[y.name][feature].squeeze() for feature in X_target.columns}
        y_row = pd.Series(dict_features_y, name="y").to_frame().T
        y_row = y_row.dropna(axis=1, how="all")

        labels_val, _closest_key = _nearest_label_from_X(
            X_cluster,
            df_cluster_train_fit,
            y_row,
            euclidean_distances=euclidean_distances,
        )

        list_cluster_ts = df_cluster_train_fit.index[df_cluster_train_fit["label"].eq(labels_val)].tolist()
        nearest_ts = pd.Series(index=list_cluster_ts, data=np.zeros(len(list_cluster_ts)), name=y.name)

        y_sets = []
        for ts in list(nearest_ts.index):
            if ts not in Y_train.columns:
                continue
            s = Y_train[ts].dropna()
            y_past = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_past) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except Exception:
                from .helpers import make_df_fc_meanfill

                df_fc = make_df_fc_meanfill(y_past, fc_horizon)["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_past, y_low, y_high))

        if not y_sets:
            return {}, {"nearest_ts": nearest_ts, "label": labels_val, "q_hat_map": q_hat_map}

        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
        subnames_fc_metrics = [
            list(
                get_metric_value(
                    name=name,
                    y_true=y_sets[0][0],
                    y_pred=y_sets[0][1],
                    y_past=y_sets[0][2],
                    y_low=y_sets[0][3],
                    y_high=y_sets[0][4],
                ).keys()
            )
            for name in names_fc_metric_scores
        ]

        for count_name, name in enumerate(names_fc_metric_scores):
            df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
            for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
                dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for key in dict_val.keys():
                    df_res.at[count, key] = float(dict_val[key])
            for subname in subnames_fc_metrics[count_name]:
                df_val = pd.DataFrame(
                    [[np.nanmean(df_res[subname]), np.quantile(df_res[subname], 0.025), np.quantile(df_res[subname], 0.975)]],
                    columns=["mean", "lower", "upper"],
                )
                dict_res[subname] = np.around(df_val, 4)

        dict_res = _apply_widening(dict_res, q_hat_map, clip01=True)

        if any(d.isna().any().any() for d in dict_res.values()):
            raise Exception("preds are nan", Y_train, Y_train.sum(), fc_train, y_sets)

        return dict_res, {"nearest_ts": nearest_ts, "label": labels_val, "q_hat_map": q_hat_map}

    def _safe_call(func, y):
        try:
            a, b = func(y)
            if a is None:
                return {}, {}
            return a, b
        except Exception:
            return {}, {}

    list_results = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_results[count][0] for count, y_name in enumerate(Y_to_pred.columns)}

    # labels for diagnostics
    df_cluster_train_all = pd.DataFrame(index=X_train.index, columns=["label"], dtype=float)
    if df_cluster_train is not None and not df_cluster_train.empty:
        df_cluster_train_all.loc[df_cluster_train.index, "label"] = df_cluster_train["label"].to_numpy(dtype=float)
        miss = df_cluster_train_all["label"].isna()
        if miss.any():
            X_fit_arr = X_cluster.to_numpy(dtype=float)
            df_fit = _reindex_labels_to_X(df_cluster_train, X_cluster)
            for idx in df_cluster_train_all.index[miss]:
                if idx not in X_train.index:
                    continue
                y_vec = _align_fill_like(X_train.loc[[idx]], X_cluster.columns).to_numpy(dtype=float)
                d = euclidean_distances(X_fit_arr, y_vec)
                nn = int(np.argmin(d[:, 0]))
                closest_key = str(X_cluster.index[nn])
                df_cluster_train_all.at[idx, "label"] = int(df_fit.loc[closest_key, "label"])
        df_cluster_train_all["label"] = df_cluster_train_all["label"].astype(int)
    else:
        df_cluster_train_all = pd.DataFrame(index=X_train.index, data={"label": np.zeros(len(X_train.index), dtype=int)})

    dict_info = {
        "X_train": X_train,
        "X_target": X_target,
        "df_cluster_train": df_cluster_train_all,
        "df_cluster_train_fit": df_cluster_train_fit,
        "df_cluster_train_all": df_cluster_train_all,
        "split_fit_cols": cols_fit,
        "split_cal_cols": cols_cal,
        "q_hat_map": q_hat_map,
        "per_ts": {y_name: list_results[count][1] for count, y_name in enumerate(Y_to_pred.columns)},
    }

    df_cluster_target = pd.DataFrame(columns=["label"], index=Y_to_pred.columns)
    for (y_name, _), (_, info) in zip(Y_to_pred.items(), list_results):
        if "label" in info:
            df_cluster_target.at[y_name, "label"] = info["label"]
    dict_info["df_cluster_target"] = df_cluster_target

    return out, dict_info
cl_density_cv.name = "Density"

@register
def meta_lightgbm(
    Y: pd.DataFrame,
    Y_to_pred: pd.DataFrame,
    model_name: str,
    model_params: dict,
    fc_horizon: int,
    *,
    Y_train=None,
    X_raw_train=None,
    X_reduced_train=None,
    pca_pipe_train=None,
    meta=None,
    X_train=None,
    X_target=None,
    fc_train=None,
    fc_eval=None,
    **kwargs,
):
    """LightGBM meta predictor with split-aware rank-based hyperparameter tuning + conformal interval calibration.

    Split usage (chronological by split index):
      - first 1/3 of splits: training (fit)
      - second 1/3 of splits: hyperparameter optimisation (S_opt)
      - last 1/3 of splits: interval calibration (S_int)
    """
    try:
        import lightgbm as lgb
    except Exception as e:
        raise ImportError("lightgbm is required for meta_lightgbm. Install via `pip install lightgbm`.") from e
    import warnings
    warnings.simplefilter("ignore", category=UserWarning)

    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
        category=UserWarning,
        module="sklearn.utils.validation",
    )
    import re
    n = 10
    user, _mp_meta, Y_train, X_raw_train, X_reduced_train, pca_pipe_train, meta, X_train, X_target, fc_train, fc_eval = _resolve_payload_inputs(
        model_params=model_params,
        kwargs=kwargs,
        Y_train=Y_train,
        X_raw_train=X_raw_train,
        X_reduced_train=X_reduced_train,
        pca_pipe_train=pca_pipe_train,
        meta=meta,
        X_train=X_train,
        X_target=X_target,
        fc_train=fc_train,
        fc_eval=fc_eval,
    )

    ml_meta = (_mp_meta or {}).get("ml", {})
    random_state = int(ml_meta.get("random_state", 0))
    q_low = float(ml_meta.get("q_low", 0.025))
    q_high = float(ml_meta.get("q_high", 0.975))
    store_meta_model = bool(ml_meta.get("store_meta_model", True))

    if Y_train is None:
        Y_train = split_windows(
            Y,
            n,
            int(user["m"] * 2 + 2 * fc_horizon * (fc_horizon / user["m"])),
            sep="_feat_",
        )

    if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
        from .helpers import prep_X
        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))

    if X_target is None:
        from .helpers import prep_x
        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

    fc_params = user
    dict_df_fc = _compute_train_fc_dict(
        Y_train=Y_train,
        model_name=model_name,
        model_params=fc_params,
        fc_horizon=fc_horizon,
        fc_train=fc_train,
        n_windows=n,
    )

    # bump cache key so old tuned states don't get reused
    cache_key = _cache_key("meta_lightgbm_v2_3way_cal", Y_train, fc_horizon, model_name, fc_params)
    state = _TUNED_PREDICTOR_CACHE["meta_lightgbm"].get(cache_key)

    X_train_s = _sanitize_feature_df(X_train.copy())
    X_train_s.index = X_train_s.index.map(str)
    X_target_s = _sanitize_feature_df(X_target.copy())
    X_target_s.index = X_target_s.index.map(str)

    def _extract_split_id(col_name: str):
        """Extract trailing split/window index from common naming schemes."""
        s = str(col_name)
        m = re.search(r"(?:_feat_|__rol_|_split)(\d+)$", s)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                return None
        return None

    def _split_keys_train_opt_cal(all_keys):
        """Split by split-index into thirds: train / opt / cal (chronological)."""
        split_ids = []
        key_to_id = {}
        for k in all_keys:
            sid = _extract_split_id(k)
            key_to_id[k] = sid
            if sid is not None:
                split_ids.append(sid)

        uniq = sorted(set([i for i in split_ids if i is not None]))
        if len(uniq) < 3:
            # Fallback: original behavior (2/3 train, 1/3 opt), no cal set
            train_keys, opt_keys = _split_train_opt_keys(all_keys, train_frac=2.0 / 3.0)
            return train_keys, opt_keys, []

        n_ids = len(uniq)
        n_train = max(1, n_ids // 3)
        n_opt = max(1, n_ids // 3)
        # ensure at least 1 id for calibration
        if (n_ids - n_train - n_opt) <= 0:
            n_opt = max(1, n_opt - 1)
        n_cal = n_ids - n_train - n_opt
        if n_cal <= 0:
            n_cal = 1
            if n_opt > 1:
                n_opt -= 1
            elif n_train > 1:
                n_train -= 1

        train_ids = set(uniq[:n_train])
        opt_ids = set(uniq[n_train : n_train + n_opt])
        cal_ids = set(uniq[n_train + n_opt :])

        train_keys = [k for k in all_keys if key_to_id.get(k) in train_ids]
        opt_keys = [k for k in all_keys if key_to_id.get(k) in opt_ids]
        cal_keys = [k for k in all_keys if key_to_id.get(k) in cal_ids]

        # Safety fallback if something went wrong
        if not train_keys:
            train_keys = [k for k in all_keys if key_to_id.get(k) == uniq[0]]
        if not opt_keys:
            opt_keys = [k for k in all_keys if key_to_id.get(k) == uniq[min(n_train, n_ids - 1)]]
        return train_keys, opt_keys, cal_keys

    def _conformal_gamma(n_cal: int, alpha: float) -> float:
        if n_cal <= 0:
            return 1.0
        gamma = float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        return float(min(1.0, max(0.0, gamma)))

    def _quantile_higher(x, q):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return 0.0
        try:
            return float(np.quantile(x, q, method="higher"))
        except TypeError:
            # numpy<1.22
            return float(np.quantile(x, q, interpolation="higher"))

    if state is None:
        profiles = _build_profiles(Y_train, dict_df_fc, fc_horizon)
        all_keys = [str(c) for c in Y_train.columns]

        # 3-way split by split index into thirds
        train_keys, opt_keys, cal_keys = _split_keys_train_opt_cal(all_keys)

        fit_keys = [k for k in train_keys if k in set(X_train_s.index) and k in profiles]
        opt_eval_keys = [k for k in opt_keys if k in set(X_train_s.index) and k in profiles]
        cal_eval_keys = [k for k in cal_keys if k in set(X_train_s.index) and k in profiles]

        # Fallbacks to keep pipeline robust
        if not fit_keys:
            fit_keys = [k for k in all_keys if k in set(X_train_s.index) and k in profiles]
        if not opt_eval_keys:
            opt_eval_keys = [k for k in fit_keys if k in profiles]
        # calibration can be empty; then qhat=0

        X_fit = X_train_s.loc[fit_keys].copy()
        col_means = X_fit.mean(axis=0, numeric_only=True).fillna(0.0)
        X_fit = X_fit.fillna(col_means)

        true_opt_profiles = {k: profiles[k] for k in opt_eval_keys if k in profiles}
        scale_map = _metric_scale_map(true_opt_profiles)

        y_fit_df = pd.DataFrame([profiles[k] for k in fit_keys if k in profiles], index=[k for k in fit_keys if k in profiles])
        y_fit_df = y_fit_df.dropna(axis=1, how="all")

        # nominal alpha from raw quantile levels (assume symmetric if possible)
        nominal = float(max(0.0, min(1.0, q_high - q_low)))
        alpha = float(max(0.0, min(1.0, 1.0 - nominal)))
        if alpha == 0.0:
            # fallback to symmetric assumption
            alpha = float(max(0.0, min(1.0, 2.0 * min(q_low, 1.0 - q_high))))

        if y_fit_df.empty or len(X_fit.index) < 2:
            state = {
                "meta_model": {
                    "models": {},
                    "feature_columns": list(X_fit.columns),
                    "col_means": col_means.to_dict(),
                    "settings": {"q_low": q_low, "q_high": q_high, "alpha": alpha, "qhat": {}},
                },
                "train_keys": fit_keys,
                "opt_keys": opt_eval_keys,
                "cal_keys": cal_eval_keys,
                "best_params": {},
                "candidate_scores": {},
                "interval_calibration": {"used": False, "alpha": alpha, "n_cal": 0, "qhat": {}},
            }
            _TUNED_PREDICTOR_CACHE["meta_lightgbm"][cache_key] = state
        else:
            rng = np.random.RandomState(random_state)
            trial_grid = {
                "n_estimators": [300, 500, 800],
                "learning_rate": [0.01, 0.03, 0.05, 0.1],
                "num_leaves": [15, 31, 63, 127],
                "min_child_samples": [10, 20, 50],
                "subsample": [0.6, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "reg_alpha": [0.0, 0.01, 0.1, 1.0],
                "reg_lambda": [0.0, 0.01, 0.1, 1.0],
            }
            keys = list(trial_grid.keys())
            combos = list(product(*[trial_grid[k] for k in keys]))
            rng.shuffle(combos)
            combos = combos[: min(24, len(combos))]

            base_common = {
                "random_state": random_state,
                "n_jobs": int(ml_meta.get("n_jobs", -1)),
                "verbose": -1,
            }

            min_samples_per_metric = max(1, int(ml_meta.get("min_samples_per_metric", 2)))

            def _fit_models_for_params(params: dict):
                models = {}
                X_mat = X_fit.loc[y_fit_df.index].to_numpy(dtype=float)
                for target_col in y_fit_df.columns:
                    yv = pd.to_numeric(y_fit_df[target_col], errors="coerce").to_numpy(dtype=float)
                    mask = np.isfinite(yv)
                    n_obs = int(mask.sum())
                    if n_obs < min_samples_per_metric:
                        if n_obs >= 1:
                            ys = yv[mask]
                            m_const = float(np.nanmean(ys))
                            l_const = float(np.nanquantile(ys, q_low))
                            u_const = float(np.nanquantile(ys, q_high))
                            if l_const > u_const:
                                l_const, u_const = u_const, l_const
                            models[target_col] = {"kind": "const", "mean": m_const, "low": l_const, "high": u_const, "n_train": n_obs}
                        continue

                    X_sub = X_mat[mask]
                    y_sub = yv[mask]

                    p_mean = dict(base_common)
                    p_mean.update(params)
                    p_low = dict(p_mean)
                    p_low.update({"objective": "quantile", "alpha": float(q_low)})
                    p_high = dict(p_mean)
                    p_high.update({"objective": "quantile", "alpha": float(q_high)})

                    try:
                        m_mean = lgb.LGBMRegressor(objective="regression", **p_mean)
                        m_low = lgb.LGBMRegressor(**p_low)
                        m_high = lgb.LGBMRegressor(**p_high)

                        m_mean.fit(X_sub, y_sub)
                        m_low.fit(X_sub, y_sub)
                        m_high.fit(X_sub, y_sub)

                        models[target_col] = {"kind": "lgb", "lgb_mean": m_mean, "lgb_low": m_low, "lgb_high": m_high, "n_train": n_obs}
                    except Exception:
                        ys = y_sub
                        if ys.size >= 1:
                            m_const = float(np.nanmean(ys))
                            l_const = float(np.nanquantile(ys, q_low))
                            u_const = float(np.nanquantile(ys, q_high))
                            if l_const > u_const:
                                l_const, u_const = u_const, l_const
                            models[target_col] = {"kind": "const", "mean": m_const, "low": l_const, "high": u_const, "n_train": n_obs}
                return models

            def _predict_profiles(models: dict, X_df: pd.DataFrame):
                out_profiles = {}
                if not models or X_df.empty:
                    return out_profiles
                for ts in X_df.index:
                    Xp = X_df.loc[[ts]].to_numpy(dtype=float)
                    pred = {}
                    for tname, mm in models.items():
                        try:
                            if mm.get("kind", "lgb") == "const":
                                m = float(mm["mean"])
                                l = float(mm["low"])
                                u = float(mm["high"])
                            else:
                                with warnings.catch_warnings():
                                    warnings.filterwarnings(
                                        "ignore",
                                        message="X does not have valid feature names.*",
                                        category=UserWarning,
                                    )
                                    m = float(mm["lgb_mean"].predict(Xp)[0])
                                    l = float(mm["lgb_low"].predict(Xp)[0])
                                    u = float(mm["lgb_high"].predict(Xp)[0])
                            if l > u:
                                l, u = u, l
                            pred[tname] = pd.DataFrame([[m, l, u]], columns=["mean", "lower", "upper"])
                        except Exception:
                            continue
                    out_profiles[str(ts)] = pred
                return out_profiles

            X_opt = X_train_s.loc[[k for k in opt_eval_keys if k in set(X_train_s.index)]].copy()
            X_opt = X_opt.fillna(col_means)

            candidate_scores = {}

            for combo in combos:
                params = dict(zip(keys, combo))
                try:
                    models_try = _fit_models_for_params(params)
                except Exception:
                    continue

                pred_opt = _predict_profiles(models_try, X_opt)
                abs_mean, mis_mean = _evaluate_candidate(pred_opt, true_opt_profiles, scale_map)
                pkey = json.dumps(params, sort_keys=True)
                candidate_scores[pkey] = {"abs": abs_mean, "mis": mis_mean, "params": params}

            best_key = _select_best_by_rank(candidate_scores)
            if best_key is not None:
                best_params = candidate_scores[best_key]["params"]
            else:
                best_params = {
                    "n_estimators": 500,
                    "learning_rate": 0.03,
                    "num_leaves": 31,
                    "min_child_samples": 20,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "reg_alpha": 0.0,
                    "reg_lambda": 0.0,
                }

            best_models = _fit_models_for_params(best_params)

            # conformal interval calibration on last 1/3 splits (cal_eval_keys)
            qhat = {}
            n_cal_total = 0
            if cal_eval_keys:
                X_cal = X_train_s.loc[[k for k in cal_eval_keys if k in set(X_train_s.index)]].copy()
                X_cal = X_cal.fillna(col_means)
                pred_cal = _predict_profiles(best_models, X_cal)
                true_cal_profiles = {k: profiles[k] for k in cal_eval_keys if k in profiles}

                # collect nonconformity scores per target metric
                scores = {}
                for ts, pred_metrics in pred_cal.items():
                    tru = true_cal_profiles.get(ts)
                    if not isinstance(tru, dict):
                        continue
                    for tname, dfp in (pred_metrics or {}).items():
                        if tname not in tru:
                            continue
                        try:
                            y_true = float(tru[tname])
                            l_raw = float(dfp["lower"].iloc[0])
                            u_raw = float(dfp["upper"].iloc[0])
                        except Exception:
                            continue
                        s = float(max(l_raw - y_true, y_true - u_raw, 0.0))
                        scores.setdefault(tname, []).append(s)
                        n_cal_total += 1

                for tname, arr in scores.items():
                    n_i = len(arr)
                    if n_i <= 0:
                        continue
                    gamma = _conformal_gamma(n_i, alpha)
                    qhat[tname] = _quantile_higher(arr, gamma)

            meta_model = {
                "models": best_models,
                "feature_columns": list(X_fit.columns),
                "col_means": col_means.to_dict(),
                "settings": {
                    "q_low": q_low,
                    "q_high": q_high,
                    "alpha": alpha,
                    "random_state": random_state,
                    "best_params": best_params,
                    "qhat": qhat,  # widening constants per metric/submetric
                },
            }

            state = {
                "meta_model": meta_model,
                "train_keys": fit_keys,
                "opt_keys": opt_eval_keys,
                "cal_keys": cal_eval_keys,
                "best_params": best_params,
                "candidate_scores": candidate_scores,
                "interval_calibration": {"used": bool(qhat), "alpha": alpha, "n_cal": int(n_cal_total), "qhat": qhat},
            }
            _TUNED_PREDICTOR_CACHE["meta_lightgbm"][cache_key] = state

    meta_model = state.get("meta_model", {})
    models = meta_model.get("models", {}) if isinstance(meta_model, dict) else {}
    feature_columns = list(meta_model.get("feature_columns", list(X_target_s.columns))) if isinstance(meta_model, dict) else list(X_target_s.columns)
    col_means = pd.Series(meta_model.get("col_means", {})) if isinstance(meta_model, dict) else pd.Series(dtype=float)
    settings = meta_model.get("settings", {}) if isinstance(meta_model, dict) else {}
    qhat_map = settings.get("qhat", {}) if isinstance(settings, dict) else {}

    X_target_aligned = X_target_s.copy()
    for c in feature_columns:
        if c not in X_target_aligned.columns:
            X_target_aligned[c] = np.nan
    X_target_aligned = X_target_aligned[feature_columns]
    if not col_means.empty:
        X_target_aligned = X_target_aligned.fillna(col_means)
    else:
        X_target_aligned = X_target_aligned.fillna(X_target_aligned.median(axis=0, numeric_only=True).fillna(0.0))

    def _clip01(x: float) -> float:
        return float(min(1.0, max(0.0, x)))

    def _predict_one(ts_name: str):
        if ts_name not in X_target_aligned.index:
            return ts_name, {}, {"reason": "missing_features"}

        Xp = X_target_aligned.loc[[ts_name]].to_numpy(dtype=float)
        res = {}
        for tname, mm in (models or {}).items():
            try:
                if mm.get("kind", "lgb") == "const":
                    m = float(mm["mean"])
                    l = float(mm["low"])
                    u = float(mm["high"])
                else:
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message="X does not have valid feature names.*",
                            category=UserWarning,
                        )
                        m = float(mm["lgb_mean"].predict(Xp)[0])
                        l = float(mm["lgb_low"].predict(Xp)[0])
                        u = float(mm["lgb_high"].predict(Xp)[0])
                if l > u:
                    l, u = u, l

                # Apply conformal widening (if available)
                q = float(qhat_map.get(tname, 0.0)) if isinstance(qhat_map, dict) else 0.0
                l = l - q
                u = u + q

                # metrics are on [0,1]
                l = _clip01(l)
                u = _clip01(u)
                if l > u:
                    l, u = u, l

                res[tname] = np.around(pd.DataFrame([[m, l, u]], columns=["mean", "lower", "upper"]), 4)
            except Exception:
                continue
        return ts_name, res, {"predicted_metrics": list(res.keys()), "n_models": len(models or {})}

    pred_list = Parallel(n_jobs=-1)(delayed(_predict_one)(str(y_name)) for y_name in Y_to_pred.columns)
    out = {y_name: rr for (y_name, rr, _info) in pred_list}

    dict_info = {
        "X_train": X_train,
        "X_target": X_target,
        "per_ts": {y_name: info for (y_name, _rr, info) in pred_list},
        "tuning": {
            "train_splits": state.get("train_keys", []),
            "opt_splits": state.get("opt_keys", []),
            "cal_splits": state.get("cal_keys", []),
            "best_params": state.get("best_params", {}),
            "candidate_scores": state.get("candidate_scores", {}),
        },
        "interval_calibration": state.get("interval_calibration", {}),
    }

    if store_meta_model:
        dict_info["meta_model"] = meta_model

    return out, dict_info
meta_lightgbm.name = "Meta LightGBM"

from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

#@register
def meta_random_forest(
    Y: pd.DataFrame,
    Y_to_pred: pd.DataFrame,
    model_name: str,
    model_params: dict,
    fc_horizon: int,
    *,
    Y_train=None,
    X_raw_train=None,
    X_reduced_train=None,
    pca_pipe_train=None,
    meta=None,
    X_train=None,
    X_target=None,
    fc_train=None,
    **kwargs,
):
    """
    Meta-model predictor.

    Output format matches sim_cv:
      out[y_name][metric_subname] = DataFrame([[mean, lower, upper]], columns=["mean","lower","upper"])

    This function can optionally:
      - store the trained meta-model in dict_info["meta_model"]
      - reuse a previously trained meta-model passed via kwargs/model_params/__meta__/payload
    """
    n = 10
    # Parse params and side-channel
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})

    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")

    # Accept pretrained meta-model from various places
    pretrained_meta_model = (
        kwargs.get("meta_model")
        or kwargs.get("pretrained_meta_model")
        or _mp_meta.get("meta_model")
        or _mp_meta.get("pretrained_meta_model")
    )

    if payload_path and os.path.exists(payload_path):

        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if X_train is None and "X_train" in bundle:
                X_train = bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target = bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]

            # Also allow the pretrained meta-model to come from payload
            if pretrained_meta_model is None:
                pretrained_meta_model = bundle.get("meta_model") or bundle.get("meta_random_forest_model")

    # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames)
    if X_train is None:
        v = kwargs.get("X_train")
        if v is None:
            v = kwargs.get("x_train")
        if v is None:
            v = kwargs.get("features")
        X_train = v
    if X_raw_train is None:
        v = kwargs.get("X_raw_train")
        if v is None:
            v = kwargs.get("x_raw_train")
        X_raw_train = v
    if X_reduced_train is None:
        v = kwargs.get("X_reduced_train")
        if v is None:
            v = kwargs.get("x_reduced_train")
        X_reduced_train = v
    if pca_pipe_train is None:
        pca_pipe_train = kwargs.get("pca_pipe_train", pca_pipe_train)
    if meta is None:
        meta = kwargs.get("meta", meta)
    if X_target is None:
        X_target = kwargs.get("X_target", X_target)
    if fc_train is None:
        v = kwargs.get("fc_train")
        if v is None:
            v = kwargs.get("list_fc")
        fc_train = v

    # Keep forecast params "clean"
    fc_params = user

    # Build/prepare training data
    if Y_train is None:
        Y_train = split_windows(
            Y,
            n,
            int(fc_params["m"] * 2 + 2 * fc_horizon * (fc_horizon / fc_params["m"])),
            sep="_feat_",
        )

    if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
        from .helpers import prep_X

        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))

    if X_target is None:
        from .helpers import prep_x

        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

    dict_info = {"X_train": X_train, "X_target": X_target}

    # Forecast cache (same pattern as sim_cv)
    if fc_train is None:
        dict_df_fc = {}
        for window in range(n):
            dict_df_fc.update(
                get_fc_results(
                    Y=cut_last_non_na(
                        Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")],
                        fc_horizon,
                    ),
                    name=model_name,
                    steps=int(fc_horizon),
                    **fc_params,
                )
            )
    else:
        dict_df_fc = get_fc_results(
            name=model_name,
            Y=cut_last_non_na(Y_train, fc_horizon),
            steps=fc_horizon,
            **fc_params,
            pretrained=fc_train[list(fc_train.keys())[0]]["model"],
        )

    # Meta-model configuration
    ml_meta = (_mp_meta or {}).get("ml", {})

    random_state = int(ml_meta.get("random_state", 0))
    q_low = float(ml_meta.get("q_low", 0.025))
    q_high = float(ml_meta.get("q_high", 0.975))
    w_rf = float(ml_meta.get("ensemble_weight_rf", 0.5))
    w_rf = min(1.0, max(0.0, w_rf))
    w_gb = 1.0 - w_rf

    rf_params = dict(ml_meta.get("rf_params", {}))
    rf_params.setdefault("n_estimators", 300)
    rf_params.setdefault("random_state", random_state)
    rf_params.setdefault("n_jobs", -1)

    gbr_params = dict(ml_meta.get("gbr_params", {}))
    gbr_params.setdefault("n_estimators", 300)
    gbr_params.setdefault("learning_rate", 0.05)
    gbr_params.setdefault("subsample", 0.8)
    gbr_params.setdefault("max_depth", 3)
    gbr_params.setdefault("random_state", random_state)

    # If True: ignore pretrained meta-model and retrain
    force_retrain = bool(ml_meta.get("force_retrain", False))

    # If True: include trained model in dict_info (can be large)
    store_meta_model = bool(ml_meta.get("store_meta_model", True))

    # Feature preparation (numeric + mean imputation)
    X_train_ml = X_train.copy().apply(pd.to_numeric, errors="coerce")
    X_target_ml = X_target.copy().apply(pd.to_numeric, errors="coerce")

    # Train or reuse meta-model
    meta_model = None
    if pretrained_meta_model is not None and not force_retrain:
        meta_model = pretrained_meta_model
        dict_info["meta_model_source"] = "pretrained"
    else:
        dict_info["meta_model_source"] = "trained"

        # Use train means for imputation
        col_means = X_train_ml.mean(axis=0)
        X_train_ml = X_train_ml.fillna(col_means)
        X_target_ml = X_target_ml.fillna(col_means)

        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())

        def _metrics_for_ts(ts: str):
            # Compute target metrics for one training time series (ts)
            if ts not in Y_train.columns or ts not in X_train_ml.index:
                return ts, None

            s = Y_train[ts].dropna()
            if len(s) <= fc_horizon:
                return ts, None

            y_past = s.iloc[:-fc_horizon]
            y_true = s.iloc[-fc_horizon:]
            if len(y_past) == 0 or len(y_true) != fc_horizon:
                return ts, None

            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except Exception:
                from .helpers import make_df_fc_meanfill

                df_fc = make_df_fc_meanfill(y_past, fc_horizon)["forecast"]

            if "mean" not in df_fc.columns:
                return ts, None

            y_pred = df_fc["mean"].dropna()
            y_low_s = df_fc["lower"].dropna() if "lower" in df_fc.columns else y_pred.copy()
            y_high_s = df_fc["upper"].dropna() if "upper" in df_fc.columns else y_pred.copy()
            if len(y_pred) != fc_horizon:
                return ts, None

            d = {}
            for name in names_fc_metric_scores:
                try:
                    dv = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low_s, y_high=y_high_s)
                    for k, v in dv.items():
                        try:
                            d[k] = float(v)
                        except Exception:
                            d[k] = np.nan
                except Exception:
                    continue

            if len(d) == 0:
                return ts, None
            return ts, d

        ts_list = list(X_train_ml.index.intersection(Y_train.columns))
        metric_rows = Parallel(n_jobs=-1)(delayed(_metrics_for_ts)(ts) for ts in ts_list)

        x_table, y_table, ts_used = [], [], []
        for ts, d in metric_rows:
            if d is None:
                continue
            x_table.append(X_train_ml.loc[ts].to_numpy(dtype=float))
            y_table.append(d)
            ts_used.append(ts)

        if len(x_table) < 5:
            out = {y_name: {} for y_name in Y_to_pred.columns}
            dict_info["per_ts"] = {
                y_name: {"reason": "not_enough_training_samples", "n_train": len(x_table)}
                for y_name in Y_to_pred.columns
            }
            if store_meta_model:
                dict_info["meta_model"] = None
            return out, dict_info

        X_mat = np.vstack(x_table)
        df_y = pd.DataFrame(y_table, index=ts_used).dropna(axis=1, how="all")

        def _fit_one_target(tname: str, y_vec: np.ndarray):
            # Fit RF + GB (mean + quantiles) for a single target metric
            mask = np.isfinite(y_vec)
            if int(mask.sum()) < 5:
                return tname, None

            X_sub = X_mat[mask]
            y_sub = y_vec[mask]

            rf = RandomForestRegressor(**rf_params)
            rf.fit(X_sub, y_sub)

            gbr_mean = GradientBoostingRegressor(loss="squared_error", **gbr_params)
            gbr_low = GradientBoostingRegressor(loss="quantile", alpha=q_low, **gbr_params)
            gbr_high = GradientBoostingRegressor(loss="quantile", alpha=q_high, **gbr_params)

            gbr_mean.fit(X_sub, y_sub)
            gbr_low.fit(X_sub, y_sub)
            gbr_high.fit(X_sub, y_sub)

            return tname, {
                "rf": rf,
                "gbr_mean": gbr_mean,
                "gbr_low": gbr_low,
                "gbr_high": gbr_high,
                "n_train": int(mask.sum()),
            }

        fitted = Parallel(n_jobs=-1)(
            delayed(_fit_one_target)(col, df_y[col].to_numpy(dtype=float)) for col in df_y.columns
        )

        models = {tname: m for tname, m in fitted if m is not None}

        meta_model = {
            "models": models,
            "feature_columns": list(X_train_ml.columns),
            "col_means": col_means.to_dict(),
            "settings": {
                "q_low": q_low,
                "q_high": q_high,
                "ensemble_weight_rf": w_rf,
                "random_state": random_state,
                "rf_params": rf_params,
                "gbr_params": gbr_params,
            },
        }

    # Prediction using meta-model
    def _align_features(df: pd.DataFrame, feature_columns, col_means_dict):
        # Align columns, fill missing with means, drop extras, impute NaNs
        df_num = df.copy().apply(pd.to_numeric, errors="coerce")
        for c in feature_columns:
            if c not in df_num.columns:
                df_num[c] = np.nan
        df_num = df_num[feature_columns]
        means = pd.Series(col_means_dict)
        df_num = df_num.fillna(means)
        return df_num

    def _rf_pred_interval(rf: RandomForestRegressor, Xp: np.ndarray, ql: float, qh: float):
        # Predict distribution via tree predictions and take quantiles
        all_preds = np.vstack([est.predict(Xp) for est in rf.estimators_])  # (n_trees, n_samples)
        mean = np.mean(all_preds, axis=0)
        low = np.quantile(all_preds, ql, axis=0)
        high = np.quantile(all_preds, qh, axis=0)
        return mean, low, high

    feature_columns = meta_model.get("feature_columns", list(X_target_ml.columns))
    col_means_dict = meta_model.get("col_means", {})

    X_target_aligned = _align_features(X_target_ml, feature_columns, col_means_dict)

    models = meta_model.get("models", {}) or {}
    settings = meta_model.get("settings", {}) or {}
    ql = float(settings.get("q_low", q_low))
    qh = float(settings.get("q_high", q_high))
    w_rf_used = float(settings.get("ensemble_weight_rf", w_rf))
    w_rf_used = min(1.0, max(0.0, w_rf_used))
    w_gb_used = 1.0 - w_rf_used

    def _predict_one_series(y_name: str):
        if y_name not in X_target_aligned.index:
            return y_name, {}, {"reason": "missing_features"}

        Xp = X_target_aligned.loc[[y_name]].to_numpy(dtype=float)
        res = {}

        for tname, m in models.items():
            try:
                mean_rf, low_rf, high_rf = _rf_pred_interval(m["rf"], Xp, ql, qh)

                mean_gb = m["gbr_mean"].predict(Xp)
                low_gb = m["gbr_low"].predict(Xp)
                high_gb = m["gbr_high"].predict(Xp)

                mean = w_rf_used * mean_rf + w_gb_used * mean_gb
                low = w_rf_used * low_rf + w_gb_used * low_gb
                high = w_rf_used * high_rf + w_gb_used * high_gb

                df_val = pd.DataFrame([[float(mean[0]), float(low[0]), float(high[0])]],
                                      columns=["mean", "lower", "upper"])
                res[tname] = np.around(df_val, 4)
            except Exception:
                continue

        info = {"predicted_metrics": list(res.keys()), "n_models": len(models)}
        return y_name, res, info

    pred_list = Parallel(n_jobs=-1)(delayed(_predict_one_series)(y_name) for y_name in Y_to_pred.columns)
    out = {y_name: r for (y_name, r, _) in pred_list}
    dict_info["per_ts"] = {y_name: info for (y_name, _, info) in pred_list}

    # Optionally store trained model for reuse
    if store_meta_model:
        dict_info["meta_model"] = meta_model

    return out, dict_info
meta_random_forest.name = "Meta Random Forest"


@register
def best_method(Y: pd.DataFrame, Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, n=5, **kwargs):
    """Determine Best Method based on features of the whole data set."""
    Y_train = split_windows(Y, n, int(model_params['m']*2+2*fc_horizon*(fc_horizon/model_params['m'])), sep='_feat_')
    # Extract Y from kwargs if not provided (when called via get_pred_value)
    if Y is None:
        Y = kwargs.get('Y') or kwargs.get('df')
    if Y is None or (isinstance(Y, pd.DataFrame) and Y.empty):
        raise ValueError("best_method requires Y (full dataset) to be provided via Y or df parameter")
    
    Y_train = split_windows(cut_last_non_na(Y, fc_horizon), n, fc_horizon)
    from .helpers import prep_X
    X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))
    from .helpers import prep_x
    # fc for each window
    dict_df_fc = {}
    for window in range(n):
        dict_df_fc.update(get_fc_results(Y=cut_last_non_na(Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")], fc_horizon), name=model_name, steps=int(fc_horizon), **model_params))
    def get_pred_y(y):
        dict_res = {}
        x = prep_x(y.to_frame(), pca_pipe_train, meta)
        # transform to dict
        dict_features_y = {feature: x[feature].squeeze() for feature in x.columns}
        # nearest series
        nearest_ts = find_nearest_series_euclidean(X_train, dict_features_y, k=int(min(np.ceil(len(Y.columns)*0.1), 10)))
        # fc results
        y_sets = []
        for ts in list(nearest_ts.index):
            s = Y_train[ts].dropna()
            # Train on the window's history and validate on the last H points
            y_train = s.iloc[:-fc_horizon]
            y_true  = s.iloc[-fc_horizon:]
            if len(y_train) == 0 or len(y_true) != fc_horizon:
                continue
            df_fc = dict_df_fc[ts]['forecast']
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_train, y_low, y_high))

        # Evaluate metrics using the cached forecasts
        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
        subnames_fc_metrics = [list(get_metric_value(name=name, y_true=y_sets[0][0], y_pred=y_sets[0][1], y_past=y_sets[0][2], y_low=y_sets[0][3], y_high=y_sets[0][4]).keys()) for name in names_fc_metric_scores]
        dict_res = {}
        for count_name, name in enumerate(names_fc_metric_scores):
            df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
            for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
                dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
                for key in dict_val.keys():
                    df_res.at[count, key] = float(dict_val[key])
            for subname in subnames_fc_metrics[count_name]:
                df_val = pd.DataFrame([[np.nanmean(df_res[subname]), np.quantile(df_res[subname], 0.025), np.quantile(df_res[subname], 0.975)]], columns=["mean", "lower", "upper"])
                dict_res[subname] = np.around(df_val, 4)

        SCORE_KEY_MEAN, SCORE_KEY_LOWER, SCORE_KEY_UPPER = "mean", "lower", "upper"
        INTERVAL_AGG = "mean"      # "mean" or "max"
        SCORE_KEY_MEAN, SCORE_KEY_LOWER, SCORE_KEY_UPPER = "mean", "lower", "upper"
        INTERVAL_AGG = "mean"      # "mean" or "max"

        # Build predictions per evaluator × ts
        evaluator_names = [getattr(f, "name", k) for k, f in PREDICTORS.items()]
        dict_preds = {e: {} for e in evaluator_names[:-1]}
        ts_list = list(nearest_ts.index)

        # get evaluations from each evaluator for splitted df
        for count, e in enumerate(evaluator_names[:-1]):
            for i, ts in enumerate(ts_list):
                dict_preds[e][ts], _ = get_pred_value(
                    name=list(PREDICTORS.items())[count][0],
                    df=Y_train.iloc[:-fc_horizon],
                    y=Y_train[ts].iloc[:-fc_horizon],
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

        dict_res_best, _ = get_pred_value(
                name=next((f.__name__ for f in PREDICTORS.values()
                    if getattr(f, "name", None) == best_evaluator), None),
                df=Y,
                y=y,
                model_name=model_name,
                model_params=model_params,
                fc_horizon=int(fc_horizon),
            )
        return dict_res_best
    
    def _safe_call(func, y):
        try:
            a = func(y)
            if a is None:# or not isinstance(out, (tuple, list)) or len(out) != 2:
                return {}
            return a
        except Exception:
            return {}
    list_results = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_results[count] for count, y_name in enumerate(Y_to_pred.columns)}

    return out, {}
best_method.name = "BestMethod"


#@register
def meta_learning_regressor(Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int,
                            *, model_path: Optional[str] = None, **kwargs):
    """Meta-Learning: estimate metrics using a fitted regressor bundle.

    If `model_path` is provided, loads a pre-trained model.
    If no model is provided, automatically trains a new model using the entire dataset.
    """

    # Extract dataset from kwargs for automatic training
    df = kwargs.get('df', None)

    # Try to get model path from different sources
    final_model_path = model_path
    if final_model_path is None and model_params:
        final_model_path = (model_params.get("__meta__", {}) or {}).get("meta_model_path")
    if final_model_path is None:
        final_model_path = kwargs.get("meta_model_path")
    
    # Handle uploaded file from Streamlit
    meta_model_file = kwargs.get("meta_model_file")
    if meta_model_file is not None and final_model_path is None:
        # Save uploaded file to a temporary location
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp_file:
            tmp_file.write(meta_model_file.read())
            final_model_path = tmp_file.name
            # Rewind the file for potential re-reads
            meta_model_file.seek(0)

    # If no model path provided, train automatically using available data
    if not final_model_path:
        try:
            from .meta_trainer import train_and_save_meta_model

            # Use df if provided, otherwise try to use Y_to_pred as training data
            training_data = df if df is not None else Y_to_pred
            
            if training_data is None or len(training_data.columns) == 0:
                return {col: {} for col in Y_to_pred.columns}, {"error": "No dataset available for auto-training"}

            # Create a temporary file for the model
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp_file:
                tmp_model_path = tmp_file.name

            # Train the model using the available dataset
            print(f"Auto-training meta-learning model on dataset with {len(training_data.columns)} series...")
            # Use default parameters for automatic training
            # Adjust n_windows based on data size to ensure there are enough training samples
            min_required_length = (fc_horizon or 12) * 3
            max_windows = 5
            # Reduce windows if data is small
            for col in training_data.columns:
                series_len = len(training_data[col].dropna())
                if series_len < min_required_length:
                    max_windows = min(max_windows, max(1, (series_len - min_required_length) // (fc_horizon or 12)))
            
            training_results = train_and_save_meta_model(
                data=training_data,
                target_model_family=model_name or "LightGBM",
                target_output_name="metric",
                horizon=fc_horizon or 12,
                ground_truth_mode="fast",
                n_windows=max(1, max_windows),
                model_path=tmp_model_path,
                n_jobs=-1
            )

            # Get the model path from training results
            final_model_path = training_results.get('model_path')
            if not final_model_path or 'error' in training_results:
                error_msg = training_results.get('error', 'Auto-training completed but no model path returned')
                print(f"Auto-training failed: {error_msg}")
                return {col: {} for col in Y_to_pred.columns}, {"error": error_msg}

            # Store the model path for potential reuse
            if model_params is None:
                model_params = {}
            if "__meta__" not in model_params:
                model_params["__meta__"] = {}
            model_params["__meta__"]["meta_model_path"] = final_model_path

            # Mark this as a temporary file for cleanup
            model_params["__meta__"]["is_temporary"] = True
            print(f"Auto-training completed successfully. Model saved to: {final_model_path}")

        except Exception as e:
            import traceback
            print(f"Auto-training failed: {e}")
            print(traceback.format_exc())
            return {col: {} for col in Y_to_pred.columns}, {"error": f"Auto-training failed: {e}"}

    if not final_model_path:
        return {col: {} for col in Y_to_pred.columns}, {"error": "No meta-model path was provided and auto-training not possible (no dataset available)."}

    # Log inference mode (pre-trained model found, no training needed)
    n_series = len(Y_to_pred.columns) if Y_to_pred is not None else 0
    print(f"[META-LEARNING] Using pre-trained model for inference on {n_series} series...")

    # Use LRU-cached model loading to avoid repeated disk I/O
    try:
        models = _load_meta_model_cached(str(final_model_path))
    except FileNotFoundError:
        return {col: {} for col in Y_to_pred.columns}, {"error": f"Meta-model file not found at: {final_model_path}"}
    except Exception as e:
        return {col: {} for col in Y_to_pred.columns}, {"error": f"Failed to load meta-model: {e}"}

    # Import metrics modules to ensure registration
    from . import fc_metrics_predictability, fc_metrics_effectiveness
    from .core.registry import FC_METRICS_PREDICTABILITY, FC_METRICS_EFFECTIVENESS, FC_METRICS_SCORES
    from afmo import get_feature_names_by_group, compute_features
    
    meta_feature_names = get_feature_names_by_group('meta_learning')
    all_metrics = list(FC_METRICS_PREDICTABILITY.keys()) + list(FC_METRICS_EFFECTIVENESS.keys())
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
    predictability_metrics = list(FC_METRICS_PREDICTABILITY.keys())
    effectiveness_metrics = list(FC_METRICS_EFFECTIVENESS.keys())
    
    meta = models.get("__meta__", {})
    feature_names = meta.get("feature_names", [])
    scaler = meta.get("scaler", None)
    feature_stats = meta.get('feature_stats', {})
    residual_quantiles = meta.get("residual_quantiles", {})
    
    info = {"model_path": str(final_model_path)}
    
   # Batch feature computation: compute all features for all series

    def _compute_features_for_series(y):
        """Compute features for a single series."""
        try:
            freq = pd.infer_freq(y.index)
        except:
            freq = None
        feats = compute_features(y.dropna(), freq=freq, features=meta_feature_names)
        feats['horizon'] = float(fc_horizon)
        feats['series_length'] = float(len(y.dropna()))
        return feats
    
    # Compute features in parallel for all series
    series_list = [(y_name, Y_to_pred[y_name]) for y_name in Y_to_pred.columns]
    all_feats_list = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_compute_features_for_series)(y) for _, y in series_list
    )
    
    # Build batch feature DataFrame (all series at once)
    all_feats_df = pd.DataFrame(all_feats_list, index=Y_to_pred.columns)
    
    # Align columns and handle missing features
    for col in feature_names:
        if col not in all_feats_df.columns:
            all_feats_df[col] = np.nan
    
    if feature_names:
        all_feats_df = all_feats_df[feature_names].astype(float)
    else:
        all_feats_df = all_feats_df.astype(float)
    
    # Fill NaNs with column means
    col_means = all_feats_df.mean(numeric_only=True)
    all_feats_df = all_feats_df.fillna(col_means)
    
    # Store unscaled features for OOD detection
    unscaled_feats_df = all_feats_df.copy()
    
    # Scale features if scaler exists
    if scaler is not None:
        try:
            all_feats_df = pd.DataFrame(
                scaler.transform(all_feats_df), 
                index=all_feats_df.index,
                columns=feature_names
            )
        except Exception as e:
            print(f"Warning: Failed to scale features: {e}")
    
    # Out-of-distribution (OOD) detection

    ood_results = {}
    if feature_stats:
        for series_name in all_feats_df.index:
            ood_features = []
            for feat_name in unscaled_feats_df.columns:
                if feat_name in feature_stats:
                    feat_val = unscaled_feats_df.loc[series_name, feat_name]
                    stats = feature_stats[feat_name]
                    q01 = stats.get('q01', float('-inf'))
                    q99 = stats.get('q99', float('inf'))
                    if feat_val < q01 or feat_val > q99:
                        ood_features.append(feat_name)
            ood_results[series_name] = ood_features
    
   # Batch predictions: predict all series at once for each metric
   
    # Store all predictions: {metric_name: DataFrame with columns [mean, lower, upper], index=series}
    batch_predictions = {}
    
    for metric_name in all_metrics:
        pipeline_mean = models.get(metric_name)
        if pipeline_mean is None:
            continue
        
        try:
            # Predict all series at once
            mean_preds = pipeline_mean.predict(all_feats_df)
        except Exception as e:
            print(f"Warning: Failed to predict {metric_name}: {e}")
            continue
        
        # Try quantile predictions
        pipeline_q05 = models.get(f"{metric_name}__q05")
        pipeline_q95 = models.get(f"{metric_name}__q95")
        
        if pipeline_q05 is not None and pipeline_q95 is not None:
            try:
                lower_preds = pipeline_q05.predict(all_feats_df)
                upper_preds = pipeline_q95.predict(all_feats_df)
            except:
                lower_preds = mean_preds * 0.8
                upper_preds = mean_preds * 1.2
        else:
            # Fallback: use residual quantiles
            if metric_name in residual_quantiles:
                q05, q95 = residual_quantiles[metric_name]
                lower_preds = mean_preds + q05
                upper_preds = mean_preds + q95
            else:
                lower_preds = mean_preds * 0.8
                upper_preds = mean_preds * 1.2
        
        # Clip bounded metrics to [0, 1]
        metric_func = FC_METRICS_PREDICTABILITY.get(metric_name) or FC_METRICS_EFFECTIVENESS.get(metric_name)
        if metric_func and getattr(metric_func, 'bounded_01', False):
            mean_preds = np.clip(mean_preds, 0, 1)
            lower_preds = np.clip(lower_preds, 0, 1)
            upper_preds = np.clip(upper_preds, 0, 1)
        
        batch_predictions[metric_name] = pd.DataFrame({
            'mean': mean_preds,
            'lower': lower_preds,
            'upper': upper_preds
        }, index=all_feats_df.index)
    
    # Build results per series

    out = {}
    # Store OOD info in the info dict (not in results, which breaks table rendering)
    info['ood_warnings'] = {}
    
    for series_name in Y_to_pred.columns:
        dict_res = {}
        
        # Store OOD warning in info dict (not in results - breaks UI table rendering)
        if series_name in ood_results and ood_results[series_name]:
            info['ood_warnings'][series_name] = ood_results[series_name]
        
        individual_predictions = {}
        
        # Extract predictions for this series
        for metric_name, pred_df in batch_predictions.items():
            if series_name in pred_df.index:
                row = pred_df.loc[series_name]
                dfm = pd.DataFrame([[row['mean'], row['lower'], row['upper']]], 
                                   columns=["mean", "lower", "upper"])
                individual_predictions[metric_name] = np.around(dfm, 4)
        
        # Compute aggregate scores
        for score_name in names_fc_metric_scores:
            if score_name == "predictability":
                values = [float(individual_predictions[m].iloc[0]['mean']) 
                          for m in predictability_metrics if m in individual_predictions]
                if values:
                    score = np.mean(values)
                    df_score = pd.DataFrame(
                        [[score, max(0.0, score * 0.8), min(1.0, score * 1.2)]],
                        columns=["mean", "lower", "upper"]
                    )
                    dict_res["predictability"] = np.around(df_score, 4)
                    for m in predictability_metrics:
                        if m in individual_predictions:
                            dict_res[m] = individual_predictions[m]
            
            elif score_name == "effectiveness":
                values = [float(individual_predictions[m].iloc[0]['mean']) 
                          for m in effectiveness_metrics if m in individual_predictions]
                if values:
                    score = np.mean(values)
                    df_score = pd.DataFrame(
                        [[score, max(0.0, score * 0.8), min(1.0, score * 1.2)]],
                        columns=["mean", "lower", "upper"]
                    )
                    dict_res["effectiveness"] = np.around(df_score, 4)
                    for m in effectiveness_metrics:
                        if m in individual_predictions:
                            dict_res[m] = individual_predictions[m]
        
        out[series_name] = dict_res
    
    return out, info
meta_learning_regressor.name = "Meta-Learning"
