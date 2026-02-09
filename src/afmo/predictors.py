"""Registered evaluation methods for AFMo (src/afmo/evaluators.py).

This module standardizes the 4 canonical evaluation methods and exposes
them via the central :data:`EVALUATORS` registry using :func:`register_evaluator`.

**Only here** do the method labels live. Everywhere else uses the registry.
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

import os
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
    # try:
    #     Y = kwargs["Y"]
    # except KeyError:
    #     raise TypeError("func() missing required keyword argument: 'Y'")

    func = PREDICTORS.get(name)

    try:
        return func(**kwargs)
    except:
        return {}, {}

    try:
        res = Parallel(n_jobs=-1, prefer="threads")(delayed(_safe_call)(col) for col in Y.columns)
    except Exception:
        # Fallback
        res = [_safe_call(col) for col in Y.columns]

    A = {col: a for col, a, _ in res}
    B = {col: b for col, _, b in res}
    return A, B

def get_pred_values(name, **kwargs):
    try:
        return compute_preds(name, **kwargs)
    except Exception:
        # Very defensive fallback: empty dict on failure
        return {}, {}

#@register
def insample(Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, fc_train=None, **kwargs):
    names_fc_metric_scores = list(FC_METRICS_SCORES.keys())

    # Split model_params into meta (payload etc.) and user (real hyperparams)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # Load side-channel payload (path is inside meta)
    import os
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_train / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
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

    # --- CI/Bootstrap settings from kwargs (keeps signature unchanged)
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
        # if fc_train is not None:
        #     df_fc = get_fc_results(name=model_name, Y=y.to_frame(), steps=fc_horizon, **model_params, pretrained=fc_train[list(fc_train.keys())[0]]['model'])[y.name]["forecast"]
        # else:
        #     df_fc = get_fc_results(name=model_name, Y=y.to_frame(), steps=fc_horizon, **model_params)[y.name]["forecast"]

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
            # if no bootstrap (few points or n_boot==0), keep mean=lower=upper as before
            if n_boot <= 0 or n < 4:
                for subname, v in dict_val.items():
                    df_val = pd.DataFrame([[v, v, v]], columns=["mean", "lower", "upper"])
                    dict_res[subname] = np.around(df_val, 4)
                continue

            # bootstrap distribution per sub-metric
            boot_vals = {k: [] for k in dict_val.keys()}
            # bootstrap distribution per sub-metric
            boot_vals = {k: [] for k in dict_val.keys()}

            for _ in range(n_boot):
                idx = _draw_indices(n)
                yt = y_true.iloc[idx]
                yp = y_pred.iloc[idx]
                yl = (y_low.iloc[idx] if has_low else None)
                yh = (y_high.iloc[idx] if has_high else None)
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
            if out is None:# or not isinstance(out, (tuple, list)) or len(out) != 2:
                return {}
            return out
        except Exception:
            return {}
    list_dict_res = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_dict_res[count] for count, y_name in enumerate(Y_to_pred.columns)}

    return out, {}
insample.name = "In-sample fit"

#@register
def backtest_k(Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, fc_train=None, **kwargs):
    """Backtest(k): refit and forecast on k-step last windows, averaged over n windows of length W."""

    # Split model_params into meta (payload etc.) and user (real hyperparams)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # Load side-channel payload (path is inside meta)
    import os
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_train / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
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

    # CI/Bootstrap settings from kwargs (keeps signature unchanged)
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

        # if fc_train is not None:
        #     df_fc = get_fc_results(name=model_name, Y=y_to_fc.to_frame(), steps=fc_horizon, **model_params, pretrained=fc_train[list(fc_train.keys())[0]]['model'])[y.name]["forecast"]
        # else:
        #     df_fc = get_fc_results(name=model_name, Y=y_to_fc.to_frame(), steps=fc_horizon, **model_params)[y.name]["forecast"]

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
        names_fc_metric_scores = list(FC_METRICS_SCORES.keys())
        dict_res = {}

        n = len(y_true)
        n = len(y_true)

        for name in names_fc_metric_scores:
            # point estimate on full aligned data (y_past=y_to_fc kept as in original)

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
            # if no bootstrap (few points or n_boot==0), keep mean=lower=upper as before
            if n_boot <= 0 or n < 4:
                for subname, v in dict_val.items():
                    df_val = pd.DataFrame([[v, v, v]], columns=["mean", "lower", "upper"])
                    dict_res[subname] = np.around(df_val, 4)
                continue

            # bootstrap distribution per sub-metric
            boot_vals = {k: [] for k in dict_val.keys()}
            # bootstrap distribution per sub-metric
            boot_vals = {k: [] for k in dict_val.keys()}

            for _ in range(n_boot):
                idx = _draw_indices(n)
                yt = y_true.iloc[idx]
                yp = y_pred.iloc[idx]
                yl = (y_low.iloc[idx] if has_low else None)
                yh = (y_high.iloc[idx] if has_high else None)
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
    **kwargs,
):
    """SimCV-based baseline using global metric distribution over all training series."""

    n = 10

    # Split model_params into meta (payload, etc.) and user (real hyperparameters)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})

    # Load side-channel payload, if present (same pattern as in sim_cv)
    import os
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    if payload_path and os.path.exists(payload_path):
        import pickle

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
            q_low, q_up = np.quantile(arr, [0.025, 0.975])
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
def rolling_cv(Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, fc_train=None, **kwargs):
    """RollingCV: fixed-length rolling origin with horizon h over last W samples, averaged over n windows."""
    n = 10

    # Split model_params into meta (payload etc.) and user (real hyperparams)
    meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # Load side-channel payload (path is inside meta)
    import os
    payload_path = meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_train / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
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

    df_win = split_windows(Y_to_pred, n=int(n), window_length=int(model_params['m']*2+fc_horizon*2), fallback_length=int(model_params['m']*2+fc_horizon+int(n)), sep="__rol_") # int(model_params['m']*2+3*fc_horizon*(fc_horizon/model_params['m']))

    df_win_cut = cut_last_non_na(df_win, fc_horizon).copy()
    diff = len(df_win_cut[df_win_cut.columns[0]].dropna(axis=0)) - 2*model_params['m'] - 5
    if diff <= 0:
        fc_horizon -= abs(diff)
        fc_horizon = max(1, fc_horizon)
    if fc_train is None:
        # fc for each window
        dict_fc = {}
        for window in range(n):
            dict_fc.update(get_fc_results(Y=cut_last_non_na(df_win.loc[:, df_win.columns.str.contains(f"__rol_{window}")], fc_horizon), name=model_name, steps=int(fc_horizon), **model_params))
    else:
        dict_fc = {}
        for window in range(n):
            dict_fc.update(get_fc_results(Y=cut_last_non_na(df_win.loc[:, df_win.columns.str.contains(f"__rol_{window}")], fc_horizon), name=model_name, steps=int(fc_horizon), **model_params, pretrained=fc_train[list(fc_train.keys())[0]]['model']))

    def get_pred_y(y):
        dict_res = {}
        # Build (y_true, y_pred) pairs from split_windows; rely on column order (__win_0, __win_1, ...)
        H = int(fc_horizon)
        # df_win = split_windows(y.to_frame(name=y.name or "y"), n=int(n), fc_horizon=H, sep="__win_")
        y_sets = []
        if not df_win.empty and len(df_win) > H:
            cols = list(df_win.loc[:, df_win.columns.str.contains(y.name)].columns)  # already in window order
            # bunch do fc
            # if fc_train is None:
            #     dict_fc = get_fc_results(Y=df_win, name=model_name, steps=H, **model_params)
            # else:
            #     dict_fc = get_fc_results(name=model_name, Y=df_win, steps=fc_horizon, **model_params, pretrained=fc_train[list(fc_train.keys())[0]]['model'])
            for col in cols:
                s = df_win[col].dropna()
                # Train on the window's history and validate on the last H points
                y_train = s.iloc[:-H]
                y_true  = s.iloc[-H:]
                if len(y_train) == 0 or len(y_true) != H:
                    continue
                df_fc = dict_fc[col]["forecast"]
                y_pred = df_fc["mean"].dropna()
                y_low = df_fc["lower"].dropna()
                y_high = df_fc["upper"].dropna()
                if len(y_pred) == H:
                    y_sets.append((y_true, y_pred, y_train, y_low, y_high))

        # # Evaluate metrics using the cached forecasts
        # names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
        # subnames_fc_metrics = [list(get_metric_value(name=name, y_true=y_sets[0][0], y_pred=y_sets[0][1], y_past=y_sets[0][2], y_low=y_sets[0][3], y_high=y_sets[0][4]).keys()) for name in names_fc_metric_scores]
        # dict_res = {}
        # for count_name, name in enumerate(names_fc_metric_scores):
        #     df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
        #     for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
        #         dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
        #         for key in dict_val.keys():
        #             df_res.at[count, key] = float(dict_val[key])
        #     for subname in subnames_fc_metrics[count_name]:
        #         df_val = pd.DataFrame([[np.nanmedian(df_res[subname]), np.quantile(df_res[subname], 0.025), np.quantile(df_res[subname], 0.975)]], columns=["mean", "lower", "upper"])
        #         dict_res[subname] = np.around(df_val, 4)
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

        if any(d.isna().any().any() for d in dict_res.values()):
            raise Exception('preds are nan ', df_win, df_win.sum(), y_sets)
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
            [[float(np.nanmean(a)), float(np.nanquantile(a, 0.025)), float(np.nanquantile(a, 0.975))]],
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

    return user, _mp_meta, Y_train, X_raw_train, X_reduced_train, pca_pipe_train, meta, X_train, X_target, fc_train


# @register
# def sim_cv(Y: pd.DataFrame, Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, Y_train=None, X_raw_train=None, X_reduced_train=None, pca_pipe_train=None, meta=None, X_train=None, X_target=None, fc_train=None, **kwargs):
#     """Similarity-based predictor with split-aware K optimization."""
#     n = 10

#     user, _mp_meta, Y_train, X_raw_train, X_reduced_train, pca_pipe_train, meta, X_train, X_target, fc_train = _resolve_payload_inputs(
#         model_params=model_params,
#         kwargs=kwargs,
#         Y_train=Y_train,
#         X_raw_train=X_raw_train,
#         X_reduced_train=X_reduced_train,
#         pca_pipe_train=pca_pipe_train,
#         meta=meta,
#         X_train=X_train,
#         X_target=X_target,
#         fc_train=fc_train,
#     )

#     if Y_train is None:
#         Y_train = split_windows(
#             Y,
#             n,
#             int(user["m"] * 2 + 2 * fc_horizon * (fc_horizon / user["m"])),
#             sep="_feat_",
#         )

#     if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
#         from .helpers import prep_X
#         X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))

#     if X_target is None:
#         from .helpers import prep_x
#         X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

#     fc_params = user
#     dict_df_fc = _compute_train_fc_dict(
#         Y_train=Y_train,
#         model_name=model_name,
#         model_params=fc_params,
#         fc_horizon=fc_horizon,
#         fc_train=fc_train,
#         n_windows=n,
#     )

#     cache_key = _cache_key("sim_cv", Y_train, fc_horizon, model_name, fc_params)
#     state = _TUNED_PREDICTOR_CACHE["sim_cv"].get(cache_key)

#     if state is None:
#         X_train_s = _sanitize_feature_df(X_train.copy())
#         X_train_s.index = X_train_s.index.map(str)

#         profiles = _build_profiles(Y_train, dict_df_fc, fc_horizon)
#         all_keys = [str(c) for c in Y_train.columns]
#         train_keys, opt_keys = _split_train_opt_keys(all_keys, train_frac=2.0 / 3.0)

#         fit_keys = [k for k in train_keys if k in set(X_train_s.index) and k in profiles]
#         opt_eval_keys = [k for k in opt_keys if k in set(X_train_s.index) and k in profiles]

#         if not fit_keys:
#             fit_keys = [k for k in all_keys if k in set(X_train_s.index) and k in profiles]
#         if not opt_eval_keys:
#             opt_eval_keys = [k for k in fit_keys if k in profiles]

#         X_fit = X_train_s.loc[fit_keys].copy()

#         max_k = max(1, min(30, len(X_fit.index)))
#         k_candidates = list(range(1, max_k + 1))

#         true_opt_profiles = {k: profiles[k] for k in opt_eval_keys if k in profiles}
#         scale_map = _metric_scale_map(true_opt_profiles)

#         nearest_full = {}
#         for ts in opt_eval_keys:
#             x_ts = X_train_s.loc[ts]
#             nearest_full[ts] = find_nearest_series_euclidean(X_fit, x_ts, k=max_k)

#         cand_scores = {}
#         for k in k_candidates:
#             pred_opt = {}
#             for ts, neigh in nearest_full.items():
#                 neigh_names = _extract_neighbor_names(neigh)[:k]
#                 neigh_names = [nm for nm in neigh_names if nm in profiles]
#                 pred_opt[ts] = _aggregate_profiles_to_pred(profiles, neigh_names)
#             abs_mean, mis_mean = _evaluate_candidate(pred_opt, true_opt_profiles, scale_map)
#             cand_scores[k] = {"abs": abs_mean, "mis": mis_mean}

#         best_k = _select_best_by_rank(cand_scores)
#         if best_k is None:
#             best_k = max(1, min(4, len(X_fit.index)))

#         state = {
#             "k_best": int(best_k),
#             "X_fit": X_fit,
#             "profiles": {k: v for k, v in profiles.items() if k in set(X_fit.index)},
#             "train_keys": fit_keys,
#             "opt_keys": opt_eval_keys,
#             "candidate_scores": cand_scores,
#         }
#         _TUNED_PREDICTOR_CACHE["sim_cv"][cache_key] = state

#     X_fit = state["X_fit"]
#     profiles_fit = state["profiles"]
#     k_best = int(state["k_best"])

#     dict_info = {
#         "X_train": X_train,
#         "X_target": X_target,
#         "tuning": {
#             "k_best": k_best,
#             "train_splits": state.get("train_keys", []),
#             "opt_splits": state.get("opt_keys", []),
#             "candidate_scores": state.get("candidate_scores", {}),
#         },
#     }

#     def _predict_one(y_name: str):
#         if y_name not in X_target.index:
#             return {}, {"nearest_ts": pd.Series(dtype=float)}

#         x_row = pd.to_numeric(X_target.loc[y_name], errors="coerce")
#         x_row = x_row.reindex(X_fit.columns).fillna(X_fit.median(axis=0, numeric_only=True).fillna(0.0))

#         nearest_ts = find_nearest_series_euclidean(X_fit, x_row, k=max(1, min(k_best, len(X_fit.index))))
#         neigh_names = _extract_neighbor_names(nearest_ts)
#         neigh_names = [nm for nm in neigh_names if nm in profiles_fit]

#         pred_obj = _aggregate_profiles_to_pred(profiles_fit, neigh_names)
#         return pred_obj, {"nearest_ts": nearest_ts}

#     list_results = Parallel(n_jobs=-1)(
#         delayed(lambda yn: _predict_one(yn))(str(y_name)) for y_name in Y_to_pred.columns
#     )

#     out = {y_name: list_results[i][0] for i, y_name in enumerate(Y_to_pred.columns)}
#     dict_info["per_ts"] = {y_name: list_results[i][1] for i, y_name in enumerate(Y_to_pred.columns)}
#     return out, dict_info
# sim_cv.name = "Nearest Neighbour"


# @register
# def cl_kmeans_cv(Y: pd.DataFrame, Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, Y_train=None, X_raw_train=None, X_reduced_train=None, pca_pipe_train=None, meta=None, X_train=None, X_target=None, fc_train=None, df_cluster_train=None, **kwargs):
#     """KMeans clustering predictor with split-aware cluster-count optimization."""
#     n = 10

#     user, _mp_meta, Y_train, X_raw_train, X_reduced_train, pca_pipe_train, meta, X_train, X_target, fc_train = _resolve_payload_inputs(
#         model_params=model_params,
#         kwargs=kwargs,
#         Y_train=Y_train,
#         X_raw_train=X_raw_train,
#         X_reduced_train=X_reduced_train,
#         pca_pipe_train=pca_pipe_train,
#         meta=meta,
#         X_train=X_train,
#         X_target=X_target,
#         fc_train=fc_train,
#     )

#     if Y_train is None:
#         Y_train = split_windows(
#             Y,
#             n,
#             int(user["m"] * 2 + 2 * fc_horizon * (fc_horizon / user["m"])),
#             sep="_feat_",
#         )

#     if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
#         from .helpers import prep_X
#         X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))

#     if X_target is None:
#         from .helpers import prep_x
#         X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

#     fc_params = user
#     dict_df_fc = _compute_train_fc_dict(
#         Y_train=Y_train,
#         model_name=model_name,
#         model_params=fc_params,
#         fc_horizon=fc_horizon,
#         fc_train=fc_train,
#         n_windows=n,
#     )

#     cache_key = _cache_key("cl_kmeans_cv", Y_train, fc_horizon, model_name, fc_params)
#     state = _TUNED_PREDICTOR_CACHE["cl_kmeans_cv"].get(cache_key)

#     if state is None:
#         from sklearn.cluster import KMeans

#         X_train_s = _sanitize_feature_df(X_train.copy())
#         X_train_s.index = X_train_s.index.map(str)
#         profiles = _build_profiles(Y_train, dict_df_fc, fc_horizon)

#         all_keys = [str(c) for c in Y_train.columns]
#         train_keys, opt_keys = _split_train_opt_keys(all_keys, train_frac=2.0 / 3.0)

#         fit_keys = [k for k in train_keys if k in set(X_train_s.index) and k in profiles]
#         opt_eval_keys = [k for k in opt_keys if k in set(X_train_s.index) and k in profiles]

#         if not fit_keys:
#             fit_keys = [k for k in all_keys if k in set(X_train_s.index) and k in profiles]
#         if not opt_eval_keys:
#             opt_eval_keys = [k for k in fit_keys if k in profiles]

#         X_fit = X_train_s.loc[fit_keys].copy()

#         min_c = 2
#         max_c = max(2, min(30, len(X_fit.index) - 1))
#         cands = list(range(min_c, max_c + 1)) if len(X_fit.index) >= 3 else [1]

#         true_opt_profiles = {k: profiles[k] for k in opt_eval_keys if k in profiles}
#         scale_map = _metric_scale_map(true_opt_profiles)

#         cand_scores = {}
#         for c in cands:
#             try:
#                 km = KMeans(n_clusters=int(c), random_state=42, n_init=10)
#                 labels = km.fit_predict(X_fit.to_numpy(dtype=float))
#             except Exception:
#                 continue

#             df_lbl = pd.DataFrame(index=X_fit.index, data=labels, columns=["label"])
#             pred_opt = {}
#             for ts in opt_eval_keys:
#                 pred_opt[ts], _info = _predict_with_cluster_state(ts, X_train_s, X_fit, df_lbl, profiles)

#             abs_mean, mis_mean = _evaluate_candidate(pred_opt, true_opt_profiles, scale_map)
#             cand_scores[int(c)] = {"abs": abs_mean, "mis": mis_mean}

#         c_best = _select_best_by_rank(cand_scores)
#         if c_best is None:
#             c_best = 1

#         if len(X_fit.index) >= 2 and int(c_best) >= 2:
#             km = KMeans(n_clusters=int(c_best), random_state=42, n_init=10)
#             labels_final = km.fit_predict(X_fit.to_numpy(dtype=float))
#             df_labels = pd.DataFrame(index=X_fit.index, data=labels_final, columns=["label"])
#         else:
#             df_labels = pd.DataFrame(index=X_fit.index, data=np.zeros(len(X_fit.index), dtype=int), columns=["label"])

#         state = {
#             "n_clusters_best": int(c_best),
#             "X_fit": X_fit,
#             "profiles": {k: v for k, v in profiles.items() if k in set(X_fit.index)},
#             "df_cluster_train": df_labels,
#             "train_keys": fit_keys,
#             "opt_keys": opt_eval_keys,
#             "candidate_scores": cand_scores,
#         }
#         _TUNED_PREDICTOR_CACHE["cl_kmeans_cv"][cache_key] = state

#     X_fit = state["X_fit"]
#     profiles_fit = state["profiles"]
#     df_cluster_final = state["df_cluster_train"]

#     dict_info = {
#         "X_train": X_train,
#         "X_target": X_target,
#         "df_cluster_train": df_cluster_final,
#         "tuning": {
#             "n_clusters_best": int(state.get("n_clusters_best", 1)),
#             "train_splits": state.get("train_keys", []),
#             "opt_splits": state.get("opt_keys", []),
#             "candidate_scores": state.get("candidate_scores", {}),
#         },
#     }

#     list_results = Parallel(n_jobs=-1)(
#         delayed(lambda yn: _predict_with_cluster_state(str(yn), X_target, X_fit, df_cluster_final, profiles_fit))(y_name)
#         for y_name in Y_to_pred.columns
#     )

#     out = {y_name: list_results[i][0] for i, y_name in enumerate(Y_to_pred.columns)}
#     dict_info["per_ts"] = {y_name: list_results[i][1] for i, y_name in enumerate(Y_to_pred.columns)}

#     df_cluster_target = _empty_cluster_target(Y_to_pred.columns)
#     for i, y_name in enumerate(Y_to_pred.columns):
#         info = list_results[i][1]
#         if isinstance(info, dict) and "label" in info:
#             df_cluster_target.at[y_name, "label"] = info["label"]
#     dict_info["df_cluster_target"] = df_cluster_target

#     return out, dict_info
# cl_kmeans_cv.name = "KMeans"


# @register
# def cl_hier_cv(Y: pd.DataFrame, Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, Y_train=None, X_raw_train=None, X_reduced_train=None, pca_pipe_train=None, meta=None, X_train=None, X_target=None, fc_train=None, df_cluster_train=None, **kwargs):
#     """Hierarchical clustering predictor with split-aware cluster-count optimization."""
#     n = 10

#     user, _mp_meta, Y_train, X_raw_train, X_reduced_train, pca_pipe_train, meta, X_train, X_target, fc_train = _resolve_payload_inputs(
#         model_params=model_params,
#         kwargs=kwargs,
#         Y_train=Y_train,
#         X_raw_train=X_raw_train,
#         X_reduced_train=X_reduced_train,
#         pca_pipe_train=pca_pipe_train,
#         meta=meta,
#         X_train=X_train,
#         X_target=X_target,
#         fc_train=fc_train,
#     )

#     if Y_train is None:
#         Y_train = split_windows(
#             Y,
#             n,
#             int(user["m"] * 2 + 2 * fc_horizon * (fc_horizon / user["m"])),
#             sep="_feat_",
#         )

#     if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
#         from .helpers import prep_X
#         X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))

#     if X_target is None:
#         from .helpers import prep_x
#         X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

#     fc_params = user
#     dict_df_fc = _compute_train_fc_dict(
#         Y_train=Y_train,
#         model_name=model_name,
#         model_params=fc_params,
#         fc_horizon=fc_horizon,
#         fc_train=fc_train,
#         n_windows=n,
#     )

#     cache_key = _cache_key("cl_hier_cv", Y_train, fc_horizon, model_name, fc_params)
#     state = _TUNED_PREDICTOR_CACHE["cl_hier_cv"].get(cache_key)

#     if state is None:
#         from sklearn.cluster import AgglomerativeClustering

#         X_train_s = _sanitize_feature_df(X_train.copy())
#         X_train_s.index = X_train_s.index.map(str)
#         profiles = _build_profiles(Y_train, dict_df_fc, fc_horizon)

#         all_keys = [str(c) for c in Y_train.columns]
#         train_keys, opt_keys = _split_train_opt_keys(all_keys, train_frac=2.0 / 3.0)

#         fit_keys = [k for k in train_keys if k in set(X_train_s.index) and k in profiles]
#         opt_eval_keys = [k for k in opt_keys if k in set(X_train_s.index) and k in profiles]

#         if not fit_keys:
#             fit_keys = [k for k in all_keys if k in set(X_train_s.index) and k in profiles]
#         if not opt_eval_keys:
#             opt_eval_keys = [k for k in fit_keys if k in profiles]

#         X_fit = X_train_s.loc[fit_keys].copy()

#         min_c = 2
#         max_c = max(2, min(30, len(X_fit.index) - 1))
#         cands = list(range(min_c, max_c + 1)) if len(X_fit.index) >= 3 else [1]

#         true_opt_profiles = {k: profiles[k] for k in opt_eval_keys if k in profiles}
#         scale_map = _metric_scale_map(true_opt_profiles)

#         cand_scores = {}
#         for c in cands:
#             try:
#                 model = AgglomerativeClustering(n_clusters=int(c))
#                 labels = model.fit_predict(X_fit.to_numpy(dtype=float))
#             except Exception:
#                 continue

#             df_lbl = pd.DataFrame(index=X_fit.index, data=labels, columns=["label"])
#             pred_opt = {}
#             for ts in opt_eval_keys:
#                 pred_opt[ts], _info = _predict_with_cluster_state(ts, X_train_s, X_fit, df_lbl, profiles)

#             abs_mean, mis_mean = _evaluate_candidate(pred_opt, true_opt_profiles, scale_map)
#             cand_scores[int(c)] = {"abs": abs_mean, "mis": mis_mean}

#         c_best = _select_best_by_rank(cand_scores)
#         if c_best is None:
#             c_best = 1

#         if len(X_fit.index) >= 2 and int(c_best) >= 2:
#             labels_final = AgglomerativeClustering(n_clusters=int(c_best)).fit_predict(X_fit.to_numpy(dtype=float))
#             df_labels = pd.DataFrame(index=X_fit.index, data=labels_final, columns=["label"])
#         else:
#             df_labels = pd.DataFrame(index=X_fit.index, data=np.zeros(len(X_fit.index), dtype=int), columns=["label"])

#         state = {
#             "n_clusters_best": int(c_best),
#             "X_fit": X_fit,
#             "profiles": {k: v for k, v in profiles.items() if k in set(X_fit.index)},
#             "df_cluster_train": df_labels,
#             "train_keys": fit_keys,
#             "opt_keys": opt_eval_keys,
#             "candidate_scores": cand_scores,
#         }
#         _TUNED_PREDICTOR_CACHE["cl_hier_cv"][cache_key] = state

#     X_fit = state["X_fit"]
#     profiles_fit = state["profiles"]
#     df_cluster_final = state["df_cluster_train"]

#     dict_info = {
#         "X_train": X_train,
#         "X_target": X_target,
#         "df_cluster_train": df_cluster_final,
#         "tuning": {
#             "n_clusters_best": int(state.get("n_clusters_best", 1)),
#             "train_splits": state.get("train_keys", []),
#             "opt_splits": state.get("opt_keys", []),
#             "candidate_scores": state.get("candidate_scores", {}),
#         },
#     }

#     list_results = Parallel(n_jobs=-1)(
#         delayed(lambda yn: _predict_with_cluster_state(str(yn), X_target, X_fit, df_cluster_final, profiles_fit))(y_name)
#         for y_name in Y_to_pred.columns
#     )

#     out = {y_name: list_results[i][0] for i, y_name in enumerate(Y_to_pred.columns)}
#     dict_info["per_ts"] = {y_name: list_results[i][1] for i, y_name in enumerate(Y_to_pred.columns)}

#     df_cluster_target = _empty_cluster_target(Y_to_pred.columns)
#     for i, y_name in enumerate(Y_to_pred.columns):
#         info = list_results[i][1]
#         if isinstance(info, dict) and "label" in info:
#             df_cluster_target.at[y_name, "label"] = info["label"]
#     dict_info["df_cluster_target"] = df_cluster_target

#     return out, dict_info
# cl_hier_cv.name = "Hierarchy"


# @register
# def cl_density_cv(Y: pd.DataFrame, Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, Y_train=None, X_raw_train=None, X_reduced_train=None, pca_pipe_train=None, meta=None, X_train=None, X_target=None, fc_train=None, df_cluster_train=None, **kwargs):
#     """Density clustering predictor with split-aware target cluster-count optimization."""
#     n = 10

#     user, _mp_meta, Y_train, X_raw_train, X_reduced_train, pca_pipe_train, meta, X_train, X_target, fc_train = _resolve_payload_inputs(
#         model_params=model_params,
#         kwargs=kwargs,
#         Y_train=Y_train,
#         X_raw_train=X_raw_train,
#         X_reduced_train=X_reduced_train,
#         pca_pipe_train=pca_pipe_train,
#         meta=meta,
#         X_train=X_train,
#         X_target=X_target,
#         fc_train=fc_train,
#     )

#     if Y_train is None:
#         Y_train = split_windows(
#             Y,
#             n,
#             int(user["m"] * 2 + 2 * fc_horizon * (fc_horizon / user["m"])),
#             sep="_feat_",
#         )

#     if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
#         from .helpers import prep_X
#         X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))

#     if X_target is None:
#         from .helpers import prep_x
#         X_target = prep_x(Y_to_pred, pca_pipe_train, meta)

#     fc_params = user
#     dict_df_fc = _compute_train_fc_dict(
#         Y_train=Y_train,
#         model_name=model_name,
#         model_params=fc_params,
#         fc_horizon=fc_horizon,
#         fc_train=fc_train,
#         n_windows=n,
#     )

#     cache_key = _cache_key("cl_density_cv", Y_train, fc_horizon, model_name, fc_params)
#     state = _TUNED_PREDICTOR_CACHE["cl_density_cv"].get(cache_key)

#     if state is None:
#         X_train_s = _sanitize_feature_df(X_train.copy())
#         X_train_s.index = X_train_s.index.map(str)
#         profiles = _build_profiles(Y_train, dict_df_fc, fc_horizon)

#         all_keys = [str(c) for c in Y_train.columns]
#         train_keys, opt_keys = _split_train_opt_keys(all_keys, train_frac=2.0 / 3.0)

#         fit_keys = [k for k in train_keys if k in set(X_train_s.index) and k in profiles]
#         opt_eval_keys = [k for k in opt_keys if k in set(X_train_s.index) and k in profiles]

#         if not fit_keys:
#             fit_keys = [k for k in all_keys if k in set(X_train_s.index) and k in profiles]
#         if not opt_eval_keys:
#             opt_eval_keys = [k for k in fit_keys if k in profiles]

#         X_fit = X_train_s.loc[fit_keys].copy()

#         min_c = 2
#         max_c = max(2, min(30, len(X_fit.index) - 1))
#         cands = list(range(min_c, max_c + 1)) if len(X_fit.index) >= 3 else [1]

#         true_opt_profiles = {k: profiles[k] for k in opt_eval_keys if k in profiles}
#         scale_map = _metric_scale_map(true_opt_profiles)

#         cand_scores = {}
#         for c in cands:
#             try:
#                 labels = _fit_dbscan_target_clusters(X_fit.to_numpy(dtype=float), int(c))
#             except Exception:
#                 continue

#             df_lbl = pd.DataFrame(index=X_fit.index, data=labels, columns=["label"])
#             pred_opt = {}
#             for ts in opt_eval_keys:
#                 pred_opt[ts], _info = _predict_with_cluster_state(ts, X_train_s, X_fit, df_lbl, profiles)

#             abs_mean, mis_mean = _evaluate_candidate(pred_opt, true_opt_profiles, scale_map)
#             cand_scores[int(c)] = {"abs": abs_mean, "mis": mis_mean}

#         c_best = _select_best_by_rank(cand_scores)
#         if c_best is None:
#             c_best = 1

#         if len(X_fit.index) >= 2 and int(c_best) >= 2:
#             labels_final = _fit_dbscan_target_clusters(X_fit.to_numpy(dtype=float), int(c_best))
#             df_labels = pd.DataFrame(index=X_fit.index, data=labels_final, columns=["label"])
#         else:
#             df_labels = pd.DataFrame(index=X_fit.index, data=np.zeros(len(X_fit.index), dtype=int), columns=["label"])

#         state = {
#             "n_clusters_best": int(c_best),
#             "X_fit": X_fit,
#             "profiles": {k: v for k, v in profiles.items() if k in set(X_fit.index)},
#             "df_cluster_train": df_labels,
#             "train_keys": fit_keys,
#             "opt_keys": opt_eval_keys,
#             "candidate_scores": cand_scores,
#         }
#         _TUNED_PREDICTOR_CACHE["cl_density_cv"][cache_key] = state

#     X_fit = state["X_fit"]
#     profiles_fit = state["profiles"]
#     df_cluster_final = state["df_cluster_train"]

#     dict_info = {
#         "X_train": X_train,
#         "X_target": X_target,
#         "df_cluster_train": df_cluster_final,
#         "tuning": {
#             "n_clusters_best": int(state.get("n_clusters_best", 1)),
#             "train_splits": state.get("train_keys", []),
#             "opt_splits": state.get("opt_keys", []),
#             "candidate_scores": state.get("candidate_scores", {}),
#         },
#     }

#     list_results = Parallel(n_jobs=-1)(
#         delayed(lambda yn: _predict_with_cluster_state(str(yn), X_target, X_fit, df_cluster_final, profiles_fit))(y_name)
#         for y_name in Y_to_pred.columns
#     )

#     out = {y_name: list_results[i][0] for i, y_name in enumerate(Y_to_pred.columns)}
#     dict_info["per_ts"] = {y_name: list_results[i][1] for i, y_name in enumerate(Y_to_pred.columns)}

#     df_cluster_target = _empty_cluster_target(Y_to_pred.columns)
#     for i, y_name in enumerate(Y_to_pred.columns):
#         info = list_results[i][1]
#         if isinstance(info, dict) and "label" in info:
#             df_cluster_target.at[y_name, "label"] = info["label"]
#     dict_info["df_cluster_target"] = df_cluster_target

#     return out, dict_info
# cl_density_cv.name = "Density"

@register
def sim_cv(Y: pd.DataFrame, Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, Y_train=None, X_raw_train=None, X_reduced_train=None, pca_pipe_train=None, meta=None, X_train=None, X_target=None, fc_train=None, **kwargs):
    """SimCV."""
    n = 10
    # Load side-channel payload, if present

    # Split model_params into _mp_meta (payload etc.) and user (real hyperparams)
    # Note: Do NOT overwrite meta parameter here - it may contain feature metadata from caller
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # Load side-channel payload (path is inside _mp_meta)
    import os
    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_train / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if X_train is None and "X_train" in bundle:
                X_train= bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target= bundle["X_target"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target= bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]

    # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames!)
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

    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    # get Y_train
    if Y_train is None:
        Y_train = split_windows(Y, n, int(model_params['m']*2+2*fc_horizon*(fc_horizon/model_params['m'])), sep = '_feat_')
        
    if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
        from .helpers import prep_X
        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))
    if X_target is None:
        from .helpers import prep_x
        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)
    dict_info = {'X_train': X_train,
                 'X_target': X_target
                 }
    if fc_train is None:
        # fc for each window
        dict_df_fc = {}
        for window in range(n):
            dict_df_fc.update(get_fc_results(Y=cut_last_non_na(Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")], fc_horizon), name=model_name, steps=int(fc_horizon), **model_params))
    else:
        dict_df_fc = get_fc_results(name=model_name, Y=cut_last_non_na(Y_train, fc_horizon), steps=fc_horizon, **model_params, pretrained=fc_train[list(fc_train.keys())[0]]['model'])

    # if fc_train is None:
    #     dict_df_fc = get_fc_results(Y=Y_train[:-fc_horizon], name=model_name, steps=fc_horizon, **model_params)
    # else:
    #     dict_df_fc = get_fc_results(name=model_name, Y=Y_train[:-fc_horizon], steps=fc_horizon, **model_params) # fc_train
    def get_pred_y(y):
        dict_res = {}
        # transform to dict
        dict_features_y = {feature: X_target.loc[y.name][feature].squeeze() for feature in X_target.columns}
        # nearest series
        #k = min(len(Y_train.columns), 10)
        k=max(4, min(30, int(np.ceil(len(Y_train.columns) * 0.1))))
        nearest_ts = find_nearest_series_euclidean(X_train, dict_features_y, k)
        # fc results
        y_sets = []
        for ts in list(nearest_ts.index):
            s = Y_train[ts].dropna()
            # Train on the window's history and validate on the last H points
            y_train = s.iloc[:-fc_horizon]
            y_true  = s.iloc[-fc_horizon:]
            if len(y_train) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except:
                from .helpers import make_df_fc_meanfill
                df_fc = make_df_fc_meanfill(y_train, fc_horizon)["forecast"]
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_train, y_low, y_high))

        # Evaluate metrics using the cached forecasts
        # names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
        # subnames_fc_metrics = [list(get_metric_value(name=name, y_true=y_sets[0][0], y_pred=y_sets[0][1], y_past=y_sets[0][2], y_low=y_sets[0][3], y_high=y_sets[0][4]).keys()) for name in names_fc_metric_scores]
        # dict_res = {}
        # for count_name, name in enumerate(names_fc_metric_scores):
        #     df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
        #     for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
        #         dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
        #         for key in dict_val.keys():
        #             df_res.at[count, key] = float(dict_val[key])
        #     for subname in subnames_fc_metrics[count_name]:
        #         df_val = pd.DataFrame([[np.nanmean(df_res[subname]), np.quantile(df_res[subname], 0.025), np.quantile(df_res[subname], 0.975)]], columns=["mean", "lower", "upper"])
        #         dict_res[subname] = np.around(df_val, 4)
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

        if any(d.isna().any().any() for d in dict_res.values()):
            raise Exception('preds are nan ', Y_train, Y_train.sum(), fc_train, y_sets)
        return dict_res, {'nearest_ts': nearest_ts}
    def _safe_call(func, y):
        try:
            a, b = func(y)
            if a is None:# or not isinstance(out, (tuple, list)) or len(out) != 2:
                return {}, {}
            return a, b
        except Exception:
            return {}, {}
    list_results = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_results[count][0] for count, y_name in enumerate(Y_to_pred.columns)}
    dict_info['per_ts'] = {y_name: list_results[count][1] for count, y_name in enumerate(Y_to_pred.columns)}
    return out, dict_info
sim_cv.name = "Nearest Neighbour"


@register
def cl_kmeans_cv(Y: pd.DataFrame, Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, Y_train=None, X_raw_train=None, X_reduced_train=None, pca_pipe_train=None, meta=None, X_train=None, X_target=None, fc_train=None, df_cluster_train=None, **kwargs):
    """ClKMeansCV."""
    n = 10

    # Split model_params into _mp_meta (payload etc.) and user (real hyperparams)
    # Note: Do NOT overwrite meta parameter here - it may contain feature metadata from caller
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # Load side-channel payload (path is inside _mp_meta)
    import os
    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_train / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if X_train is None and "X_train" in bundle:
                X_train= bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target= bundle["X_target"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target= bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]

    # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames!)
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

    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})
    # get Y_train
    if Y_train is None:
        Y_train = split_windows(Y, n, int(model_params['m']*2+2*fc_horizon*(fc_horizon/model_params['m'])), sep='_feat_')
    if X_train is None or X_raw_train is None or X_reduced_train is None or pca_pipe_train is None:
        from .helpers import prep_X
        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))
        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))
    # clustering
    from tslearn.clustering import TimeSeriesKMeans
    from sklearn.metrics.pairwise import euclidean_distances
    X_nonan = X_train.dropna(axis=1, how='all').dropna(axis=0, how='any').copy() #[y_nonan.columns].copy()
    if df_cluster_train is None:
        # range of clusters to test for elbow method
        if len(X_train.index) < 30:
            range_cluster = np.arange(2, len(X_train.index)-1)
        else:
            range_cluster = np.arange(max(2, int(np.ceil(len(X_train.index)/100))), int(np.ceil(len(X_train.index)/10)))
        # store results of df_cluster_train in list
        list_res = []
        for n_clusters in range_cluster:
            # # n_cluster_centers
            # n_clusters = min(int(len(X_train.index)/3), 15)
            # maximum number of predicted values
            k = int(np.ceil(len(Y_train.columns)*0.25))
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=UserWarning,
                    module=r"^tslearn(\.|$)" 
                )
                # build the research using parameters
                model = TimeSeriesKMeans(n_clusters=n_clusters, metric='euclidean', random_state=42)
                # fit research with the train data
                model.fit(X_nonan)
                # predict labels of new input time series data
                labels_train = model.predict(X_nonan)
                # put into df
                df_cluster_train = pd.DataFrame(index=X_nonan.index, data=labels_train, columns=["label"])
                list_res.append(df_cluster_train)
        k, df_cluster_train = select_best_k(X_train, list_res)
    if X_target is None:
        from .helpers import prep_x
        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)
    dict_info = {'X_train': X_train,
                 'X_target': X_target,
                 'df_cluster_train': df_cluster_train
                 }
    if fc_train is None:
        # fc for each window
        dict_df_fc = {}
        for window in range(n):
            dict_df_fc.update(get_fc_results(Y=cut_last_non_na(Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")], fc_horizon), name=model_name, steps=int(fc_horizon), **model_params))
    else:
        dict_df_fc = get_fc_results(name=model_name, Y=cut_last_non_na(Y_train, fc_horizon), steps=fc_horizon, **model_params, pretrained=fc_train[list(fc_train.keys())[0]]['model'])
    def get_pred_y(y):
        # dict_res = {}
        # # transform to dict
        # dict_features_y = {feature: X_target.loc[y.name][feature].squeeze() for feature in X_target.columns}
        # # predict val labels
        # labels_val = model.predict(pd.Series(dict_features_y, name="y").to_frame().T)
        # # get train series of that cluster
        # list_cluster_ts = df_cluster_train.index[df_cluster_train.iloc[:, 0].eq(int(np.asarray(labels_val).squeeze()))].tolist()
        dict_res = {}
        # transform to dict
        dict_features_y = {feature: X_target.loc[y.name][feature].squeeze() for feature in X_target.columns}
        y_nonan = pd.Series(dict_features_y, name="y").to_frame().T.dropna(axis=1, how='all').copy()
        # assign y to the cluster of its nearest training series (same feature space)
        distances = euclidean_distances(
            X_nonan.to_numpy(dtype=float),
            y_nonan.reindex(columns=X_nonan.columns).to_numpy(dtype=float)
        )  # shape (n_train, 1)
        idx_closest = int(np.argmin(distances[:, 0]))
        labels_val = int(df_cluster_train.iloc[idx_closest, 0])
        # members of that cluster
        list_cluster_ts = df_cluster_train.index[df_cluster_train["label"].eq(labels_val)].tolist()
        if False: #len(list_cluster_ts) < 2:
            nearest_ts = find_nearest_series_euclidean(X_train, dict_features_y, k=k)
            nearest_ts.name = y.name
            if list_cluster_ts[0] not in nearest_ts:
                nearest_ts.loc[list_cluster_ts[0]] = 0
        else:
            nearest_ts = pd.Series(index=list_cluster_ts, data=np.zeros(len(list_cluster_ts)), name=y.name)

        # fc results
        y_sets = []
        # if fc_train is None:
        #     dict_df_fc = get_fc_results(Y=Y_train[:-fc_horizon], name=model_name, steps=fc_horizon, **model_params)
        # else:
        #     dict_df_fc = fc_train
        for ts in list(nearest_ts.index):
            s = Y_train[ts].dropna()
            # Train on the window's history and validate on the last H points
            y_train = s.iloc[:-fc_horizon]
            y_true  = s.iloc[-fc_horizon:]
            if len(y_train) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except:
                from .helpers import make_df_fc_meanfill
                df_fc = make_df_fc_meanfill(y_train, fc_horizon)
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_train, y_low, y_high))

        # Evaluate metrics using the cached forecasts
        # names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
        # subnames_fc_metrics = [list(get_metric_value(name=name, y_true=y_sets[0][0], y_pred=y_sets[0][1], y_past=y_sets[0][2], y_low=y_sets[0][3], y_high=y_sets[0][4]).keys()) for name in names_fc_metric_scores]
        # dict_res = {}
        # for count_name, name in enumerate(names_fc_metric_scores):
        #     df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
        #     for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
        #         dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
        #         for key in dict_val.keys():
        #             df_res.at[count, key] = float(dict_val[key])
        #     for subname in subnames_fc_metrics[count_name]:
        #         df_val = pd.DataFrame([[np.nanmean(df_res[subname]), np.quantile(df_res[subname], 0.025), np.quantile(df_res[subname], 0.975)]], columns=["mean", "lower", "upper"])
        #         dict_res[subname] = np.around(df_val, 4)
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

        if any(d.isna().any().any() for d in dict_res.values()):
            raise Exception('preds are nan ', Y_train, Y_train.sum(), fc_train, y_sets)
        return dict_res, {'nearest_ts': nearest_ts, 'label': labels_val}
    def _safe_call(func, y):
        try:
            a, b = func(y)
            if a is None:# or not isinstance(out, (tuple, list)) or len(out) != 2:
                return {}, {}
            return a, b
        except Exception:
            return {}, {}
    list_results = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_results[count][0] for count, y_name in enumerate(Y_to_pred.columns)}
    dict_info['per_ts'] = {y_name: list_results[count][1] for count, y_name in enumerate(Y_to_pred.columns)}
    # create df_cluster_target
    df_cluster_target = pd.DataFrame(columns=["label"], index=Y_to_pred.columns)
    for (y_name, _), (_, info) in zip(Y_to_pred.items(), list_results):
        if 'label' in info:
            df_cluster_target.at[y_name, "label"] = info['label']
    dict_info["df_cluster_target"] = df_cluster_target

    return out, dict_info
cl_kmeans_cv.name = "KMeans"

@register
def cl_hier_cv(Y: pd.DataFrame, Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, Y_train=None, X_raw_train=None, X_reduced_train=None, pca_pipe_train=None, meta=None, X_train=None, X_target=None, fc_train=None, df_cluster_train=None, **kwargs):
    """ClHierCV."""
    n = 10

    # Split model_params into _mp_meta (payload etc.) and user (real hyperparams)
    # Note: Do NOT overwrite meta parameter here - it may contain feature metadata from caller
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # Load side-channel payload (path is inside _mp_meta)
    import os
    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_train / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if X_train is None and "X_train" in bundle:
                X_train= bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target= bundle["X_target"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target= bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]

    # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames!)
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

    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    if Y_train is None:
        Y_train = split_windows(Y, n, int(model_params['m']*2+2*fc_horizon*(fc_horizon/model_params['m'])), sep='_feat_')
    if X_train is None:
        from .helpers import prep_X
        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))
        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))
    # clustering
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics.pairwise import euclidean_distances
    X_nonan = X_train.dropna(axis=1, how='all').dropna(axis=0, how='any').copy() #[y_nonan.columns].copy()
    if df_cluster_train is None:
        # range of clusters to test for elbow method
        if len(X_train.index) < 30:
            range_cluster = np.arange(2, len(X_train.index)-1)
        else:
            range_cluster = np.arange(max(2, int(np.ceil(len(X_train.index)/100))), int(np.ceil(len(X_train.index)/10)))
        # store results of df_cluster_train in list
        list_res = []
        for n_clusters in range_cluster:
            # number of predicted values
            k = int(np.ceil(len(Y_train.columns)*0.25))
            # initiate research
            model = AgglomerativeClustering(n_clusters=n_clusters)
            # fit on train data
            labels_train = model.fit_predict(X_nonan)
            # store labels with explicit column name
            df_cluster_train = pd.DataFrame({"label": labels_train}, index=X_nonan.index)
            list_res.append(df_cluster_train)
        k, df_cluster_train = select_best_k(X_train, list_res)
    if X_target is None:
        from .helpers import prep_x
        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)
    dict_info = {'X_train': X_train,
                 'X_target': X_target,
                 'df_cluster_train': df_cluster_train
                 }
    if fc_train is None:
        # fc for each window
        dict_df_fc = {}
        for window in range(n):
            dict_df_fc.update(get_fc_results(Y=cut_last_non_na(Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")], fc_horizon), name=model_name, steps=int(fc_horizon), **model_params))
    else:
        dict_df_fc = get_fc_results(name=model_name, Y=cut_last_non_na(Y_train, fc_horizon), steps=fc_horizon, **model_params, pretrained=fc_train[list(fc_train.keys())[0]]['model'])
    def get_pred_y(y):
        dict_res = {}
        # transform to dict
        dict_features_y = {feature: X_target.loc[y.name][feature].squeeze() for feature in X_target.columns}
        y_nonan = pd.Series(dict_features_y, name="y").to_frame().T.dropna(axis=1, how='all').copy()
        # assign y to the cluster of its nearest training series (same feature space)
        distances = euclidean_distances(
            X_nonan.to_numpy(dtype=float),
            y_nonan.reindex(columns=X_nonan.columns).to_numpy(dtype=float)
        )  # shape (n_train, 1)
        idx_closest = int(np.argmin(distances[:, 0]))
        labels_val = int(df_cluster_train.iloc[idx_closest, 0])
        # members of that cluster
        list_cluster_ts = df_cluster_train.index[df_cluster_train["label"].eq(labels_val)].tolist()
        # if too many ts in cluster, size down by simCV approach
        if False:#len(list_cluster_ts) < 2:
            nearest_ts = find_nearest_series_euclidean(X_train, dict_features_y, k=k)
            nearest_ts.name = y.name
            if list_cluster_ts[0] not in nearest_ts:
                nearest_ts.loc[list_cluster_ts[0]] = 0
        else:
            nearest_ts = pd.Series(index=list_cluster_ts, data=np.zeros(len(list_cluster_ts)), name=y.name)

        # fc results
        y_sets = []
        # if fc_train is None:
        #     dict_df_fc = get_fc_results(Y=Y_train, name=model_name, steps=fc_horizon, **model_params)
        # else:
        #     dict_df_fc = fc_train
        for ts in list(nearest_ts.index):
            s = Y_train[ts].dropna()
            # Train on the window's history and validate on the last H points
            y_train = s.iloc[:-fc_horizon]
            y_true  = s.iloc[-fc_horizon:]
            if len(y_train) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except:
                from .helpers import make_df_fc_meanfill
                df_fc = make_df_fc_meanfill(y_train, fc_horizon)
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_train, y_low, y_high))

        # Evaluate metrics using the cached forecasts
        # names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
        # subnames_fc_metrics = [list(get_metric_value(name=name, y_true=y_sets[0][0], y_pred=y_sets[0][1], y_past=y_sets[0][2], y_low=y_sets[0][3], y_high=y_sets[0][4]).keys()) for name in names_fc_metric_scores]
        # dict_res = {}
        # for count_name, name in enumerate(names_fc_metric_scores):
        #     df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
        #     for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
        #         dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
        #         for key in dict_val.keys():
        #             df_res.at[count, key] = float(dict_val[key])
        #     for subname in subnames_fc_metrics[count_name]:
        #         df_val = pd.DataFrame([[np.nanmean(df_res[subname]), np.quantile(df_res[subname], 0.025), np.quantile(df_res[subname], 0.975)]], columns=["mean", "lower", "upper"])
        #         dict_res[subname] = np.around(df_val, 4)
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

        if any(d.isna().any().any() for d in dict_res.values()):
            print('ZZZ preds are nan ', Y_train, Y_train.sum(), fc_train, y_sets)
            raise Exception('preds are nan ', Y_train, Y_train.sum(), fc_train, y_sets)
        
        return dict_res, {'nearest_ts': nearest_ts, 'label': labels_val}
    def _safe_call(func, y):
        try:
            a, b = func(y)
            if a is None:# or not isinstance(out, (tuple, list)) or len(out) != 2:
                return {}, {}
            return a, b
        except Exception:
            return {}, {}
    list_results = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_results[count][0] for count, y_name in enumerate(Y_to_pred.columns)}
    dict_info['per_ts'] = {y_name: list_results[count][1] for count, y_name in enumerate(Y_to_pred.columns)}
        # create df_cluster_target
    df_cluster_target = pd.DataFrame(columns=["label"], index=Y_to_pred.columns)
    for (y_name, _), (_, info) in zip(Y_to_pred.items(), list_results):
        if 'label' in info:
            df_cluster_target.at[y_name, "label"] = info['label']
    dict_info["df_cluster_target"] = df_cluster_target

    return out, dict_info
cl_hier_cv.name = "Agglomerative"

@register
def cl_density_cv(Y: pd.DataFrame, Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, *, Y_train=None, X_raw_train=None, X_reduced_train=None, pca_pipe_train=None, meta=None, X_train=None, X_target=None, fc_train=None, df_cluster_train=None, **kwargs):
    """ClDensityCV."""
    n = 10

    # Split model_params into _mp_meta (payload etc.) and user (real hyperparams)
    # Note: Do NOT overwrite meta parameter here - it may contain feature metadata from caller
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})
    # Load side-channel payload (path is inside _mp_meta)
    import os
    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")
    # Fill only if still None; support both keys fc_train / list_fc
    if payload_path and os.path.exists(payload_path):
        import pickle
        with open(payload_path, "rb") as f:
            bundle = pickle.load(f)

        if isinstance(bundle, dict):
            if X_train is None and "X_train" in bundle:
                X_train= bundle["X_train"]
            if X_raw_train is None and "X_raw_train" in bundle:
                X_raw_train = bundle["X_raw_train"]
            if X_reduced_train is None and "X_reduced_train" in bundle:
                X_reduced_train = bundle["X_reduced_train"]
            if pca_pipe_train is None and "pca_pipe_train" in bundle:
                pca_pipe_train = bundle["pca_pipe_train"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target= bundle["X_target"]
            if meta is None and "meta" in bundle:
                meta = bundle["meta"]
            if X_target is None and "X_target" in bundle:
                X_target= bundle["X_target"]
            if fc_train is None:
                if "fc_train" in bundle:
                    fc_train = bundle["fc_train"]
                elif "list_fc" in bundle:
                    fc_train = bundle["list_fc"]

    # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames!)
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

    if '__user__' in model_params:
        model_params = (model_params or {}).get("__user__", model_params or {})

    if Y_train is None:
        Y_train = split_windows(Y, n, int(model_params['m']*2+2*fc_horizon*(fc_horizon/model_params['m'])), sep='_feat_')
    if X_train is None:
        from .helpers import prep_X
        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))
        X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))
    from sklearn.metrics.pairwise import euclidean_distances
    X_nonan = X_train.dropna(axis=1, how="all").dropna(axis=0, how="any").copy()#[y_nonan.columns].copy()
    # DBSCAN on X only (X_nonan is already in [0,1])
    X_arr = X_nonan.to_numpy(dtype=float)
    if df_cluster_train is None:
        from sklearn.cluster import DBSCAN
        # range of clusters to test for elbow method
        if len(X_train.index) < 30:
            range_cluster = np.arange(2, len(X_train.index)-1)
        else:
            range_cluster = np.arange(max(2, int(np.ceil(len(X_train.index)/100))), int(np.ceil(len(X_train.index)/10)), 2)
        # store results of df_cluster_train in list
        list_res = []
        for n_clusters in range_cluster:
            # n_cluster_centers
            #n_clusters = min(int(len(X_train.index)/3), 15) # max(min(int(np.ceil(len(X_train.index)/3)), 10), 2)
            # number of predicted values
            k = int(np.ceil(len(Y_train.columns)*0.25))
    X_nonan = X_train.dropna(axis=1, how="all").dropna(axis=0, how="any").copy()#[y_nonan.columns].copy()
    # DBSCAN on X only (X_nonan is already in [0,1])
    X_arr = X_nonan.to_numpy(dtype=float)
    if df_cluster_train is None:
        from sklearn.cluster import DBSCAN
        # range of clusters to test for elbow method
        if len(X_train.index) < 30:
            range_cluster = np.arange(2, len(X_train.index)-1)
        else:
            range_cluster = np.arange(max(2, int(np.ceil(len(X_train.index)/100))), int(np.ceil(len(X_train.index)/10)), 2)
        # store results of df_cluster_train in list
        list_res = []
        for n_clusters in range_cluster:
            # n_cluster_centers
            #n_clusters = min(int(len(X_train.index)/3), 15) # max(min(int(np.ceil(len(X_train.index)/3)), 10), 2)
            # number of predicted values
            k = int(np.ceil(len(Y_train.columns)*0.25))

            # X_arr: your (n_samples, n_features) array in the same space used for clustering
            n = X_arr.shape[0]
            ms = max(2, min(5, n))  # safe min_samples for small n
            # X_arr: your (n_samples, n_features) array in the same space used for clustering
            n = X_arr.shape[0]
            ms = max(2, min(5, n))  # safe min_samples for small n

            from sklearn.neighbors import NearestNeighbors
            # k-NN distances to pick a good starting eps
            nbrs = NearestNeighbors(n_neighbors=ms, metric="euclidean").fit(X_arr)
            dists, _ = nbrs.kneighbors(X_arr)
            kdist = np.sort(dists[:, -1])
            eps = float(np.quantile(kdist, 0.90))         # start near the knee
            #eps_lo = float(np.quantile(kdist, 0.50))      # lower bound for search
            #eps_hi = float(np.quantile(kdist, 0.99))      # upper bound for search
            from sklearn.neighbors import NearestNeighbors
            # k-NN distances to pick a good starting eps
            nbrs = NearestNeighbors(n_neighbors=ms, metric="euclidean").fit(X_arr)
            dists, _ = nbrs.kneighbors(X_arr)
            kdist = np.sort(dists[:, -1])
            eps = float(np.quantile(kdist, 0.90))         # start near the knee
            #eps_lo = float(np.quantile(kdist, 0.50))      # lower bound for search
            #eps_hi = float(np.quantile(kdist, 0.99))      # upper bound for search

            min_samples = ms
            target = int(n_clusters)
            tolerance_max = int(np.ceil(target * 0.3))

            best_pos = {
                "diff": float("inf"),
                "eps": None,
                "min_samples": None,
                "labels": None,
            }

            best_neg = {
                "diff": float("inf"),
                "eps": None,
                "min_samples": None,
                "labels": None,
            }
            min_samples = ms
            target = int(n_clusters)
            tolerance_max = int(np.ceil(target * 0.3))

            best_pos = {
                "diff": float("inf"),
                "eps": None,
                "min_samples": None,
                "labels": None,
            }

            best_neg = {
                "diff": float("inf"),
                "eps": None,
                "min_samples": None,
                "labels": None,
            }

            for i in range(120):
                clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit(X_arr)
                labels = clustering.labels_

                unique = np.unique(labels)
                num_clusters = int(np.sum(unique != -1))
            for i in range(120):
                clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit(X_arr)
                labels = clustering.labels_

                unique = np.unique(labels)
                num_clusters = int(np.sum(unique != -1))

                diff = num_clusters - target
                absdiff = abs(diff)

                if diff >= 0:
                    if diff < best_pos["diff"]:
                        best_pos = {
                            "diff": diff,
                            "eps": eps,
                            "min_samples": min_samples,
                            "labels": labels,
                        }
                else:
                    if absdiff < best_neg["diff"]:
                        best_neg = {
                            "diff": absdiff,
                            "eps": eps,
                            "min_samples": min_samples,
                            "labels": labels,
                        }

                if diff >= 0 and diff < tolerance_max and num_clusters > 1:
                    break
                diff = num_clusters - target
                absdiff = abs(diff)

                if diff >= 0:
                    if diff < best_pos["diff"]:
                        best_pos = {
                            "diff": diff,
                            "eps": eps,
                            "min_samples": min_samples,
                            "labels": labels,
                        }
                else:
                    if absdiff < best_neg["diff"]:
                        best_neg = {
                            "diff": absdiff,
                            "eps": eps,
                            "min_samples": min_samples,
                            "labels": labels,
                        }

                if diff >= 0 and diff < tolerance_max and num_clusters > 1:
                    break

                if num_clusters < 1:
                    eps = eps * 0.7
                    if i > 30 and min_samples > 2:
                        min_samples -= 1
                elif num_clusters < target:
                    eps = eps * 0.81
                    if i > 60 and min_samples > 2:
                        min_samples -= 1
                else:
                    eps = eps * 1.2
                    if i > 60:
                        min_samples += 1
                if num_clusters < 1:
                    eps = eps * 0.7
                    if i > 30 and min_samples > 2:
                        min_samples -= 1
                elif num_clusters < target:
                    eps = eps * 0.81
                    if i > 60 and min_samples > 2:
                        min_samples -= 1
                else:
                    eps = eps * 1.2
                    if i > 60:
                        min_samples += 1

            if best_pos["labels"] is not None:
                labels_train = best_pos["labels"]
            else:
                labels_train = best_neg["labels"]

            df_result = pd.DataFrame(index=X_nonan.index, data=labels_train, columns=["label"])
            list_res.append(df_result)
        list_res = [df for df in list_res if df["label"].nunique() >= range_cluster[0]]
        if not list_res:
            k = 1
            df_cluster_train = df_result
        else:
            k, df_cluster_train = select_best_k(X_train, list_res)
    if X_target is None:
        from .helpers import prep_x
        X_target = prep_x(Y_to_pred, pca_pipe_train, meta)
    dict_info = {'X_train': X_train,
                 'X_target': X_target,
                 'df_cluster_train': df_cluster_train
                 }
    if fc_train is None:
        # fc for each window
        dict_df_fc = {}
        for window in range(n):
            dict_df_fc.update(get_fc_results(Y=cut_last_non_na(Y_train.loc[:, Y_train.columns.str.contains(f"_feat_{window}")], fc_horizon), name=model_name, steps=int(fc_horizon), **model_params))
    else:
        dict_df_fc = get_fc_results(name=model_name, Y=cut_last_non_na(Y_train, fc_horizon), steps=fc_horizon, **model_params, pretrained=fc_train[list(fc_train.keys())[0]]['model'])
    def get_pred_y(y):
        dict_res = {}
        # transform to dict
        dict_features_y = {feature: X_target.loc[y.name][feature].squeeze() for feature in X_target.columns}

        # feature matrices without nans
        y_nonan = pd.Series(dict_features_y, name="y").to_frame().T.dropna(axis=1, how="all").copy()

        # Assign y to the best matching cluster via nearest neighbor in X space
        y_vec = y_nonan.reindex(columns=X_nonan.columns).to_numpy(dtype=float)   # shape (1, d)
        dist = euclidean_distances(X_arr, y_vec)                                  # shape (n, 1)
        idx_closest = int(np.argmin(dist[:, 0]))
        labels_val = int(df_cluster_train.iloc[idx_closest, 0])
        # Assign y to the best matching cluster via nearest neighbor in X space
        y_vec = y_nonan.reindex(columns=X_nonan.columns).to_numpy(dtype=float)   # shape (1, d)
        dist = euclidean_distances(X_arr, y_vec)                                  # shape (n, 1)
        idx_closest = int(np.argmin(dist[:, 0]))
        labels_val = int(df_cluster_train.iloc[idx_closest, 0])

        # Take all X_train series in that cluster as nearest_ts
        list_cluster_ts = df_cluster_train.index[df_cluster_train["label"].eq(labels_val)].tolist()
        nearest_ts = pd.Series(0.0, index=list_cluster_ts, name=y.name)
        nearest_ts = nearest_ts.drop(y.name, errors="ignore")
        # Take all X_train series in that cluster as nearest_ts
        list_cluster_ts = df_cluster_train.index[df_cluster_train["label"].eq(labels_val)].tolist()
        nearest_ts = pd.Series(0.0, index=list_cluster_ts, name=y.name)
        nearest_ts = nearest_ts.drop(y.name, errors="ignore")
        nearest_ts = pd.Series(index=list_cluster_ts, data=np.zeros(len(list_cluster_ts)), name=y.name)

        # fc results
        y_sets = []
        # if fc_train is None:
        #     dict_df_fc = get_fc_results(Y=Y_train, name=model_name, steps=fc_horizon, **model_params)
        # else:
        #     dict_df_fc = fc_train
        for ts in list(nearest_ts.index):
            s = Y_train[ts].dropna()
            # Train on the window's history and validate on the last H points
            y_train = s.iloc[:-fc_horizon]
            y_true  = s.iloc[-fc_horizon:]
            if len(y_train) == 0 or len(y_true) != fc_horizon:
                continue
            try:
                df_fc = dict_df_fc[ts]["forecast"]
            except:
                from .helpers import make_df_fc_meanfill
                df_fc = make_df_fc_meanfill(y_train, fc_horizon)
            y_pred = df_fc["mean"].dropna()
            y_low = df_fc["lower"].dropna()
            y_high = df_fc["upper"].dropna()
            if len(y_pred) == fc_horizon:
                y_sets.append((y_true, y_pred, y_train, y_low, y_high))

        # Evaluate metrics using the cached forecasts
        # names_fc_metric_scores = list(FC_METRICS_SCORES.keys())#[getattr(f, "name", k) for k, f in FC_METRICS_SCORES.items()]
        # subnames_fc_metrics = [list(get_metric_value(name=name, y_true=y_sets[0][0], y_pred=y_sets[0][1], y_past=y_sets[0][2], y_low=y_sets[0][3], y_high=y_sets[0][4]).keys()) for name in names_fc_metric_scores]
        # dict_res = {}
        # for count_name, name in enumerate(names_fc_metric_scores):
        #     df_res = pd.DataFrame(columns=subnames_fc_metrics[count_name], index=range(len(y_sets)))
        #     for count, (y_true, y_pred, y_past, y_low, y_high) in enumerate(y_sets):
        #         dict_val = get_metric_value(name, y_true, y_pred=y_pred, y_past=y_past, y_low=y_low, y_high=y_high)
        #         for key in dict_val.keys():
        #             df_res.at[count, key] = float(dict_val[key])
        #     for subname in subnames_fc_metrics[count_name]:
        #         df_val = pd.DataFrame([[np.nanmean(df_res[subname]), np.quantile(df_res[subname], 0.025), np.quantile(df_res[subname], 0.975)]], columns=["mean", "lower", "upper"])
        #         dict_res[subname] = np.around(df_val, 4)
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

        if any(d.isna().any().any() for d in dict_res.values()):
            print('ZZZ preds are nan ', Y_train, Y_train.sum(), fc_train, y_sets)
            raise Exception('preds are nan ', Y_train, Y_train.sum(), fc_train, y_sets)
        
        return dict_res, {'nearest_ts': nearest_ts, 'label': labels_val}
    
    def _safe_call(func, y):
        try:
            a, b = func(y)
            if a is None:# or not isinstance(out, (tuple, list)) or len(out) != 2:
                return {}, {}
            return a, b
        except Exception:
            return {}, {}
    list_results = Parallel(n_jobs=-1)(delayed(_safe_call)(get_pred_y, y.dropna()) for y_name, y in Y_to_pred.items())
    out = {y_name: list_results[count][0] for count, y_name in enumerate(Y_to_pred.columns)}
    dict_info['per_ts'] = {y_name: list_results[count][1] for count, y_name in enumerate(Y_to_pred.columns)}
        # create df_cluster_target
    df_cluster_target = pd.DataFrame(columns=["label"], index=Y_to_pred.columns)
    for (y_name, _), (_, info) in zip(Y_to_pred.items(), list_results):
        if 'label' in info:
            df_cluster_target.at[y_name, "label"] = info['label']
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
    **kwargs,
):
    """LightGBM meta predictor with split-aware rank-based hyperparameter tuning."""
    try:
        import lightgbm as lgb
    except Exception as e:
        raise ImportError("lightgbm is required for meta_lightgbm. Install via `pip install lightgbm`.") from e

    n = 10

    user, _mp_meta, Y_train, X_raw_train, X_reduced_train, pca_pipe_train, meta, X_train, X_target, fc_train = _resolve_payload_inputs(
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

    cache_key = _cache_key("meta_lightgbm", Y_train, fc_horizon, model_name, fc_params)
    state = _TUNED_PREDICTOR_CACHE["meta_lightgbm"].get(cache_key)

    X_train_s = _sanitize_feature_df(X_train.copy())
    X_train_s.index = X_train_s.index.map(str)
    X_target_s = _sanitize_feature_df(X_target.copy())
    X_target_s.index = X_target_s.index.map(str)

    if state is None:
        profiles = _build_profiles(Y_train, dict_df_fc, fc_horizon)
        all_keys = [str(c) for c in Y_train.columns]
        train_keys, opt_keys = _split_train_opt_keys(all_keys, train_frac=2.0 / 3.0)

        fit_keys = [k for k in train_keys if k in set(X_train_s.index) and k in profiles]
        opt_eval_keys = [k for k in opt_keys if k in set(X_train_s.index) and k in profiles]

        if not fit_keys:
            fit_keys = [k for k in all_keys if k in set(X_train_s.index) and k in profiles]
        if not opt_eval_keys:
            opt_eval_keys = [k for k in fit_keys if k in profiles]

        X_fit = X_train_s.loc[fit_keys].copy()
        col_means = X_fit.mean(axis=0, numeric_only=True).fillna(0.0)
        X_fit = X_fit.fillna(col_means)

        true_opt_profiles = {k: profiles[k] for k in opt_eval_keys if k in profiles}
        scale_map = _metric_scale_map(true_opt_profiles)

        y_fit_df = pd.DataFrame([profiles[k] for k in fit_keys if k in profiles], index=[k for k in fit_keys if k in profiles])
        y_fit_df = y_fit_df.dropna(axis=1, how="all")

        if y_fit_df.empty or len(X_fit.index) < 2:
            state = {
                "meta_model": {"models": {}, "feature_columns": list(X_fit.columns), "col_means": col_means.to_dict(), "settings": {"q_low": q_low, "q_high": q_high}},
                "train_keys": fit_keys,
                "opt_keys": opt_eval_keys,
                "best_params": {},
                "candidate_scores": {},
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
                            models[target_col] = {
                                "kind": "const",
                                "mean": m_const,
                                "low": l_const,
                                "high": u_const,
                                "n_train": n_obs,
                            }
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

                        models[target_col] = {
                            "kind": "lgb",
                            "lgb_mean": m_mean,
                            "lgb_low": m_low,
                            "lgb_high": m_high,
                            "n_train": n_obs,
                        }
                    except Exception:
                        ys = y_sub
                        if ys.size >= 1:
                            m_const = float(np.nanmean(ys))
                            l_const = float(np.nanquantile(ys, q_low))
                            u_const = float(np.nanquantile(ys, q_high))
                            if l_const > u_const:
                                l_const, u_const = u_const, l_const
                            models[target_col] = {
                                "kind": "const",
                                "mean": m_const,
                                "low": l_const,
                                "high": u_const,
                                "n_train": n_obs,
                            }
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
                    models = _fit_models_for_params(params)
                except Exception:
                    continue

                pred_opt = _predict_profiles(models, X_opt)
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

            meta_model = {
                "models": best_models,
                "feature_columns": list(X_fit.columns),
                "col_means": col_means.to_dict(),
                "settings": {
                    "q_low": q_low,
                    "q_high": q_high,
                    "random_state": random_state,
                    "best_params": best_params,
                },
            }

            state = {
                "meta_model": meta_model,
                "train_keys": fit_keys,
                "opt_keys": opt_eval_keys,
                "best_params": best_params,
                "candidate_scores": candidate_scores,
            }
            _TUNED_PREDICTOR_CACHE["meta_lightgbm"][cache_key] = state

    meta_model = state.get("meta_model", {})
    models = meta_model.get("models", {}) if isinstance(meta_model, dict) else {}
    feature_columns = list(meta_model.get("feature_columns", list(X_target_s.columns))) if isinstance(meta_model, dict) else list(X_target_s.columns)
    col_means = pd.Series(meta_model.get("col_means", {})) if isinstance(meta_model, dict) else pd.Series(dtype=float)

    X_target_aligned = X_target_s.copy()
    for c in feature_columns:
        if c not in X_target_aligned.columns:
            X_target_aligned[c] = np.nan
    X_target_aligned = X_target_aligned[feature_columns]
    if not col_means.empty:
        X_target_aligned = X_target_aligned.fillna(col_means)
    else:
        X_target_aligned = X_target_aligned.fillna(X_target_aligned.median(axis=0, numeric_only=True).fillna(0.0))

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
                    m = float(mm["lgb_mean"].predict(Xp)[0])
                    l = float(mm["lgb_low"].predict(Xp)[0])
                    u = float(mm["lgb_high"].predict(Xp)[0])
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
            "best_params": state.get("best_params", {}),
            "candidate_scores": state.get("candidate_scores", {}),
        },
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

    # ----------------------------
    # Parse params and side-channel
    # ----------------------------
    _mp_meta = (model_params or {}).get("__meta__", {})
    user = (model_params or {}).get("__user__", model_params or {})

    import os
    payload_path = _mp_meta.get("_simcv_payload_path") or kwargs.get("_simcv_payload_path")

    # Optional: accept pretrained meta-model from various places
    pretrained_meta_model = (
        kwargs.get("meta_model")
        or kwargs.get("pretrained_meta_model")
        or _mp_meta.get("meta_model")
        or _mp_meta.get("pretrained_meta_model")
    )

    if payload_path and os.path.exists(payload_path):
        import pickle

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

    # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames!)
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

    # ----------------------------
    # Build/prepare training data
    # ----------------------------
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

    # ----------------------------
    # Forecast cache (same pattern as sim_cv)
    # ----------------------------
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

    # ----------------------------
    # Meta-model configuration
    # ----------------------------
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

    # ----------------------------
    # Feature preparation (numeric + mean imputation)
    # ----------------------------
    X_train_ml = X_train.copy().apply(pd.to_numeric, errors="coerce")
    X_target_ml = X_target.copy().apply(pd.to_numeric, errors="coerce")

    # ----------------------------
    # Train or reuse meta-model
    # ----------------------------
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

    # ----------------------------
    # Prediction using meta-model
    # ----------------------------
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

    # ----------------------------
    # Optionally store trained model for reuse
    # ----------------------------
    if store_meta_model:
        dict_info["meta_model"] = meta_model

    return out, dict_info
meta_random_forest.name = "Meta Random Forest"


@register
def best_method(Y_to_pred: pd.DataFrame, model_name: str, model_params: dict, fc_horizon: int, n=5, *, Y: Optional[pd.DataFrame] = None, **kwargs):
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
    X_raw_train, X_reduced_train, pca_pipe_train, X_train, meta = prep_X(cut_last_non_na(Y_train, fc_horizon))
    #dict_features_y = get_feature_values(y)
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
            # df_fc = get_fc_result(
            #     name=model_name, y=y_train, steps=fc_horizon, **model_params
            # )["forecast"]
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
    
    Parameters match other predictors: (Y_to_pred, model_name, model_params, fc_horizon, ...)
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
            # Adjust n_windows based on data size to ensure we have enough training samples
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
    
    # ---------------------------------------------------------------
    # Batch feature computation: compute all features for all series
    # ---------------------------------------------------------------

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
    
    # ---------------------------------------------------------------
    # Out-of-distribution (OOD) detection
    # ---------------------------------------------------------------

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
    
    # ---------------------------------------------------------------
    # Batch predictions: predict all series at once for each metric
    # ---------------------------------------------------------------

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
    
    # ---------------------------------------------------------------
    # Build results per series
    # ---------------------------------------------------------------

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
