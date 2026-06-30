from typing import Any, Dict, Set, Optional, Iterable, Tuple
import warnings

warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=RuntimeWarning)

# warnings.filterwarnings(
#     "ignore",
#     message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
#     category=UserWarning,
#     module="sklearn.utils.validation",
# )

import numpy as np
import pandas as pd
import tempfile
import pickle
from uuid import uuid4
import math
import re
import itertools
import time
from contextlib import contextmanager
import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"

from afmo.split import split_df_train_val_test, cut_last_non_na
from afmo.core.registry import FEATURES, FC_MODELS, PREDICTORS, FC_METRICS_SCORES, FC_METRICS_PREDICTABILITY, FC_METRICS_EFFECTIVENESS, PREDICTOR_METRICS
from afmo.core.registry import (
    FEATURES as REG_FEATURES,
    FC_MODELS as REG_FCMODELS,
    PREDICTORS as REG_PREDICTORS,
    FC_METRICS_PREDICTABILITY as REG_METRICS,
    PREDICTOR_METRICS as REG_PREDICTOR_METRICS,
)
from afmo.features import get_feature_values
from afmo.fc_models import get_fc_result, get_fc_results
from afmo.predictors import get_pred_value, get_pred_values
from afmo.fc_metrics_scores import get_metric_value
from afmo.predictor_metrics import get_pred_metric_value

@contextmanager
def timed(label: str):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    print(f"[timing] {label}: {dt:.3f}s")

def _log_progress(phase: str, current: int, total: int, extra: str = ""):
    """Print a progress line for long-running operations."""
    pct = int(100 * current / total) if total > 0 else 0
    bar_len = 20
    filled = int(bar_len * current / total) if total > 0 else 0
    bar = "█" * filled + "░" * (bar_len - filled)
    suffix = f" | {extra}" if extra else ""
    print(f"\r[{phase}] {bar} {current}/{total} ({pct}%){suffix}", end="", flush=True)
    if current >= total:
        print()

def stash_simcv_payload(*, Y_train=None, X_raw_train=None, X_reduced_train=None, pca_pipe_train=None, meta=None, X_train=None, X_target=None, fc_train=None, fc_eval=None, df_cluster_train=None) -> str:
    """Serialize payload to a temp file and return its absolute path."""
    path = os.path.join(tempfile.gettempdir(), f"simcv_{uuid4().hex}.pkl")
    with open(path, "wb") as f:
        pickle.dump({"Y_train": Y_train, "X_train": X_train, "X_raw_train": X_raw_train, "X_reduced_train": X_reduced_train, "pca_pipe_train": pca_pipe_train, "meta": meta, "X_target": X_target, "fc_train": fc_train, "fc_eval": fc_eval, "df_cluster_train": df_cluster_train}, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path

def _resolve_registry(param_value, fallback_registry, display_name: str):
    """Return the registry passed by the caller or fall back to the imported one."""
    if param_value is not None:
        return param_value
    if fallback_registry is None:
        raise ValueError(f"Registry '{display_name}' is not available.")
    return fallback_registry

def make_splits(df: pd.DataFrame, n: int, fc_horizon: int, freq: int) -> Dict[str, pd.DataFrame]:
    """Return the three splits as a dict keyed by split name."""
    df_train, df_val, df_test = split_df_train_val_test(df, n, fc_horizon, freq)
    return {"train": df_train, "val": df_val, "test": df_test}

def compute_fc_for_split(df_split: pd.DataFrame,
                         model_name: str,
                         model_params: dict,
                         fc_horizon: int,
                         df_train):
    """
    Compute forecasts per series and return a dict keyed by series name (stringified).
    Uses registry implementation when available, else falls back to get_fc_result.
    """
    dict_fc_results = get_fc_results(Y=cut_last_non_na(df_split, fc_horizon), name=model_name, steps=fc_horizon, **model_params)
    return dict_fc_results

def _to_1d_finite_float_array(x: Any) -> np.ndarray:
    """Convert input to a 1D float array with finite values only."""
    arr = np.asarray(x, dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]

def _mase(y_true: Any, y_pred: Any, y_past: Any, eps: float = 1e-12) -> float:
    """Compute MASE with lag-1 scaling from in-sample history."""
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")

    mae = float(np.mean(np.abs(yt[mask] - yp[mask])))

    yhist = _to_1d_finite_float_array(y_past)
    if yhist.size < 2:
        return float("nan")

    scale = float(np.mean(np.abs(np.diff(yhist))))
    if not np.isfinite(scale) or scale <= eps:
        return float("nan")

    return float(mae / scale)

def _smape_01(y_true: Any, y_pred: Any, eps: float = 1e-12) -> float:
    """Compute sMAPE in the [0, 1] convention."""
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")

    yt = yt[mask]
    yp = yp[mask]
    denom = np.abs(yt) + np.abs(yp)
    frac = np.abs(yt - yp) / np.maximum(denom, eps)
    return float(np.mean(frac))

def _build_unique_text_path(base_dir: str, file_name: str) -> str:
    """Return a non-existing TXT path by appending a timestamp/counter when needed."""
    root, ext = os.path.splitext(file_name)
    ext = ext or ".txt"

    candidate = os.path.abspath(os.path.join(base_dir, f"{root}{ext}"))
    if not os.path.exists(candidate):
        return candidate

    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = os.path.abspath(os.path.join(base_dir, f"{root}_{stamp}{ext}"))
    if not os.path.exists(candidate):
        return candidate

    i = 1
    while True:
        candidate = os.path.abspath(os.path.join(base_dir, f"{root}_{stamp}_{i:03d}{ext}"))
        if not os.path.exists(candidate):
            return candidate
        i += 1

def _write_best_method_issue_summary_txt(
    issues: list[Dict[str, Any]],
    output_dir: Optional[str] = None,
    prefix: str = "best_method_tiebreak_issues",
) -> Optional[str]:
    """
    Write one summary TXT for all unresolved tie-break issues.
    If file exists, create a unique file name instead of overwriting.
    """
    if not issues:
        return None

    base_dir = output_dir or os.path.join(os.getcwd(), "results") # os.getcwd()
    try:
        os.makedirs(base_dir, exist_ok=True)
    except Exception:
        base_dir = tempfile.gettempdir()
        os.makedirs(base_dir, exist_ok=True)

    txt_path = _build_unique_text_path(base_dir, f"{prefix}.txt")

    lines: list[str] = []
    lines.append("Best method tie-break issue summary")
    lines.append(f"Created: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Number of unresolved ties: {len(issues)}")
    lines.append("")

    for i, item in enumerate(issues, start=1):
        lines.append(f"[{i}] ts_key: {item.get('ts_key')}")
        lines.append(f"    tied_predictors: {item.get('tied_predictors')}")
        lines.append(f"    composite_scores_tied: {item.get('composite_scores_tied')}")
        lines.append(f"    mis_diagnostic: {item.get('mis_diagnostic')}")
        lines.append(f"    pred_metric_diagnostics: {item.get('pred_metric_diagnostics')}")
        lines.append(f"    fallback_selected_by_order: {item.get('fallback_selected_by_order')}")
        lines.append("")

    try:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return txt_path
    except Exception:
        fallback_dir = tempfile.gettempdir()
        os.makedirs(fallback_dir, exist_ok=True)
        txt_path = _build_unique_text_path(fallback_dir, f"{prefix}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return txt_path

def _build_unique_csv_path(base_dir: str, file_name: str) -> str:
    """Return a non-existing CSV path by appending a timestamp/counter when needed."""
    root, ext = os.path.splitext(file_name)
    ext = ext or ".csv"

    candidate = os.path.abspath(os.path.join(base_dir, f"{root}{ext}"))
    if not os.path.exists(candidate):
        return candidate

    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = os.path.abspath(os.path.join(base_dir, f"{root}_{stamp}{ext}"))
    if not os.path.exists(candidate):
        return candidate

    i = 1
    while True:
        candidate = os.path.abspath(os.path.join(base_dir, f"{root}_{stamp}_{i:03d}{ext}"))
        if not os.path.exists(candidate):
            return candidate
        i += 1

def _compute_interval_coverage_map(
    df_split: pd.DataFrame,
    fc: Dict[str, Any],
    fc_horizon: int,
) -> Dict[str, float]:
    """
    Compute per-series interval coverage rate over the forecast horizon.

    Coverage rate = share of y_true values inside [lower, upper].
    This is computed only for CSV summary reporting.
    """
    coverage: Dict[str, float] = {}

    for ts in df_split.columns:
        ts_key = str(ts)

        y_true = np.asarray(df_split[ts].iloc[-fc_horizon:], dtype=float).reshape(-1)

        fobj = (fc.get(ts_key) or {}).get("forecast", {})
        y_low = fobj.get("lower", None)
        y_high = fobj.get("upper", None)

        if y_low is None or y_high is None:
            coverage[ts_key] = float("nan")
            continue

        y_low = np.asarray(y_low.iloc[-fc_horizon:], dtype=float).reshape(-1)
        y_high = np.asarray(y_high.iloc[-fc_horizon:], dtype=float).reshape(-1)

        n = min(y_true.size, y_low.size, y_high.size)
        if n == 0:
            coverage[ts_key] = float("nan")
            continue

        y_true = y_true[:n]
        y_low = y_low[:n]
        y_high = y_high[:n]

        # Fix accidentally flipped interval bounds.
        low = np.minimum(y_low, y_high)
        high = np.maximum(y_low, y_high)

        mask = np.isfinite(y_true) & np.isfinite(low) & np.isfinite(high)
        if not np.any(mask):
            coverage[ts_key] = float("nan")
            continue

        inside = (y_true[mask] >= low[mask]) & (y_true[mask] <= high[mask])
        coverage[ts_key] = float(np.mean(inside))

    return coverage

def _save_fc_eval_summary_csv(
    fc_eval: Dict[str, Dict[str, float]],
    split_name: str,
    output_dir: Optional[str] = None,
    prefix: str = "fc_eval_summary",
    model_name: Optional[str] = None,
    coverage_rate_map: Optional[Dict[str, float]] = None,
) -> str:
    """Save per-metric summary statistics for one split to CSV without overwriting existing files."""
    base_dir = output_dir or os.path.join(os.getcwd(), "results") # os.getcwd()
    try:
        os.makedirs(base_dir, exist_ok=True)
    except Exception:
        base_dir = tempfile.gettempdir()
        os.makedirs(base_dir, exist_ok=True)

    def _stats_from_map(ts_map: Optional[Dict[str, float]]) -> Dict[str, float]:
        vals = np.asarray(list((ts_map or {}).values()), dtype=float)
        vals = vals[np.isfinite(vals)]

        if vals.size == 0:
            return {
                "mean": float("nan"),
                "median": float("nan"),
                "std": float("nan"),
                "q05": float("nan"),
                "q95": float("nan"),
            }

        return {
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "std": float(np.std(vals, ddof=0)),
            "q05": float(np.quantile(vals, 0.05)),
            "q95": float(np.quantile(vals, 0.95)),
        }

    # Resolve coverage source
    cov_map = coverage_rate_map
    if cov_map is None:
        for k in ("CoverageRate", "coverage_rate", "coverage", "Coverage", "MIA"):
            if k in (fc_eval or {}):
                cov_map = fc_eval.get(k)
                break

    # Keep fixed metric order so CoverageRate is the 3rd metric in CSV.
    ordered_metrics = [
        ("sMAPE", (fc_eval or {}).get("sMAPE", {})),
        ("MASE", (fc_eval or {}).get("MASE", {})),
        ("CoverageRate", cov_map or {}),
    ]

    rows = []
    for metric_name, ts_map in ordered_metrics:
        st = _stats_from_map(ts_map)
        rows.append(
            {
                "metric": str(metric_name),
                "mean": st["mean"],
                "median": st["median"],
                "std": st["std"],
                "q05": st["q05"],
                "q95": st["q95"],
            }
        )

    # Preserve explicit row order.
    df_stats = pd.DataFrame(rows, columns=["metric", "mean", "median", "std", "q05", "q95"])

    # Prefer the requested directory and generate a fresh file name if one already exists.
    base_file_name = f"{prefix}_{model_name}_{split_name}.csv"
    csv_path = _build_unique_csv_path(base_dir, base_file_name) # + '/fc_model_eval/

    # mode="x" prevents accidental overwrite.
    try:
        df_stats.to_csv(csv_path, index=False, mode="x")
        return csv_path
    except FileExistsError:
        csv_path = _build_unique_csv_path(base_dir, base_file_name)
        df_stats.to_csv(csv_path, index=False, mode="x")
        return csv_path
    except PermissionError:
        # Fallback if the target folder is blocked or not writable.
        fallback_dir = tempfile.gettempdir()
        os.makedirs(fallback_dir, exist_ok=True)
        csv_path = _build_unique_csv_path(fallback_dir, base_file_name)
        df_stats.to_csv(csv_path, index=False, mode="x")
        return csv_path

def evaluate_fc(df_split: pd.DataFrame,
                fc: Dict[str, Any],
                METRICS: Dict[str, Any],
                fc_horizon: int) -> Dict[str, Dict[str, float]]:
    """
    Metric-first evaluation with minimal overhead.
    Returns {submetric_name: {ts_key: value}}.
    """
    result: Dict[str, Dict[str, float]] = {}

    for ts in df_split.columns:
        ts_key = str(ts)
        y_full = df_split[ts]
        y_true_tail = y_full.iloc[-fc_horizon:]
        y_past = y_full.iloc[:-fc_horizon:]

        fobj = fc[ts_key]["forecast"]
        y_pred_tail = fobj["mean"].iloc[-fc_horizon:]
        y_low_tail = fobj.get("lower", None)
        y_high_tail = fobj.get("upper", None)
        if y_low_tail is not None:
            y_low_tail = y_low_tail.iloc[-fc_horizon:]
        if y_high_tail is not None:
            y_high_tail = y_high_tail.iloc[-fc_horizon:]

        for metric_name in list(METRICS.keys()):
            dict_val = get_metric_value(
                metric_name,
                y_true=y_true_tail,
                y_pred=y_pred_tail,
                y_past=y_past,
                y_low=y_low_tail,
                y_high=y_high_tail,
            )
            for subname, val in dict_val.items():
                inner = result.setdefault(str(subname), {})
                inner[ts_key] = val

        result.setdefault("sMAPE", {})[ts_key] = _smape_01(
            y_true=y_true_tail,
            y_pred=y_pred_tail,
        )

        # Additional fc_eval metric
        result.setdefault("MASE", {})[ts_key] = _mase(
            y_true=y_true_tail,
            y_pred=y_pred_tail,
            y_past=y_past,
        )

    return result

def _sanitize_features_df(X: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure numeric dtype, finite values, and per-column median imputation.
    Keeps the original index labels (no stringification).
    """
    X = X.copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    med = X.median(axis=0, numeric_only=True)
    med = med.fillna(0.0)
    X = X.fillna(med)
    return X

def build_features_train(df_split: pd.DataFrame, fc_horizon: int):
    """
    Build feature matrix X using dict assembly to reduce pandas overhead. Keep index labels exactly as df_split.columns (no str()).
    """
    from .helpers import prep_X
    X_raw, X_reduced, pca_pipe, X, meta = prep_X(cut_last_non_na(df_split, fc_horizon))

    return X_raw, X_reduced, pca_pipe, X, meta

def build_features_target(Y_target: pd.DataFrame, X_raw_train: pd.DataFrame, X_reduced_train: pd.DataFrame, pca_pipe_train, meta, fc_horizon: int):
    """
    Build feature matrix X_target using dict assembly to reduce pandas overhead.
    """
    from .helpers import prep_x
    X_target = prep_x(cut_last_non_na(Y_target, fc_horizon), pca_pipe_train, meta)

    return X_target

def get_features_selected(df_split: pd.DataFrame, fc_horizon: int, freq: int):
    """
    Build feature matrix X using dict assembly to reduce pandas overhead.
    Only includes features from the 'study' group for evaluation display. Keep index labels exactly as df_split.columns (no str()).
    """
    df_train_part = cut_last_non_na(df_split, fc_horizon)
    feat_rows = {}
    for ts_name, series in df_train_part.items():
        feat_rows[ts_name] = get_feature_values(series, freq)
    X = pd.DataFrame.from_dict(feat_rows, orient="index")
    X = _sanitize_features_df(X)

    from .features import get_feature_names_by_group
    study_features = get_feature_names_by_group('study')
    if study_features:
        available_study_features = [f for f in study_features if f in X.columns]
        if available_study_features:
            X = X[available_study_features]

    return X

def make_predictions(df_split: pd.DataFrame,
                     X_raw: pd.DataFrame,
                     X_reduced: pd.DataFrame,
                     pca_pipe,
                     meta,
                     df_train: pd.DataFrame,
                     X_train: pd.DataFrame,
                     X_target: pd.DataFrame,
                     fc: Dict[str, Any],
                     fc_eval: Dict[str, Any],
                     model_name: str,
                     model_params: dict,
                     fc_horizon: int,
                     PREDICTORS: Dict[str, Any],
                     dict_df_cluster_train,
                     exclude: Optional[Set[str]] = None,
                     split_name: str = 'undefined',
                     meta_model_path: Optional[str] = None,
                     progress_callback: Optional[callable] = None):
    """
    Produce predictions and return:
      pred = {predictor_name: {ts_key: pred_obj}}
    Also return the payload_path for optional cleanup and an optional dict of nearest_ts per series.

    Parameters
    ----------
    meta_model_path : str, optional
        Path to pre-trained meta-learning model. If provided, meta_learning_regressor
        will use this model for inference instead of auto-training.
    progress_callback : callable, optional
        Function called with (phase, message, progress) for UI updates.
    """
    ex = set(map(str, (exclude or set())))
    ex_lower = {e.lower() for e in ex}
    predictors_to_run = [name for name in PREDICTORS.keys()
                         if name.lower() != "best_method" and name.lower() not in ex_lower]

    n_predictors = len(predictors_to_run)
    n_series = len(df_split.columns)
    print(f"\n[PREDS {split_name}] Running {n_predictors} predictors on {n_series} series...")

    pred: Dict[str, Dict[str, Dict[str, Any]]] = {}
    dict_nearest_ts: Dict[str, Dict] = {}
    dict_info_all: Dict[str, Dict] = {}

    for pred_idx, predictor_name in enumerate(predictors_to_run, 1):
        _log_progress(f"PREDS {split_name}", pred_idx, n_predictors, predictor_name)

        if progress_callback:
            try:
                progress_callback(predictor_name, pred_idx, n_predictors)
            except Exception:
                pass

        with timed(f"{split_name}: {predictor_name}: preds"):
            if split_name == "val" or predictor_name not in dict_df_cluster_train.keys():
                df_cluster_train = None
            else:
                df_cluster_train = dict_df_cluster_train[predictor_name]
            payload_path = stash_simcv_payload(Y_train=df_train, X_raw_train=X_raw, X_reduced_train=X_reduced, pca_pipe_train=pca_pipe, meta=meta, X_train=X_train, X_target=X_target, fc_train=fc, fc_eval=fc_eval, df_cluster_train=df_cluster_train)

            meta_dict = {"_simcv_payload_path": payload_path}
            if meta_model_path:
                meta_dict["meta_model_path"] = meta_model_path

            #print('DEBUG-1 ', df_split[df_split.columns[0]].dropna())

            per_ts, dict_info = get_pred_values(
                        name=predictor_name,
                        Y=df_train,
                        Y_to_pred=cut_last_non_na(df_split, fc_horizon),
                        model_name=model_name,
                        model_params={
                            "__user__": dict(model_params),
                            "__meta__": meta_dict,
                        },
                        fc_horizon=fc_horizon,
                        Y_train=df_train,
                        X_train=X_train,
                        X_raw_train=X_raw,
                        X_reduced_train=X_reduced,
                        pca_pipe_train=pca_pipe,
                        meta=meta,
                        fc_train=fc,
                        fc_eval=fc_eval,
                        df_cluster_train=df_cluster_train
                        )
            if isinstance(dict_info, dict) and predictor_name == "sim_cv":
                for ts_name in df_split.columns:
                    dict_nearest_ts[str(ts_name)] = dict_info['per_ts'][ts_name]['nearest_ts']
            if isinstance(dict_info, dict) and "df_cluster_train" in dict_info:
                dict_info_all[predictor_name] = dict_info
            pred[predictor_name] = per_ts

    return pred, payload_path, dict_nearest_ts, dict_info_all

def evaluate_predictions(fc_eval: Dict[str, Dict[str, float]],
                         pred: Dict[str, Dict[str, Dict[str, Any]]],
                         PREDICTOR_METRICS: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, Dict[str, float]]]]:
    """
    Return pred_eval as:
      {predictor_name: {pred_metric_name: {metric_name: {ts_key: value}}}}
    """
    out: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    fc_metric_names = list(fc_eval.keys())

    for predictor_name, per_ts in pred.items():
        out[predictor_name] = {}
        for pred_metric_name in PREDICTOR_METRICS.keys():
            inner_pred_metric: Dict[str, Dict[str, float]] = {m: {} for m in fc_metric_names}
            for ts_key, pm_map in per_ts.items():
                # Normalize keys to match evaluate_fc() which uses stringified series names.
                ts_key = str(ts_key)
                for metric_name in fc_metric_names:
                    try:
                        pm = pm_map.get(metric_name)
                    except:
                        continue
                    if pm is None:
                        continue
                    x_true = (fc_eval.get(metric_name) or {}).get(ts_key)
                    if x_true is None:
                        continue
                    inner_pred_metric[metric_name][ts_key] = get_pred_metric_value(
                        pred_metric_name,
                        x_true=x_true,
                        x_pred=pm.get("mean"),
                        x_interval=(pm.get("lower"), pm.get("upper")),
                    )
            out[predictor_name][pred_metric_name] = inner_pred_metric
    return out

def _is_greater_better(metric_obj) -> Optional[bool]:
    """Infer whether greater values mean better for a pred metric."""
    for attr in ("greater_is_better", "maximize", "higher_is_better"):
        if hasattr(metric_obj, attr):
            val = getattr(metric_obj, attr)
            if isinstance(val, bool):
                return val
    if hasattr(metric_obj, "direction"):
        val = getattr(metric_obj, "direction")
        if isinstance(val, str):
            l = val.lower()
            if l in ("max", "maximize", "higher", "higher_is_better"):
                return True
            if l in ("min", "minimize", "lower", "lower_is_better"):
                return False
    return None

def _rank_with_ties(values: Dict[str, float], reverse: bool) -> Dict[str, float]:
    """
    Return average ranks (1 = best) with tie handling.
    reverse=True means higher values rank better.
    Tie-breaking between equal values is deterministic by predictor name.
    """
    items = list(values.items())
    if reverse:
        items.sort(key=lambda kv: (-kv[1], kv[0]))
    else:
        items.sort(key=lambda kv: (kv[1], kv[0]))
    ranks: Dict[str, float] = {}
    i = 0
    n = len(items)
    while i < n:
        j = i
        v = items[i][1]
        while j + 1 < n and items[j + 1][1] == v:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[items[k][0]] = avg_rank
        i = j + 1
    return ranks

def _dense_rank_with_ties(values: Dict[str, float], reverse: bool) -> Dict[str, int]:
    """
    Return dense integer ranks (1 = best) with tie handling.
    reverse=True means higher values rank better.
    Tie-breaking between equal values is deterministic by predictor name.
    """
    items = list(values.items())
    if reverse:
        items.sort(key=lambda kv: (-kv[1], kv[0]))
    else:
        items.sort(key=lambda kv: (kv[1], kv[0]))

    ranks: Dict[str, int] = {}
    current_rank = 1
    i = 0
    n = len(items)
    while i < n:
        j = i
        v = items[i][1]
        while j + 1 < n and items[j + 1][1] == v:
            j += 1
        for k in range(i, j + 1):
            ranks[items[k][0]] = int(current_rank)
        current_rank += 1
        i = j + 1
    return ranks

def _utilities_from_ranks(ranks: Dict[str, float]) -> Dict[str, float]:
    """
    Convert ranks to utilities in [0, 1] where 1 = best.
    """
    if not ranks:
        return {}
    P = len(ranks)
    if P <= 1:
        return {k: 1.0 for k in ranks.keys()}
    return {k: 1.0 - (r - 1.0) / (P - 1.0) for k, r in ranks.items()}

def _dcg_at_k(rels: list[float], k: int) -> float:
    """Discounted cumulative gain for the first k items (k >= 1)."""
    if k <= 0:
        return 0.0
    s = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        try:
            r = float(rel)
        except Exception:
            r = 0.0
        if not (np.isfinite(r)):
            r = 0.0
        s += (2.0 ** r - 1.0) / math.log2(i + 1.0)
    return float(s)

def _ndcg_from_order(true_rel: Dict[str, float], order: list[str], k: int) -> float:
    """NDCG@k for a predicted ordering of keys, given true graded relevances."""
    if not true_rel:
        return 0.0
    keys = list(true_rel.keys())
    if not keys:
        return 0.0
    k = int(max(1, min(int(k), len(keys))))
    rels_pred = [float(true_rel.get(m, 0.0)) for m in order[:k]]
    dcg = _dcg_at_k(rels_pred, k)
    ideal = sorted([float(v) for v in true_rel.values()], reverse=True)
    idcg = _dcg_at_k(ideal, k)
    return float(dcg / idcg) if idcg > 0 else 0.0

def _ndcg_from_scores(true_rel: Dict[str, float], pred_scores: Dict[str, float], k: int) -> float:
    """NDCG@k where the model produces a score per key (higher is better)."""
    if not pred_scores:
        return 0.0
    order = [m for m, _ in sorted(pred_scores.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)]
    return _ndcg_from_order(true_rel, order, k)

def _relevance_from_pred_eval(pred_eval_split: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
                              PREDICTOR_METRICS: Dict[str, Any],
                              ts_keys: Optional[Iterable[Any]] = None) -> Tuple[Dict[str, Dict[str, int]], list[str]]:
    """
    Build per-series graded relevance labels from pred_eval using the same composite scoring.
    Relevance is derived from dense ranks: rel = P - dense_rank, so best methods get highest rel.
    Returns (rel_by_ts, predictors_in_order).
    """
    predictors = list(pred_eval_split.keys())
    P = len(predictors)
    if P == 0:
        return {}, []
    keep = {str(k) for k in ts_keys} if ts_keys is not None else None

    comp = _composite_scores_per_ts(pred_eval_split, PREDICTOR_METRICS)
    mis_secondary_by_ts = _build_mis_secondary_by_ts(pred_eval_split)

    rel_by_ts: Dict[str, Dict[str, int]] = {}
    for ts, scores in (comp or {}).items():
        ts = str(ts)
        if keep is not None and ts not in keep:
            continue
        ranks = _strict_ranks_from_scores(
            scores=scores,
            preferred_order=predictors,
            secondary_scores=mis_secondary_by_ts.get(ts, {}),
            lower_secondary_better=True,
        )
        rel_by_ts[ts] = {p: int(max(P - int(ranks.get(p, P)), 0)) for p in predictors}
    return rel_by_ts, predictors

def _is_mis_metric_name(metric_name: Any) -> bool:
    """Heuristic check whether an fc-metric name corresponds to MIS."""
    s = str(metric_name).strip().lower().replace("-", "_").replace(" ", "")
    return (
        s == "mis"
        or s.endswith("_mis")
        or s.startswith("mis_")
        or s == "mean_interval_score"
        or "Mean Interval Score" in s
        or "meanintervalscore" in s
    )

def _build_mis_secondary_by_ts(
    pred_eval_split: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
) -> Dict[str, Dict[str, float]]:
    """
    Build per-series secondary tie-break scores based on MIS values.

    Returns
    -------
    {ts_key: {predictor: mis_value}}

    Lower MIS is better. Values are averaged across all available predictor-metrics
    for fc-metrics identified as MIS.
    """
    collector: Dict[str, Dict[str, list[float]]] = {}

    for predictor, pm_map in (pred_eval_split or {}).items():
        p = str(predictor)
        for _pm_name, fm_map in (pm_map or {}).items():
            for fc_metric, ts_map in (fm_map or {}).items():
                if not _is_mis_metric_name(fc_metric):
                    continue
                for ts_key, val in (ts_map or {}).items():
                    try:
                        vv = float(val)
                    except Exception:
                        continue
                    if not np.isfinite(vv):
                        continue
                    ts = str(ts_key)
                    collector.setdefault(ts, {}).setdefault(p, []).append(vv)

    out: Dict[str, Dict[str, float]] = {}
    for ts, p_map in collector.items():
        out[ts] = {}
        for p, vals in p_map.items():
            if vals:
                out[ts][p] = float(np.mean(vals))
    return out

def _select_best_key_with_ties(
    scores: Dict[str, float],
    preferred_order: Iterable[str],
    secondary_scores: Optional[Dict[str, float]] = None,
    secondary_lower_better: bool = True,
) -> Optional[str]:
    """
    Select a best key from scores (higher primary is better).

    Tie-breaking order:
      1) secondary score (if provided)
      2) preferred_order
      3) deterministic key sort

    For MIS tie-breaks use secondary_lower_better=True.
    """
    if not scores:
        return None

    try:
        best_val = max(float(v) for v in scores.values())
    except Exception:
        return None

    tied = {str(k) for k, v in scores.items() if float(v) == best_val}
    if len(tied) == 1:
        return next(iter(tied))

    tied_scores = {k: float(scores[k]) for k in tied if k in scores}
    sec = None
    if secondary_scores is not None:
        sec = {k: secondary_scores.get(k) for k in tied}

    ranked = _sort_scores_by_preferred_order(
        tied_scores,
        preferred_order=preferred_order,
        secondary_scores=sec,
        secondary_lower_better=secondary_lower_better,
    )
    if ranked:
        return ranked[0][0]

    for k in preferred_order:
        if str(k) in tied:
            return str(k)
    return sorted(tied)[0] if tied else None

def _sort_scores_by_preferred_order(
    scores: Dict[str, float],
    preferred_order: Optional[Iterable[str]] = None,
    secondary_scores: Optional[Dict[str, float]] = None,
    secondary_lower_better: bool = True,
) -> list[tuple[str, float]]:
    """
    Sort descending by primary score.
    For exact ties, sort by secondary score (if provided), then preferred order, then key.

    secondary_lower_better=True means smaller secondary value is better (used for MIS).
    """
    if not scores:
        return []

    if preferred_order is None:
        preferred_order = list(scores.keys())

    order_idx = {str(k): i for i, k in enumerate(preferred_order)}
    missing = len(order_idx) + 1

    buckets: Dict[float, list[str]] = {}
    for k, v in scores.items():
        try:
            vv = float(v)
        except Exception:
            continue
        if not np.isfinite(vv):
            continue
        buckets.setdefault(vv, []).append(str(k))

    if not buckets:
        return []

    out_keys: list[str] = []
    for primary in sorted(buckets.keys(), reverse=True):
        tied = buckets[primary]

        has_secondary = False
        if secondary_scores:
            for k in tied:
                sv = secondary_scores.get(k)
                if sv is not None:
                    try:
                        if np.isfinite(float(sv)):
                            has_secondary = True
                            break
                    except Exception:
                        pass

        if has_secondary:
            def _sec_key(k: str):
                sv = secondary_scores.get(k) if secondary_scores is not None else None
                if sv is None:
                    return float("inf")
                try:
                    f = float(sv)
                except Exception:
                    return float("inf")
                return f if np.isfinite(f) else float("inf")

            if secondary_lower_better:
                tied.sort(key=lambda k: (_sec_key(k), order_idx.get(str(k), missing), str(k)))
            else:
                tied.sort(key=lambda k: (-_sec_key(k), order_idx.get(str(k), missing), str(k)))
        else:
            tied.sort(key=lambda k: (order_idx.get(str(k), missing), str(k)))

        out_keys.extend(tied)

    return [(k, float(scores[k])) for k in out_keys]

def _strict_ranks_from_scores(
    scores: Dict[str, float],
    preferred_order: Iterable[str],
    secondary_scores: Optional[Dict[str, float]] = None,
    lower_secondary_better: bool = True,
) -> Dict[str, float]:
    """
    Convert method scores to STRICT ranks (1..P, no tied ranks).

    Ordering:
      1) primary score (higher better)
      2) secondary score (MIS lower better by default)
      3) preferred order
      4) key name
    """
    ordered = _sort_scores_by_preferred_order(
        scores=scores or {},
        preferred_order=preferred_order,
        secondary_scores=secondary_scores,
        secondary_lower_better=lower_secondary_better,
    )
    return {str(k): float(i + 1) for i, (k, _v) in enumerate(ordered)}

def _break_equal_rank_values_with_secondary(
    rank_values: Dict[str, float],
    preferred_order: Iterable[str],
    secondary_scores: Optional[Dict[str, float]] = None,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """
    Resolve exact ties in already-computed rank values by adding a tiny epsilon offset
    according to MIS (lower better), then preferred order.

    This keeps non-integer neighbour-average ranks intact while ensuring deterministic
    tie resolution.
    """
    if not rank_values:
        return {}

    items = sorted(((str(k), float(v)) for k, v in rank_values.items()), key=lambda kv: (kv[1], kv[0]))
    out: Dict[str, float] = {}

    i = 0
    n = len(items)
    while i < n:
        j = i
        base = float(items[i][1])
        while j + 1 < n and float(items[j + 1][1]) == base:
            j += 1

        tie_keys = [items[t][0] for t in range(i, j + 1)]
        if len(tie_keys) > 1:
            tie_scores = {k: 0.0 for k in tie_keys}
            tie_order = _sort_scores_by_preferred_order(
                scores=tie_scores,
                preferred_order=preferred_order,
                secondary_scores=secondary_scores,
                secondary_lower_better=True,
            )
            tie_keys = [str(k) for k, _ in tie_order]

        for off, k in enumerate(tie_keys):
            out[str(k)] = base + float(eps) * float(off)

        i = j + 1

    return out

def _compute_composite_and_pm_utils_per_ts(
    pred_eval: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    PREDICTOR_METRICS: Dict[str, Any],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Dict[str, float]]], list[str], list[str]]:
    """
    Compute:
      1) composite score per ts and predictor
      2) per-pred-metric utility averages per ts and predictor

    Returns
    -------
    composite_by_ts:
        {ts_key: {predictor: composite_score}}
    pm_utils_by_ts:
        {ts_key: {pred_metric_name: {predictor: avg_utility}}}
    predictors:
        predictor names in preferred order
    pm_names:
        predictor-metric names in preferred order
    """
    predictors = list((pred_eval or {}).keys())
    pm_names = list((PREDICTOR_METRICS or {}).keys())

    if not predictors or not pm_names:
        return {}, {}, predictors, pm_names

    ts_keys = set()
    for p in predictors:
        p_map = pred_eval.get(p, {}) or {}
        for pm_map in p_map.values():
            for fm_map in (pm_map or {}).values():
                ts_keys |= set(map(str, (fm_map or {}).keys()))
    ts_keys = sorted(ts_keys)

    dir_map: Dict[str, bool] = {}
    for pm_name, pm_obj in (PREDICTOR_METRICS or {}).items():
        gb = _is_greater_better(pm_obj)
        dir_map[str(pm_name)] = bool(gb) if gb is not None else False

    composite_by_ts: Dict[str, Dict[str, float]] = {}
    pm_utils_by_ts: Dict[str, Dict[str, Dict[str, float]]] = {}

    for ts in ts_keys:
        pm_avg_utils: Dict[str, Dict[str, float]] = {pm: {} for pm in pm_names}

        for pm_name in pm_names:
            is_higher_better = dir_map.get(pm_name, False)
            util_sum: Dict[str, float] = {p: 0.0 for p in predictors}
            util_cnt: Dict[str, int] = {p: 0 for p in predictors}

            # Collect fc metrics available for this predictor metric
            inner_any = next(
                (((pred_eval.get(p, {}) or {}).get(pm_name, {})) for p in predictors if pm_name in (pred_eval.get(p, {}) or {})),
                {},
            )
            fc_metrics = list((inner_any or {}).keys())

            for fm in fc_metrics:
                values: Dict[str, float] = {}
                for p in predictors:
                    val = ((((pred_eval.get(p, {}) or {}).get(pm_name, {}) or {}).get(fm, {}) or {}).get(str(ts)))
                    if val is None:
                        continue
                    try:
                        fv = float(val)
                    except Exception:
                        continue
                    if not np.isfinite(fv):
                        continue
                    values[p] = fv

                if not values:
                    continue

                ranks = _rank_with_ties(values, reverse=is_higher_better)
                utils = _utilities_from_ranks(ranks)

                for p, u in utils.items():
                    util_sum[p] += float(u)
                    util_cnt[p] += 1

            for p in predictors:
                if util_cnt[p] > 0:
                    pm_avg_utils[pm_name][p] = float(util_sum[p] / util_cnt[p])

        comp: Dict[str, float] = {}
        for p in predictors:
            vals = [pm_avg_utils[pm].get(p) for pm in pm_names if p in pm_avg_utils[pm]]
            comp[p] = float(sum(vals) / len(vals)) if vals else float("-inf")

        composite_by_ts[str(ts)] = comp
        pm_utils_by_ts[str(ts)] = pm_avg_utils

    return composite_by_ts, pm_utils_by_ts, predictors, pm_names

def _try_resolve_tie_with_secondary(
    tied_predictors: Iterable[str],
    secondary_values: Optional[Dict[str, Any]],
    lower_is_better: bool,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Try to resolve a tie using secondary values.

    Resolution is only considered usable if:
      - every tied predictor has a finite secondary value, and
      - secondary values are discriminative (not all equal on best value).

    Returns
    -------
    (winner_or_none, diagnostic_dict)
    """
    tied = [str(p) for p in tied_predictors]
    sec = secondary_values or {}

    parsed: Dict[str, float] = {}
    missing_or_invalid: list[str] = []

    for p in tied:
        raw = sec.get(p, None)
        try:
            fv = float(raw)
        except Exception:
            fv = float("nan")
        if not np.isfinite(fv):
            missing_or_invalid.append(p)
        else:
            parsed[p] = fv

    diag: Dict[str, Any] = {
        "tied_predictors": tied,
        "parsed_secondary": parsed,
        "missing_or_invalid": missing_or_invalid,
        "usable": False,
        "reason": None,
    }

    if missing_or_invalid:
        diag["reason"] = "missing_or_invalid_secondary_for_tied_predictors"
        return None, diag

    if len(parsed) <= 1:
        diag["reason"] = "insufficient_secondary_values"
        return None, diag

    best_val = min(parsed.values()) if lower_is_better else max(parsed.values())
    winners = [p for p, v in parsed.items() if v == best_val]

    if len(winners) == 1:
        diag["usable"] = True
        diag["reason"] = "resolved"
        diag["winner"] = winners[0]
        return winners[0], diag

    diag["reason"] = "secondary_not_discriminative"
    diag["winners_on_secondary"] = winners
    return None, diag

def compute_actual_best_method_from_pred_eval(
    *,
    pred_eval_split: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    PREDICTOR_METRICS: Dict[str, Any],
    ts_names: Optional[Iterable[Any]] = None,
    issue_log_dir: Optional[str] = None,
    issue_log_prefix: str = "best_method_tiebreak_issues",
) -> Dict[str, str]:
    """
    Single source of truth to compute actual/oracle best methods from pred_eval.

    Tie-breaking order:
      1) MIS secondary score (lower is better)
      2) fallback to predictor-metric utility (higher is better), deterministic order
      3) fallback to preferred predictor order
    """
    if not pred_eval_split:
        return {}

    composite_by_ts, pm_utils_by_ts, predictors, pm_names = _compute_composite_and_pm_utils_per_ts(
        pred_eval=pred_eval_split,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
    )
    mis_secondary_by_ts = _build_mis_secondary_by_ts(pred_eval_split)

    if ts_names is None:
        ts_iter = list(composite_by_ts.keys())
    else:
        ts_iter = [str(ts) for ts in ts_names]

    # Deterministic fallback order for predictor metrics.
    # If exactly two metrics exist, both are tried deterministically
    pm_fallback_order = list(pm_names)

    best_by_ts: Dict[str, str] = {}
    unresolved_issues: list[Dict[str, Any]] = []

    for ts_key in ts_iter:
        ts_key = str(ts_key)
        scores = (composite_by_ts or {}).get(ts_key, {})
        if not scores:
            continue

        try:
            best_val = max(float(v) for v in scores.values())
        except Exception:
            continue

        tied = [str(p) for p, v in scores.items() if float(v) == best_val]

        if len(tied) == 1:
            best_by_ts[ts_key] = tied[0]
            continue

        # 1) MIS tie-break (lower is better)
        mis_winner, mis_diag = _try_resolve_tie_with_secondary(
            tied_predictors=tied,
            secondary_values=(mis_secondary_by_ts or {}).get(ts_key, {}),
            lower_is_better=True,
        )
        if mis_winner is not None:
            best_by_ts[ts_key] = mis_winner
            continue

        # 2) Fallback to predictor-metric utility tie-break (higher is better)
        pm_diags: Dict[str, Any] = {}
        pm_winner: Optional[str] = None

        for pm_name in pm_fallback_order:
            pm_values = (((pm_utils_by_ts or {}).get(ts_key, {}) or {}).get(pm_name, {}) or {})
            candidate, diag = _try_resolve_tie_with_secondary(
                tied_predictors=tied,
                secondary_values=pm_values,
                lower_is_better=False,
            )
            pm_diags[str(pm_name)] = diag
            if candidate is not None:
                pm_winner = str(candidate)
                break

        if pm_winner is not None:
            best_by_ts[ts_key] = pm_winner
            continue

        # 3) Final fallback: preferred predictor order
        fallback_by_order = None
        for p in predictors:
            if str(p) in set(tied):
                fallback_by_order = str(p)
                break
        if fallback_by_order is None:
            fallback_by_order = sorted(tied)[0]

        best_by_ts[ts_key] = fallback_by_order

        unresolved_issues.append({
            "ts_key": ts_key,
            "tied_predictors": tied,
            "composite_scores_tied": {p: float(scores[p]) for p in tied if p in scores},
            "mis_diagnostic": mis_diag,
            "pred_metric_diagnostics": pm_diags,
            "fallback_selected_by_order": fallback_by_order,
        })

    # if unresolved_issues:
    #     txt_path = _write_best_method_issue_summary_txt(
    #         issues=unresolved_issues,
    #         output_dir=issue_log_dir,
    #         prefix=issue_log_prefix,
    #     )
    #     if txt_path:
    #         print(f"[best_method] unresolved tie-break summary written to: {txt_path}")

    return best_by_ts

def compute_best_method_for_split(pred_eval: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
                                  PREDICTOR_METRICS: Dict[str, Any],
                                  METRICS: Dict[str, Any],
                                  ts_names) -> Dict[str, str]:
    """
    Backward-compatible wrapper.
    Actual best-method logic is centralized in compute_actual_best_method_from_pred_eval().
    """
    _ = METRICS
    return compute_actual_best_method_from_pred_eval(
        pred_eval_split=pred_eval,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
        ts_names=ts_names,
    )

def _composite_scores_per_ts(pred_eval: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
                             PREDICTOR_METRICS: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """
    Return composite scores per series and predictor.
    Higher score means better.
    """
    composite_by_ts, _pm_utils_by_ts, _predictors, _pm_names = _compute_composite_and_pm_utils_per_ts(
        pred_eval=pred_eval,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
    )
    return composite_by_ts

def _normalize_neighbor_list(neighbors) -> list[tuple[str, Optional[float]]]:
    """
    Normalize various neighbor formats to a list of (neighbor_ts_key, distance).
    """
    norm: list[tuple[str, Optional[float]]] = []

    if neighbors is None:
        return norm

    if isinstance(neighbors, dict):
        ts_key = neighbors.get("ts") or neighbors.get("series") or neighbors.get("name") or neighbors.get("key") or neighbors.get("id") or neighbors.get("index")
        if ts_key is not None:
            dist = neighbors.get("dist") or neighbors.get("distance") or neighbors.get("metric")
            return [(str(ts_key), float(dist) if isinstance(dist, (int, float, np.floating)) else dist)]

        for lk in ("neighbors", "nearest", "nearest_ts", "items", "list", "values"):
            if lk in neighbors and isinstance(neighbors[lk], (list, tuple, np.ndarray, pd.Series, pd.DataFrame)):
                return _normalize_neighbor_list(neighbors[lk])

        ids = None
        dists = None
        for ik in ("ids", "indices", "keys", "ts", "series"):
            if ik in neighbors and isinstance(neighbors[ik], (list, tuple, np.ndarray, pd.Series)):
                ids = list(neighbors[ik])
                break
        for dk in ("dist", "dists", "distances", "distance", "metric"):
            if dk in neighbors and isinstance(neighbors[dk], (list, tuple, np.ndarray, pd.Series)):
                dists = list(neighbors[dk])
                break
        if ids is not None:
            if dists is None:
                return [(str(v), None) for v in ids]
            n = min(len(ids), len(dists))
            out = []
            for i in range(n):
                d = dists[i]
                if isinstance(d, (int, float, np.floating)) and np.isfinite(float(d)):
                    d = float(d)
                out.append((str(ids[i]), d))
            return out

    if isinstance(neighbors, pd.DataFrame):
        df = neighbors
        if df.empty:
            return norm
        ts_cols = [c for c in ("ts", "series", "name", "key", "id") if c in df.columns]
        dist_cols = [c for c in ("dist", "distance", "metric", "d") if c in df.columns]
        if ts_cols:
            ts_col = ts_cols[0]
            if dist_cols:
                dist_col = dist_cols[0]
                for _, row in df.iterrows():
                    norm.append((str(row[ts_col]), row[dist_col]))
            else:
                for _, row in df.iterrows():
                    norm.append((str(row[ts_col]), None))
            return norm
        if df.shape[1] >= 2:
            ts_col = df.columns[0]
            dist_col = df.columns[1]
            for _, row in df.iterrows():
                norm.append((str(row[ts_col]), row[dist_col]))
            return norm
        only_col = df.columns[0]
        for idx, row in df.iterrows():
            norm.append((str(idx), row[only_col]))
        return norm

    if isinstance(neighbors, pd.Series):
        s = neighbors
        if np.issubdtype(s.values.dtype, np.number):
            for idx, val in s.items():
                norm.append((str(idx), float(val)))
        else:
            for v in s.tolist():
                norm.append((str(v), None))
        return norm

    if isinstance(neighbors, np.ndarray):
        arr = neighbors
        if arr.ndim == 2 and arr.shape[1] >= 2:
            for row in arr:
                norm.append((str(row[0]), float(row[1])))
        else:
            for v in arr:
                norm.append((str(v), None))
        return norm

    if isinstance(neighbors, (list, tuple)):
        iterable = neighbors
    else:
        iterable = [neighbors]

    for item in iterable:
        if isinstance(item, (list, tuple)):
            if len(item) >= 1:
                ts_key = item[0]
                dist = item[1] if len(item) >= 2 else None
                norm.append((str(ts_key), float(dist) if isinstance(dist, (int, float, np.floating)) else dist))
        elif isinstance(item, dict):
            ts_key = item.get("ts") or item.get("series") or item.get("name") or item.get("key") or item.get("id") or item.get("index")
            dist = item.get("dist") or item.get("distance") or item.get("metric")
            if ts_key is not None:
                norm.append((str(ts_key), float(dist) if isinstance(dist, (int, float, np.floating)) else dist))
        else:
            norm.append((str(item), None))

    return norm

def compute_best_method_eval_for_test(nearest_ts_val_map: Dict[str, Any],
                                      best_method_test: Dict[str, str],
                                      best_method_val: Dict[str, str],
                                      pred_eval_val: Optional[Dict[str, Dict[str, Dict[str, Dict[str, float]]]]] = None,
                                      PREDICTOR_METRICS: Optional[Dict[str, Any]] = None,
                                      use_distance_weights: bool = False,
                                      eps: float = 1e-9) -> Dict[str, Any]:
    """
    Build a validation view for KNN best-method prediction.

    Modes
    -----
    1) Legacy mode (default): if pred_eval_val/PREDICTOR_METRICS are not provided,
       compare actual best method to neighbors' oracle best methods.
    2) Rank-aggregation mode: if pred_eval_val and PREDICTOR_METRICS are provided,
       compute each method's predicted rank as the average of VALID neighbor ranks.
       Invalid neighbors are skipped (no fallback-to-P per invalid neighbor).
    """
    by_ts: Dict[str, Any] = {}
    n_test = 0
    top1_hits = 0
    mrr_sum = 0.0
    hit_at_k_counts = {1: 0, 3: 0, 5: 0}

    rr_map: Dict[str, float] = {}
    margin_map: Dict[str, Optional[float]] = {}
    top1_map: Dict[str, bool] = {}
    dist1_map: Dict[str, Optional[float]] = {}
    dist2_map: Dict[str, Optional[float]] = {}

    rank_mode = bool(pred_eval_val) and bool(PREDICTOR_METRICS)

    # rank-aggregation mode
    if rank_mode:
        predictors = list((pred_eval_val or {}).keys())
        P = len(predictors)

        comp_val = _composite_scores_per_ts(pred_eval_val or {}, PREDICTOR_METRICS or {})
        mis_secondary_val = _build_mis_secondary_by_ts(pred_eval_val or {})

        real_ranks_val: Dict[str, Dict[str, float]] = {
            str(ts): _strict_ranks_from_scores(
                scores=scores,
                preferred_order=predictors,
                secondary_scores=mis_secondary_val.get(str(ts), {}),
                lower_secondary_better=True,
            )
            for ts, scores in comp_val.items()
        }

        # Global prior for degenerate cases with no valid neighbor.
        global_mean_rank: Dict[str, float] = {}
        for m in predictors:
            vals = []
            for rr in real_ranks_val.values():
                rv = rr.get(m)
                if rv is None:
                    continue
                fv = float(rv)
                if np.isfinite(fv):
                    vals.append(fv)
            global_mean_rank[m] = float(np.mean(vals)) if vals else float(max(P, 1))

        for ts_key, nei_raw in nearest_ts_val_map.items():
            ts_key = str(ts_key)
            actual = best_method_test.get(ts_key)
            if actual is None:
                continue

            neighbors = _normalize_neighbor_list(nei_raw)

            valid_neighbors: list[tuple[str, Optional[float], Dict[str, float]]] = []
            for v_key, d in neighbors:
                rr = real_ranks_val.get(str(v_key))
                if not rr:
                    continue
                ok = True
                for m in predictors:
                    rv = rr.get(m)
                    if rv is None or not np.isfinite(float(rv)):
                        ok = False
                        break
                if ok:
                    valid_neighbors.append((str(v_key), d, rr))

            weights = None
            if use_distance_weights and valid_neighbors:
                w = []
                for _vk, d, _rr in valid_neighbors:
                    dd = float(d) if isinstance(d, (int, float, np.floating)) else 0.0
                    w.append(1.0 / (eps + dd))
                sw = float(np.sum(w)) if len(w) else 0.0
                if sw > 0:
                    weights = [float(x / sw) for x in w]

            avg_ranks: Dict[str, float] = {}
            for m in predictors:
                vals = []
                for i, (_vk, _d, rr) in enumerate(valid_neighbors):
                    rv = float(rr[m])
                    if weights is None:
                        vals.append(rv)
                    else:
                        vals.append(rv * float(weights[i]))
                if vals:
                    avg = float(np.sum(vals)) if weights is not None else float(np.mean(vals))
                else:
                    avg = float(global_mean_rank.get(m, float(max(P, 1))))
                avg_ranks[m] = avg

            # deterministic tie resolution
            avg_ranks = _break_equal_rank_values_with_secondary(
                rank_values=avg_ranks,
                preferred_order=predictors,
                secondary_scores=None,
                eps=1e-6,
            )

            ranked_methods = sorted(avg_ranks.items(), key=lambda kv: (float(kv[1]), str(kv[0])))
            detailed = []
            first_match_rank = None
            for rnk, (m, ar) in enumerate(ranked_methods, start=1):
                agree = (m == actual)
                detailed.append({
                    "predictor": str(m),
                    "rank": int(rnk),
                    "avg_neighbor_rank": float(ar),
                    "agree": bool(agree),
                })
                if agree and first_match_rank is None:
                    first_match_rank = rnk

            top1_agree = bool(detailed[0]["agree"]) if detailed else False
            rr = 1.0 / first_match_rank if isinstance(first_match_rank, int) and first_match_rank > 0 else 0.0

            dist1 = None
            dist2 = None
            if len(valid_neighbors) >= 1:
                d1 = valid_neighbors[0][1]
                dist1 = float(d1) if isinstance(d1, (int, float, np.floating)) else None
            if len(valid_neighbors) >= 2:
                d2 = valid_neighbors[1][1]
                dist2 = float(d2) if isinstance(d2, (int, float, np.floating)) else None

            margin = None
            if len(ranked_methods) >= 2:
                margin = float(ranked_methods[1][1]) - float(ranked_methods[0][1])

            n_test += 1
            if top1_agree:
                top1_hits += 1
            if rr > 0:
                mrr_sum += rr
            for K in hit_at_k_counts.keys():
                if any(d["agree"] for d in detailed[:K]):
                    hit_at_k_counts[K] += 1

            by_ts[ts_key] = {
                "actual": actual,
                "nearest_val": [
                    {
                        "ts": v,
                        "rank": i + 1,
                        "distance": d,
                        "used": True,
                    }
                    for i, (v, d, _rr) in enumerate(valid_neighbors)
                ],
                "predicted_ranking": detailed,
                "top1_agree": top1_agree,
                "first_match_rank": first_match_rank,
            }

            rr_map[ts_key] = rr
            margin_map[ts_key] = margin
            top1_map[ts_key] = bool(top1_agree)
            dist1_map[ts_key] = dist1
            dist2_map[ts_key] = dist2

    # legacy mode
    else:
        for ts_key, nei_raw in nearest_ts_val_map.items():
            ts_key = str(ts_key)
            actual = best_method_test.get(ts_key)
            if actual is None:
                continue

            neighbors = _normalize_neighbor_list(nei_raw)
            detailed = []
            first_match_rank = None

            for rank, (val_ts_key, dist) in enumerate(neighbors, start=1):
                val_best = best_method_val.get(str(val_ts_key))
                agree = (val_best == actual) if val_best is not None else False
                detailed.append({
                    "ts": str(val_ts_key),
                    "rank": rank,
                    "distance": dist,
                    "best_method_val": val_best,
                    "agree": agree,
                })
                if agree and first_match_rank is None:
                    first_match_rank = rank

            top1_agree = detailed[0]["agree"] if detailed else False
            rr = 1.0 / first_match_rank if isinstance(first_match_rank, int) and first_match_rank > 0 else 0.0

            dist1 = detailed[0]["distance"] if len(detailed) >= 1 else None
            dist2 = detailed[1]["distance"] if len(detailed) >= 2 else None
            margin = None
            if isinstance(dist1, (int, float, np.floating)) and isinstance(dist2, (int, float, np.floating)):
                margin = float(dist2) - float(dist1)

            n_test += 1
            if top1_agree:
                top1_hits += 1
            if rr > 0:
                mrr_sum += rr
            for K in hit_at_k_counts.keys():
                if any(d["agree"] for d in detailed[:K]):
                    hit_at_k_counts[K] += 1

            by_ts[ts_key] = {
                "actual": actual,
                "nearest_val": detailed,
                "top1_agree": top1_agree,
                "first_match_rank": first_match_rank,
            }

            rr_map[ts_key] = rr
            margin_map[ts_key] = margin
            top1_map[ts_key] = bool(top1_agree)
            dist1_map[ts_key] = float(dist1) if isinstance(dist1, (int, float, np.floating)) else None
            dist2_map[ts_key] = float(dist2) if isinstance(dist2, (int, float, np.floating)) else None

    x_thresh_default = 0.5
    margins = np.array([v for v in margin_map.values() if v is not None], dtype=float)
    y_thresh_default = float(np.nanmedian(margins)) if margins.size > 0 else None

    summary = {
        "n_test": n_test,
        "top1_accuracy": (top1_hits / n_test) if n_test else None,
        "mrr": (mrr_sum / n_test) if n_test else None,
        "hit_at_k": {str(k): (v / n_test) if n_test else None for k, v in hit_at_k_counts.items()},
        "quadrant": {
            "x_metric": "reciprocal_rank",
            "x_values": rr_map,
            "x_thresh_default": x_thresh_default,
            "y_metric": "margin",
            "y_values": margin_map,
            "y_thresh_default": y_thresh_default,
            "correct_label": "top1_agree",
            "correct_values": top1_map,
            "extras": {
                "dist1": dist1_map,
                "dist2": dist2_map,
            },
        },
    }

    return {"by_ts": by_ts, "summary": summary}

def compute_rank_deviations_for_test(*,
                                     nearest_ts_val_map: Dict[str, Any],
                                     best_method_val: Dict[str, str],
                                     pred_eval_test: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
                                     PREDICTOR_METRICS: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build per-series predicted ranks from validation neighbors and compare to real composite ranks.
    Returns a dict with per-series ranks and a histogram over integer deviations (pred − real).
    """
    predictors = list(pred_eval_test.keys())
    P = len(predictors)

    comp_scores = _composite_scores_per_ts(pred_eval_test, PREDICTOR_METRICS)
    mis_secondary_test = _build_mis_secondary_by_ts(pred_eval_test)
    real_ranks_by_ts: Dict[str, Dict[str, float]] = {
        str(ts): _strict_ranks_from_scores(
            scores=scores,
            preferred_order=predictors,
            secondary_scores=mis_secondary_test.get(str(ts), {}),
            lower_secondary_better=True,
        )
        for ts, scores in comp_scores.items()
    }

    pred_ranks_by_ts: Dict[str, Dict[str, int]] = {}
    for ts_key, nei_raw in nearest_ts_val_map.items():
        ts = str(ts_key)
        neighbors = _normalize_neighbor_list(nei_raw)
        first_pos: Dict[str, int] = {}

        rank_pos = 1
        for val_ts_key, _dist in neighbors:
            m = best_method_val.get(str(val_ts_key))
            if m is None:
                rank_pos += 1
                continue
            if m not in first_pos:
                first_pos[m] = rank_pos
            rank_pos += 1
            if len(first_pos) == P:
                break

        default_rank = P
        pred_ranks_by_ts[ts] = {m: first_pos.get(m, default_rank) for m in predictors}

    devs_per_ts: Dict[str, Dict[str, float]] = {}
    from collections import defaultdict as _dd
    hist_int = _dd(int)

    for ts, real_ranks in real_ranks_by_ts.items():
        predr = pred_ranks_by_ts.get(ts, {})
        inner: Dict[str, float] = {}
        for m in predictors:
            r_real = real_ranks.get(m)
            if r_real is None:
                continue
            r_pred = float(predr.get(m, P))
            dev = r_pred - float(r_real)
            inner[m] = dev
            dev_int = int(np.rint(dev))
            hist_int[str(dev_int)] += 1
        devs_per_ts[ts] = inner

    full_hist = {str(k): int(hist_int.get(str(k), 0)) for k in range(-(P - 1), (P - 1) + 1)}

    return {
        "per_ts": {
            "real_ranks": real_ranks_by_ts,
            "pred_ranks": pred_ranks_by_ts,
            "deviations": devs_per_ts,
        },
        "hist_int": full_hist,
        "meta": {"P": P, "bin_min": -(P - 1), "bin_max": (P - 1)}
    }

def compute_pred_ranks_from_neighbors_avg(*,
    nearest_ts_val_map: Dict[str, Any],
    pred_eval_val: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    pred_eval_test: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    PREDICTOR_METRICS: Dict[str, Any],
    use_distance_weights: bool = False,
    eps: float = 1e-9,
) -> Dict[str, Any]:
    comp_val = _composite_scores_per_ts(pred_eval_val, PREDICTOR_METRICS)
    comp_test = _composite_scores_per_ts(pred_eval_test, PREDICTOR_METRICS)

    predictors = list(pred_eval_test.keys())
    P = len(predictors)
    default_rank = P

    # MIS as secondary tie-breaker
    mis_secondary_val = _build_mis_secondary_by_ts(pred_eval_val)
    mis_secondary_test = _build_mis_secondary_by_ts(pred_eval_test)

    # ACTUAL ranks on validation/test: strict (no 1.5 etc.), tie-break by MIS then preferred order
    real_ranks_val = {
        str(ts): _strict_ranks_from_scores(
            scores=scores,
            preferred_order=predictors,
            secondary_scores=mis_secondary_val.get(str(ts), {}),
            lower_secondary_better=True,
        )
        for ts, scores in comp_val.items()
    }
    real_ranks_test = {
        str(ts): _strict_ranks_from_scores(
            scores=scores,
            preferred_order=predictors,
            secondary_scores=mis_secondary_test.get(str(ts), {}),
            lower_secondary_better=True,
        )
        for ts, scores in comp_test.items()
    }

    # Global mean rank prior (used only if a test series has no valid neighbor at all)
    global_mean_rank: Dict[str, float] = {}
    for m in predictors:
        vals = []
        for rr in real_ranks_val.values():
            rv = rr.get(m)
            if rv is None:
                continue
            fv = float(rv)
            if np.isfinite(fv):
                vals.append(fv)
        global_mean_rank[m] = float(np.mean(vals)) if vals else float(default_rank)

    pred_ranks_by_ts: Dict[str, Dict[str, float]] = {}
    for ts_key, nei_raw in nearest_ts_val_map.items():
        ts = str(ts_key)
        neighbors = _normalize_neighbor_list(nei_raw)

        # Keep only valid neighbors: complete finite rank vectors in validation
        valid_neighbors: list[tuple[str, Optional[float], Dict[str, float]]] = []
        for v, d in neighbors:
            rr = real_ranks_val.get(str(v))
            if not rr:
                continue
            is_valid = True
            for m in predictors:
                rv = rr.get(m)
                if rv is None or not np.isfinite(float(rv)):
                    is_valid = False
                    break
            if is_valid:
                valid_neighbors.append((str(v), d, rr))

        if use_distance_weights and valid_neighbors:
            weights = []
            for _v, d, _rr in valid_neighbors:
                w = 1.0 / (eps + float(d if isinstance(d, (int, float, np.floating)) else 0.0))
                weights.append(w)
            wsum = float(sum(weights)) if weights else 1.0
            weights = [w / wsum for w in weights] if wsum > 0 else None
        else:
            weights = None

        avg_ranks: Dict[str, float] = {}
        for m in predictors:
            vals = []
            for i, (_v, _d, rr) in enumerate(valid_neighbors):
                r = float(rr[m])
                if weights is None:
                    vals.append(r)
                else:
                    vals.append(r * float(weights[i]))

            if vals:
                avg = float(np.sum(vals)) if weights is not None else float(np.mean(vals))
            else:
                # No valid neighbors for this ts -> use global rank prior, not fallback-to-P per neighbor
                avg = float(global_mean_rank.get(m, float(default_rank)))
            avg_ranks[m] = avg

        # Keep neighbour-average behaviour (non-integer possible), but resolve exact ties deterministically
        avg_ranks = _break_equal_rank_values_with_secondary(
            rank_values=avg_ranks,
            preferred_order=predictors,
            secondary_scores=mis_secondary_test.get(ts, {}),
            eps=1e-6,
        )

        pred_ranks_by_ts[ts] = avg_ranks

    real_best_method_by_ts: Dict[str, str] = {}
    for ts, scores in comp_test.items():
        bm = _select_best_key_with_ties(
            scores,
            preferred_order=predictors,
            secondary_scores=mis_secondary_test.get(str(ts), {}),
            secondary_lower_better=True,
        )
        if bm is not None:
            real_best_method_by_ts[str(ts)] = bm

    devs_per_ts: Dict[str, Dict[str, float]] = {}
    from collections import defaultdict as _dd
    hist_int = _dd(int)
    for ts, real_ranks in real_ranks_test.items():
        predr = pred_ranks_by_ts.get(ts, {})
        inner: Dict[str, float] = {}
        for m in predictors:
            r_real = real_ranks.get(m)
            if r_real is None:
                continue
            r_pred = float(predr.get(m, default_rank))
            if not np.isfinite(r_pred):
                continue
            dev = r_pred - float(r_real)
            inner[m] = dev
            hist_int[str(int(np.rint(dev)))] += 1
        devs_per_ts[ts] = inner

    full_hist = {str(k): int(hist_int.get(str(k), 0)) for k in range(-(P - 1), (P - 1) + 1)}
    return {
        "per_ts": {
            "real_ranks": real_ranks_test,
            "pred_ranks": pred_ranks_by_ts,
            "deviations": devs_per_ts,
            "real_best_method": real_best_method_by_ts,
        },
        "hist_int": full_hist,
    }

def _try_import_lightgbm():
    """Return the imported lightgbm module or None if unavailable."""
    try:
        import lightgbm as lgb  # type: ignore
        return lgb
    except Exception:
        return None

def _parse_split_index(ts_key: Any) -> Optional[int]:
    """Extract an integer split index from a key like 'series_split3'."""
    s = str(ts_key)
    m = re.search(r"_split(\d+)$", s)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None

def _split_ts_keys_by_split_index(ts_keys: Iterable[Any], train_frac: float = 2.0/3.0) -> Tuple[list[str], list[str]]:
    """Split keys into (train, opt) by their '_splitN' suffix (small N = older)."""
    keys = [str(k) for k in ts_keys]
    split_idx = [(k, _parse_split_index(k)) for k in keys]
    idx_vals = [i for _k, i in split_idx if i is not None]
    if not idx_vals:
        n = len(keys)
        cut = max(1, int(math.floor(n * train_frac)))
        cut = min(cut, n - 1) if n > 1 else cut
        return keys[:cut], keys[cut:]

    n_splits = max(idx_vals)
    cut_split = int(math.floor(n_splits * train_frac))
    cut_split = max(1, min(cut_split, n_splits - 1)) if n_splits > 1 else 1

    train = [k for k, i in split_idx if i is not None and i <= cut_split]
    opt = [k for k, i in split_idx if i is not None and i > cut_split]

    # If something went wrong (e.g., all keys on one side), fall back.
    if not train or not opt:
        n = len(keys)
        cut = max(1, int(math.floor(n * train_frac)))
        cut = min(cut, n - 1) if n > 1 else cut
        return keys[:cut], keys[cut:]
    return train, opt

def _filter_pred_eval_by_ts(pred_eval: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
                            ts_keys: Iterable[Any]) -> Dict[str, Dict[str, Dict[str, Dict[str, float]]]]:
    """Return a pred_eval dict restricted to a set of time series keys."""
    keep = {str(k) for k in ts_keys}
    out: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for pred_name, pm_map in (pred_eval or {}).items():
        out[pred_name] = {}
        for pm_name, fm_map in (pm_map or {}).items():
            out[pred_name][pm_name] = {}
            for fm_name, ts_map in (fm_map or {}).items():
                if not ts_map:
                    out[pred_name][pm_name][fm_name] = {}
                    continue
                out[pred_name][pm_name][fm_name] = {str(ts): float(val) for ts, val in ts_map.items() if str(ts) in keep}
    return out

def _tune_knn_k_for_best_method(*,
    feat_train: pd.DataFrame,
    feat_opt: pd.DataFrame,
    best_method_train: Dict[str, str],
    best_method_opt: Dict[str, str],
    pred_eval_train: Optional[Dict[str, Dict[str, Dict[str, Dict[str, float]]]]] = None,
    pred_eval_opt: Optional[Dict[str, Dict[str, Dict[str, Dict[str, float]]]]] = None,
    PREDICTOR_METRICS: Optional[Dict[str, Any]] = None,
    ndcg_k: int = 3,
    use_distance_weights: bool = False,
    eps: float = 1e-9,
    k_candidates: Optional[list[int]] = None,
) -> int:
    """Tune KNN neighborhood size using ranking quality (NDCG), not top-1 accuracy.

    Prediction rule for a candidate k:
      - For each opt series, collect up to k nearest train neighbors.
      - For each method, compute the average method-rank across valid neighbors.
      - Invalid neighbors are skipped (no fallback-to-P per invalid neighbor).
      - Convert averaged ranks to scores (-rank) and evaluate mean NDCG@ndcg_k on opt.
    """
    from afmo.helpers import find_nearest_series_euclidean

    n_train = int(len(feat_train.index)) if isinstance(feat_train, pd.DataFrame) else 0
    if n_train <= 0 or feat_opt is None or getattr(feat_opt, "empty", True):
        return 1

    # Candidate k values
    if k_candidates is None:
        max_k = min(30, n_train)
        k_candidates = list(range(1, max_k + 1))
    k_candidates = [int(k) for k in (k_candidates or []) if int(k) >= 1]
    k_candidates = [k for k in k_candidates if k <= n_train]
    if not k_candidates:
        return 1

    # If rank targets are unavailable, keep legacy fallback behavior (top1)
    if not pred_eval_train or not pred_eval_opt or not PREDICTOR_METRICS:
        max_k = max(k_candidates)
        nearest_full: Dict[str, Any] = {}
        for ts in feat_opt.index:
            x_ts = _loc_flexible(feat_opt, ts)
            nearest_full[str(ts)] = find_nearest_series_euclidean(feat_train, x_ts, k=max_k)

        best_k = int(k_candidates[0])
        best_acc = float("-inf")
        for k in k_candidates:
            sliced = {ts: _normalize_neighbor_list(neigh)[:k] for ts, neigh in nearest_full.items()}
            eval_dict = compute_best_method_eval_for_test(
                nearest_ts_val_map=sliced,
                best_method_test=best_method_opt,
                best_method_val=best_method_train,
            )
            acc = ((eval_dict.get("summary") or {}).get("top1_accuracy"))
            acc = float(acc) if acc is not None else float("-inf")
            if acc > best_acc or (acc == best_acc and k < best_k):
                best_acc = acc
                best_k = int(k)
        return int(best_k)

    predictors = list(pred_eval_train.keys())
    P = len(predictors)
    if P == 0:
        return int(k_candidates[0])

    comp_train = _composite_scores_per_ts(pred_eval_train, PREDICTOR_METRICS)
    comp_opt = _composite_scores_per_ts(pred_eval_opt, PREDICTOR_METRICS)

    mis_train = _build_mis_secondary_by_ts(pred_eval_train)
    mis_opt = _build_mis_secondary_by_ts(pred_eval_opt)

    real_ranks_train = {
        str(ts): _strict_ranks_from_scores(
            scores=scores,
            preferred_order=predictors,
            secondary_scores=mis_train.get(str(ts), {}),
            lower_secondary_better=True,
        )
        for ts, scores in comp_train.items()
    }
    real_ranks_opt = {
        str(ts): _strict_ranks_from_scores(
            scores=scores,
            preferred_order=predictors,
            secondary_scores=mis_opt.get(str(ts), {}),
            lower_secondary_better=True,
        )
        for ts, scores in comp_opt.items()
    }

    # Global mean rank prior for degenerate "no-valid-neighbor" cases
    global_mean_rank: Dict[str, float] = {}
    for m in predictors:
        vals = []
        for rr in real_ranks_train.values():
            rv = rr.get(m)
            if rv is None:
                continue
            fv = float(rv)
            if np.isfinite(fv):
                vals.append(fv)
        global_mean_rank[m] = float(np.mean(vals)) if vals else float(max(P, 1))

    max_k = max(k_candidates)
    nearest_full: Dict[str, Any] = {}
    for ts in feat_opt.index:
        x_ts = _loc_flexible(feat_opt, ts)
        nearest_full[str(ts)] = find_nearest_series_euclidean(
            feat_train,
            x_ts,
            k=max_k,
        )

    k_eval = int(max(1, min(int(ndcg_k), P)))
    best_k = int(k_candidates[0])
    best_score = float("-inf")

    for k in k_candidates:
        ndcgs: list[float] = []

        for ts, neigh in nearest_full.items():
            neighbors = _normalize_neighbor_list(neigh)[:k]
            rr_opt = real_ranks_opt.get(str(ts))
            if not rr_opt:
                continue

            # valid neighbors only
            valid_neighbors: list[tuple[str, Optional[float], Dict[str, float]]] = []
            for v, d in neighbors:
                rr = real_ranks_train.get(str(v))
                if not rr:
                    continue
                ok = True
                for m in predictors:
                    rv = rr.get(m)
                    if rv is None or not np.isfinite(float(rv)):
                        ok = False
                        break
                if ok:
                    valid_neighbors.append((str(v), d, rr))

            weights = None
            if use_distance_weights and valid_neighbors:
                w = []
                for _vk, d, _rr in valid_neighbors:
                    dd = float(d) if isinstance(d, (int, float, np.floating)) else 0.0
                    w.append(1.0 / (eps + dd))
                sw = float(np.sum(w)) if len(w) else 0.0
                if sw > 0:
                    weights = [float(x / sw) for x in w]

            avg_ranks: Dict[str, float] = {}
            for m in predictors:
                vals = []
                for i, (_vk, _d, rr) in enumerate(valid_neighbors):
                    rv = float(rr[m])
                    if weights is None:
                        vals.append(rv)
                    else:
                        vals.append(rv * float(weights[i]))
                if vals:
                    avg_ranks[m] = float(np.sum(vals)) if weights is not None else float(np.mean(vals))
                else:
                    avg_ranks[m] = float(global_mean_rank.get(m, float(P)))

            # deterministic tie handling
            avg_ranks = _break_equal_rank_values_with_secondary(
                rank_values=avg_ranks,
                preferred_order=predictors,
                secondary_scores=mis_opt.get(str(ts), {}),
                eps=1e-6,
            )

            pred_scores = {m: -float(r) for m, r in avg_ranks.items()}  # lower rank -> higher score
            true_rel = {m: int(max(P - int(rr_opt.get(m, P)), 0)) for m in predictors}
            nd = _ndcg_from_scores(true_rel, pred_scores, k=k_eval)
            ndcgs.append(float(nd))

        score = float(np.mean(ndcgs)) if ndcgs else float("-inf")
        if score > best_score or (score == best_score and k < best_k):
            best_score = score
            best_k = int(k)

    return int(best_k)

def _random_search_lgbm_params(rng: np.random.RandomState, n_trials: int) -> list[Dict[str, Any]]:
    """Sample hyperparameter configurations for LightGBM.

    Kept close to previous setup, but expanded minimally to reduce underfitting risk:
      - smaller min_data_in_leaf values
      - smaller num_leaves options
      - max_depth search
    """
    grid = {
        "num_leaves": [7, 15, 31, 63, 79, 127],
        "max_depth": [-1, 3, 5, 7],
        "min_data_in_leaf": [1, 2, 5, 10, 20, 50, 100, 200],
        "feature_fraction": [0.5, 0.6, 0.8, 1.0],
        "bagging_fraction": [0.5, 0.6, 0.8, 1.0],
        "bagging_freq": [0, 1, 5],
        "lambda_l1": [0.0, 1e-3, 1e-2, 1e-1, 1.0],
        "lambda_l2": [0.0, 1e-3, 1e-2, 1e-1, 1.0],
        "learning_rate": [0.01, 0.05, 0.1],
    }
    keys = list(grid.keys())
    all_combos = list(itertools.product(*[grid[k] for k in keys]))
    rng.shuffle(all_combos)
    combos = all_combos[:min(int(n_trials), len(all_combos))]
    return [dict(zip(keys, vals)) for vals in combos]

def _build_lgbm_regression_dataset(*,
    pred_eval_split: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    X_split: pd.DataFrame,
    PREDICTOR_METRICS: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], list[str], Dict[str, Dict[str, float]]]:
    """
    Build a regression dataset for LightGBM with one target per predictor/method.

    Features
    --------
    Time-series features only.

    Targets
    -------
    Per method, a utility target derived from oracle composite ranks:
      utility = 1 - (rank - 1) / (P - 1)  in [0, 1] (higher is better)
    where rank is strict and ties are resolved by MIS, then preferred predictor order.
    """
    predictors = list((pred_eval_split or {}).keys())
    if not predictors or X_split is None or getattr(X_split, "empty", True):
        return pd.DataFrame(), {}, [], {}

    X_s = _sanitize_features_df(X_split).copy()
    X_s.index = X_s.index.map(str)

    rel_by_ts, predictors_rel = _relevance_from_pred_eval(
        pred_eval_split=pred_eval_split,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
        ts_keys=list(X_s.index),
    )

    if not predictors_rel:
        return pd.DataFrame(), {}, [], {}
    predictors = list(predictors_rel)

    # Convert relevance (rel = P - rank) to utility in [0, 1].
    P = len(predictors)
    if P <= 1:
        utility_by_ts: Dict[str, Dict[str, float]] = {
            str(ts): {str(p): 1.0 for p in predictors}
            for ts in rel_by_ts.keys()
        }
    else:
        denom = float(P - 1)
        utility_by_ts = {}
        for ts, rel_map in (rel_by_ts or {}).items():
            ts_key = str(ts)
            inner: Dict[str, float] = {}
            for p in predictors:
                rv = (rel_map or {}).get(p)
                try:
                    fv = float(rv)
                except Exception:
                    fv = 0.0
                if not np.isfinite(fv):
                    fv = 0.0
                uv = fv / denom
                if uv < 0.0:
                    uv = 0.0
                elif uv > 1.0:
                    uv = 1.0
                inner[str(p)] = float(uv)
            utility_by_ts[ts_key] = inner

    ts_keep = [str(ts) for ts in X_s.index if str(ts) in utility_by_ts]
    if not ts_keep:
        return pd.DataFrame(), {}, predictors, utility_by_ts

    X_out = X_s.loc[ts_keep].copy()

    y_by_method: Dict[str, np.ndarray] = {}
    for p in predictors:
        vals = []
        for ts in ts_keep:
            rv = utility_by_ts.get(str(ts), {}).get(p)
            try:
                fv = float(rv)
            except Exception:
                fv = 0.0
            if not np.isfinite(fv):
                fv = 0.0
            vals.append(fv)
        y_by_method[p] = np.asarray(vals, dtype=float)

    return X_out, y_by_method, predictors, utility_by_ts

def _fit_lgbm_regressors(*,
    X_train: pd.DataFrame,
    y_train_by_method: Dict[str, np.ndarray],
    predictors: list[str],
    X_eval: Optional[pd.DataFrame] = None,
    y_eval_by_method: Optional[Dict[str, np.ndarray]] = None,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
    early_stopping_rounds: int = 50,
) -> Optional[Dict[str, Any]]:
    """
    Fit one LightGBMRegressor per predictor/method.
    """
    lgb = _try_import_lightgbm()
    if lgb is None:
        return None

    if X_train is None or X_train.empty or not predictors:
        return None

    base_params: Dict[str, Any] = {
        "objective": "regression",
        "metric": "l2",
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "lambda_l1": 0.0,
        "lambda_l2": 0.0,
        "random_state": random_state,
        "n_jobs": 1,
    }
    if params:
        base_params.update(dict(params))

    Xtr = _sanitize_features_df(X_train).copy()
    train_cols = list(Xtr.columns)

    has_eval = (
        X_eval is not None
        and y_eval_by_method is not None
        and not getattr(X_eval, "empty", True)
    )
    Xev = None
    if has_eval:
        Xev = _sanitize_features_df(X_eval).reindex(columns=train_cols, fill_value=0.0)

    models: Dict[str, Any] = {}

    for p in predictors:
        y = y_train_by_method.get(p)
        if y is None:
            continue
        y = np.asarray(y, dtype=float)
        if y.size != len(Xtr):
            continue
        if y.size == 0:
            continue

        if not np.isfinite(y).any():
            continue

        reg = lgb.LGBMRegressor(**base_params)

        try:
            if has_eval and Xev is not None:
                y_ev = np.asarray((y_eval_by_method or {}).get(p, np.array([])), dtype=float)
                if y_ev.size == len(Xev) and y_ev.size > 0:
                    reg.fit(
                        Xtr,
                        y,
                        eval_set=[(Xev, y_ev)],
                        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
                    )
                else:
                    reg.fit(Xtr, y)
            else:
                reg.fit(Xtr, y)
        except Exception:
            continue

        models[p] = reg

    return models if models else None

def _predict_lgbm_scores(*,
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    predictors: list[str],
    train_cols: list[str],
) -> Dict[str, Dict[str, float]]:
    """
    Predict method scores for each test time series from per-method regressors.
    Returns {ts_key: {predictor: score}}.
    """
    if not models or X_test is None or X_test.empty or not predictors or not train_cols:
        return {}

    X_test_s = _sanitize_features_df(X_test).copy()
    X_test_s.index = X_test_s.index.map(str)
    X_test_s = X_test_s.reindex(columns=train_cols, fill_value=0.0)

    out_scores: Dict[str, Dict[str, float]] = {str(ts): {} for ts in X_test_s.index}
    fallback_low = float(-1e9)

    for p in predictors:
        mdl = models.get(p)
        if mdl is None:
            for ts in out_scores.keys():
                out_scores[ts][p] = fallback_low
            continue

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="X does not have valid feature names.*",
                    category=UserWarning,
                )
                vals = np.asarray(mdl.predict(X_test_s), dtype=float)
        except Exception:
            vals = np.full(shape=(len(X_test_s),), fill_value=fallback_low, dtype=float)

        if vals.size != len(X_test_s):
            vals = np.full(shape=(len(X_test_s),), fill_value=fallback_low, dtype=float)

        for i, ts in enumerate(X_test_s.index):
            v = float(vals[i])
            if not np.isfinite(v):
                v = fallback_low
            out_scores[str(ts)][p] = v

    return out_scores

def _build_lgbm_ranking_dataset(*,
    pred_eval_split: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    X_split: pd.DataFrame,
    PREDICTOR_METRICS: Dict[str, Any],
    predictors: Optional[list[str]] = None,
) -> Tuple[pd.DataFrame, np.ndarray, list[int], list[str], Dict[str, Dict[str, int]], list[str]]:
    """
    Build a listwise ranking dataset for LightGBMRanker.

    Each time series is one query/group and each predictor/method is a document.
    Features = time-series features + categorical method-id feature.
    Labels   = graded relevance derived from oracle strict ranks (higher is better).
    """
    if X_split is None or getattr(X_split, "empty", True) or not pred_eval_split:
        return pd.DataFrame(), np.asarray([], dtype=np.int32), [], [], {}, []

    X_s = _sanitize_features_df(X_split).copy()
    X_s.index = X_s.index.map(str)

    rel_by_ts_raw, predictors_rel = _relevance_from_pred_eval(
        pred_eval_split=pred_eval_split,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
        ts_keys=list(X_s.index),
    )

    if predictors is None:
        predictors_use = [str(p) for p in (predictors_rel or [])]
    else:
        predictors_use = [str(p) for p in predictors]

    if not predictors_use:
        return pd.DataFrame(), np.asarray([], dtype=np.int32), [], [], {}, []

    ts_keep = [str(ts) for ts in X_s.index if str(ts) in set(map(str, (rel_by_ts_raw or {}).keys()))]
    if not ts_keep:
        return pd.DataFrame(), np.asarray([], dtype=np.int32), [], predictors_use, {}, []

    # Normalize relevance dict and ensure complete method coverage per query.
    rel_by_ts: Dict[str, Dict[str, int]] = {}
    for ts in ts_keep:
        rm = (rel_by_ts_raw or {}).get(str(ts), {}) or {}
        inner: Dict[str, int] = {}
        for p in predictors_use:
            v = rm.get(p, 0)
            try:
                iv = int(np.rint(float(v)))
            except Exception:
                iv = 0
            if iv < 0:
                iv = 0
            inner[p] = int(iv)
        rel_by_ts[str(ts)] = inner

    X_base = X_s.loc[ts_keep].copy()
    P = len(predictors_use)
    n_q = len(ts_keep)

    # Repeat each query row for all methods and append method-id as categorical feature.
    X_rep = np.repeat(X_base.to_numpy(dtype=float), repeats=P, axis=0)
    method_ids = np.tile(np.arange(P, dtype=np.int32), n_q)
    X_rank = pd.DataFrame(
        np.hstack([X_rep, method_ids.reshape(-1, 1)]),
        columns=list(X_base.columns) + ["__method_id__"],
    )
    X_rank["__method_id__"] = pd.to_numeric(X_rank["__method_id__"], errors="coerce").fillna(0).astype(np.int32)

    y_list: list[int] = []
    for ts in ts_keep:
        rm = rel_by_ts.get(str(ts), {})
        for p in predictors_use:
            y_list.append(int(rm.get(p, 0)))
    y_rank = np.asarray(y_list, dtype=np.int32)

    group = [int(P)] * int(n_q)
    return X_rank, y_rank, group, predictors_use, rel_by_ts, ts_keep

def _fit_lgbm_ranker(*,
    X_train_rank: pd.DataFrame,
    y_train_rank: np.ndarray,
    group_train: list[int],
    X_eval_rank: Optional[pd.DataFrame] = None,
    y_eval_rank: Optional[np.ndarray] = None,
    group_eval: Optional[list[int]] = None,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
    early_stopping_rounds: int = 50,
    eval_at: int = 3,
) -> Optional[Any]:
    """
    Fit a single LightGBMRanker (listwise) over method candidates per series/query.
    """
    lgb = _try_import_lightgbm()
    if lgb is None:
        return None

    if X_train_rank is None or getattr(X_train_rank, "empty", True):
        return None
    if y_train_rank is None or len(y_train_rank) != len(X_train_rank):
        return None
    if not group_train or int(np.sum(group_train)) != int(len(X_train_rank)):
        return None

    Xtr = X_train_rank.copy()
    ytr = np.asarray(y_train_rank, dtype=np.int32)

    base_params: Dict[str, Any] = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "lambda_l1": 0.0,
        "lambda_l2": 0.0,
        "random_state": random_state,
        "n_jobs": 1,
    }
    if params:
        base_params.update(dict(params))

    ranker = lgb.LGBMRanker(**base_params)

    fit_kwargs: Dict[str, Any] = {
        "group": list(map(int, group_train)),
    }
    if "__method_id__" in Xtr.columns:
        fit_kwargs["categorical_feature"] = ["__method_id__"]

    has_eval = (
        X_eval_rank is not None
        and y_eval_rank is not None
        and group_eval is not None
        and not getattr(X_eval_rank, "empty", True)
        and len(y_eval_rank) == len(X_eval_rank)
        and len(group_eval) > 0
        and int(np.sum(group_eval)) == int(len(X_eval_rank))
    )

    try:
        if has_eval:
            Xev = X_eval_rank.copy()
            yev = np.asarray(y_eval_rank, dtype=np.int32)
            fit_kwargs.update({
                "eval_set": [(Xev, yev)],
                "eval_group": [list(map(int, group_eval))],
                "eval_at": [int(max(1, eval_at))],
                "callbacks": [lgb.early_stopping(int(max(1, early_stopping_rounds)), verbose=False)],
            })
        ranker.fit(Xtr, ytr, **fit_kwargs)
    except Exception:
        # Robust fallback without eval/early-stopping.
        try:
            fit_kwargs = {"group": list(map(int, group_train))}
            if "__method_id__" in Xtr.columns:
                fit_kwargs["categorical_feature"] = ["__method_id__"]
            ranker.fit(Xtr, ytr, **fit_kwargs)
        except Exception:
            return None

    return ranker

def _predict_lgbm_ranker_scores(*,
    ranker: Any,
    X_test: pd.DataFrame,
    predictors: list[str],
    train_cols: list[str],
) -> Dict[str, Dict[str, float]]:
    """
    Predict method scores for each test time series using one LightGBMRanker.
    Returns {ts_key: {predictor: score}}.
    """
    if ranker is None or X_test is None or getattr(X_test, "empty", True) or not predictors or not train_cols:
        return {}

    X_ts = _sanitize_features_df(X_test).copy()
    X_ts.index = X_ts.index.map(str)
    if X_ts.empty:
        return {}

    predictors_use = [str(p) for p in predictors]
    P = len(predictors_use)
    n_q = len(X_ts.index)

    X_rep = np.repeat(X_ts.to_numpy(dtype=float), repeats=P, axis=0)
    method_ids = np.tile(np.arange(P, dtype=np.int32), n_q)

    X_rank = pd.DataFrame(
        np.hstack([X_rep, method_ids.reshape(-1, 1)]),
        columns=list(X_ts.columns) + ["__method_id__"],
    )
    X_rank["__method_id__"] = pd.to_numeric(X_rank["__method_id__"], errors="coerce").fillna(0).astype(np.int32)

    X_rank = X_rank.reindex(columns=train_cols, fill_value=0.0)
    if "__method_id__" in X_rank.columns:
        X_rank["__method_id__"] = pd.to_numeric(X_rank["__method_id__"], errors="coerce").fillna(0).astype(np.int32)

    fallback_low = float(-1e9)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                    "ignore",
                    message="X does not have valid feature names.*",
                    category=UserWarning,
                )
            pred_vals = np.asarray(ranker.predict(X_rank), dtype=float)
    except Exception:
        pred_vals = np.full(shape=(len(X_rank),), fill_value=fallback_low, dtype=float)

    if pred_vals.size != len(X_rank):
        pred_vals = np.full(shape=(len(X_rank),), fill_value=fallback_low, dtype=float)

    out: Dict[str, Dict[str, float]] = {}
    pos = 0
    for ts in X_ts.index:
        ts_key = str(ts)
        inner: Dict[str, float] = {}
        for m in predictors_use:
            v = float(pred_vals[pos]) if pos < pred_vals.size else fallback_low
            if not np.isfinite(v):
                v = fallback_low
            inner[m] = float(v)
            pos += 1
        out[ts_key] = inner
    return out

def _collect_lgbm_ranker_score_debug(*,
    score_map_by_ts: Dict[str, Dict[str, float]],
    predictors: list[str],
    best_map: Optional[Dict[str, str]] = None,
    fallback_low: float = -1e9,
) -> Dict[str, Any]:
    """Collect lightweight debug stats for ranker score outputs."""
    predictors_use = [str(p) for p in (predictors or [])]
    n_ts = int(len(score_map_by_ts or {}))

    per_predictor_vals: Dict[str, list[float]] = {p: [] for p in predictors_use}
    per_predictor_fallback: Dict[str, int] = {p: 0 for p in predictors_use}
    n_ts_all_fallback = 0
    n_ts_top_tie = 0
    top_tie_size_hist: Dict[str, int] = {}

    for _ts_key, sc in (score_map_by_ts or {}).items():
        vals_this_ts: list[tuple[str, float]] = []
        is_all_fallback = True

        for p in predictors_use:
            v_raw = (sc or {}).get(p)
            try:
                v = float(v_raw)
            except Exception:
                v = float(fallback_low)
            if not np.isfinite(v):
                v = float(fallback_low)

            per_predictor_vals[p].append(v)
            if v == float(fallback_low):
                per_predictor_fallback[p] += 1
            else:
                is_all_fallback = False
            vals_this_ts.append((p, v))

        if is_all_fallback:
            n_ts_all_fallback += 1

        if vals_this_ts:
            max_v = max(v for _, v in vals_this_ts)
            tie = [p for p, v in vals_this_ts if v == max_v]
            if len(tie) > 1:
                n_ts_top_tie += 1
                kk = str(len(tie))
                top_tie_size_hist[kk] = int(top_tie_size_hist.get(kk, 0) + 1)

    per_predictor_summary: Dict[str, Dict[str, Any]] = {}
    for p in predictors_use:
        arr = np.asarray(per_predictor_vals.get(p, []), dtype=float)
        finite = arr[np.isfinite(arr)] if arr.size else np.asarray([], dtype=float)
        per_predictor_summary[p] = {
            "mean": float(np.mean(finite)) if finite.size else None,
            "std": float(np.std(finite)) if finite.size else None,
            "min": float(np.min(finite)) if finite.size else None,
            "max": float(np.max(finite)) if finite.size else None,
            "fallback_count": int(per_predictor_fallback.get(p, 0)),
            "fallback_frac": (float(per_predictor_fallback.get(p, 0)) / float(n_ts)) if n_ts > 0 else None,
        }

    dist_abs: Dict[str, int] = {}
    dist_frac: Dict[str, float] = {}
    if best_map:
        total = int(len(best_map))
        for p in predictors_use:
            c = int(sum(1 for _ts, bm in best_map.items() if str(bm) == p))
            dist_abs[p] = c
            dist_frac[p] = (float(c) / float(total)) if total > 0 else 0.0

    return {
        "n_series": n_ts,
        "n_series_all_fallback": int(n_ts_all_fallback),
        "frac_series_all_fallback": (float(n_ts_all_fallback) / float(n_ts)) if n_ts > 0 else None,
        "n_series_top_tie": int(n_ts_top_tie),
        "frac_series_top_tie": (float(n_ts_top_tie) / float(n_ts)) if n_ts > 0 else None,
        "top_tie_size_hist": {str(k): int(v) for k, v in sorted(top_tie_size_hist.items(), key=lambda kv: int(kv[0]))},
        "per_predictor_score_summary": per_predictor_summary,
        "predicted_best_distribution_abs": dist_abs,
        "predicted_best_distribution_frac": dist_frac,
    }

def compute_best_method_lightgbm_for_test(*,
    X_val: Optional[pd.DataFrame] = None,
    pred_eval_val: Optional[Dict[str, Dict[str, Dict[str, Dict[str, float]]]]] = None,
    X_test: Optional[pd.DataFrame] = None,
    best_method_test: Optional[Dict[str, str]] = None,
    pred_eval_test: Optional[Dict[str, Dict[str, Dict[str, Dict[str, float]]]]] = None,
    PREDICTOR_METRICS: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
    ndcg_k: int = 3,
    **kwargs,
) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, Any]]:
    """
    Train one LightGBMRanker-based selector and predict the best method for test.

    Implemented behavior:
    - Hyperparameter tuning on val-train / val-opt with NDCG@k
    - Search space extended minimally (incl. small leaves + max_depth)
    - Objective candidates: lambdarank and rank_xendcg
    - Final refit on full validation split with best config before test inference

    Tie-breaking for predicted best method:
      1) lowest MIS on test pred_eval (secondary)
      2) preferred predictor order
    """
    # Backward-compatible aliases for older/newer call sites.
    if X_val is None:
        X_val = kwargs.get("X_val_features", kwargs.get("X_val_df", kwargs.get("X_val_data")))
    if pred_eval_val is None:
        pred_eval_val = kwargs.get("pred_eval_validation", kwargs.get("pred_eval_val_split"))
    if X_test is None:
        X_test = kwargs.get("X_test_features", kwargs.get("X_test_df", kwargs.get("X_test_data")))
    if best_method_test is None:
        best_method_test = kwargs.get("best_method_oracle_test", kwargs.get("oracle_best_method_test"))
    if pred_eval_test is None:
        pred_eval_test = kwargs.get("pred_eval_testing", kwargs.get("pred_eval_test_split"))
    if PREDICTOR_METRICS is None:
        PREDICTOR_METRICS = (
            kwargs.get("predictor_metrics")
            or kwargs.get("PRED_METRICS")
            or kwargs.get("pred_metrics")
        )

    # Keep robust defaults.
    pred_eval_val = pred_eval_val or {}
    pred_eval_test = pred_eval_test or {}
    best_method_test = best_method_test or {}
    PREDICTOR_METRICS = PREDICTOR_METRICS or {}

    lgb = _try_import_lightgbm()
    if lgb is None:
        return {}, {"error": "lightgbm_not_available"}, {"error": "lightgbm_not_available"}

    if X_val is None or X_val.empty or not pred_eval_val:
        return {}, {"error": "no_validation_data"}, {"error": "no_validation_data"}

    val_train_keys, val_opt_keys = _split_ts_keys_by_split_index(list(X_val.index), train_frac=2.0/3.0)

    X_val_s = _sanitize_features_df(X_val).copy()
    X_val_s.index = X_val_s.index.map(str)

    X_val_train_ts = X_val_s.loc[[k for k in val_train_keys if k in set(X_val_s.index)]]
    X_val_opt_ts = X_val_s.loc[[k for k in val_opt_keys if k in set(X_val_s.index)]]

    pred_eval_val_train = _filter_pred_eval_by_ts(pred_eval_val, val_train_keys)
    pred_eval_val_opt = _filter_pred_eval_by_ts(pred_eval_val, val_opt_keys)

    X_tr_rank, y_tr_rank, group_tr, predictors, _true_rel_train, _ts_train = _build_lgbm_ranking_dataset(
        pred_eval_split=pred_eval_val_train,
        X_split=X_val_train_ts,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
        predictors=None,
    )
    if X_tr_rank.empty or y_tr_rank.size == 0 or not predictors or not group_tr:
        return {}, {"error": "no_training_data"}, {"error": "no_training_data"}

    X_ev_rank, y_ev_rank, group_ev, predictors_ev, true_rel_opt, _ts_opt = _build_lgbm_ranking_dataset(
        pred_eval_split=pred_eval_val_opt,
        X_split=X_val_opt_ts,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
        predictors=predictors,
    )

    has_eval = (
        (X_ev_rank is not None)
        and (not getattr(X_ev_rank, "empty", True))
        and (y_ev_rank is not None)
        and (len(y_ev_rank) == len(X_ev_rank))
        and bool(true_rel_opt)
        and bool(group_ev)
        and (int(np.sum(group_ev)) == int(len(X_ev_rank)))
        and (predictors_ev == predictors)
    )

    rng = np.random.RandomState(int(random_state))
    param_trials = _random_search_lgbm_params(rng, n_trials=30) if has_eval else [None]
    objective_trials = ["lambdarank", "rank_xendcg"]

    k_eval = int(max(1, min(int(ndcg_k), len(predictors))))

    best_score = float("-inf")
    best_ranker: Optional[Any] = None
    best_params: Optional[Dict[str, Any]] = None
    best_objective: Optional[str] = None

    trial_count = 0
    fit_success_count = 0
    trial_log: list[Dict[str, Any]] = []

    for params in param_trials:
        for obj in objective_trials:
            trial_count += 1
            p_use = dict(params or {})
            p_use["objective"] = str(obj)

            ranker = _fit_lgbm_ranker(
                X_train_rank=X_tr_rank,
                y_train_rank=y_tr_rank,
                group_train=group_tr,
                X_eval_rank=(X_ev_rank if has_eval else None),
                y_eval_rank=(y_ev_rank if has_eval else None),
                group_eval=(group_ev if has_eval else None),
                params=p_use,
                random_state=random_state,
                early_stopping_rounds=50,
                eval_at=k_eval,
            )
            if ranker is None:
                trial_log.append({"objective": obj, "params": p_use, "fit_ok": False, "score": None})
                continue

            fit_success_count += 1

            if has_eval:
                score_map_opt = _predict_lgbm_ranker_scores(
                    ranker=ranker,
                    X_test=X_val_opt_ts,
                    predictors=predictors,
                    train_cols=list(X_tr_rank.columns),
                )
                ndcgs = []
                for ts_key, scores in (score_map_opt or {}).items():
                    rel_true = true_rel_opt.get(str(ts_key))
                    if rel_true is None or not scores:
                        continue
                    ndcgs.append(_ndcg_from_scores(rel_true, scores, k=k_eval))
                score = float(np.mean(ndcgs)) if ndcgs else float("-inf")
            else:
                score = 0.0

            trial_log.append({"objective": obj, "params": p_use, "fit_ok": True, "score": float(score)})

            if (best_ranker is None) or (score > best_score):
                best_score = float(score)
                best_ranker = ranker
                best_params = dict(p_use)
                best_objective = str(obj)

    if best_ranker is None or best_params is None:
        return {}, {"error": "ranker_fit_failed"}, {"error": "ranker_fit_failed"}

    # Final refit on FULL validation data with best config
    X_full_rank, y_full_rank, group_full, predictors_full, _true_rel_full, ts_full = _build_lgbm_ranking_dataset(
        pred_eval_split=pred_eval_val,
        X_split=X_val_s,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
        predictors=predictors,
    )

    final_ranker = None
    refit_full_ok = False
    train_cols_used = list(X_tr_rank.columns)

    if (
        X_full_rank is not None
        and not getattr(X_full_rank, "empty", True)
        and y_full_rank is not None
        and len(y_full_rank) == len(X_full_rank)
        and group_full
        and int(np.sum(group_full)) == int(len(X_full_rank))
        and predictors_full == predictors
    ):
        final_ranker = _fit_lgbm_ranker(
            X_train_rank=X_full_rank,
            y_train_rank=y_full_rank,
            group_train=group_full,
            X_eval_rank=None,
            y_eval_rank=None,
            group_eval=None,
            params=best_params,
            random_state=random_state,
            early_stopping_rounds=50,
            eval_at=k_eval,
        )
        if final_ranker is not None:
            refit_full_ok = True
            train_cols_used = list(X_full_rank.columns)

    if final_ranker is None:
        final_ranker = best_ranker

    score_map_by_ts = _predict_lgbm_ranker_scores(
        ranker=final_ranker,
        X_test=X_test,
        predictors=predictors,
        train_cols=train_cols_used,
    )

    mis_secondary_test = _build_mis_secondary_by_ts(pred_eval_test)

    best_map: Dict[str, str] = {}
    for ts_key, scores in score_map_by_ts.items():
        if not scores:
            continue
        ts_key = str(ts_key)
        bm = _select_best_key_with_ties(
            scores,
            preferred_order=predictors,
            secondary_scores=mis_secondary_test.get(ts_key, {}),
            secondary_lower_better=True,
        )
        if bm is not None:
            best_map[ts_key] = bm

    oracle_best_method_test = _oracle_best_method_from_pred_eval(
        pred_eval_split=pred_eval_test,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
    )
    eval_dict = compute_best_method_eval_from_scores(
        score_map_by_ts=score_map_by_ts,
        best_method_test=oracle_best_method_test,
        mis_secondary_by_ts=mis_secondary_test,
        preferred_order=predictors,
    )
    rank_dev = compute_rank_deviation_from_scores(
        score_map_by_ts=score_map_by_ts,
        pred_eval_test=pred_eval_test,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
    )

    # Debug stats to diagnose winner-collapse / fallback behavior.
    y_full_arr = np.asarray(y_full_rank, dtype=np.int32) if y_full_rank is not None else np.asarray([], dtype=np.int32)
    y_hist: Dict[str, int] = {}
    if y_full_arr.size:
        uniq, cnt = np.unique(y_full_arr, return_counts=True)
        y_hist = {str(int(u)): int(c) for u, c in zip(uniq, cnt)}

    score_debug = _collect_lgbm_ranker_score_debug(
        score_map_by_ts=score_map_by_ts,
        predictors=predictors,
        best_map=best_map,
        fallback_low=-1e9,
    )

    debug_stats = {
        "tuning": {
            "has_eval": bool(has_eval),
            "k_eval": int(k_eval),
            "param_trials": int(len(param_trials)),
            "objective_trials": list(objective_trials),
            "trial_count": int(trial_count),
            "fit_success_count": int(fit_success_count),
            "best_score_mean_ndcg": float(best_score) if np.isfinite(best_score) else None,
            "best_objective": best_objective,
            "best_params": dict(best_params or {}),
            "top_trials": sorted(
                [t for t in trial_log if t.get("fit_ok") and t.get("score") is not None],
                key=lambda d: float(d.get("score", float("-inf"))),
                reverse=True,
            )[:5],
        },
        "refit_full_validation": {
            "used": bool(refit_full_ok),
            "n_queries_train_subset": int(len(group_tr)),
            "n_queries_full_val": int(len(group_full)) if group_full else 0,
            "docs_train_subset": int(np.sum(group_tr)) if group_tr else 0,
            "docs_full_val": int(np.sum(group_full)) if group_full else 0,
            "label_hist_full_val": y_hist,
            "n_ts_full_val_with_rel": int(len(ts_full)) if ts_full is not None else 0,
            "n_ts_full_val_with_features": int(len(X_val_s.index)) if X_val_s is not None else 0,
        },
        "prediction": score_debug,
    }

    if isinstance(eval_dict, dict):
        eval_dict.setdefault("debug", debug_stats)

    try:
        dist = (score_debug or {}).get("predicted_best_distribution_frac", {})
        dist_txt = ", ".join([f"{k}:{v:.2f}" for k, v in sorted(dist.items(), key=lambda kv: kv[0])]) if dist else "-"
        # print(
        #     "[LGBMRanker debug] "
        #     f"best_objective={best_objective}, best_ndcg={best_score:.4f}, "
        #     f"refit_full_val={refit_full_ok}, "
        #     f"all_fallback_frac={(score_debug or {}).get('frac_series_all_fallback')}, "
        #     f"top_tie_frac={(score_debug or {}).get('frac_series_top_tie')}, "
        #     f"best_dist={dist_txt}"
        # )
    except Exception:
        pass

    return best_map, eval_dict, rank_dev

def compute_best_method_eval_from_scores(*,

    score_map_by_ts: Dict[str, Dict[str, float]],
    best_method_test: Dict[str, str],
    mis_secondary_by_ts: Optional[Dict[str, Dict[str, float]]] = None,
    preferred_order: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a score-based best-method selector against the oracle best_method_test.

    Tie-breaking in predicted ranking:
      1) lower MIS (if provided)
      2) preferred order
    """
    by_ts: Dict[str, Any] = {}
    n_test = 0
    top1_hits = 0
    mrr_sum = 0.0
    hit_at_k_counts = {1: 0, 3: 0, 5: 0}

    for ts_key, scores in score_map_by_ts.items():
        ts_key = str(ts_key)
        actual = best_method_test.get(ts_key)
        if actual is None:
            continue

        pref = list(preferred_order) if preferred_order is not None else list(scores.keys())
        ranked = _sort_scores_by_preferred_order(
            scores,
            preferred_order=pref,
            secondary_scores=(mis_secondary_by_ts or {}).get(ts_key, {}),
            secondary_lower_better=True,
        )

        detailed = []
        first_match_rank = None
        for rank, (pred_name, score) in enumerate(ranked, start=1):
            agree = (pred_name == actual)
            detailed.append({
                "predictor": pred_name,
                "rank": rank,
                "score": float(score),
                "agree": bool(agree),
            })
            if agree and first_match_rank is None:
                first_match_rank = rank

        top1_agree = detailed[0]["agree"] if detailed else False
        rr = 1.0 / first_match_rank if isinstance(first_match_rank, int) and first_match_rank > 0 else 0.0

        n_test += 1
        if top1_agree:
            top1_hits += 1
        if rr > 0:
            mrr_sum += rr
        for K in hit_at_k_counts.keys():
            if any(d["agree"] for d in detailed[:K]):
                hit_at_k_counts[K] += 1

        by_ts[ts_key] = {
            "actual": actual,
            "predicted_ranking": detailed,
            "top1_agree": bool(top1_agree),
            "first_match_rank": first_match_rank,
        }

    summary = {
        "n_test": n_test,
        "top1_accuracy": (top1_hits / n_test) if n_test else None,
        "mrr": (mrr_sum / n_test) if n_test else None,
        "hit_at_k": {str(k): (v / n_test) if n_test else None for k, v in hit_at_k_counts.items()},
    }

    return {"by_ts": by_ts, "summary": summary}

def compute_rank_deviation_from_scores(*,
    score_map_by_ts: Dict[str, Dict[str, float]],
    pred_eval_test: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    PREDICTOR_METRICS: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare predicted ranks from score_map_by_ts to real composite ranks from pred_eval_test.
    Returns a dict with per-series ranks and a histogram over integer deviations (pred − real).

    Tie policy (for ACTUAL and PREDICTED ranks):
      1) lowest MIS
      2) preferred order
    """
    predictors = list(pred_eval_test.keys())
    P = len(predictors)
    if not predictors:
        return {"per_ts": {"real_ranks": {}, "pred_ranks": {}, "deviations": {}}, "hist_int": {}}

    comp_test = _composite_scores_per_ts(pred_eval_test, PREDICTOR_METRICS)
    mis_secondary_by_ts = _build_mis_secondary_by_ts(pred_eval_test)

    real_ranks_test = {
        str(ts): _strict_ranks_from_scores(
            scores=scores,
            preferred_order=predictors,
            secondary_scores=mis_secondary_by_ts.get(str(ts), {}),
            lower_secondary_better=True,
        )
        for ts, scores in comp_test.items()
    }

    real_best_method_by_ts: Dict[str, str] = {}
    for ts, scores in comp_test.items():
        bm = _select_best_key_with_ties(
            scores,
            preferred_order=predictors,
            secondary_scores=mis_secondary_by_ts.get(str(ts), {}),
            secondary_lower_better=True,
        )
        if bm is not None:
            real_best_method_by_ts[str(ts)] = bm

    pred_ranks_by_ts: Dict[str, Dict[str, float]] = {}
    for ts, scores in score_map_by_ts.items():
        s = {p: float(scores.get(p, float("-inf"))) for p in predictors}
        pred_ranks_by_ts[str(ts)] = _strict_ranks_from_scores(
            scores=s,
            preferred_order=predictors,
            secondary_scores=mis_secondary_by_ts.get(str(ts), {}),
            lower_secondary_better=True,
        )

    devs_per_ts: Dict[str, Dict[str, float]] = {}
    from collections import defaultdict as _dd
    hist_int = _dd(int)

    default_rank = float(P)
    for ts, real_ranks in real_ranks_test.items():
        predr = pred_ranks_by_ts.get(str(ts), {})
        inner: Dict[str, float] = {}
        for m in predictors:
            r_real = real_ranks.get(m)
            if r_real is None:
                continue
            r_pred = float(predr.get(m, default_rank))
            dev = r_pred - float(r_real)
            inner[m] = dev
            hist_int[str(int(np.rint(dev)))] += 1
        devs_per_ts[str(ts)] = inner

    full_hist = {str(k): int(hist_int.get(str(k), 0)) for k in range(-(P - 1), (P - 1) + 1)}
    return {
        "per_ts": {
            "real_ranks": real_ranks_test,
            "pred_ranks": pred_ranks_by_ts,
            "deviations": devs_per_ts,
            "real_best_method": real_best_method_by_ts,
        },
        "hist_int": full_hist,
    }

def _oracle_best_method_from_pred_eval(*,
    pred_eval_split: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    PREDICTOR_METRICS: Dict[str, Any],
) -> Dict[str, str]:
    """
    Backward-compatible oracle wrapper.
    Actual best-method logic is centralized in compute_actual_best_method_from_pred_eval().
    """
    return compute_actual_best_method_from_pred_eval(
        pred_eval_split=pred_eval_split,
        PREDICTOR_METRICS=PREDICTOR_METRICS,
        ts_names=None,
    )

def _rank_average(arr):
    import numpy as _np
    arr = _np.asarray(arr, dtype=float)
    n = arr.size
    if n == 0:
        return arr
    order = _np.argsort(arr, kind="mergesort")
    ranks = _np.empty(n, dtype=float)
    ranks[order] = _np.arange(1, n + 1, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        if j > i:
            avg = (i + j + 2) / 2.0
            ranks[i:j+1] = avg
        i = j + 1
    return ranks

def _fisher_ci(r, n_eff, alpha=0.05):
    import math
    if r is None or not isinstance(r, float):
        return [None, None]
    if n_eff is None or n_eff < 4:
        return [None, None]
    r = max(min(r, 0.999999), -0.999999)
    z = 0.5 * math.log((1 + r) / (1 - r))
    se = 1.0 / math.sqrt(max(n_eff - 3.0, 1.0))
    zcrit = 1.959963984540054
    lo = z - zcrit * se
    hi = z + zcrit * se
    rlo = (math.exp(2*lo) - 1) / (math.exp(2*lo) + 1)
    rhi = (math.exp(2*hi) - 1) / (math.exp(2*hi) + 1)
    return [float(rlo), float(rhi)]

def _spearman_rho_p(x, y):
    """
    Return dict with rho, pvalue, n, ci95 and meta (engine, sided, method).
    Two-sided by default.
    """
    import numpy as _np, math
    x = _np.asarray(x, dtype=float); y = _np.asarray(y, dtype=float)
    mask = _np.isfinite(x) & _np.isfinite(y)
    x = x[mask]; y = y[mask]
    n = int(x.size)
    if n < 3:
        return {"rho": None, "pvalue": None, "n": n, "ci95": [None, None], "engine": None, "sided": "two-sided", "method": "spearman", "tie_handling": "average", "nan_policy": "pairwise_complete"}
    try:
        from scipy.stats import spearmanr  # type: ignore
        res = spearmanr(x, y, alternative="two-sided")
        rho = np.around(float(res.correlation), 2) if res.correlation is not None else None
        p = float(res.pvalue) if res.pvalue is not None else None
        ci = _fisher_ci(rho if rho is not None else 0.0, n)
        return {"rho": rho, "pvalue": p, "n": n, "ci95": ci, "engine": "scipy", "sided": "two-sided", "method": "spearman", "tie_handling": "average", "nan_policy": "pairwise_complete"}
    except Exception:
        rx = _rank_average(x); ry = _rank_average(y)
        rx_m = rx - rx.mean(); ry_m = ry - ry.mean()
        num = float((rx_m * ry_m).sum())
        den = float(_np.sqrt((rx_m**2).sum() * (ry_m**2).sum()))
        rho = np.around((num / den), 2) if den > 0 else 0.0
        z = 0.5 * math.log((1 + rho) / (1 - rho)) if abs(rho) < 1 else float("inf")
        se = 1.0 / math.sqrt(max(n - 3.0, 1.0))
        zscore = z / se if se > 0 else float("inf")
        try:
            from math import erf, sqrt
            def norm_cdf(t): return 0.5 * (1.0 + erf(t / sqrt(2.0)))
            p = 2.0 * (1.0 - norm_cdf(abs(zscore)))
        except Exception:
            p = float("nan")
        ci = _fisher_ci(rho, n)
        return {"rho": float(rho), "pvalue": float(p), "n": n, "ci95": ci, "engine": "fallback", "sided": "two-sided", "method": "spearman", "tie_handling": "average", "nan_policy": "pairwise_complete"}

def _partial_spearman_rank_resid(x, y, Z, ridge_alpha: float = 1e-6):
    """
    Partial Spearman via rank-residualization with ridge regularization.
    - Rank x, y, Z (average ties)
    - Regress rx ~ [1, RZ] and ry ~ [1, RZ] using ridge
    - Pearson corr(ex, ey)
    Robust to missing values in Z:
      * If listwise-complete n >= 3 → standard computation.
      * Else: median-impute Z columns (on rows where x & y are finite), drop all-NaN columns.
    Returns dict with rho, pvalue, n, ci95, controls_k and meta.
    """
    import numpy as _np, math

    x = _np.asarray(x, dtype=float); y = _np.asarray(y, dtype=float)

    mask_xy = _np.isfinite(x) & _np.isfinite(y)
    x = x[mask_xy]; y = y[mask_xy]
    if Z is not None and len(Z) > 0:
        Z = _np.asarray(Z, dtype=float)
        Z = Z[mask_xy]

    n0 = int(x.size)
    if n0 < 3:
        return {"rho": None, "pvalue": None, "n": n0, "ci95": [None, None], "engine": None, "sided": "two-sided",
                "method": "partial_spearman", "controls_k": int(Z.shape[1]) if isinstance(Z, _np.ndarray) else 0,
                "tie_handling": "average", "nan_policy": "xy_pairwise"}

    if Z is None or (isinstance(Z, _np.ndarray) and (Z.ndim != 2 or Z.shape[1] == 0)):
        return _spearman_rho_p(x, y)

    mask_controls = _np.isfinite(Z).all(axis=1)
    if int(mask_controls.sum()) >= 3:
        x = x[mask_controls]; y = y[mask_controls]; Z_used = Z[mask_controls]
        nan_policy_used = "listwise_complete"
    else:
        Z_used = Z.copy()
        col_medians = _np.nanmedian(Z_used, axis=0)
        keep_cols = _np.isfinite(col_medians)
        if keep_cols.any():
            Z_used = Z_used[:, keep_cols]
            col_medians = col_medians[keep_cols]
            inds = _np.where(~_np.isfinite(Z_used))
            if inds[0].size > 0:
                Z_used[inds] = _np.take(col_medians, inds[1])
            nan_policy_used = "controls_median_impute_on_xy_finite"
        else:
            return _spearman_rho_p(x, y)

    n = int(x.size)
    k = int(Z_used.shape[1]) if isinstance(Z_used, _np.ndarray) and Z_used.ndim == 2 else 0
    if n < 3:
        return {"rho": None, "pvalue": None, "n": n, "ci95": [None, None], "engine": None, "sided": "two-sided",
                "method": "partial_spearman", "controls_k": k, "tie_handling": "average", "nan_policy": nan_policy_used}

    rx = _rank_average(x); ry = _rank_average(y)
    if k > 0:
        RZ = _np.column_stack([_rank_average(Z_used[:, j]) for j in range(k)])
        Xd = _np.column_stack([_np.ones(n), RZ])
    else:
        RZ = _np.empty((n, 0))
        Xd = _np.ones((n, 1))

    def _ridge_resid(r, lam=ridge_alpha):
        XtX = Xd.T @ Xd
        I = _np.eye(XtX.shape[0], dtype=float)
        try:
            beta = _np.linalg.solve(XtX + lam * I, Xd.T @ r)
        except _np.linalg.LinAlgError:
            beta = _np.linalg.pinv(XtX + lam * I) @ (Xd.T @ r)
        return r - Xd @ beta

    ex = _ridge_resid(rx)
    ey = _ridge_resid(ry)

    ex_m = ex - ex.mean(); ey_m = ey - ey.mean()
    num = float((ex_m * ey_m).sum())
    den = float(_np.sqrt((ex_m**2).sum() * (ey_m**2).sum()))
    r = (num / den) if den > 0 else 0.0

    df_eff = max(n - min(k, n-2) - 3, 1)
    z = 0.5 * math.log((1 + r) / (1 - r)) if abs(r) < 1 else float("inf")
    se = 1.0 / math.sqrt(df_eff)
    zscore = z / se if se > 0 else float("inf")
    try:
        from math import erf, sqrt
        def norm_cdf(t): return 0.5 * (1.0 + erf(t / sqrt(2.0)))
        p = 2.0 * (1.0 - norm_cdf(abs(zscore)))
    except Exception:
        p = float("nan")
    ci = _fisher_ci(float(r), n_eff=(df_eff + 3))

    return {"rho": float(r), "pvalue": float(p), "n": int(n), "ci95": ci, "engine": "ridge",
            "sided": "two-sided", "method": "partial_spearman", "controls_k": k, "tie_handling": "average",
            "nan_policy": nan_policy_used}

def compute_associations_for_split(
    fc_eval: Dict[str, Dict[str, float]],
    pred_eval: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    features_df: "pd.DataFrame"
) -> Dict[str, Any]:
    """
    Compute Spearman and partial Spearman associations with minimized pandas overhead.
    Uses pre-aligned numpy arrays and avoids repeated DataFrame reindexing and copying.

    Aggregated Spearman results are added without changing existing keys and always aggregate raw values
    timestamp-wise first, then compute Spearman on the aggregated series.

    In "pred_eval_vs_features":
      - Mean over fc metrics per predictor/feat/pred_metric is stored at ["__agg_fc__"].
      - Mean over predictors per feat/pred_metric and per fc_metric is stored under ["__agg_pred__"][fc_metric].
      - Mean over both predictors and fc metrics per feat/pred_metric is stored at ["__agg_fc_pred__"].

    In "pred_eval_vs_fc_eval":
      - Mean over predictors per pred_metric and per fc_metric is stored at top-level ["__agg_pred__"][pred_metric][fc_metric].
    """
    import numpy as _np

    def _to_float_scalar(v: Any) -> float:
        """
        Robust conversion of potentially nested/non-scalar values to a numeric scalar.
        If multiple numeric values are present, their mean is used.
        Returns np.nan if no finite numeric value can be extracted.
        """
        if v is None:
            return _np.nan

        if isinstance(v, (int, float, _np.integer, _np.floating)):
            try:
                f = float(v)
                return f if _np.isfinite(f) else _np.nan
            except Exception:
                return _np.nan

        if isinstance(v, dict):
            # Prefer common scalar keys first.
            for k in ("mean", "value", "median", "score", "x_pred"):
                if k in v:
                    return _to_float_scalar(v.get(k))

            # Single-value dict -> recurse into the value.
            if len(v) == 1:
                try:
                    return _to_float_scalar(next(iter(v.values())))
                except Exception:
                    return _np.nan

            # Multi-value dict -> mean of finite extracted values.
            vals = [_to_float_scalar(x) for x in v.values()]
            arr = _np.asarray(vals, dtype=float)
            arr = arr[_np.isfinite(arr)]
            return float(_np.mean(arr)) if arr.size else _np.nan

        if isinstance(v, (pd.Series, pd.Index, _np.ndarray, list, tuple, set)):
            try:
                if isinstance(v, set):
                    seq = list(v)
                else:
                    seq = v
                arr_obj = _np.asarray(seq, dtype=object).reshape(-1)
            except Exception:
                return _np.nan

            if arr_obj.size == 0:
                return _np.nan

            vals = [_to_float_scalar(x) for x in arr_obj.tolist()]
            arr = _np.asarray(vals, dtype=float)
            arr = arr[_np.isfinite(arr)]
            if arr.size == 0:
                return _np.nan
            if arr.size == 1:
                return float(arr[0])
            return float(_np.mean(arr))

        try:
            f = float(v)
            return f if _np.isfinite(f) else _np.nan
        except Exception:
            return _np.nan

    def _map_to_float_dict(d: Dict[Any, Any]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for k, v in (d or {}).items():
            out[str(k)] = _to_float_scalar(v)
        return out

    def _aligned_array_from_map(x_map: Dict[str, Any]) -> _np.ndarray:
        if idx_str:
            return _np.array([_to_float_scalar(x_map.get(k)) for k in idx_str], dtype=float)
        return _np.array([_to_float_scalar(v) for v in (x_map or {}).values()], dtype=float)

    if isinstance(features_df, pd.DataFrame):
        Xs = features_df.copy()
        Xs.index = Xs.index.map(str)
        idx_str = list(Xs.index)
        features = list(Xs.columns)
        F = Xs.to_numpy(dtype=float, copy=False)
        feat_index = {f: j for j, f in enumerate(features)}
        controls_by_feat = {f: [c for c in features if c != f] for f in features}
    else:
        Xs = None
        idx_str = []
        features = []
        F = np.empty((0, 0))
        feat_index = {}
        controls_by_feat = {}

    def _collect_fc_metrics_from_pred_eval(pe: Dict) -> set:
        s = set()
        for _predictor, pm_map in (pe or {}).items():
            for _pred_metric, inner1 in (pm_map or {}).items():
                s.update(map(str, (inner1 or {}).keys()))
        return s

    pred_fc_metrics = _collect_fc_metrics_from_pred_eval(pred_eval)
    fc_eval_norm: Dict[str, Dict[str, float]] = {}
    if fc_eval:
        outer = set(map(str, fc_eval.keys()))
        if len(outer & pred_fc_metrics) > 0:
            for m, ts_map in fc_eval.items():
                fc_eval_norm[str(m)] = _map_to_float_dict(ts_map or {})
        else:
            tmp: Dict[str, Dict[str, float]] = {}
            for ts, m_map in fc_eval.items():
                for m, val in (m_map or {}).items():
                    tmp.setdefault(str(m), {})[str(ts)] = _to_float_scalar(val)
            fc_eval_norm = tmp

    assoc = {
        "spearman": {"features_vs_fc_eval": {}, "pred_eval_vs_features": {}, "pred_eval_vs_fc_eval": {}},
        "partial_spearman": {"features_vs_fc_eval": {}, "pred_eval_vs_features": {}, "pred_eval_vs_fc_eval": {}},
        "meta": {
            "sided": "two-sided",
            "tie_handling": "average",
            "nan_policy": {"spearman": "pairwise_complete", "partial_spearman": "listwise_complete"},
            "fc_eval_shape": "metric-first (normalized)",
        },
    }

    for fc_metric, ts_map in (fc_eval_norm or {}).items():
        assoc["spearman"]["features_vs_fc_eval"].setdefault(fc_metric, {"features": {}})
        assoc["partial_spearman"]["features_vs_fc_eval"].setdefault(fc_metric, {"features": {}})
        x_map = _map_to_float_dict(ts_map or {})
        x = _aligned_array_from_map(x_map)

        for feat in features:
            j = feat_index[feat]
            y = F[:, j] if F.size else _np.array([], dtype=float)
            res_s = _spearman_rho_p(x, y)
            assoc["spearman"]["features_vs_fc_eval"][fc_metric]["features"][feat] = res_s

            if F.size:
                mask = _np.ones(F.shape[1], dtype=bool); mask[j] = False
                Z = F[:, mask]
                ctrl_cols = controls_by_feat[feat]
            else:
                Z = None
                ctrl_cols = []
            res_p = _partial_spearman_rank_resid(x, y, Z)
            res_p["controls"] = ctrl_cols
            assoc["partial_spearman"]["features_vs_fc_eval"][fc_metric]["features"][feat] = res_p

    for predictor, pm_map in (pred_eval or {}).items():
        assoc["spearman"]["pred_eval_vs_features"].setdefault(predictor, {})
        assoc["partial_spearman"]["pred_eval_vs_features"].setdefault(predictor, {})
        for pred_metric, inner1 in (pm_map or {}).items():
            for fc_metric, ts_map in (inner1 or {}).items():
                x_map = _map_to_float_dict(ts_map or {})
                x = _aligned_array_from_map(x_map)
                for feat in features:
                    j = feat_index[feat]
                    y = F[:, j] if F.size else _np.array([], dtype=float)
                    res_s = _spearman_rho_p(x, y)
                    assoc["spearman"]["pred_eval_vs_features"].setdefault(predictor, {})
                    assoc["spearman"]["pred_eval_vs_features"][predictor].setdefault(feat, {})
                    assoc["spearman"]["pred_eval_vs_features"][predictor][feat].setdefault(pred_metric, {})
                    assoc["spearman"]["pred_eval_vs_features"][predictor][feat][pred_metric][fc_metric] = res_s

                    if F.size:
                        mask = _np.ones(F.shape[1], dtype=bool); mask[j] = False
                        Z = F[:, mask]
                        ctrl_cols = controls_by_feat[feat]
                    else:
                        Z = None
                        ctrl_cols = []
                    res_p = _partial_spearman_rank_resid(x, y, Z)
                    res_p["controls"] = ctrl_cols
                    assoc["partial_spearman"]["pred_eval_vs_features"].setdefault(predictor, {})
                    assoc["partial_spearman"]["pred_eval_vs_features"][predictor].setdefault(feat, {})
                    assoc["partial_spearman"]["pred_eval_vs_features"][predictor][feat].setdefault(pred_metric, {})
                    assoc["partial_spearman"]["pred_eval_vs_features"][predictor][feat][pred_metric][fc_metric] = res_p

    def _mean_over_dicts(dicts: list) -> Dict[str, float]:
        sums: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        for d in dicts or []:
            for k, v in (d or {}).items():
                k = str(k)
                val = _to_float_scalar(v)
                if not (_np.isnan(val) or _np.isinf(val)):
                    sums[k] = sums.get(k, 0.0) + val
                    counts[k] = counts.get(k, 0) + 1
        return {k: (sums[k] / counts[k]) for k in sums if counts.get(k, 0) > 0}

    def _to_array_from_map(x_map: Dict[str, float]) -> _np.ndarray:
        if idx_str:
            return _np.array([_to_float_scalar(x_map.get(k)) for k in idx_str], dtype=float)
        return _np.array([_to_float_scalar(v) for v in (x_map or {}).values()], dtype=float)

    for predictor, pm_map in (pred_eval or {}).items():
        for pred_metric, inner1 in (pm_map or {}).items():
            ts_maps = [_map_to_float_dict(ts_map or {}) for _, ts_map in (inner1 or {}).items()]
            if not ts_maps:
                continue
            x_mean_map = _mean_over_dicts(ts_maps)
            x = _to_array_from_map(x_mean_map)
            for feat in features:
                j = feat_index[feat]
                y = F[:, j] if F.size else _np.array([], dtype=float)
                res_s = _spearman_rho_p(x, y)
                assoc["spearman"]["pred_eval_vs_features"].setdefault(predictor, {})
                assoc["spearman"]["pred_eval_vs_features"][predictor].setdefault(feat, {})
                assoc["spearman"]["pred_eval_vs_features"][predictor][feat].setdefault(pred_metric, {})
                assoc["spearman"]["pred_eval_vs_features"][predictor][feat][pred_metric]["__agg_fc__"] = res_s

    all_pred_metrics = set()
    all_fc_metrics = set()
    for _pred, pm_map in (pred_eval or {}).items():
        for pm, inner1 in (pm_map or {}).items():
            all_pred_metrics.add(pm)
            for fm in (inner1 or {}).keys():
                all_fc_metrics.add(fm)

    for pred_metric in sorted(all_pred_metrics):
        for fc_metric in sorted(all_fc_metrics):
            dicts = []
            for predictor, pm_map in (pred_eval or {}).items():
                ts_map = ((pm_map or {}).get(pred_metric, {}) or {}).get(fc_metric, None)
                if ts_map:
                    dicts.append(_map_to_float_dict(ts_map or {}))
            if not dicts:
                continue
            x_mean_map = _mean_over_dicts(dicts)
            x = _to_array_from_map(x_mean_map)
            for feat in features:
                j = feat_index[feat]
                y = F[:, j] if F.size else _np.array([], dtype=float)
                res_s = _spearman_rho_p(x, y)
                assoc["spearman"]["pred_eval_vs_features"].setdefault(feat, {})
                assoc["spearman"]["pred_eval_vs_features"][feat].setdefault(pred_metric, {})
                assoc["spearman"]["pred_eval_vs_features"][feat][pred_metric].setdefault("__agg_pred__", {})
                assoc["spearman"]["pred_eval_vs_features"][feat][pred_metric]["__agg_pred__"][fc_metric] = res_s

    for pred_metric in sorted(all_pred_metrics):
        dicts = []
        for predictor, pm_map in (pred_eval or {}).items():
            inner1 = (pm_map or {}).get(pred_metric, {}) or {}
            for _, ts_map in (inner1 or {}).items():
                if ts_map:
                    dicts.append(_map_to_float_dict(ts_map or {}))
        if not dicts:
            continue
        x_mean_map = _mean_over_dicts(dicts)
        x = _to_array_from_map(x_mean_map)
        for feat in features:
            j = feat_index[feat]
            y = F[:, j] if F.size else _np.array([], dtype=float)
            res_s = _spearman_rho_p(x, y)
            assoc["spearman"]["pred_eval_vs_features"].setdefault(feat, {})
            assoc["spearman"]["pred_eval_vs_features"][feat].setdefault(pred_metric, {})
            assoc["spearman"]["pred_eval_vs_features"][feat][pred_metric]["__agg_fc_pred__"] = res_s

    idx_pos = {k: i for i, k in enumerate(idx_str)}
    for predictor, pm_map in (pred_eval or {}).items():
        assoc["spearman"]["pred_eval_vs_fc_eval"].setdefault(predictor, {})
        assoc["partial_spearman"]["pred_eval_vs_fc_eval"].setdefault(predictor, {})
        for pred_metric, inner1 in (pm_map or {}).items():
            assoc["spearman"]["pred_eval_vs_fc_eval"][predictor].setdefault(pred_metric, {})
            assoc["partial_spearman"]["pred_eval_vs_fc_eval"][predictor].setdefault(pred_metric, {})
            for fc_metric, ts_map in (inner1 or {}).items():
                x_map = _map_to_float_dict(ts_map or {})
                y_map = _map_to_float_dict((fc_eval_norm.get(str(fc_metric), {}) or {}))
                ts_keys = sorted(set(x_map.keys()) | set(y_map.keys()))
                x = np.array([_to_float_scalar(x_map.get(k)) for k in ts_keys], dtype=float)
                y = np.array([_to_float_scalar(y_map.get(k)) for k in ts_keys], dtype=float)

                res_s = _spearman_rho_p(x, y)
                assoc["spearman"]["pred_eval_vs_fc_eval"][predictor][pred_metric][fc_metric] = res_s

                if F.size and idx_pos:
                    rows = [idx_pos.get(k) for k in ts_keys]
                    rows = [r for r in rows if r is not None]
                    if rows:
                        Z = F[rows, :]
                        ctrl_cols = list(features)
                    else:
                        Z = None
                        ctrl_cols = []
                else:
                    Z = None
                    ctrl_cols = []
                res_p = _partial_spearman_rank_resid(x, y, Z)
                res_p["controls"] = ctrl_cols
                assoc["partial_spearman"]["pred_eval_vs_fc_eval"][predictor][pred_metric][fc_metric] = res_p

    assoc["spearman"]["pred_eval_vs_fc_eval"].setdefault("__agg_pred__", {})
    for pred_metric in sorted(all_pred_metrics):
        for fc_metric in sorted(all_fc_metrics):
            dicts = []
            for predictor, pm_map in (pred_eval or {}).items():
                ts_map = ((pm_map or {}).get(pred_metric, {}) or {}).get(fc_metric, None)
                if ts_map:
                    dicts.append(_map_to_float_dict(ts_map or {}))
            if not dicts:
                continue
            x_mean_map = _mean_over_dicts(dicts)
            y_map = _map_to_float_dict((fc_eval_norm.get(str(fc_metric), {}) or {}))
            ts_keys = sorted(set(x_mean_map.keys()) | set(y_map.keys()))
            x = np.array([_to_float_scalar(x_mean_map.get(k)) for k in ts_keys], dtype=float)
            y = np.array([_to_float_scalar(y_map.get(k)) for k in ts_keys], dtype=float)
            res_s = _spearman_rho_p(x, y)
            assoc["spearman"]["pred_eval_vs_fc_eval"]["__agg_pred__"].setdefault(pred_metric, {})
            assoc["spearman"]["pred_eval_vs_fc_eval"]["__agg_pred__"][pred_metric][fc_metric] = res_s

    return assoc

def _mannwhitney_two_sided(x1, x2):
    import numpy as _np, math
    x1 = _np.asarray(x1, dtype=float); x2 = _np.asarray(x2, dtype=float)
    x1 = x1[_np.isfinite(x1)]; x2 = x2[_np.isfinite(x2)]
    n1 = int(x1.size); n2 = int(x2.size)
    if n1 < 1 or n2 < 1:
        return {"U": None, "pvalue": None, "z": None, "continuity_correction": False, "n1": n1, "n2": n2}
    try:
        from scipy.stats import mannwhitneyu  # type: ignore
        res = mannwhitneyu(x1, x2, alternative="two-sided", method="asymptotic")
        U = float(res.statistic); p = float(res.pvalue)
    except Exception:
        allv = _np.concatenate([x1, x2])
        ranks = _np.argsort(_np.argsort(allv)) + 1
        R1 = ranks[:n1].sum()
        U1 = R1 - n1*(n1+1)/2.0
        U2 = n1*n2 - U1
        U = float(min(U1, U2))
        mu = n1*n2/2.0
        sigma = math.sqrt(n1*n2*(n1+n2+1)/12.0) if n1>0 and n2>0 else float("nan")
        if sigma and sigma>0:
            z = (U - mu)/sigma
            try:
                from math import erf, sqrt
                def norm_cdf(t): return 0.5*(1.0 + erf(t/sqrt(2.0)))
                p = 2.0*(1.0 - norm_cdf(abs(z)))
            except Exception:
                p = float("nan")
        else:
            z = float("nan"); p = float("nan")
        return {"U": U, "pvalue": float(p), "z": float(z), "continuity_correction": False, "n1": n1, "n2": n2}
    mu = n1*n2/2.0
    sigma = math.sqrt(n1*n2*(n1+n2+1)/12.0) if n1>0 and n2>0 else float("nan")
    z = (U - mu)/sigma if sigma and sigma>0 else float("nan")
    return {"U": float(U), "pvalue": float(p), "z": float(z), "continuity_correction": False, "n1": n1, "n2": n2}

def compute_pred_eval_stat(*, pred_eval: Dict[str, Dict[str, Dict[str, Dict[str, float]]]]) -> Dict[str, Any]:
    """
    Compare predictors via Mann–Whitney with reduced dict overhead.
    """
    import numpy as _np, math
    predictors = list(pred_eval.keys())
    out_stats: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    for p1 in predictors:
        out_stats.setdefault(p1, {})
        for p2 in predictors:
            if p1 == p2:
                continue
            out_stats[p1].setdefault(p2, {})
            p1_map = pred_eval.get(p1) or {}
            p2_map = pred_eval.get(p2) or {}
            for pm_name, inner in p1_map.items():
                out_stats[p1][p2].setdefault(pm_name, {})
                inner2 = p2_map.get(pm_name) or {}
                for fc_metric, map1 in inner.items():
                    map2 = inner2.get(fc_metric) or {}
                    keys = sorted(set(map1.keys()) & set(map2.keys()))
                    if not keys:
                        out_stats[p1][p2][pm_name][fc_metric] = {
                            "n1": 0, "n2": 0,
                            "descriptives": {"group1": {"median": None, "iqr": None},
                                             "group2": {"median": None, "iqr": None}},
                            "u_stat": None, "z_value": None, "pvalue": None,
                            "pvalue_type": "asymptotic", "pvalue_sided": "two-sided",
                            "continuity_correction": False, "effect_r": None,
                            "alternative": "two-sided", "greater_is_better": None, "better_at_5pct": False,
                        }
                        continue
                    x1 = _np.array([map1[k] for k in keys], dtype=float)
                    x2 = _np.array([map2[k] for k in keys], dtype=float)
                    res = _mannwhitney_two_sided(x1, x2)
                    def _iqr(a):
                        a = a[_np.isfinite(a)]
                        return float(_np.percentile(a, 75) - float(_np.percentile(a, 25))) if a.size>0 else None
                    med1 = float(_np.nanmedian(x1)) if _np.isfinite(x1).any() else None
                    med2 = float(_np.nanmedian(x2)) if _np.isfinite(x2).any() else None
                    iqr1 = _iqr(x1); iqr2 = _iqr(x2)
                    n1 = res.get("n1") or int(_np.isfinite(x1).sum())
                    n2 = res.get("n2") or int(_np.isfinite(x2).sum())
                    z = res.get("z"); n_tot = max(n1+n2, 1)
                    effect_r = (float(z)/math.sqrt(n_tot)) if isinstance(z, (int, float)) and n_tot>0 and not math.isnan(z) else None
                    out_stats[p1][p2][pm_name][fc_metric] = {
                        "n1": n1, "n2": n2,
                        "descriptives": {
                            "group1": {"median": med1, "iqr": iqr1},
                            "group2": {"median": med2, "iqr": iqr2},
                        },
                        "u_stat": res.get("U"),
                        "z_value": z,
                        "pvalue": res.get("pvalue"),
                        "pvalue_type": "asymptotic",
                        "pvalue_sided": "two-sided",
                        "continuity_correction": res.get("continuity_correction"),
                        "effect_r": effect_r,
                        "alternative": "two-sided",
                        "greater_is_better": None,
                        "better_at_5pct": (res.get("pvalue") is not None and res.get("pvalue") <= 0.05),
                    }
    return out_stats

def _loc_flexible(df: pd.DataFrame, key: Any):
    """
    Flexible row selection that tries original key, str(key), and int(key) in this order.
    Helpful when series labels are numeric but sometimes stringified.
    """
    try:
        return df.loc[key]
    except KeyError:
        try:
            return df.loc[str(key)]
        except KeyError:
            try:
                return df.loc[int(key)]
            except Exception as e:
                raise

def run_experiment_split(df: pd.DataFrame,
                   split_name: str,
                   out: dict = {},
                   *,
                   freq: int,
                   fc_horizon: int,
                   n: int,
                   model_name: str,
                   model_params: dict,
                   METRICS: Optional[Dict[str, Any]] = None,
                   PREDICTORS: Optional[Dict[str, Any]] = None,
                   PREDICTOR_METRICS: Optional[Dict[str, Any]] = None,
                   exclude_predictors: Optional[Set[str]] = None) -> Dict[str, Any]:
    """
    Execute the full pipeline and return a structured dict.
    The 'out' structure and keys remain exactly the same as before, plus:
      - out["splits"]["test"]["rank_deviation"] with per-series ranks and histogram.
    """
    if exclude_predictors is None:
        exclude_predictors = {"best_method"}

    METRICS = _resolve_registry(METRICS, FC_METRICS_SCORES, "FC_METRICS_SCORES")
    PREDICTORS = _resolve_registry(PREDICTORS, REG_PREDICTORS, "PREDICTORS")
    PREDICTOR_METRICS = _resolve_registry(PREDICTOR_METRICS, REG_PREDICTOR_METRICS, "PREDICTOR_METRICS")

    dict_splits = make_splits(df, n=n, fc_horizon=fc_horizon, freq=freq)
    df_split_val = dict_splits['val']
    df_split = dict_splits[split_name]

    if split_name == 'train':
        out: Dict[str, Any] = {
            "config": {
                "freq": freq,
                "fc_horizon": fc_horizon,
                "n": n,
                "model_name": model_name,
                "model_params": dict(model_params),
                "exclude_predictors": set(exclude_predictors),
            },
            "splits": {}
        }

    with timed(f"{split_name}: fc"):
        fc = compute_fc_for_split(df_split, model_name, model_params, fc_horizon)
    with timed(f"{split_name}: fc_eval"):
        fc_eval = evaluate_fc(df_split, fc, METRICS, fc_horizon)

    # Compute interval coverage for CSV summary reporting.
    fc_eval_coverage_rate = _compute_interval_coverage_map(
        df_split=df_split,
        fc=fc,
        fc_horizon=fc_horizon,
    )

    fc_eval_summary_dir = (model_params or {}).get("_fc_eval_summary_dir")
    fc_eval_summary_csv = _save_fc_eval_summary_csv(
        fc_eval=fc_eval,
        split_name=split_name,
        output_dir=fc_eval_summary_dir,
        model_name=model_name,
        coverage_rate_map=fc_eval_coverage_rate,
    )

    with timed(f"{split_name}: features"):
        X_raw, X_reduced, pca_pipe, X_train, meta = build_features_train(df_split, fc_horizon)
        if split_name == 'train':
            X_target = build_features_target(df_split, X_raw, X_reduced, pca_pipe, meta, fc_horizon)
        else:
            X_target = build_features_target(df_split, out["splits"]["train"]["X_raw"], out["splits"]["train"]      ["X_reduced"], out["splits"]["train"]["pca_pipe"], out["splits"]["train"]["meta"], fc_horizon)
        X_sel = get_features_selected(df_split, fc_horizon, freq)
        out["splits"][split_name] = {
                "df": df_split,
                "fc": fc,
                "fc_eval": fc_eval,
                "fc_eval_summary_csv": fc_eval_summary_csv,
                "X_train": X_train,
                "X_raw": X_raw,
                "X_reduced": X_reduced,
                "pca_pipe": pca_pipe,
                "meta": meta,
                "X_target": X_target,
                "X_sel": X_sel,
            }
    if split_name != "train":
        with timed(f"{split_name}: preds"):
            if split_name == 'val':
                dict_df_cluster_train = None
            else:
                dict_df_cluster_train = out["splits"]["train"]["df_cluster_train"]
            pred, payload_path, dict_nearest_ts, dict_info = make_predictions(
                df_split=df_split,
                df_train=out["splits"]["train"]["df"],
                X_train=out["splits"]["train"]["X_train"],
                X_raw=out["splits"]["train"]["X_raw"],
                X_reduced=out["splits"]["train"]["X_reduced"],
                pca_pipe=out["splits"]["train"]["pca_pipe"],
                meta=out["splits"]["train"]["meta"],
                X_target=X_target,
                fc=out["splits"]["train"]["fc"],
                fc_eval=out["splits"]["train"]["fc_eval"],
                model_name=model_name,
                model_params=model_params,
                fc_horizon=fc_horizon,
                PREDICTORS=PREDICTORS,
                exclude=exclude_predictors,
                split_name=split_name,
                dict_df_cluster_train=dict_df_cluster_train
            )
            if split_name == "val":
                out["splits"]["train"]["df_cluster_train"] = {}
                for predictor in list(dict_info.keys()):
                    out["splits"]["train"]["df_cluster_train"][predictor] = dict_info[predictor]["df_cluster_train"]
            if split_name == "val" or split_name == "test":
                out["splits"][split_name]["df_cluster_target"] = {}
                for predictor in list(dict_info.keys()):
                    out["splits"][split_name]["df_cluster_target"][predictor] = dict_info[predictor]["df_cluster_target"]
        with timed(f"{split_name}: pred_eval"):
            pred_eval = evaluate_predictions(fc_eval, pred, PREDICTOR_METRICS)
        with timed(f"{split_name}: best_method"):
            best_method = compute_best_method_for_split(
                pred_eval=pred_eval,
                PREDICTOR_METRICS=PREDICTOR_METRICS,
                METRICS=METRICS,
                ts_names=df_split.columns,
            )

        with timed(f"{split_name}: assoc"):
            pred_eval_stat = compute_pred_eval_stat(pred_eval=pred_eval)
            assoc = compute_associations_for_split(
                fc_eval=fc_eval,
                pred_eval=pred_eval,
                features_df=X_sel,
            )
        out["splits"][split_name].update({
            "pred": pred,
            "pred_eval": pred_eval,
            "best_method": best_method,
            "assoc": assoc,
            "nearest_ts_train": dict_nearest_ts
        })

        if (model_params or {}).get("_simcv_cleanup"):
            try:
                os.remove(payload_path)
            except OSError:
                pass

    if split_name == 'test':
        from afmo.helpers import find_nearest_series_euclidean
        dict_nearest_ts = {}
        with timed(f"nearest series test val"):
            feat_val_all = out["splits"]["val"]["X_target"]
            feat_test = out["splits"]["test"]["X_target"]

            val_keys = list(out["splits"]["val"]["df"].columns)
            val_train_keys, val_opt_keys = _split_ts_keys_by_split_index(val_keys, train_frac=2.0/3.0)

            feat_val_all_s = _sanitize_features_df(feat_val_all).copy()
            feat_val_all_s.index = feat_val_all_s.index.map(str)

            feat_val_train = feat_val_all_s.loc[[str(k) for k in val_train_keys if str(k) in set(feat_val_all_s.index)]]
            feat_val_opt = feat_val_all_s.loc[[str(k) for k in val_opt_keys if str(k) in set(feat_val_all_s.index)]]

            if feat_val_train is None or feat_val_train.empty:
                feat_val_train = feat_val_all_s

            best_method_val = out["splits"]["val"]["best_method"] or {}
            best_method_train = {str(k): v for k, v in best_method_val.items() if str(k) in set(map(str, val_train_keys))}
            best_method_opt = {str(k): v for k, v in best_method_val.items() if str(k) in set(map(str, val_opt_keys))}

            pred_eval_val = out["splits"]["val"]["pred_eval"] or {}
            pred_eval_val_train = _filter_pred_eval_by_ts(pred_eval_val, val_train_keys)
            pred_eval_val_opt = _filter_pred_eval_by_ts(pred_eval_val, val_opt_keys)

            k_best = _tune_knn_k_for_best_method(
                feat_train=feat_val_train,
                feat_opt=feat_val_opt,
                best_method_train=best_method_train,
                best_method_opt=best_method_opt,
                pred_eval_train=pred_eval_val_train,
                pred_eval_opt=pred_eval_val_opt,
                PREDICTOR_METRICS=PREDICTOR_METRICS,
                ndcg_k=3,
            )

            for ts in out["splits"]["test"]["df"].columns:
                x_ts = _loc_flexible(feat_test, ts)
                dict_nearest_ts[str(ts)] = find_nearest_series_euclidean(
                    feat_val_train,
                    x_ts,
                    k=k_best,
                )
        out["splits"]["test"]["nearest_ts_val"] = dict_nearest_ts

        with timed(f"best_method_eval"):
            best_method_eval = compute_best_method_eval_for_test(
                nearest_ts_val_map=out["splits"]["test"]["nearest_ts_val"],
                best_method_test=out["splits"]["test"]["best_method"],
                best_method_val=out["splits"]["val"]["best_method"],
                pred_eval_val=out["splits"]["val"]["pred_eval"],
                PREDICTOR_METRICS=PREDICTOR_METRICS,
                use_distance_weights=False,
            )
        out["splits"]["test"]["best_method_eval"] = best_method_eval

        with timed("rank_deviation"):
            rank_dev = compute_pred_ranks_from_neighbors_avg(
                nearest_ts_val_map=out["splits"]["test"]["nearest_ts_val"],
                pred_eval_val=out["splits"]["val"]["pred_eval"],
                pred_eval_test=out["splits"]["test"]["pred_eval"],
                PREDICTOR_METRICS=PREDICTOR_METRICS,
                use_distance_weights=False,
            )

        out["splits"]["test"]["rank_deviation"] = rank_dev

        lgbm_debug_info = {}
        try:
            x_val_dbg = out["splits"]["val"].get("X_target")
            x_test_dbg = out["splits"]["test"].get("X_target")
            pe_val_dbg = out["splits"]["val"].get("pred_eval") or {}
            pe_test_dbg = out["splits"]["test"].get("pred_eval") or {}
            bm_test_dbg = out["splits"]["test"].get("best_method") or {}

            def _dbg_shape(obj):
                return tuple(obj.shape) if hasattr(obj, "shape") else None

            def _dbg_count_ts(pred_eval_block):
                ts_keys = set()
                for _p, pm_map in (pred_eval_block or {}).items():
                    for _pm, fm_map in (pm_map or {}).items():
                        for _fm, ts_map in (fm_map or {}).items():
                            ts_keys.update(map(str, (ts_map or {}).keys()))
                return int(len(ts_keys))

            lgbm_debug_info = {
                "x_val_shape": _dbg_shape(x_val_dbg),
                "x_test_shape": _dbg_shape(x_test_dbg),
                "n_predictors_val": int(len(pe_val_dbg)),
                "n_predictors_test": int(len(pe_test_dbg)),
                "predictor_names_val": list(pe_val_dbg.keys()),
                "predictor_names_test": list(pe_test_dbg.keys()),
                "n_ts_pred_eval_val": _dbg_count_ts(pe_val_dbg),
                "n_ts_pred_eval_test": _dbg_count_ts(pe_test_dbg),
                "n_best_method_test": int(len(bm_test_dbg)),
                "n_predictor_metrics": int(len(PREDICTOR_METRICS or {})),
                "predictor_metrics": list((PREDICTOR_METRICS or {}).keys()),
            }

        #     print("[LGBM DEBUG] Starting LightGBM ranker evaluation")
        #     print(f"[LGBM DEBUG] X_val shape={lgbm_debug_info['x_val_shape']}, X_test shape={lgbm_debug_info['x_test_shape']}")
        #     print(
        #         "[LGBM DEBUG] "
        #         f"pred_eval val predictors={lgbm_debug_info['n_predictors_val']} "
        #         f"(ts={lgbm_debug_info['n_ts_pred_eval_val']}), "
        #         f"pred_eval test predictors={lgbm_debug_info['n_predictors_test']} "
        #         f"(ts={lgbm_debug_info['n_ts_pred_eval_test']}), "
        #         f"best_method_test={lgbm_debug_info['n_best_method_test']}"
        #     )
        #     print(
        #         "[LGBM DEBUG] "
        #         f"predictor metrics ({lgbm_debug_info['n_predictor_metrics']}): "
        #         f"{lgbm_debug_info['predictor_metrics']}"
        #     )
        except Exception as dbg_ex:
            print(f"[LGBM DEBUG] Failed to assemble input debug info: {dbg_ex}")

        try:
            with timed("best_method_lightgbm"):
                best_method_lgbm, best_method_lgbm_eval, rank_dev_lgbm = compute_best_method_lightgbm_for_test(
                    X_val=out["splits"]["val"]["X_target"],
                    pred_eval_val=out["splits"]["val"]["pred_eval"],
                    X_test=out["splits"]["test"]["X_target"],
                    best_method_test=out["splits"]["test"]["best_method"],
                    pred_eval_test=out["splits"]["test"]["pred_eval"],
                    PREDICTOR_METRICS=PREDICTOR_METRICS,
                )
            out["splits"]["test"]["best_method_lightgbm"] = best_method_lgbm
            out["splits"]["test"]["best_method_lightgbm_eval"] = best_method_lgbm_eval
            out["splits"]["test"]["rank_deviation_lightgbm"] = rank_dev_lgbm

            try:
                n_best_pred = int(len(best_method_lgbm or {}))
                top1 = ((best_method_lgbm_eval or {}).get("summary") or {}).get("top1_accuracy")
                mrr = ((best_method_lgbm_eval or {}).get("summary") or {}).get("mrr")
                # print(
                #     "[LGBM DEBUG] Finished LightGBM ranker: "
                #     f"predicted_best={n_best_pred}, top1_accuracy={top1}, mrr={mrr}"
                # )
            except Exception as dbg_ex:
                # print(f"[LGBM DEBUG] Failed to summarize ranker result: {dbg_ex}")
                pass

        except Exception as ex:
            import traceback as _tb
            # print(f"[LGBM DEBUG] LightGBM ranker failed with exception: {ex!r}")
            _tb.print_exc()
            out["splits"]["test"]["best_method_lightgbm"] = {}
            out["splits"]["test"]["best_method_lightgbm_eval"] = {
                "error": repr(ex),
                "debug": lgbm_debug_info,
            }
            out["splits"]["test"]["rank_deviation_lightgbm"] = {
                "error": repr(ex),
            }
    return out

def run_experiment(df: pd.DataFrame,
                   *,
                   freq: int,
                   fc_horizon: int,
                   n: int,
                   model_name: str,
                   model_params: dict,
                   METRICS: Optional[Dict[str, Any]] = None,
                   PREDICTORS: Optional[Dict[str, Any]] = None,
                   PREDICTOR_METRICS: Optional[Dict[str, Any]] = None,
                   exclude_predictors: Optional[Set[str]] = None,
                   progress_callback: Optional[callable] = None) -> Dict[str, Any]:
    """
    Execute the full pipeline and return a structured dict.
    The 'out' structure and keys remain exactly the same as before, plus:
      - out["splits"]["test"]["rank_deviation"] with per-series ranks and histogram.

    Parameters
    ----------
    progress_callback : callable, optional
        Function called with (phase: str, message: str, progress: float)
        where progress is 0.0 to 1.0. Used for UI updates.
    """
    def _notify(phase: str, message: str, progress: float):
        """Helper to call progress callback if provided."""
        if progress_callback:
            try:
                progress_callback(phase, message, progress)
            except Exception:
                pass
    if exclude_predictors is None:
        exclude_predictors = {"best_method"}

    METRICS = _resolve_registry(METRICS, FC_METRICS_SCORES, "FC_METRICS_SCORES")
    PREDICTORS = _resolve_registry(PREDICTORS, REG_PREDICTORS, "PREDICTORS")
    PREDICTOR_METRICS = _resolve_registry(PREDICTOR_METRICS, REG_PREDICTOR_METRICS, "PREDICTOR_METRICS")

    splits = make_splits(df, n=n, fc_horizon=fc_horizon, freq=freq)

    n_series = len(df.columns)
    n_predictors = len([p for p in PREDICTORS.keys() if p.lower() != "best_method" and p.lower() not in {e.lower() for e in (exclude_predictors or set())}])

    print("=" * 60)
    print(f"[EVAL STUDY] Starting evaluation study")
    print(f"[EVAL STUDY] Series: {n_series} | Horizon: {fc_horizon} | Model: {model_name}")
    print(f"[EVAL STUDY] Predictors: {n_predictors} | Splits: {list(splits.keys())}")
    print("=" * 60)

    _notify("init", f"Starting evaluation study ({n_series} series)", 0.0)

    experiment_start = time.perf_counter()

    out: Dict[str, Any] = {
        "config": {
            "freq": freq,
            "fc_horizon": fc_horizon,
            "n": n,
            "model_name": model_name,
            "model_params": dict(model_params),
            "exclude_predictors": set(exclude_predictors),
        },
        "splits": {}
    }

    split_progress = {"train": (0.0, 0.33), "val": (0.33, 0.66), "test": (0.66, 0.95)}

    for count_split, (split_name, df_split) in enumerate(splits.items()):
        split_start = time.perf_counter()
        n_split_series = len(df_split.columns)
        base_progress, end_progress = split_progress.get(split_name, (0.0, 1.0))

        print(f"\n{'='*60}")
        print(f"[SPLIT {count_split+1}/3] Processing '{split_name}' split ({n_split_series} series)")
        print(f"{'='*60}")

        _notify(split_name.upper(), f"Computing forecasts ({n_split_series} series)", base_progress)
        with timed(f"{split_name}: fc"):
            fc = compute_fc_for_split(df_split, model_name, model_params, fc_horizon, splits['train'])
        with timed(f"{split_name}: fc_eval"):
            fc_eval = evaluate_fc(df_split, fc, METRICS, fc_horizon)

        # Compute interval coverage for CSV summary reporting.
        fc_eval_coverage_rate = _compute_interval_coverage_map(
            df_split=df_split,
            fc=fc,
            fc_horizon=fc_horizon,
        )

        fc_eval_summary_dir = (model_params or {}).get("_fc_eval_summary_dir")
        fc_eval_summary_csv = _save_fc_eval_summary_csv(
            fc_eval=fc_eval,
            split_name=split_name,
            output_dir=fc_eval_summary_dir,
            model_name=model_name,
            coverage_rate_map=fc_eval_coverage_rate,
        )

        _notify(split_name.upper(), "Computing features", base_progress + 0.05)
        with timed(f"{split_name}: features"):
            X_raw, X_reduced, pca_pipe, X_train, meta = build_features_train(df_split, fc_horizon)
            if split_name == 'train':
                X_target = build_features_target(df_split, X_raw, X_reduced, pca_pipe, meta, fc_horizon)
            else:
                X_target = build_features_target(df_split, out["splits"]["train"]["X_raw"], out["splits"]["train"]["X_reduced"], out["splits"]["train"]["pca_pipe"], out["splits"]["train"]["meta"], fc_horizon)
            X_sel = get_features_selected(df_split, fc_horizon, freq)
        out["splits"][split_name] = {
                "df": df_split,
                "fc": fc,
                "fc_eval": fc_eval,
                "fc_eval_summary_csv": fc_eval_summary_csv,
                "X_train": X_train,
                "X_raw": X_raw,
                "X_reduced": X_reduced,
                "pca_pipe": pca_pipe,
                "meta": meta,
                "X_target": X_target,
                "X_sel": X_sel,
            }

        if split_name != "train":
            _notify(split_name.upper(), f"Running {n_predictors} predictors", base_progress + 0.10)

            def _predictor_progress(predictor_name, pred_idx, total_preds):
                pred_progress = pred_idx / total_preds
                split_range = end_progress - base_progress - 0.10
                current_progress = base_progress + 0.10 + (pred_progress * split_range * 0.8)
                _notify(split_name.upper(), f"Running {predictor_name} ({pred_idx}/{total_preds})", current_progress)

            with timed(f"{split_name}: preds"):
                if split_name == 'val':
                    dict_df_cluster_train = None
                else:
                    dict_df_cluster_train = out["splits"]["train"]["df_cluster_train"]
                pred, payload_path, dict_nearest_ts, dict_info = make_predictions(
                    df_split=df_split,
                    df_train=out["splits"]["train"]["df"],
                    X_train=out["splits"]["train"]["X_train"],
                    X_raw=out["splits"]["train"]["X_raw"],
                    X_reduced=out["splits"]["train"]["X_reduced"],
                    pca_pipe=out["splits"]["train"]["pca_pipe"],
                    meta=out["splits"]["train"]["meta"],
                    X_target=X_target,
                    fc=out["splits"]["train"]["fc"],
                    fc_eval=out["splits"]["train"]["fc_eval"],
                    model_name=model_name,
                    model_params=model_params,
                    fc_horizon=fc_horizon,
                    PREDICTORS=PREDICTORS,
                    exclude=exclude_predictors,
                    split_name=split_name,
                    dict_df_cluster_train=dict_df_cluster_train,
                    meta_model_path=out.get("meta_model_path"),
                    progress_callback=_predictor_progress
                )
                if split_name == "val":
                    out["splits"]["train"]["df_cluster_train"] = {}
                    for predictor in list(dict_info.keys()):
                        out["splits"]["train"]["df_cluster_train"][predictor] = dict_info[predictor]["df_cluster_train"]
                if split_name == "val" or split_name == "test":
                    out["splits"][split_name]["df_cluster_target"] = {}
                    for predictor in list(dict_info.keys()):
                        out["splits"][split_name]["df_cluster_target"][predictor] = dict_info[predictor]["df_cluster_target"]
            with timed(f"{split_name}: pred_eval"):
                pred_eval = evaluate_predictions(fc_eval, pred, PREDICTOR_METRICS)
            with timed(f"{split_name}: best_method"):
                best_method = compute_best_method_for_split(
                    pred_eval=pred_eval,
                    PREDICTOR_METRICS=PREDICTOR_METRICS,
                    METRICS=METRICS,
                    ts_names=df_split.columns,
                )

            with timed(f"{split_name}: assoc"):
                assoc = compute_associations_for_split(
                    fc_eval=fc_eval,
                    pred_eval=pred_eval,
                    features_df=X_sel,
                )

            out["splits"][split_name].update({
                    "pred": pred,
                    "pred_eval": pred_eval,
                    "best_method": best_method,
                    "assoc": assoc,
                    "nearest_ts_train": dict_nearest_ts
                })

            if (model_params or {}).get("_simcv_cleanup"):
                try:
                    os.remove(payload_path)
                except OSError:
                    pass

        split_elapsed = time.perf_counter() - split_start
        print(f"\n[SPLIT '{split_name}'] Completed in {split_elapsed:.1f}s")

    _notify("POST", "Computing final evaluations", 0.95)
    print(f"\n{'='*60}")
    print(f"[POST] Computing test-validation nearest series and evaluations...")
    print(f"{'='*60}")

    from afmo.helpers import find_nearest_series_euclidean
    dict_nearest_ts = {}
    with timed(f"nearest series test val"):
        feat_val_all = out["splits"]["val"]["X_target"]
        feat_test = out["splits"]["test"]["X_target"]

        val_keys = list(out["splits"]["val"]["df"].columns)
        val_train_keys, val_opt_keys = _split_ts_keys_by_split_index(val_keys, train_frac=2.0/3.0)

        feat_val_all_s = _sanitize_features_df(feat_val_all).copy()
        feat_val_all_s.index = feat_val_all_s.index.map(str)

        feat_val_train = feat_val_all_s.loc[[str(k) for k in val_train_keys if str(k) in set(feat_val_all_s.index)]]
        feat_val_opt = feat_val_all_s.loc[[str(k) for k in val_opt_keys if str(k) in set(feat_val_all_s.index)]]

        if feat_val_train is None or feat_val_train.empty:
            feat_val_train = feat_val_all_s

        best_method_val = out["splits"]["val"]["best_method"] or {}
        best_method_train = {str(k): v for k, v in best_method_val.items() if str(k) in set(map(str, val_train_keys))}
        best_method_opt = {str(k): v for k, v in best_method_val.items() if str(k) in set(map(str, val_opt_keys))}

        pred_eval_val = out["splits"]["val"]["pred_eval"] or {}
        pred_eval_val_train = _filter_pred_eval_by_ts(pred_eval_val, val_train_keys)
        pred_eval_val_opt = _filter_pred_eval_by_ts(pred_eval_val, val_opt_keys)

        k_best = _tune_knn_k_for_best_method(
            feat_train=feat_val_train,
            feat_opt=feat_val_opt,
            best_method_train=best_method_train,
            best_method_opt=best_method_opt,
            pred_eval_train=pred_eval_val_train,
            pred_eval_opt=pred_eval_val_opt,
            PREDICTOR_METRICS=PREDICTOR_METRICS,
            ndcg_k=3,
        )

        for ts in out["splits"]["test"]["df"].columns:
            x_ts = _loc_flexible(feat_test, ts)
            dict_nearest_ts[str(ts)] = find_nearest_series_euclidean(
                feat_val_train,
                x_ts,
                k=k_best,
            )
    out["splits"]["test"]["nearest_ts_val"] = dict_nearest_ts

    with timed(f"best_method_eval"):
        best_method_eval = compute_best_method_eval_for_test(
            nearest_ts_val_map=out["splits"]["test"]["nearest_ts_val"],
            best_method_test=out["splits"]["test"]["best_method"],
            best_method_val=out["splits"]["val"]["best_method"],
            pred_eval_val=out["splits"]["val"]["pred_eval"],
            PREDICTOR_METRICS=PREDICTOR_METRICS,
            use_distance_weights=False,
        )
    out["splits"]["test"]["best_method_eval"] = best_method_eval

    with timed("rank_deviation"):
        rank_dev = compute_pred_ranks_from_neighbors_avg(
            nearest_ts_val_map=out["splits"]["test"]["nearest_ts_val"],
            pred_eval_val=out["splits"]["val"]["pred_eval"],
            pred_eval_test=out["splits"]["test"]["pred_eval"],
            PREDICTOR_METRICS=PREDICTOR_METRICS,
            use_distance_weights=False,
        )

    out["splits"]["test"]["rank_deviation"] = rank_dev

    lgbm_debug_info = {}
    try:
        x_val_dbg = out["splits"]["val"].get("X_target")
        x_test_dbg = out["splits"]["test"].get("X_target")
        pe_val_dbg = out["splits"]["val"].get("pred_eval") or {}
        pe_test_dbg = out["splits"]["test"].get("pred_eval") or {}
        bm_test_dbg = out["splits"]["test"].get("best_method") or {}

        def _dbg_shape(obj):
            return tuple(obj.shape) if hasattr(obj, "shape") else None

        def _dbg_count_ts(pred_eval_block):
            ts_keys = set()
            for _p, pm_map in (pred_eval_block or {}).items():
                for _pm, fm_map in (pm_map or {}).items():
                    for _fm, ts_map in (fm_map or {}).items():
                        ts_keys.update(map(str, (ts_map or {}).keys()))
            return int(len(ts_keys))

        lgbm_debug_info = {
            "x_val_shape": _dbg_shape(x_val_dbg),
            "x_test_shape": _dbg_shape(x_test_dbg),
            "n_predictors_val": int(len(pe_val_dbg)),
            "n_predictors_test": int(len(pe_test_dbg)),
            "predictor_names_val": list(pe_val_dbg.keys()),
            "predictor_names_test": list(pe_test_dbg.keys()),
            "n_ts_pred_eval_val": _dbg_count_ts(pe_val_dbg),
            "n_ts_pred_eval_test": _dbg_count_ts(pe_test_dbg),
            "n_best_method_test": int(len(bm_test_dbg)),
            "n_predictor_metrics": int(len(PREDICTOR_METRICS or {})),
            "predictor_metrics": list((PREDICTOR_METRICS or {}).keys()),
        }

        # print("[LGBM DEBUG] Starting LightGBM ranker evaluation")
        # print(f"[LGBM DEBUG] X_val shape={lgbm_debug_info['x_val_shape']}, X_test shape={lgbm_debug_info['x_test_shape']}")
        # print(
        #     "[LGBM DEBUG] "
        #     f"pred_eval val predictors={lgbm_debug_info['n_predictors_val']} "
        #     f"(ts={lgbm_debug_info['n_ts_pred_eval_val']}), "
        #     f"pred_eval test predictors={lgbm_debug_info['n_predictors_test']} "
        #     f"(ts={lgbm_debug_info['n_ts_pred_eval_test']}), "
        #     f"best_method_test={lgbm_debug_info['n_best_method_test']}"
        # )
        # print(
        #     "[LGBM DEBUG] "
        #     f"predictor metrics ({lgbm_debug_info['n_predictor_metrics']}): "
        #     f"{lgbm_debug_info['predictor_metrics']}"
        # )
    except Exception as dbg_ex:
        # print(f"[LGBM DEBUG] Failed to assemble input debug info: {dbg_ex}")
        pass

    try:
        with timed("best_method_lightgbm"):
            best_method_lgbm, best_method_lgbm_eval, rank_dev_lgbm = compute_best_method_lightgbm_for_test(
                X_val=out["splits"]["val"]["X_target"],
                pred_eval_val=out["splits"]["val"]["pred_eval"],
                X_test=out["splits"]["test"]["X_target"],
                best_method_test=out["splits"]["test"]["best_method"],
                pred_eval_test=out["splits"]["test"]["pred_eval"],
                PREDICTOR_METRICS=PREDICTOR_METRICS,
            )
        out["splits"]["test"]["best_method_lightgbm"] = best_method_lgbm
        out["splits"]["test"]["best_method_lightgbm_eval"] = best_method_lgbm_eval
        out["splits"]["test"]["rank_deviation_lightgbm"] = rank_dev_lgbm

        try:
            n_best_pred = int(len(best_method_lgbm or {}))
            top1 = ((best_method_lgbm_eval or {}).get("summary") or {}).get("top1_accuracy")
            mrr = ((best_method_lgbm_eval or {}).get("summary") or {}).get("mrr")
            # print(
            #     "[LGBM DEBUG] Finished LightGBM ranker: "
            #     f"predicted_best={n_best_pred}, top1_accuracy={top1}, mrr={mrr}"
            # )
        except Exception as dbg_ex:
            # print(f"[LGBM DEBUG] Failed to summarize ranker result: {dbg_ex}")
            pass

    except Exception as ex:
        import traceback as _tb
        # print(f"[LGBM DEBUG] LightGBM ranker failed with exception: {ex!r}")
        _tb.print_exc()
        out["splits"]["test"]["best_method_lightgbm"] = {}
        out["splits"]["test"]["best_method_lightgbm_eval"] = {
            "error": repr(ex),
            "debug": lgbm_debug_info,
        }
        out["splits"]["test"]["rank_deviation_lightgbm"] = {
            "error": repr(ex),
        }

    total_elapsed = time.perf_counter() - experiment_start
    _notify("DONE", f"Completed in {total_elapsed:.1f}s", 1.0)
    print(f"\n{'='*60}")
    print(f"[EVAL STUDY] Completed in {total_elapsed:.1f}s")
    print(f"[EVAL STUDY] Processed {n_series} series across 3 splits")

    if "best_method" in out["splits"].get("test", {}):
        from collections import Counter
        bm_dist = Counter(out["splits"]["test"]["best_method"].values())
        print(f"[EVAL STUDY] Best method distribution (test):")
        for method, count in bm_dist.most_common():
            pct = 100 * count / sum(bm_dist.values())
            print(f"[EVAL STUDY]   {method}: {count} ({pct:.1f}%)")
    print(f"{'='*60}\n")

    for count_split, (split_name, df_split) in enumerate(splits.items()):
        ts_keys = list(out["splits"][split_name]["fc"].keys())
        for ts_key in ts_keys:
            del out["splits"][split_name]["fc"][ts_key]["model"]

    return out