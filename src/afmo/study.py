from typing import Any, Dict, Set, Optional, Iterable, Tuple
import os
import tempfile
import pickle
from uuid import uuid4
import math
from collections import defaultdict

import numpy as np
import pandas as pd
from afmo.split import split_df_train_val_test
from afmo.core.registry import FEATURES, FCMODELS, PREDICTORS, METRICS, PRED_METRICS
from afmo.features import get_feature_values
from afmo.fc_models import get_fcmodel_values
from afmo.pred_models import get_pred_values
from afmo.eval_metrics import get_metric_value
from afmo.pred_eval_metrics import get_pred_metric_value

# am Datei-Anfang:
import time
from contextlib import contextmanager

@contextmanager
def timed(label: str):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    print(f"[timing] {label}: {dt:.3f}s")

# explicit registry imports with aliases to avoid name shadowing
from afmo.core.registry import (
    FEATURES as REG_FEATURES,
    FCMODELS as REG_FCMODELS,
    PREDICTORS as REG_PREDICTORS,
    METRICS as REG_METRICS,
    PRED_METRICS as REG_PRED_METRICS,
)

# payload helper must stay exactly as-is from a caller’s perspective
def stash_simcv_payload(*, df_split=None, X=None, fc_split=None) -> str:
    """Serialize payload to a temp file and return its absolute path."""
    path = os.path.join(tempfile.gettempdir(), f"simcv_{uuid4().hex}.pkl")
    with open(path, "wb") as f:
        pickle.dump({"df_split": df_split, "X": X, "fc_split": fc_split}, f, protocol=pickle.HIGHEST_PROTOCOL)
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
                         fc_horizon: int) -> Dict[str, Any]:
    """
    Compute forecasts per series and return a dict keyed by series name (always stringified).
    If the model is registered in REG_FCMODELS, use that implementation; otherwise,
    fall back to get_fcmodel_values to remain backward compatible.
    """
    def _fc_fn(series):
        if REG_FCMODELS and model_name in REG_FCMODELS:
            # assumes registry stores a callable like fn(series=..., steps=..., **params) -> fc_obj
            return REG_FCMODELS[model_name](series=series, steps=fc_horizon, **model_params)
        return get_fcmodel_values(y=series, name=model_name, steps=fc_horizon, **model_params)

    # normalize keys to strings so JSON or other serializers never coerce this mapping to a list
    return {str(ts): _fc_fn(df_split[ts]) for ts in df_split.columns}

def evaluate_fc(df_split: pd.DataFrame,
                fc: Dict[str, Any],
                METRICS: Dict[str, Any],
                fc_horizon: int) -> Dict[str, Dict[str, float]]:
    """
    Return forecast evaluation as {metric_name: {ts_key: value}} with ts_key as string.
    Uses the last fc_horizon points as ground truth and the forecast mean series.
    """
    return {
        metric_name: {
            str(ts_name): get_metric_value(
                metric_name,
                df_split[ts_name].iloc[-fc_horizon:],
                fc[str(ts_name)]["forecast"]["mean"],
            )
            for ts_name in df_split.columns
        }
        for metric_name in METRICS.keys()
    }

def build_features(df_split: pd.DataFrame, fc_horizon: int) -> pd.DataFrame:
    """
    Build feature matrix X in the same way as before.
    Rows correspond to series (original columns), columns are feature names from get_feature_values.
    """
    X = df_split.iloc[:-fc_horizon].apply(lambda s: pd.Series(get_feature_values(s)), axis=0).T
    return X

def make_predictions(df_split: pd.DataFrame,
                     X: pd.DataFrame,
                     fc: Dict[str, Any],
                     model_name: str,
                     model_params: dict,
                     fc_horizon: int,
                     PREDICTORS: Dict[str, Any],
                     exclude: Optional[Set[str]] = None):
    """
    Produce predictions and return:
      pred = {predictor_name: {ts_key: pred_obj}}
    Also return the payload_path for optional cleanup and an optional dict of nearest_ts per series.
    """
    exclude = exclude or set()
    predictors_to_run = [p for p in PREDICTORS.keys() if p not in exclude]

    # keep list_fc order-compatible with df_split.columns; values come from the dict 'fc'
    list_fc_seq = [fc[str(ts)] for ts in df_split.columns]

    # payload remains exactly the same and is referenced through model_params["__meta"]["_simcv_payload_path"]
    payload_path = stash_simcv_payload(df_split=df_split, X=X, fc_split=list_fc_seq)

    pred: Dict[str, Dict[str, Dict[str, Any]]] = {}
    dict_nearest_ts: Dict[str, Dict] = {}
    for predictor_name in predictors_to_run:
        with timed(f"{predictor_name}: preds"):
            pred[predictor_name] = {}
            for ts_name in df_split.columns:
                ts_key = str(ts_name)
                pred[predictor_name][ts_key], dict_info = get_pred_values(
                    predictor_name,
                    df=df_split.iloc[:-fc_horizon],
                    y=df_split[ts_name].iloc[:-fc_horizon],
                    y_pred=fc[ts_key]["forecast"]["is"].dropna(),
                    model_name=model_name,
                    model_params={
                        "__user__": dict(model_params),
                        "__meta__": {"_simcv_payload_path": payload_path},
                    },
                    fc_horizon=fc_horizon,
                    df_split=df_split,
                    X=X,
                    list_fc=list_fc_seq,
                )
                # if 'smape' not in list(pred[predictor_name][ts_key].keys()):
                #     print('TEST H ', predictor_name, ts_name)
                #     print('TEST H ', df_split[ts_name].iloc[:-fc_horizon], df_split[ts_name].iloc[:-fc_horizon].sum())
                if isinstance(dict_info, dict) and 'nearest_ts' in dict_info:
                    dict_nearest_ts[ts_key] = dict_info['nearest_ts']

    return pred, payload_path, dict_nearest_ts

def evaluate_predictions(fc_eval: Dict[str, Dict[str, float]],
                         pred: Dict[str, Dict[str, Dict[str, Any]]],
                         PRED_METRICS: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, Dict[str, float]]]]:
    """
    Return pred_eval as:
      {predictor_name: {pred_metric_name: {metric_name: {ts_key: value}}}}
    Uses:
      x_true = fc_eval[metric_name][ts_key]
      x_pred = pred[predictor][ts_key][metric_name]["mean"]
      x_interval = (lower, upper)
    """
    out: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for predictor_name, per_ts in pred.items():
        out[predictor_name] = {}
        for pred_metric_name in PRED_METRICS.keys():
            out[predictor_name][pred_metric_name] = {}
            for metric_name in fc_eval.keys():
                out[predictor_name][pred_metric_name][metric_name] = {}
                for ts_key in per_ts.keys():  # ts_key is already a string
                    if metric_name not in list(per_ts[ts_key].keys()):
                        print("TESTB ", predictor_name, ts_key, metric_name, per_ts)
                    pm = per_ts[ts_key][metric_name]
                    out[predictor_name][pred_metric_name][metric_name][ts_key] = get_pred_metric_value(
                        pred_metric_name,
                        x_true=fc_eval[metric_name][ts_key],
                        x_pred=pm["mean"],
                        x_interval=(pm["lower"], pm["upper"]),
                    )
    return out

# --- Best-method selection: rank-based, scale-free aggregation ---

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
    return None  # unknown

def _rank_with_ties(values: Dict[str, float], reverse: bool) -> Dict[str, float]:
    """
    Return average ranks (1 = best) with tie handling.
    reverse=True means higher values rank better.
    """
    items = list(values.items())
    items.sort(key=lambda kv: kv[1], reverse=reverse)
    ranks: Dict[str, float] = {}
    i = 0
    n = len(items)
    while i < n:
        j = i
        v = items[i][1]
        while j + 1 < n and items[j + 1][1] == v:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based average rank
        for k in range(i, j + 1):
            ranks[items[k][0]] = avg_rank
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

def compute_best_method_for_split(pred_eval: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
                                  PRED_METRICS: Dict[str, Any],
                                  METRICS: Dict[str, Any],
                                  ts_names) -> Dict[str, str]:
    """
    Compute the best predictor per time series using rank-based, equal-weight aggregation.
    Each pred_metric contributes equally to the final score.
    Within a pred_metric, all inner metric_name components contribute equally.
    """
    predictors = list(pred_eval.keys())
    ts_keys = [str(ts) for ts in ts_names]

    # determine direction per pred_metric; default to lower-is-better if unknown
    dir_map: Dict[str, bool] = {}
    for pm_name, pm_obj in PRED_METRICS.items():
        gb = _is_greater_better(pm_obj)
        dir_map[pm_name] = bool(gb) if gb is not None else False

    best_by_ts: Dict[str, str] = {}

    for ts in ts_keys:
        # collect per-pred_metric utilities averaged over inner metrics
        pm_avg_utils: Dict[str, Dict[str, float]] = {pm: {} for pm in PRED_METRICS.keys()}

        for pm_name in PRED_METRICS.keys():
            is_higher_better = dir_map[pm_name]
            util_sum_pm = defaultdict(float)
            util_cnt_pm = defaultdict(int)

            for metric_name in METRICS.keys():
                values: Dict[str, float] = {}
                for pred_name in predictors:
                    try:
                        val = pred_eval[pred_name][pm_name][metric_name][ts]
                    except KeyError:
                        continue
                    if val is None or (isinstance(val, float) and math.isnan(val)):
                        continue
                    values[pred_name] = val
                if not values:
                    continue

                ranks = _rank_with_ties(values, reverse=is_higher_better)
                utils = _utilities_from_ranks(ranks)
                for pred_name, u in utils.items():
                    util_sum_pm[pred_name] += u
                    util_cnt_pm[pred_name] += 1

            for pred_name in predictors:
                if util_cnt_pm[pred_name] > 0:
                    pm_avg_utils[pm_name][pred_name] = util_sum_pm[pred_name] / util_cnt_pm[pred_name]

        composite: Dict[str, float] = {}
        for pred_name in predictors:
            vals = [pm_avg_utils[pm].get(pred_name) for pm in PRED_METRICS.keys() if pred_name in pm_avg_utils[pm]]
            composite[pred_name] = (sum(vals) / len(vals)) if vals else float("-inf")

        best_pred = max(sorted(composite.keys()), key=lambda p: composite[p])
        best_by_ts[ts] = best_pred

    return best_by_ts

# --- New: evaluation of test best_method against nearest validation best_methods ---

def _normalize_neighbor_list(neighbors) -> list[tuple[str, Optional[float]]]:
    """
    Normalize various neighbor formats to a list of (neighbor_ts_key, distance).
    Handles:
      - None
      - pandas.DataFrame with columns like ['ts','dist'] or index as ts and a distance column
      - pandas.Series with index=ts and values=distance, or values=list of ts
      - numpy arrays of shape (n,) -> ts, (n,2) -> (ts, dist)
      - lists/tuples of ts, (ts,), (ts, dist)
      - dicts with keys 'ts'/'series'/'name'/'key'/'id' and optional 'dist'/'distance'
      - single scalar ts
    Distances are passed through when available; otherwise None.
    """
    norm: list[tuple[str, Optional[float]]] = []

    # None -> empty
    if neighbors is None:
        return norm

    # pandas DataFrame
    if isinstance(neighbors, pd.DataFrame):
        df = neighbors
        if df.empty:
            return norm

        # try explicit column names first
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

        # fallbacks: assume first column is ts, second column distance if present
        if df.shape[1] >= 2:
            ts_col = df.columns[0]
            dist_col = df.columns[1]
            for _, row in df.iterrows():
                norm.append((str(row[ts_col]), row[dist_col]))
            return norm

        # final fallback: single distance column with ts in the index
        only_col = df.columns[0]
        for idx, row in df.iterrows():
            norm.append((str(idx), row[only_col]))
        return norm

    # pandas Series
    if isinstance(neighbors, pd.Series):
        s = neighbors
        # numeric values treated as distances keyed by ts
        if np.issubdtype(s.values.dtype, np.number):
            for idx, val in s.items():
                norm.append((str(idx), float(val)))
        else:
            # values are ts keys
            for v in s.tolist():
                norm.append((str(v), None))
        return norm

    # numpy ndarray
    if isinstance(neighbors, np.ndarray):
        arr = neighbors
        if arr.ndim == 2 and arr.shape[1] >= 2:
            for row in arr:
                norm.append((str(row[0]), float(row[1])))
        else:
            for v in arr:
                norm.append((str(v), None))
        return norm

    # list / tuple
    if isinstance(neighbors, (list, tuple)):
        iterable = neighbors
    else:
        # single scalar or unknown object — treat as one neighbor without distance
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
                                      best_method_val: Dict[str, str]) -> Dict[str, Any]:
    """
    Build a validation view comparing each test series' actual best method to the best methods
    of its nearest validation series. Returns per-series details and a summary with additional
    'quadrant' inputs for plotting a true/false quadrant.
    """
    by_ts: Dict[str, Any] = {}
    n_test = 0
    top1_hits = 0
    mrr_sum = 0.0
    hit_at_k_counts = {1: 0, 3: 0, 5: 0}

    # inputs collected for quadrant plotting
    rr_map: Dict[str, float] = {}          # reciprocal_rank per ts
    margin_map: Dict[str, Optional[float]] = {}  # distance margin per ts (dist2 - dist1)
    top1_map: Dict[str, bool] = {}         # correctness per ts
    dist1_map: Dict[str, Optional[float]] = {}
    dist2_map: Dict[str, Optional[float]] = {}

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

        # extract neighbor distances to compute margin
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

        # store quadrant inputs
        rr_map[ts_key] = rr
        margin_map[ts_key] = margin
        top1_map[ts_key] = bool(top1_agree)
        dist1_map[ts_key] = float(dist1) if isinstance(dist1, (int, float, np.floating)) else None
        dist2_map[ts_key] = float(dist2) if isinstance(dist2, (int, float, np.floating)) else None

    # defaults for quadrant thresholds
    x_thresh_default = 0.5
    margins = np.array([v for v in margin_map.values() if v is not None], dtype=float)
    y_thresh_default = float(np.nanmedian(margins)) if margins.size > 0 else None

    summary = {
        "n_test": n_test,
        "top1_accuracy": (top1_hits / n_test) if n_test else None,
        "mrr": (mrr_sum / n_test) if n_test else None,
        "hit_at_k": {str(k): (v / n_test) if n_test else None for k, v in hit_at_k_counts.items()},
        # new: everything needed to build a quadrant plot or confusion-style view
        "quadrant": {
            "x_metric": "reciprocal_rank",
            "x_values": rr_map,                 # dict ts -> float in [0,1]
            "x_thresh_default": x_thresh_default,
            "y_metric": "margin",
            "y_values": margin_map,             # dict ts -> float or None
            "y_thresh_default": y_thresh_default,
            "correct_label": "top1_agree",
            "correct_values": top1_map,         # dict ts -> bool
            "extras": {
                "dist1": dist1_map,
                "dist2": dist2_map,
            },
        },
    }

    return {"by_ts": by_ts, "summary": summary}

def run_experiment(df: pd.DataFrame,
                   *,
                   freq: int,
                   fc_horizon: int,
                   n: int,
                   model_name: str,
                   model_params: dict,
                   METRICS: Optional[Dict[str, Any]] = None,
                   PREDICTORS: Optional[Dict[str, Any]] = None,
                   PRED_METRICS: Optional[Dict[str, Any]] = None,
                   exclude_predictors: Optional[Set[str]] = None) -> Dict[str, Any]:
    """
    Execute the full pipeline and return a structured dict.
    If METRICS, PREDICTORS, or PRED_METRICS are not provided, use the imported registries.
    The default exclusion is {"best_method"}.
    """
    if exclude_predictors is None:
        exclude_predictors = {"best_method"}

    METRICS = _resolve_registry(METRICS, REG_METRICS, "METRICS")
    PREDICTORS = _resolve_registry(PREDICTORS, REG_PREDICTORS, "PREDICTORS")
    PRED_METRICS = _resolve_registry(PRED_METRICS, REG_PRED_METRICS, "PRED_METRICS")

    splits = make_splits(df, n=n, fc_horizon=fc_horizon, freq=freq)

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

    # compute fc, fc_eval, predictions, pred_eval, and best_method per split
    for count_split, (split_name, df_split) in enumerate(splits.items()):
        with timed(f"{split_name}: fc"):
            fc = compute_fc_for_split(df_split, model_name, model_params, fc_horizon)   # dict with string keys
        with timed(f"{split_name}: fc_eval"):
            fc_eval = evaluate_fc(df_split, fc, METRICS, fc_horizon)
        with timed(f"{split_name}: features"):
            X = build_features(df_split, fc_horizon)
        with timed(f"{split_name}: preds"):
            pred, payload_path, dict_nearest_ts = make_predictions(
                df_split=df_split,
                X=X,
                fc=fc,
                model_name=model_name,
                model_params=model_params,
                fc_horizon=fc_horizon,
                PREDICTORS=PREDICTORS,
                exclude=exclude_predictors,
            )
        with timed(f"{split_name}: pred_eval"):
            pred_eval = evaluate_predictions(fc_eval, pred, PRED_METRICS)

        with timed(f"{split_name}: best_method"):
            # compute best predictor per time series and attach it to the split
            best_method = compute_best_method_for_split(
                pred_eval=pred_eval,
                PRED_METRICS=PRED_METRICS,
                METRICS=METRICS,
                ts_names=df_split.columns,
            )

        if count_split == 0:
            out["splits"][split_name] = {
                "df": df_split,
                "features": X,
                "fc": fc,          # dict, keyed by series name (string)
                "fc_eval": fc_eval,
                "pred": pred,
                "pred_eval": pred_eval,
                "best_method": best_method,
            }
        else:
            out["splits"][split_name] = {
                "df": df_split,
                "features": X,
                "fc": fc,          # dict, keyed by series name (string)
                "fc_eval": fc_eval,
                "pred": pred,
                "pred_eval": pred_eval,
                "best_method": best_method,
                "nearest_ts_train": dict_nearest_ts
            }

        if (model_params or {}).get("_simcv_cleanup"):
            try:
                os.remove(payload_path)
            except OSError:
                pass

    # nearest validation series for each test series
    from afmo.helpers import find_nearest_series_euclidean
    dict_nearest_ts = {}
    with timed(f"nearest series test val"):
        for ts in out["splits"]["test"]["df"].columns:
            x_ts = out["splits"]["test"]["features"].loc[ts]
            dict_nearest_ts[str(ts)] = find_nearest_series_euclidean(
                out["splits"]["val"]["features"],
                x_ts,
                k=len(out["splits"]["val"]["df"].columns),
            )
    out["splits"]["test"]["nearest_ts_val"] = dict_nearest_ts

    with timed(f"best_method_eval"):
        # new: evaluate test best_method against nearest validation best_methods
        best_method_eval = compute_best_method_eval_for_test(
            nearest_ts_val_map=out["splits"]["test"]["nearest_ts_val"],
            best_method_test=out["splits"]["test"]["best_method"],
            best_method_val=out["splits"]["val"]["best_method"],
        )
    out["splits"]["test"]["best_method_eval"] = best_method_eval

    return out

# # quick smoke-test example
# dict_res = run_experiment(df=pd.DataFrame(np.full((200, 3), 2)),
#                           freq=52,
#                           fc_horizon=12,
#                           n=5,
#                           model_name='AUTOARIMA',
#                           model_params={})


# # Example:
# figs = plot_study_histograms(dict_res)
# for name, fig in figs.items():
#     fig.show()
# for name, fig in make_quadrant_best_method_eval(dict_res).items():
#     fig.show()
#print("")