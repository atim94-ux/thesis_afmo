from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Tuple, Optional, Dict, Any

from .core.registry import PREDICTOR_METRICS, register_predictor_metric as register

def compute_pred_metric(name, **kwargs) -> dict:
    func = PREDICTOR_METRICS.get(name)
    try:
        return func(**kwargs)
    except Exception:
        return {}

def get_pred_metric_value(name, **kwargs) -> dict:
    try:
        return compute_pred_metric(name, **kwargs)
    except Exception:
        # Very defensive fallback: empty dict on failure
        return {}

# @register
# def abs_diff(x_true, x_pred, x_scale: tuple = (0, 1), **kwargs) -> dict:
#     if isinstance(x_true, pd.Series):
#         a = x_true.squeeze()
#     else:
#         a = x_true
#     if isinstance(x_pred, pd.Series):
#         b = x_pred.squeeze()
#     else:
#         b = x_pred
#     return np.abs(a - b)
# abs_diff.name = "Absolute Error"

# @register
# def mis(x_true: float,
#         x_interval: Tuple[float, float],
#         x_scale: Optional[Tuple[float, float]] = (0, 1),
#         *,
#         alpha: float = 0.05,
#         normalize: bool = True,
#         **kwargs) -> Dict[str, Any]:
#     """
#     Mean Interval Score for a single interval:
#       MIS_α(l,u;y) = (u-l) + (2/α)*(l-y)*1{y<l} + (2/α)*(y-u)*1{y>u}
#     Lower is better. Optionally normalized by data range from x_scale.
#     """
#         # extract lower/upper
#     if isinstance(x_interval[0], pd.Series):
#         l = x_interval[0].squeeze()
#         u = x_interval[1].squeeze()
#     else:
#         l, u = x_interval
#     if x_true is None or x_interval is None or len(x_interval) != 2 or not (0 < alpha < 1):
#         return {"score": math.nan, "normalized_score": math.nan, "covered": None, "width": math.nan}

#     if math.isnan(l) or math.isnan(u) or math.isnan(x_true):
#         return {"score": math.nan, "normalized_score": math.nan, "covered": None, "width": math.nan}

#     if l > u:   # make sure order is valid
#         l, u = u, l

#     width = u - l
#     under_pen = (2.0 / alpha) * (l - x_true) if x_true < l else 0.0
#     over_pen  = (2.0 / alpha) * (x_true - u) if x_true > u else 0.0
#     score = width + under_pen + over_pen
#     covered = (l <= x_true <= u)

#     norm_score = math.nan
#     if normalize and x_scale is not None and len(x_scale) == 2:
#         xmin, xmax = x_scale
#         rng = xmax - xmin
#         if isinstance(rng, (int, float)) and rng > 0:
#             norm_score = score / rng

#     dict_res = {
#         "score": float(score),
#         "normalized_score": float(norm_score) if not math.isnan(norm_score) else math.nan,
#         "covered": bool(covered),
#         "width": float(width),
#         "alpha": float(alpha),
#     }

#     return dict_res["normalized_score"]
# mis.name = "Mean Interval Score"

import math
from typing import Any, Dict, Optional, Tuple, List, Union
import numpy as np
import pandas as pd

Number = Union[int, float, np.number]

def _to_float_scalar(x: Any, default: float = math.nan) -> float:
    """Robust scalar conversion for Python / numpy / pandas inputs."""
    if x is None:
        return default
    if isinstance(x, pd.Series):
        arr = x.to_numpy()
    else:
        arr = np.asarray(x)

    if arr.size == 0:
        return default
    arr = arr.astype(float).reshape(-1)

    # If multiple values arrive unexpectedly, use median (robust) instead of crashing
    val = np.nanmedian(arr)
    return float(val) if np.isfinite(val) else default


@register
def abs_diff(
    x_true,
    x_pred,
    x_scale: tuple = (0, 1),
    *,
    normalize: bool = False,
    invalid_fallback: float = 1e12,
    eps: float = 1e-12,
    **kwargs
):
    # finite fallback absichern
    try:
        fb = float(invalid_fallback)
    except Exception:
        fb = 1e12
    if not np.isfinite(fb):
        fb = 1e12

    def _to_arr(x):
        if isinstance(x, pd.Series):
            x = x.to_numpy()
        return np.asarray(x, dtype=float)

    # sichere Konvertierung
    try:
        a = _to_arr(x_true)
        b = _to_arr(x_pred)
    except Exception:
        return fb

    # Form robust machen:
    # - Skalar gegen Array: Skalar aufblasen
    # - sonst bei Konflikt auf gemeinsame Länge kürzen
    if a.ndim == 0 and b.ndim > 0:
        a = np.full(b.shape, float(a), dtype=float)
    elif b.ndim == 0 and a.ndim > 0:
        b = np.full(a.shape, float(b), dtype=float)
    elif a.shape != b.shape:
        a = a.ravel()
        b = b.ravel()
        n = min(a.size, b.size)
        if n == 0:
            return fb
        a = a[:n]
        b = b[:n]

    # Jetzt ggf. broadcasten
    try:
        a, b = np.broadcast_arrays(a, b)
    except Exception:
        a = np.ravel(a)
        b = np.ravel(b)
        n = min(a.size, b.size)
        if n == 0:
            return fb
        a, b = a[:n], b[:n]

    # Fehler finite-first: ungültige Paare bekommen Penalty, nicht 0
    err = np.full(a.shape, fb, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    if np.any(valid):
        err[valid] = np.abs(a[valid] - b[valid])

    # optionale Normalisierung
    if normalize and isinstance(x_scale, (tuple, list)) and len(x_scale) == 2:
        xmin = float(np.asarray(x_scale[0], dtype=float))
        xmax = float(np.asarray(x_scale[1], dtype=float))
        rng = xmax - xmin
        if np.isfinite(rng) and rng > eps:
            err = err / rng
        # sonst: unnormalisiert lassen (aber weiterhin finite)

    # letzter finite guard
    err = np.nan_to_num(err, nan=fb, posinf=fb, neginf=fb)

    return float(err) if err.ndim == 0 else err

abs_diff.name = "Absolute Error"



@register
def mis(
    x_true: Number,
    x_interval: Tuple[Any, Any],
    x_scale: Optional[Tuple[Number, Number]] = (0, 1),
    *,
    alpha: float = 0.05,
    normalize: bool = True,
    invalid_fallback: float = 1e12,  # finite penalty instead of NaN
    eps: float = 1e-12,
    **kwargs
) -> float:
    """
    Robust single-interval MIS (finite-first).
    Returns a scalar score (normalized if requested and possible).
    """

    # Validate interval first (before indexing!)
    if x_interval is None or not isinstance(x_interval, (tuple, list)) or len(x_interval) != 2:
        return float(invalid_fallback)

    # Clamp alpha away from 0/1 to avoid division explosions
    if not np.isfinite(alpha):
        alpha = 0.05
    alpha = float(np.clip(alpha, eps, 1.0 - eps))

    y = _to_float_scalar(x_true, default=math.nan)
    l = _to_float_scalar(x_interval[0], default=math.nan)
    u = _to_float_scalar(x_interval[1], default=math.nan)

    # Non-finite inputs -> finite fallback
    if not (np.isfinite(y) and np.isfinite(l) and np.isfinite(u)):
        return float(invalid_fallback)

    if l > u:
        l, u = u, l

    width = max(u - l, 0.0)
    under_pen = (2.0 / alpha) * (l - y) if y < l else 0.0
    over_pen  = (2.0 / alpha) * (y - u) if y > u else 0.0
    score = width + under_pen + over_pen

    # Ensure finite score
    score = float(np.nan_to_num(score, nan=invalid_fallback, posinf=invalid_fallback, neginf=invalid_fallback))

    if normalize:
        if x_scale is not None and isinstance(x_scale, (tuple, list)) and len(x_scale) == 2:
            xmin = _to_float_scalar(x_scale[0], default=math.nan)
            xmax = _to_float_scalar(x_scale[1], default=math.nan)
            rng = xmax - xmin
            if np.isfinite(rng) and rng > eps:
                score = score / rng
            # else: keep raw score (finite), not NaN

    return float(score)

mis.name = "Mean Interval Score"



def rank_based_dual_objective(abs_values: dict, mis_values: dict):
    """Combine two optimization criteria via average ranks (lower is better)."""
    def _ranks(d):
        finite = [(k, float(v)) for k, v in d.items() if np.isfinite(v)]
        if not finite:
            return {k: np.inf for k in d.keys()}
        finite.sort(key=lambda kv: (kv[1], str(kv[0])))
        r = {}
        i = 0
        n = len(finite)
        while i < n:
            j = i
            while j + 1 < n and finite[j + 1][1] == finite[i][1]:
                j += 1
            rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[finite[k][0]] = rank
            i = j + 1
        fallback = len(finite) + 1.0
        for key in d.keys():
            r.setdefault(key, fallback)
        return r

    abs_r = _ranks(abs_values)
    has_mis = any(np.isfinite(v) for v in mis_values.values())
    mis_r = _ranks(mis_values) if has_mis else {k: 0.0 for k in mis_values.keys()}

    out = {}
    for key in abs_values.keys():
        out[key] = (abs_r[key] + mis_r.get(key, 0.0)) / (2.0 if has_mis else 1.0)
    return out
