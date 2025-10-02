"""Forecast error metrics with a plugin registry.

To add a new metric, implement ``metric(y_true, y_pred) -> float`` and
decorate it with :func:`register_metric`.
"""
from __future__ import annotations
from typing import Optional, Dict, Iterable
import numpy as np
import pandas as pd
from .core.registry import register_metric, METRICS

def _clean_pair(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    diff = len(yt) - len(yp)
    if diff > 0:
        yt = yt[diff:]
    elif diff < 0:
        yp = yp[-diff:]  # diff is negative
    mask = ~(np.isnan(yt) | np.isnan(yp) | np.isinf(yt) | np.isinf(yp))
    yt = yt[mask]
    yp = yp[mask]
    return yt, yp

@register_metric
def smape(y_true, y_pred) -> Optional[float]:
    """Symmetric mean absolute percentage error (sMAPE).

    Defined as:
        mean( |y - yhat| / (|y| + |yhat|) )
    """
    yt, yp = _clean_pair(y_true, y_pred)
    if yt.size == 0 or yp.size == 0:
        return 0.0
    denom = np.abs(yt) + np.abs(yp)
    denom = np.where(denom < 1e-12, np.nan, denom)
    frac = np.abs(yt - yp) / denom
    val = np.nanmean(frac)
    if np.isnan(val):
        if y_true.sum() == 0.0 and y_pred.sum() == 0.0:
            return 0.0
        else:
            print('TEST D ', y_true, y_pred, y_true.sum(), y_pred.sum())
            return 1.0
    return float(val)

@register_metric
def mae(y_true, y_pred):
    """Mean Absolute Error (NaN/inf safe)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if yt.size == 0:
        return None
    return float(np.mean(np.abs(yt - yp)))

@register_metric
def rmse(y_true, y_pred):
    """Root Mean Squared Error (NaN/inf safe)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if yt.size == 0:
        return None
    return float(np.sqrt(np.mean((yt - yp) ** 2)))

def compute_metrics(y_true, y_pred, metrics: Optional[Iterable[str]] = None) -> Dict[str, Optional[float]]:
    """Compute selected (or all) registered metrics for a forecast.

    Any metric that throws an exception results in a value of ``None`` so a
    single failure never breaks the pipeline.

    Parameters
    ----------
    metrics : list[str] or None
        If ``None``, compute **all** registered metrics.
    """
    names = list(METRICS.keys()) if metrics is None else list(metrics)
    out: Dict[str, Optional[float]] = {}
    for name in names:
        func = METRICS.get(name)
        if func is None:
            continue
        try:
            out[name] = func(y_true, y_pred)
        except Exception:
            out[name] = None
    return out

def compute_metric(name, y_true, y_pred, metrics: Optional[Iterable[str]] = None) -> Dict[str, Optional[float]]:
    """Compute selected (or all) registered metrics for a forecast.

    Any metric that throws an exception results in a value of ``None`` so a
    single failure never breaks the pipeline.

    Parameters
    ----------
    metrics : list[str] or None
        If ``None``, compute **all** registered metrics.
    """
    func = METRICS.get(name)
    if func is None:
        return {}
    try:
        return func(y_true, y_pred)
    except Exception:
        return {}

def get_metric_values(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Compute **all registered time-series features** for a series.

    Returns a mapping ``{feature_name: value_or_None}``. The list of features
    is discovered dynamically from the central registry in :mod:`afmo.features`,
    so adding/removing features only requires edits in ``features.py``.
    """
    try:
        return compute_metrics(y_true, y_pred)
    except Exception:
        # Very defensive fallback: empty dict on failure
        return {}
    
def get_metric_value(name, y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Compute **all registered time-series features** for a series.

    Returns a mapping ``{feature_name: value_or_None}``. The list of features
    is discovered dynamically from the central registry in :mod:`afmo.features`,
    so adding/removing features only requires edits in ``features.py``.
    """
    try:
        return compute_metric(name, y_true, y_pred)
    except Exception:
        # Very defensive fallback: empty dict on failure
        return {}