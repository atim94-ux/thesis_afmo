"""Feature functions for individual time series (src/afmo/features.py).

This module implements a plugin system: new features can be added
by defining a function and decorating it with :func:`@register`.

The *feature registry* (``FEATURES``) lives in :mod:`afmo.core.registry`.

Example
-------
>>> import pandas as pd
>>> from afmo.features import compute_featuresweighted_permutation_entropy
>>> s = pd.Series([1.0, 2.0, 3.0])
>>> out = compute_features(s)
>>> isinstance(out, dict)
True
"""

from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import pandas as pd

import warnings

from scipy.stats import linregress
from statsmodels.tools.sm_exceptions import InterpolationWarning

from .helpers import calculate_seasonal_strength, infer_period, calculate_trend_strength

warnings.filterwarnings("ignore", category=InterpolationWarning,message=r".*The test statistic is outside of the range of p-values available in the*")

# Prefer ARCH; fall back to statsmodels
try:
    from arch.unitroot import ADF as ARCH_ADF, KPSS as ARCH_KPSS
except Exception:
    ARCH_ADF = None
    ARCH_KPSS = None

try:
    from statsmodels.stats.diagnostic import acorr_ljungbox
except Exception:
    acorr_ljungbox = None

try:
    from statsmodels.tsa.stattools import adfuller as SM_ADF, kpss as SM_KPSS, bds
except Exception:
    SM_ADF = None
    SM_KPSS = None
    bds = None

# Import the central registry and expose a short alias `register`
from .core.registry import FEATURES, register_feature as register

# --------------------------------------------------------------------------------------
# Public helper to compute one or many features dynamically
# --------------------------------------------------------------------------------------
def compute_features(y: pd.Series, features: Optional[list[str]] = None) -> Dict[str, Optional[float]]:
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
    names = list(FEATURES.keys()) if features is None else list(features)
    out: Dict[str, Optional[float]] = {}
    for name in names:
        func = FEATURES.get(name)
        if func is None:
            continue
        try:
            out[name] = func(y)
        except Exception:
            out[name] = None
    return out

def get_feature_values(y: pd.Series) -> dict:
    """Compute **all registered time-series features** for a series.

    Returns a mapping ``{feature_name: value_or_None}``. The list of features
    is discovered dynamically from the central registry in :mod:`afmo.features`,
    so adding/removing features only requires edits in ``features.py``.
    """
    try:
        return compute_features(y)
    except Exception:
        # Very defensive fallback: empty dict on failure
        return {}

def _as_clean_series(y: pd.Series) -> pd.Series:
    s = pd.to_numeric(pd.Series(y).astype(float), errors="coerce").dropna()
    return s

def get_feature_names_by_group(group: str) -> list[str]:
    """
    Collects the names of all registered features that belong to a specific group.
    Features are assigned to a group by setting the '.group' attribute on the function object.

    Args:
        group: The name of the group to filter by (e.g., 'meta_learning').

    Returns:
        A list of feature names.
    """
    names = []
    for name, func in FEATURES.items():
        if hasattr(func, 'group') and func.group == group:
            names.append(name)
    return names


# --------------------------------------------------------------------------------------
# Built-in example feature (kept for documentation and tests)
# --------------------------------------------------------------------------------------

# ADF p-value
def _interpret_adf(value):
    if value is None:
        return "No result (insufficient data)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    return "Unit root rejected (stationary)" if v < 0.05 else "Cannot reject unit root"

def _adf_pvalue(y: pd.Series) -> float:
    """
    Returns a numeric p-value. Strategy:
    1) If series is constant or too short, return 1.0 (cannot reject unit root).
    2) Try ARCH; else statsmodels; on any error, return 1.0.
    """
    s = _as_clean_series(y)
    if len(s) < 20 or s.std(ddof=1) == 0 or s.nunique(dropna=True) < 2:
        return 1.0
    # ARCH
    if ARCH_ADF is not None:
        try:
            res = ARCH_ADF(s, trend="c")
            return float(res.pvalue)
        except Exception:
            pass
    # statsmodels fallback
    if SM_ADF is not None:
        try:
            _, p, *_ = SM_ADF(s, regression="c", autolag="AIC")
            return float(p)
        except Exception:
            return 1.0
    return 1.0
@register
def adf_pvalue(y: pd.Series) -> Optional[float]:
    """Augmented Dickey–Fuller unit-root test (returns p-value)."""
    try:
        return _adf_pvalue(y)
    except Exception:
        return None
adf_pvalue.name = "ADF p-value"
adf_pvalue.note = "H0: unit root (non-stationary). Small p rejects H0."
adf_pvalue.interpret = _interpret_adf

# BDS p-value
def _bds_pvalue(y: pd.Series, max_dim: int = 2) -> Optional[float]:
    s = _as_clean_series(y)
    if len(s) < 2:
        return None
    try:
        x = np.asarray(s, dtype=float)
        stat, pvals = bds(x)
        return float(pvals)
    except Exception:
        return None
def _interpret_bds(value):
    if value is None:
        return "No result (insufficient data)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    return "I.I.D. (no dependence detected)" if v > 0.05 else "Non-IID structure detected"
@register
def bds_pvalue(y: pd.Series) -> Optional[float]:
    """Brock–Dechert–Scheinkman (BDS) test for i.i.d. (returns p-value)."""
    try:
        return _bds_pvalue(y)
    except Exception:
        return None
bds_pvalue.name = "BDS p-value"
bds_pvalue.note = "H0: i.i.d. (no dependence/nonlinearity). Small p rejects H0."
bds_pvalue.interpret = _interpret_bds

@register
def coefficient_of_variation(y: pd.Series) -> Optional[float]:
    """Scaled dispersion: standard deviation divided by absolute mean.

    Returns ``None`` if the series is empty or the mean is ~0.
    """
    if y is None or len(y) == 0:
        return None
    x = pd.Series(y).astype(float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return None
    mu = float(x.mean())
    sd = float(x.std(ddof=1)) if len(x) >= 2 else 0.0
    if abs(mu) < 1e-12:
        return None
    return sd / abs(mu)
coefficient_of_variation.name = "Coefficient of Variation"
coefficient_of_variation.note = "Standard deviation divided by the absolute mean."
coefficient_of_variation.interpret = lambda v: (
    "No result (insufficient data)" if v is None else
    ("Low dispersion" if v < 0.2 else "Moderate dispersion" if v < 0.5 else "High dispersion")
)

# Hurst exponent
def _hurst_exponent(y: pd.Series) -> Optional[float]:
    # Classic rescaled-range (R/S) H exponent.
    # - Works well for series with length >= 20
    # - Returns a value typically in [0,1]
    s = pd.to_numeric(pd.Series(y).astype(float), errors="coerce").dropna()
    N = len(s)
    if N < 20:
        return None
    try:
        # chunk sizes for R/S calculation
        lags = np.floor(np.logspace(1, np.log10(N // 2), num=20)).astype(int)
        lags = np.unique(lags)
        tau = []
        for lag in lags:
            if lag < 2 or lag >= N:
                continue
            # Standard deviation of differenced series
            diff = s.diff(lag).dropna()
            if len(diff) > 0:
                tau.append(np.sqrt(np.var(diff, ddof=1)))
        if len(tau) < 2:
            return None
        x = np.log(lags[:len(tau)])
        ylog = np.log(np.maximum(tau, 1e-12))
        H = float(np.polyfit(x, ylog, 1)[0])
        return max(min(H, 1.0), 0.0)
    except Exception:
        return None
def _interpret_hurst(value):
    if value is None:
        return "No result (insufficient data)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    if v < 0.45:
        return "Mean-reverting"
    elif v <= 0.55:
        return "Random walk-like"
    else:
        return "Persistent (trending)"

@register
def hurst_exponent(y: pd.Series) -> Optional[float]:
    """Long-range dependence / roughness estimate via log-log scaling."""
    try:
        return _hurst_exponent(y)
    except Exception:
        return None
hurst_exponent.name = "Hurst exponent"
hurst_exponent.note = "<0.5 = mean-reverting, ≈0.5 = random walk, >0.5 = persistent."
hurst_exponent.interpret = _interpret_hurst

# KPSS p-value
def _kpss_pvalue(y: pd.Series) -> float:
    """
    Returns a numeric p-value. Strategy:
    1) If series is constant or too short, return 1.0 (do not reject stationarity).
    2) Try ARCH; else statsmodels; on any error, return 1.0.
    """
    s = _as_clean_series(y)
    if len(s) < 20 or s.std(ddof=1) == 0 or s.nunique(dropna=True) < 2:
        return 1.0
    # ARCH
    if ARCH_KPSS is not None:
        try:
            res = ARCH_KPSS(s, trend="c")
            return float(res.pvalue)
        except Exception:
            pass
    # statsmodels fallback
    if SM_KPSS is not None:
        try:
            _, p, *_ = SM_KPSS(s, regression="c", nlags="auto")
            return float(p)
        except Exception:
            return 1.0
    return 1.0

def _interpret_kpss(value):
    if value is None:
        return "No result (insufficient data)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    return "Stationarity rejected" if v < 0.05 else "Cannot reject stationarity"

@register
def kpss_pvalue(y: pd.Series) -> Optional[float]:
    """KPSS test for (trend-)stationarity (returns p-value)."""
    try:
        return _kpss_pvalue(y)
    except Exception:
        return None
kpss_pvalue.name = "KPSS p-value"
kpss_pvalue.note = "H0: (trend-)stationary. Small p rejects H0."
kpss_pvalue.interpret = _interpret_kpss

# Ljung–Box p-value
def _ljung_box_pvalue(y: pd.Series, lags: int = 20) -> Optional[float]:
    s = _as_clean_series(y)
    if acorr_ljungbox is None or len(s) < 5:
        return None
    try:
        L = min(lags, max(1, len(s) // 4))
        res = acorr_ljungbox(s, lags=[L], return_df=True)
        return float(res["lb_pvalue"].iloc[-1])  # position-based indexing into DataFrame
    except Exception:
        return None
def _interpret_ljung_box(value):
    if value is None:
        return "No result (insufficient data)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    return "No autocorrelation detected" if v > 0.05 else "Autocorrelation present"

@register
def ljung_box_pvalue(y: pd.Series) -> Optional[float]:
    """Portmanteau test for autocorrelation (returns p-value)."""
    try:
        return _ljung_box_pvalue(y)
    except Exception:
        return None
ljung_box_pvalue.name = "Ljung-Box p-value"
ljung_box_pvalue.note = "H0: no autocorrelation up to the selected lag. Small p rejects H0."
ljung_box_pvalue.interpret = _interpret_ljung_box

# Runs sign-change ratio
def _interpret_runs_ratio(value):
    if value is None:
        return "No result (insufficient data)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    if v < 0.10:
        return "Very few sign changes (strong persistence)"
    elif v < 0.40:
        return "Few sign changes (possible trend)"
    elif v <= 0.70:
        return "Moderate sign changes"
    else:
        return "Many sign changes (noisy)"

def _runs_ratio_sign_changes(y: pd.Series) -> Optional[float]:
    """Fraction of step-to-step sign flips; 0↔nonzero counts as a change."""
    s = _as_clean_series(y)
    n = len(s)
    if n < 2:
        return 0.0
    signs = np.sign(s.values)  # -1, 0, +1
    changes = np.sum(signs[1:] != signs[:-1])
    return float(changes / (n - 1))
@register
def runs_ratio_sign_changes(y: pd.Series) -> Optional[float]:
    """Share of sign flips in first-differences; lower means smoother/persistent."""
    try:
        return _runs_ratio_sign_changes(y)
    except Exception:
        return None
runs_ratio_sign_changes.name = "Runs sign-change ratio"
runs_ratio_sign_changes.note = "Share of sign flips in the signal (0≈none, 1≈every step)."
runs_ratio_sign_changes.interpret = _interpret_runs_ratio

# Weighted Permutation Entropy
def _weighted_permutation_entropy(y: pd.Series, m: int = 3, tau: int = 1) -> Optional[float]:
    s = _as_clean_series(y)
    if len(s) < m * tau + 1:
        return None
    try:
        X = np.array([s.values[i:i + (m * tau):tau] for i in range(len(s) - (m - 1) * tau)])
        # weights currently not used in the Shannon calc, but structure allows extension
        patterns = np.argsort(X, axis=1)
        _, counts = np.unique(patterns, axis=0, return_counts=True)
        probs = counts / counts.sum()
        H = -(probs * np.log(probs + 1e-12)).sum()
        Hmax = np.log(np.math.factorial(m))
        wpe = float(H / Hmax)
        return min(max(wpe, 0.0), 1.0)
    except Exception:
        return None
def _interpret_wpe(value):
    if value is None:
        return "No result (insufficient data)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    if v < 0.3:
        return "Low complexity (predictable)"
    elif v < 0.7:
        return "Moderate complexity"
    else:
        return "High complexity/random-like"

@register
def weighted_permutation_entropy(y: pd.Series) -> Optional[float]:
    """Complexity of the series based on ordinal patterns (weighted variant)."""
    try:
        return _weighted_permutation_entropy(y)
    except Exception:
        return None
weighted_permutation_entropy.name = "Weighted Permutation Entropy"
weighted_permutation_entropy.note = "0 = predictable, 1 = highly complex/random."
weighted_permutation_entropy.interpret = _interpret_wpe


# MetaLearning Feature Priorities:

# Priority 1
# Trend Strength (Medium Complexity)
@register
def trend_strength(y: pd.Series) -> Optional[float]:
    try:
        s = _as_clean_series(y)
        period = infer_period(y)
        if len(s) < 2 * period:
            if len(s) < 2:
                return 0.0
            slope, _, r_value, _, _ = linregress(x=np.arange(len(s)), y=s.values)
            return abs(r_value ** 2)  # r-squared as trend strength
        return calculate_trend_strength(s, period)

    except Exception:
        return None


trend_strength.name = "Trend Strength"
trend_strength.note = "0 = no trend, 1 = strong trend."
trend_strength.group = 'meta_learning'
trend_strength.interpret = lambda v: (
    "No result (insufficient data)" if v is None else
    ("No trend" if v < 0.1 else "Weak trend" if v < 0.4 else "Moderate trend" if v < 0.7 else "Strong trend")
)


# Seasonal Strength (Medium Complexity)
@register
def seasonal_strength(y: pd.Series) -> Optional[float]:
    try:
        s = _as_clean_series(y)
        period = infer_period(s)

        return calculate_seasonal_strength(s, period)
    except Exception:
        return None


seasonal_strength.name = "Seasonal Strength"
seasonal_strength.note = "0 = no seasonality, 1 = strong seasonality."
seasonal_strength.group = 'meta_learning'
seasonal_strength.interpret = lambda v: (
    "No result (insufficient data)" if v is None else
    (
        "No seasonality" if v < 0.1 else "Weak seasonality" if v < 0.4 else "Moderate seasonality" if v < 0.7 else "Strong seasonality")
)

# ACF Lag 1 (Low Complexity)
# Series Length (Very Low Complexity)

# Priority 2
# Skewness (Very Low Complexity)
# Kurtosis (Very Low Complexity)
# Differencing ACF1 (Low Complexity)

# Priority 3
# Stability (Low Complexity)
# Lumpiness (Low Complexity)
# ACF Lag 5 (Sum of Squares) (Low Complexity)
# PACF Lag 5 (Sum of Squares) (Low Complexity)

# Priority 4
# Spikiness (Medium to High Complexity)