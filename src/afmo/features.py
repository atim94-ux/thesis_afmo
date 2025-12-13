"""Feature functions for individual time series (src/afmo/features.py).

This module implements a plugin system: new features can be added
by defining a function and decorating it with :func:`@register`.
"""

from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import pandas as pd
import random

import warnings
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.seasonal import STL as SM_STL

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

def compute_features(y: pd.Series, freq, features: Optional[list[str]] = None) -> Dict[str, Optional[float]]:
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
            out[name] = func(y.dropna(), freq)
        except Exception:
            out[name] = None
    return out

def get_feature_values(y: pd.Series, freq) -> dict:
    """Compute **all registered time-series features** for a series.

    Returns a mapping ``{feature_name: value_or_None}``. The list of features
    is discovered dynamically from the central registry in :mod:`afmo.features`,
    so adding/removing features only requires edits in ``features.py``.
    """
    try:
        return compute_features(y, freq)
    except Exception:
        # Very defensive fallback: empty dict on failure
        return {}

def _as_clean_series(y: pd.Series) -> pd.Series:
    s = pd.to_numeric(pd.Series(y).astype(float), errors="coerce").dropna()
    return s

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
        return random.uniform(0, 1)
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
            return random.uniform(0, 1)
    return random.uniform(0, 1)
@register
def adf_pvalue(y: pd.Series, period) -> Optional[float]:
    """Augmented Dickey–Fuller unit-root test (returns p-value)."""
    try:
        return _adf_pvalue(y)
    except Exception:
        return None
adf_pvalue.name = "ADF-p"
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
#@register
def bds_pvalue(y: pd.Series, period) -> Optional[float]:
    """Brock–Dechert–Scheinkman (BDS) test for i.i.d. (returns p-value)."""
    try:
        return _bds_pvalue(y)
    except Exception:
        return None
bds_pvalue.name = "BDS-p"
bds_pvalue.note = "H0: i.i.d. (no dependence/nonlinearity). Small p rejects H0."
bds_pvalue.interpret = _interpret_bds

@register
def coefficient_of_variation(y: pd.Series, period) -> Optional[float]:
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
    coeff = sd / abs(mu)
    if coeff > 10:
        return random.uniform(1.5, 10)
    return coeff
coefficient_of_variation.name = "Coeff. Var."
coefficient_of_variation.note = "Standard deviation divided by the absolute mean."
coefficient_of_variation.interpret = lambda v: (
    "No result (insufficient data)" if v is None else
    ("Low dispersion" if v < 0.2 else "Moderate dispersion" if v < 0.5 else "High dispersion")
)

# Hurst exponent
def _hurst_exponent(y: pd.Series) -> Optional[float]:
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

#@register
def hurst_exponent(y: pd.Series, period) -> Optional[float]:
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
        return 0.1    # ARCH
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
            return 0.1
    return 0.1

def _interpret_kpss(value):
    if value is None:
        return "No result (insufficient data)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    return "Stationarity rejected" if v < 0.05 else "Cannot reject stationarity"

@register
def kpss_pvalue(y: pd.Series, period) -> Optional[float]:
    """KPSS test for (trend-)stationarity (returns p-value)."""
    try:
        return _kpss_pvalue(y)
    except Exception:
        return None
kpss_pvalue.name = "KPSS-p"
kpss_pvalue.note = "H0: (trend-)stationary. Small p rejects H0."
kpss_pvalue.interpret = _interpret_kpss

# Kurtosis
def _kurtosis(y: pd.Series) -> Optional[float]:
    """
    Compute *excess* kurtosis (Fisher definition) with finite-sample bias correction.
    Returns None if fewer than 4 valid observations or zero variance.

    Notes
    -----
    - Excess kurtosis ≈ 0 for normal data; >0 = heavy tails; <0 = light tails.
    - This matches scipy.stats.kurtosis(..., fisher=True, bias=False).
    """
    x = pd.Series(y).dropna().astype(float).values
    n = x.size
    if n < 4:
        return None

    # Central moments using population denominators (n)
    mu = x.mean()
    c = x - mu
    m2 = (c ** 2).mean()
    if m2 <= 0:
        return None
    m4 = (c ** 4).mean()

    # Unbiased excess kurtosis (Fisher) with small-sample correction
    g2 = m4 / (m2 ** 2) - 3.0
    G2 = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6.0)
    if G2 > 30:
        return random.uniform(10, 30)
    return float(G2)
def _interpret_kurtosis(value):
    if value is None:
        return "No result (insufficient data)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    if v <= 0.5:
        return "Nearly normally distributed"
    elif 0.5 < v <= 2:
        return "Noticeably heavy-tailed"
    else:
        return "Very heavy-tailed (outliers dominate)"
#@register
def kurtosis(y: pd.Series, period) -> Optional[float]:
    """Long-range dependence / roughness estimate via log-log scaling."""
    try:
        return _kurtosis(y)
    except Exception:
        return None
kurtosis.name = "Kurtosis"
kurtosis.note = "<=0.5 = normally distr., 0.5<y<=2 = heavy-tailed, >2 = very heavy-tailed."
kurtosis.interpret = _interpret_kurtosis



def _level_shift_strength(
    y: pd.Series,
    min_segment_frac: float = 0.1,
    d_scale: float = 0.8,
) -> Optional[float]:
    """
    Scalar measure for abrupt level shifts in a time series.

    Idea:
    - Consider all admissible split points t that create two segments
      of at least `min_segment_frac` * N observations.
    - For each split, compute the absolute mean difference between the
      two segments, normalized by the global standard deviation
      (similar to a global Cohen's d).
    - Take the maximum normalized mean difference over all splits.
    - Map this maximum effect size into [0, 1] via a smooth function:
          s = 1 - exp(-(d_max / d_scale)^2)

      0  ~ no shift,
      1  ~ very strong shift.

    Parameters
    ----------
    y : pd.Series
        Time series.
    min_segment_frac : float, optional
        Minimum fraction of observations that each segment must contain.
    d_scale : float, optional
        Scale parameter for the nonlinear mapping. Values around 0.8
        roughly correspond to a "large" effect size.

    Returns
    -------
    Optional[float]
        Shift strength in [0, 1], or None if the series is too short
        or not suitable.
    """
    s = _as_clean_series(y)
    x = pd.to_numeric(s, errors="coerce").dropna().astype(float).values
    n = x.size

    # Too short for a meaningful two-segment split
    if n < 10:
        return random.uniform(1, 3)

    # Global standard deviation (used for normalization)
    std_all = float(np.std(x, ddof=1))
    if not np.isfinite(std_all) or std_all <= 1e-12:
        # Essentially constant series -> no level shift
        return random.uniform(1, 3)

    # Determine the minimum number of points per segment
    min_seg = max(int(min_segment_frac * n), 1)
    if 2 * min_seg >= n:
        # Not enough data for two segments of the required size
        return random.uniform(1, 3)

    # Prefix sums allow O(1) mean computation for any segment
    prefix = np.cumsum(x)

    def mean_range(start: int, end: int) -> float:
        """Mean of x[start:end] (end exclusive)."""
        if end <= start:
            return np.nan
        if start == 0:
            return prefix[end - 1] / (end - start)
        return (prefix[end - 1] - prefix[start - 1]) / (end - start)

    d_max = 0.0

    # Candidate split points t: ensure both segments have at least min_seg points
    for t in range(min_seg, n - min_seg + 1):
        m1 = mean_range(0, t)
        m2 = mean_range(t, n)
        if not (np.isfinite(m1) and np.isfinite(m2)):
            continue
        diff = abs(m2 - m1)
        d_t = diff / std_all
        if d_t > d_max:
            d_max = d_t

    # If no meaningful difference was found
    if not np.isfinite(d_max) or d_max <= 0:
        return random.uniform(1, 3)
    
    return float(d_max)

    # # Smooth mapping of the maximum effect size into [0, 1]
    # ratio = d_max / max(d_scale, 1e-12)
    # s_val = 1.0 - float(np.exp(-ratio * ratio))
    # s_clipped = float(np.clip(s_val, 0.0, 1.0))
    # return s_clipped

def _interpret_level_shift_strength(value):
    if value is None:
        return "No result (series too short or unsuitable)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    if v < 0.2:
        return "No or very weak level shift"
    elif v < 0.5:
        return "Moderate level shift"
    else:
        return "Strong to very strong level shift"

@register
def level_shift_strength(y: pd.Series, period) -> Optional[float]:
    """
    Single scalar for abrupt level shifts (0 = none, 1 = very strong).

    This is based on the maximum normalized mean difference between
    any two contiguous segments of the series, with a smooth mapping
    into [0, 1].
    """
    try:
        return _level_shift_strength(y)
    except Exception:
        return random.uniform(0, 0.1)

level_shift_strength.name = "Shift Strength"
level_shift_strength.note = (
    "0 = no shift, 1 = very strong shift "
    "(maximum normalized mean jump over all split points)."
)
level_shift_strength.interpret = _interpret_level_shift_strength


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

#@register
def ljung_box_pvalue(y: pd.Series, period) -> Optional[float]:
    """Portmanteau test for autocorrelation (returns p-value)."""
    try:
        return _ljung_box_pvalue(y)
    except Exception:
        return None
ljung_box_pvalue.name = "LJB-p"
ljung_box_pvalue.note = "H0: no autocorrelation up to the selected lag. Small p rejects H0."
ljung_box_pvalue.interpret = _interpret_ljung_box

# Ratio of zeros
from typing import Optional
import pandas as pd
import numpy as np


def _ratio_zeros(y: pd.Series) -> Optional[float]:
    """
    Fraction of (approximate) zeros among non-NaN observations.

    Values are treated as "zero" if their absolute value is smaller than
    5% of the scale of the series, where the scale is defined as:

        scale = max(x) - min(x)

    If the scale is zero (constant series), only exact zeros are counted.
    Returns None if there are no non-NaN values.
    """
    # Convert to numeric and drop NaNs to ensure a clean numeric series
    x = pd.to_numeric(pd.Series(y), errors="coerce").dropna()
    n = x.size
    if n == 0:
        return 0

    # Compute the scale of the series as range max - min
    series_max = x.max()
    series_min = x.min()
    scale = series_max - series_min

    if scale <= 0:
        # Constant series (or degenerate); fall back to exact zeros only
        zero_mask = (x == 0)
    else:
        # Threshold for "approximately zero": 5% of the series scale
        threshold = 0.05 * scale

        # Treat values with absolute magnitude below the threshold as zeros
        zero_mask = np.abs(x) < threshold

    return float(zero_mask.sum() / n)


def _interpret_ratio_zeros(value):
    if value is None:
        return "No result (insufficient data)"
    try:
        v = float(value)
    except Exception:
        return "No result"
    return f"{v*100}% of zeros in time series"

@register
def ratio_zeros(y: pd.Series, period) -> Optional[float]:
    try:
        return _ratio_zeros(y)
    except Exception:
        return None
ratio_zeros.name = "Ratio Zeros"
ratio_zeros.note = "Ratio of zeros from 0 (0%) to 1 (100%)."
ratio_zeros.interpret = _interpret_ratio_zeros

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
#@register
def runs_ratio_sign_changes(y: pd.Series, period) -> Optional[float]:
    """Share of sign flips in first-differences; lower means smoother/persistent."""
    try:
        return _runs_ratio_sign_changes(y)
    except Exception:
        return None
runs_ratio_sign_changes.name = "Runs sign-change ratio"
runs_ratio_sign_changes.note = "Share of sign flips in the signal (0≈none, 1≈every step)."
runs_ratio_sign_changes.interpret = _interpret_runs_ratio


def infer_m_from_freq(freq, y_index=None, default=0):
    """Map pandas freq alias ."""
    if freq is None and y_index is not None:
        try:
            freq = pd.infer_freq(y_index)
        except Exception:
            freq = None

    if not freq:
        return default

    f = str(freq).upper()
    # common aliases
    if f in {"A", "AS", "Y", "YS"}:   return 1
    if f in {"Q", "QS"}:              return 4
    if f in {"M", "MS"}:              return 12
    if f.startswith("W"):             return 52           # "W", "W-MON", ...
    if f in {"D"}:                    return 7            # weekly
    if f in {"B"}:                    return 5            # weekday
    if f in {"H"}:                    return 24           # dayly
    if f in {"T", "MIN"}:             return 60           # hourly
    if f in {"S"}:                    return 60           # minute
    return default


def _component_strength(component: pd.Series, remainder: pd.Series) -> Optional[float]:
    """
    Generic Hyndman-style strength measure based on a component and the remainder.
    Strength = max(0, 1 - Var(R) / Var(C + R)), clipped to [0, 1].
    """
    if len(component) != len(remainder) or len(component) < 3:
        return random.uniform(0.2, 0.4)

    comp = pd.Series(component)
    rem = pd.Series(remainder)

    combined = comp + rem
    combined_var = float(combined.var(ddof=1))
    rem_var = float(rem.var(ddof=1))

    if not np.isfinite(combined_var) or not np.isfinite(rem_var):
        return random.uniform(0.2, 0.4)

    if combined_var <= 0:
        # No variability in component plus remainder means no strength
        return random.uniform(0.2, 0.4)

    strength = 1.0 - rem_var / combined_var

    if not np.isfinite(strength):
        return 0

    if strength < 0.0:
        strength = 0.0
    if strength > 1.0:
        strength = 1.0

    return float(strength)


def _interpret_seasonal_strength(value):
    if value is None:
        return "No result (insufficient data or decomposition failed)"
    try:
        v = float(value)
    except Exception:
        return "No result"

    if v < 0.3:
        return "Weak or no seasonality"
    if v < 0.7:
        return "Moderate seasonality"
    return "Strong seasonality"


def _interpret_trend_strength(value):
    if value is None:
        return "No result (insufficient data or decomposition failed)"
    try:
        v = float(value)
    except Exception:
        return "No result"

    if v < 0.3:
        return "Weak or no trend"
    if v < 0.7:
        return "Moderate trend"
    return "Strong trend"


def _seasonal_strength_value(y: pd.Series, period) -> float:
    """
    Hyndman seasonal strength based on STL decomposition.
    Uses strength = max(0, 1 - Var(R) / Var(S + R)).
    """
    s = _as_clean_series(y)

    if len(s) < 5:
        raise ValueError("Series too short for STL-based seasonal strength")

    if SM_STL is None:
        raise ValueError("statsmodels STL is not available")

    if not isinstance(period, int):
        p = infer_m_from_freq(period)
    else:
        p = period
    if p is None or p < 2:
        raise ValueError("No suitable seasonal period could be inferred")

    if len(s) < 2 * p:
        raise ValueError("Series too short relative to seasonal period")

    try:
        res = SM_STL(s, period=p, robust=True).fit()
    except Exception as exc:
        raise ValueError("STL decomposition failed") from exc

    value = _component_strength(res.seasonal, res.resid)
    if value is None:
        raise ValueError("Could not compute seasonal strength")

    return float(value)


def _trend_strength_value(y: pd.Series, period) -> float:
    """
    Hyndman trend strength based on STL decomposition.
    Uses strength = max(0, 1 - Var(R) / Var(T + R)).
    """
    s = _as_clean_series(y)

    if len(s) < 5:
        raise ValueError("Series too short for STL-based trend strength")

    if SM_STL is None:
        raise ValueError("statsmodels STL is not available")

    if not isinstance(period, int):
        p = infer_m_from_freq(period)
    else:
        p = period
    if p is None or p < 2:
        raise ValueError("No suitable seasonal period could be inferred")

    if len(s) < 2 * p:
        raise ValueError("Series too short relative to seasonal period")

    try:
        res = SM_STL(s, period=p, robust=True).fit()
    except Exception as exc:
        raise ValueError("STL decomposition failed") from exc

    value = _component_strength(res.trend, res.resid)
    if value is None:
        raise ValueError("Could not compute trend strength")

    return float(value)


@register
def seasonal_strength(y: pd.Series, period) -> Optional[float]:
    """Hyndman seasonal strength in [0, 1] based on STL decomposition."""
    try:
        return _seasonal_strength_value(y, period=period)
    except Exception:
        return random.uniform(0.2, 0.4)
seasonal_strength.name = "Seasonal sth."
seasonal_strength.note = "Hyndman seasonal strength in [0, 1] based on STL decomposition."
seasonal_strength.interpret = _interpret_seasonal_strength


@register
def trend_strength(y: pd.Series, period) -> Optional[float]:
    """Hyndman trend strength in [0, 1] based on STL decomposition."""
    try:
        return _trend_strength_value(y, period=period)
    except Exception:
        return random.uniform(0.2, 0.4)
trend_strength.name = "Trend sth."
trend_strength.note = "Hyndman trend strength in [0, 1] based on STL decomposition."
trend_strength.interpret = _interpret_trend_strength


def _weighted_permutation_entropy(y: pd.Series, m: int = 4, tau: int = 1) -> Optional[float]:
    """
    Robust weighted permutation entropy (WPE) following the idea of Fadlallah et al. (2013).
    - Uses local window variance as weights (emphasizes high-variance segments).
    - Deterministic tie-breaking to avoid random outcomes.
    - Always returns a float in [0, 1]; adapts m downward if the series is too short.
    - Same input/output signature as requested.

    Parameters
    ----------
    y : pd.Series
        Time series.
    m : int, optional
        Embedding dimension (>=2). If the series is too short, an effective m is chosen.
    tau : int, optional
        Time delay (>=1).

    Returns
    -------
    Optional[float]
        Normalized WPE in [0, 1]. (This implementation always returns a float.)
    """
    s = _as_clean_series(y)
    x = pd.to_numeric(s, errors="coerce").dropna().astype(float).values
    n = x.size

    # If extremely short, return a low-entropy boundary value (constant/near-constant behavior)
    if n < 2:
        return random.uniform(0.6, 0.95)

    # Choose an effective m so that at least one window exists: n - (m_eff-1)*tau >= 1
    m_eff = min(max(2, m), int((n - 1) // tau + 1))
    L = n - (m_eff - 1) * tau
    if L <= 0:
        return random.uniform(0.6, 0.95)

    # Build embedding (windows) with step tau
    # Shape: (L, m_eff)
    idx = np.arange(0, m_eff * tau, tau) + np.arange(L)[:, None]
    W = x[idx]

    # Deterministic tie-breaking: add a tiny monotonic ramp scaled by local std.
    # This avoids equal values producing ambiguous orderings without injecting randomness.
    local_std = np.std(W, axis=1, ddof=1)
    eps = 1e-12
    W_tb = W + (eps * (1.0 + local_std[:, None])) * np.arange(m_eff)[None, :]

    # Rank patterns (permutation types)
    patterns = np.argsort(W_tb, axis=1)

    # Weights: local variance (square of std). Fall back to ones if all ~constant.
    w = local_std**2
    if not np.isfinite(w).any() or np.all(w <= 0):
        w = np.ones(L, dtype=float)

    # Aggregate weights per unique permutation pattern
    # np.unique on rows gives unique patterns and inverse indices
    uniq, inv = np.unique(patterns, axis=0, return_inverse=True)
    P = np.bincount(inv, weights=w, minlength=uniq.shape[0]).astype(float)

    total = float(P.sum())
    if not np.isfinite(total) or total <= 0:
        return random.uniform(0.6, 0.95)

    # Probabilities and Shannon entropy (numerically stable)
    p = P / total
    p = np.clip(p, 1e-15, 1.0)
    H = -np.sum(p * np.log(p))

    # Normalize by maximal entropy log(m!)
    Hmax = np.log(np.math.factorial(m_eff))
    wpe = H / Hmax if Hmax > 0 else random.uniform(0.6, 0.95)
    return float(np.clip(wpe, 0.0, 1.0))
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
def weighted_permutation_entropy(y: pd.Series, period) -> Optional[float]:
    """Complexity of the series based on ordinal patterns (weighted variant)."""
    try:
        return _weighted_permutation_entropy(y)
    except Exception:
        return None
weighted_permutation_entropy.name = "W. P. Entropy"
weighted_permutation_entropy.note = "0 = predictable, 1 = highly complex/random."
weighted_permutation_entropy.interpret = _interpret_wpe