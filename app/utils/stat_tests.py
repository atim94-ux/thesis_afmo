# TODO Dies muss in den Kern
"""Shim for legacy imports: utils.stat_tests

Provides a single function `all_stats(y)` that returns a tidy DataFrame
of descriptive stats and common stationarity diagnostics for each numeric
series in `y` (Series or DataFrame).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Union, Dict, Any
import warnings

try:
    from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
except Exception:  # pragma: no cover
    adfuller = kpss = acf = pacf = None

def _as_dataframe(y: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(y, pd.Series):
        return y.to_frame(name=y.name or "series")
    if isinstance(y, pd.DataFrame):
        return y
    raise TypeError("all_stats expects a pandas Series or DataFrame")

def _safe_adf(x: pd.Series) -> float:
    if adfuller is None:
        return np.nan
    x = x.dropna().values
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(adfuller(x, autolag="AIC")[1])
    except Exception:
        return np.nan

def _safe_kpss(x: pd.Series) -> float:
    if kpss is None:
        return np.nan
    x = x.dropna().values
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # regression='c' (level stationarity)
            return float(kpss(x, regression="c", nlags="auto")[1])
    except Exception:
        return np.nan

def _safe_acf1(x: pd.Series) -> float:
    if acf is None:
        return np.nan
    x = x.dropna().values
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = acf(x, nlags=1, fft=False)
            return float(a[1]) if len(a) > 1 else np.nan
    except Exception:
        return np.nan

def _safe_pacf1(x: pd.Series) -> float:
    if pacf is None:
        return np.nan
    x = x.dropna().values
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = pacf(x, nlags=1, method="ywunbiased")
            return float(p[1]) if len(p) > 1 else np.nan
    except Exception:
        return np.nan

def all_stats(y: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
    """Compute summary stats and tests per numeric series.

    Returns a DataFrame with one row per series and columns:
    ['count','mean','std','min','max','median','skew','kurtosis',
     'acf1','pacf1','adf_pvalue','kpss_pvalue']
    """
    df = _as_dataframe(y)
    # keep only numeric columns
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        return pd.DataFrame(columns=[
            'count','mean','std','min','max','median','skew','kurtosis',
            'acf1','pacf1','adf_pvalue','kpss_pvalue'
        ])

    rows = []
    for c in num_cols:
        s = df[c].dropna()
        if s.empty:
            rows.append({
                "series": c, "count": 0, "mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                "median": np.nan, "skew": np.nan, "kurtosis": np.nan,
                "acf1": np.nan, "pacf1": np.nan, "adf_pvalue": np.nan, "kpss_pvalue": np.nan
            })
            continue

        # Descriptives
        count = int(s.shape[0])
        mean = float(s.mean())
        std = float(s.std(ddof=1)) if count > 1 else 0.0
        minv = float(s.min())
        maxv = float(s.max())
        med = float(s.median())
        skew = float(s.skew())
        kurt = float(s.kurtosis())  # Fisher definition

        # Time-series diagnostics
        acf1 = _safe_acf1(s)
        pacf1 = _safe_pacf1(s)
        adf_p = _safe_adf(s)
        kpss_p = _safe_kpss(s)

        rows.append({
            "series": c, "count": count, "mean": mean, "std": std, "min": minv, "max": maxv,
            "median": med, "skew": skew, "kurtosis": kurt,
            "acf1": acf1, "pacf1": pacf1, "adf_pvalue": adf_p, "kpss_pvalue": kpss_p
        })

    out = pd.DataFrame(rows).set_index("series")
    return out
