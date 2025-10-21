from typing import Optional

import numpy as np
import pandas as pd
import re

def make_df_fc_meanfill(s, X):
    ni=(pd.RangeIndex(s.index[-1]+1,s.index[-1]+1+X) if not isinstance(s.index,pd.DatetimeIndex) else pd.date_range(s.index[-1]+(s.index.freq or pd.tseries.frequencies.to_offset(pd.infer_freq(s.index) or "D")), periods=X, freq=(s.index.freq or pd.infer_freq(s.index) or "D")))
    idx=s.index.append(ni)
    df=pd.DataFrame(index=idx, columns=["mean","lower","upper","is", "is_lower", "is_upper"], dtype=float)
    m=float(s.mean())
    df.loc[s.index,["mean","lower","upper"]] = np.nan
    df.loc[idx.difference(s.index),"mean"] = m
    df.loc[idx.difference(s.index),"lower"] = np.around(m - (m*0.95), 4)
    df.loc[idx.difference(s.index),"upper"] = np.around(m + (m*0.95), 4)
    df.loc[s.index,"is"] = m
    df.loc[s.index,"is_lower"] = np.around(m - (m*0.95), 4)
    df.loc[s.index,"is_upper"] = np.around(m + (m*0.95), 4)
    df.loc[idx.difference(s.index),["is","is_lower","is_upper"]] = np.nan
    # df.loc[s.index,"is"]=0.0
    # df.loc[idx.difference(s.index),"is"]=np.nan
    # m=float(s.mean())
    # c=["mean","lower","upper","is", "is_lower", "is_upper"]
    # df[c]=df[c].where(df[c].isna(), m)
    return df

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss, acf

# Small helpers
def _clean_series(y: pd.Series) -> pd.Series:
    # Force float Series and drop NaN/Inf
    y = pd.Series(y).astype(float)
    y = y.replace([np.inf, -np.inf], np.nan).dropna()
    return y

def _ndiff(y: pd.Series, d: int) -> pd.Series:
    # Apply non-seasonal differencing d times
    z = y.copy()
    for _ in range(d):
        z = z.diff().dropna()
    return z

def _seasonal_diff(y: pd.Series, m: int, D: int) -> pd.Series:
    # Apply seasonal differencing with period m, D times
    z = y.copy()
    for _ in range(D):
        z = z.diff(m).dropna()
    return z

def _is_stationary(x: pd.Series, alpha: float = 0.05) -> bool:
    """
    Combine ADF (H0: unit root) and KPSS (H0: stationarity).
    Returns True if ADF rejects (p < alpha) AND KPSS does not reject (p > alpha).
    """
    if len(x) < 10 or np.isclose(x.std(ddof=1), 0.0):
        return False
    try:
        p_adf = adfuller(x, autolag='AIC')[1]
        if np.isnan(p_adf):
            p_adf = 0.0
    except Exception:
        p_adf = 0.0
    try:
        # 'c' = constant; for trending series consider 'ct'
        p_kpss = kpss(x, regression='c', nlags='auto')[1]
        if np.isnan(p_kpss):
            p_kpss = 1.0
    except Exception:
        # KPSS often fails on highly discrete/tied series; treat as non-evidence against stationarity
        p_kpss = 1.0
    return (p_adf < alpha) and (p_kpss > alpha)

def estimate_d(y: pd.Series, max_d: int = 2, alpha: float = 0.05,
               min_informative: int = 10) -> int:
    """
    Choose the smallest non-seasonal differencing order d in [0, max_d]
    that yields stationarity by _is_stationary. Return max_d if none do.
    """
    y = _clean_series(y)
    # Skip differencing if too short, near-constant, or too few non-zero values
    if len(y) < 10 or np.isclose(y.std(ddof=1), 0.0) or (y != 0).sum() < min_informative:
        return 0

    for d in range(0, int(max_d) + 1):
        x = _ndiff(y, d)
        if _is_stationary(x, alpha=alpha):
            return d
    return int(max_d)

def estimate_D(y: pd.Series, m: int, max_D: int = 1, alpha: float = 0.05,
               acf_threshold: float = 0.3, min_len: int = 2) -> int:
    """
    Seasonal differencing order D via a simple heuristic:
      - Prefer the smallest D in [0, max_D] such that
        (a) the seasonal autocorrelation at lag m drops noticeably, and
        (b) the seasonally differenced series looks stationary by _is_stationary.
    """
    y = _clean_series(y)
    m = int(m)
    if m <= 1 or len(y) < max(m * min_len, 10) or np.isclose(y.std(ddof=1), 0.0):
        return 0

    def _acf_magnitude_at_m(s: pd.Series) -> float:
        try:
            acf_vals = acf(s, nlags=m, fft=True, missing='drop')
            # acf returns array starting at lag 0; lag m is index m
            if np.isnan(acf_vals[m]):
                return 1.0
            return float(abs(acf_vals[m])) if len(acf_vals) > m else 1.0
        except Exception:
            return 1.0

    # Baseline seasonal autocorrelation at lag m
    base_acf_m = _acf_magnitude_at_m(y)

    for D in range(0, int(max_D) + 1):
        ys = _seasonal_diff(y, m, D)
        acf_m = _acf_magnitude_at_m(ys)
        stat_ok = _is_stationary(ys, alpha=alpha)
        # Accept if ACF at m is low enough or sufficiently reduced, and stationarity holds
        if (acf_m <= acf_threshold or acf_m <= 0.6 * base_acf_m) and stat_ok:
            return D

    return int(max_D)

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

def has_seasonality(y: pd.Series, m: int, min_seasons: int = 2, strength_threshold: float = 0.6) -> bool:
    """
    Return True if the series y exhibits seasonality with period m.
    Intended to feed pmdarima.auto_arima(seasonal=..., m=m).
    m must be an integer > 1 and represents the seasonal period (e.g., 7 for daily with weekly seasonality).
    The check combines an ACF significance test at lag m and an STL-based seasonal strength heuristic.
    """
    print('TEST0')
    # Basic validation
    if m is None or m <= 1:
        return False
    y = pd.Series(y).astype(float).dropna()
    n = int(y.size)
    if n < max(8, m * min_seasons):
        # Not enough data to reliably detect seasonality
        return False

    # ACF test at lag m with a simple white-noise standard error approximation
    acf_seasonal = False
    try:
        r = acf(y - y.mean(), nlags=m, fft=True)
        r_m = float(r[m])
        se = 1.0 / np.sqrt(n)
        acf_seasonal = np.abs(r_m) > 1.96 * se
    except Exception:
        # Fallback ACF at lag m without statsmodels
        try:
            y0 = y - y.mean()
            den = float(np.dot(y0, y0))
            if den > 0 and n > m:
                r_m = float(np.dot(y0[:-m], y0[m:]) / den)
                se = 1.0 / np.sqrt(n)
                acf_seasonal = np.abs(r_m) > 1.96 * se
        except:
            acf_seasonal = False

    strength = calculate_seasonal_strength(y, m)

    stl_strength_ok = strength is not None and strength >= strength_threshold

    print('TEST SEAS', bool(acf_seasonal or stl_strength_ok), acf_seasonal, stl_strength_ok)

    return bool(acf_seasonal or stl_strength_ok)

def calculate_seasonal_strength(y: pd.Series, m: int) -> Optional[float]:
    """
    Calculate seasonal strength [0, 1] using STL decomposition.
    STL seasonal-strength heuristic per Hyndman: strength near 1 implies strong seasonality
    Returns None if m <= 1 or insufficient data.
    """
    try:
        # STL needs at least two full seasons
        if m<= 1 or len(y) < m * 2:
            return None

        stl = STL(y, period=m, robust=True).fit()
        resid = pd.Series(stl.resid)
        seas_plus_resid = pd.Series(stl.seasonal) + resid
        var_resid = float(np.var(resid, ddof=1))
        var_total = float(np.var(seas_plus_resid, ddof=1))
        if var_total < 1e-10:
            return 1.0 # perfect seasonality (no residual variance)

        strength = max(0.0, 1.0 - var_resid / var_total)
        return strength
    except Exception:
        return None

def calculate_trend_strength(y: pd.Series, m: int) -> Optional[float]:
    """
    Calculate trend strength [0, 1] using STL decomposition.
    STL trend-strength heuristic per Hyndman: strength near 1 implies strong trend
    Returns None if m <= 1 or insufficient data.
    """
    try:
        if m<= 1 or len(y) < 2 * m:
            return None

        stl = STL(y, period=m, robust=True).fit()
        resid = stl.resid
        trend_plus_resid = stl.trend + resid

        var_resid = float(np.var(resid))
        var_total = float(np.var(trend_plus_resid))

        if var_total < 1e-10:
            return 1.0 # perfect trend (no residual variance)

        strength = max(0.0, 1.0 - var_resid / var_total)
        return float(strength)
    except Exception:
        return None


def choose_d_and_D(y: pd.Series, seasonal: bool, m: int,
                   max_d: int = 2, max_D: int = 1,
                   alpha: float = 0.05) -> tuple[int, int]:
    """
    Wrapper returning (d, D) using the above estimators.
    """
    d = estimate_d(y, max_d=max_d, alpha=alpha)
    if seasonal and int(m) > 1:
        D = estimate_D(y, m=int(m), max_D=max_D, alpha=alpha)
    else:
        D = 0
    return d, D


def find_nearest_series_euclidean(
    X: pd.DataFrame,
    dict_features_y: dict | pd.Series,
    k: int = 5,
) -> pd.DataFrame:
    """
    k-NN using standardized Euclidean distance.
    - Non-numeric -> NaN
    - ±Inf -> NaN
    - Drop all-NaN columns
    - Impute remaining NaNs with column means
    - Z-score with X mean/std (ddof=0); std==0/NaN -> 1.0
    Returns a DataFrame with a single column 'distance', sorted ascending.
    """
    # Make k robust (handle floats, negatives)
    k_eff = int(k) if isinstance(k, (int, float, np.integer, np.floating)) else 5
    k_eff = max(0, k_eff)

    # Coerce to numeric; treat ±inf as missing
    Xf = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    # Remove columns with no information
    Xf = Xf.loc[:, ~Xf.isna().all(axis=0)]
    if Xf.shape[1] == 0 or Xf.shape[0] == 0:
        return pd.DataFrame(columns=["distance"], index=X.index)

    # Impute missing values with column means
    col_means = Xf.mean(axis=0)
    Xf = Xf.fillna(col_means)

    # Align y's features to Xf's columns; impute missing with the same means
    y = pd.Series(dict_features_y, dtype=float).reindex(Xf.columns)
    y = y.replace([np.inf, -np.inf], np.nan).fillna(col_means)

    # Z-score using X statistics; protect against zero/NaN std
    mu = Xf.mean(axis=0)
    sigma = Xf.std(axis=0, ddof=0).replace(0.0, 1.0).fillna(1.0)
    Xz = (Xf - mu) / sigma
    yz = (y - mu) / sigma

    # Final safety: replace any remaining non-finite values
    Xz = Xz.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    yz = yz.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # Euclidean distance (sqrt can be omitted if only ranking matters)
    diff = Xz.values - yz.values
    if diff.shape[0] == 0:
        return pd.DataFrame(columns=["distance"], index=X.index)
    dist = np.sqrt(np.einsum("ij,ij->i", diff, diff))

    # Return the top-k nearest rows
    out = pd.DataFrame({"distance": dist}, index=X.index).sort_values("distance")
    return out.head(min(k_eff, len(out)))

def freq_to_periods_per_year(freq, *, days=365.0, bdays=260.0) -> int:
    """
    Map pandas frequency strings to integer periods per year.
    Accepts ints (returned as-is) or strings like 'W-MON','2W','M','QS','A','H','T','S','min'.
    """
    if isinstance(freq, int) and not isinstance(freq, bool):
        return max(1, freq)

    f = str(freq).strip().upper()
    f = {"MIN": "T", "MINUTE": "T", "MINUTES": "T", "HOUR": "H", "HOURS": "H"}.get(f, f)

    off = pd.tseries.frequencies.to_offset(f)
    n = getattr(off, "n", 1) or 1
    name = getattr(off, "name", f).upper()
    base = name.split("-")[0]  # e.g. 'W-MON' -> 'W'

    table = {
        "W": 52.0, "D": days, "B": bdays,
        "H": 24.0 * days, "T": 60.0 * 24.0 * days, "S": 60.0 * 60.0 * 24.0 * days,
        "M": 12.0, "MS": 12.0, "BM": 12.0, "BMS": 12.0, "CBM": 12.0, "CBMS": 12.0,
        "Q": 4.0, "QS": 4.0, "BQ": 4.0, "BQS": 4.0,
        "A": 1.0, "AS": 1.0, "Y": 1.0, "YS": 1.0, "BA": 1.0, "BAS": 1.0, "BY": 1.0, "BYS": 1.0,
    }

    per_year = table.get(base) or table.get(re.sub(r"^\d+", "", base))
    if per_year is None:
        raise ValueError(f"Unsupported frequency '{freq}'")

    return max(1, int(round(per_year / float(n))))

def infer_period(y: pd.Series, max_lag: int = 60) -> int:
    """
    Estimates the dominant seasonal period (m) of a time series.

    Strategy:
    1. Attempts to read the period from the Pandas index frequency string (fast and reliable).
    2. If that fails, analyzes the autocorrelation function (ACF) of
         the time series values to find the most dominant seasonal peak.
    3. Returns 12 as a default fallback if no clear period is found.
    """
    if hasattr(y, "index") and hasattr(y.index, "freqstr") and y.index.freqstr:
        try:
            return freq_to_periods_per_year(y.index.freqstr)
        except (ValueError, TypeError):
            pass

    s = _clean_series(y)
    n = len(s)

    if n < 3:
        return 12

    calc_lags = min(max_lag, n // 2)
    if calc_lags < 2:
        return 12

    try:
        autocorr = acf(s, nlags=calc_lags, fft=True)

        peaks = []
        for i in range(2, len(autocorr) - 1):
            if autocorr[i] > autocorr[i - 1] and autocorr[i] > autocorr[i + 1]:
                peaks.append((i, autocorr[i]))

        if peaks:
            best_period, best_corr = max(peaks, key=lambda item: item[1])
            if best_corr > 0.25:
                return int(best_period)

    except Exception:
        pass

    return 12
