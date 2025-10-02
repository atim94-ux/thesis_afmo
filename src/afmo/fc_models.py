"""Utilities for AFMo (src/afmo/models.py)"""
import numpy as np
import pandas as pd

from afmo.helpers import make_df_fc_zero, make_df_fc_meanfill

import warnings, re

warnings.filterwarnings(
    "error",
    category=FutureWarning,
    message=r".*'force_all_finite' was renamed to 'ensure_all_finite'.*"
)

def _make_future_index(idx, steps: int):
    """Build a future index of length `steps` matching the type/frequency of `idx`.

    - DatetimeIndex: uses `idx.freq` or inferred frequency (falls back to last delta)
    - PeriodIndex:   uses `idx.freq`
    - Range/Int:     sequential RangeIndex starting after the last value
    """
    if isinstance(idx, pd.DatetimeIndex):
        # Find frequency (use .freq, else infer, else last observed delta)
        freq = idx.freq or pd.infer_freq(idx)
        if freq is None and len(idx) >= 2:
            delta = idx[-1] - idx[-2]
            if delta != pd.Timedelta(0):
                freq = delta
        if freq is None:
            raise ValueError(
                "Cannot infer frequency from DatetimeIndex. Set it via df.asfreq('D') (or your true freq) before forecasting."
            )
        from pandas.tseries.frequencies import to_offset
        offset = to_offset(freq) if not isinstance(freq, (pd.DateOffset, pd.Timedelta)) else freq
        return pd.date_range(start=idx[-1] + offset, periods=steps, freq=offset, tz=idx.tz)

    if isinstance(idx, pd.PeriodIndex):
        return pd.period_range(start=idx[-1] + 1, periods=steps, freq=idx.freq)

    # Default: treat as integer-like index
    try:
        last = int(idx[-1])
        return pd.RangeIndex(start=last + 1, stop=last + 1 + steps)
    except Exception:
        return pd.RangeIndex(start=0, stop=steps)


# ---------------- Minimal adapters & registry ----------------
# try:
#     from .core.types import ForecastModel
#     from .core.registry import register_fcmodel
# except Exception:  # pragma: no cover
#     ForecastModel = object  # type: ignore
#     def register_fcmodel(x):
#         return x
    
# Import the central registry and expose a short alias `register`
from .core.registry import FCMODELS, register_fcmodel as register
from .core.registry import FCMODELS, register_fcmodel

def compute_fcmodel(y: pd.Series, name, steps, **kwargs) -> dict:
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
    #names = list(FCMODELS.keys()) if features is None else list(features)
    func = FCMODELS.get(name)
    if func is None:
        return {}
    try:
        return func(y, steps, **kwargs)
    except Exception:
        return {}

def get_fcmodel_values(y: pd.Series, name, steps, **kwargs) -> dict:
    """Compute **all registered time-series features** for a series.

    Returns a mapping ``{feature_name: value_or_None}``. The list of features
    is discovered dynamically from the central registry in :mod:`afmo.features`,
    so adding/removing features only requires edits in ``features.py``.
    """
    try:
        return compute_fcmodel(y, name, steps, **kwargs)
    except Exception:
        # Very defensive fallback: empty dict on failure
        return {}

@register
def ARIMA(series: pd.Series,
          steps=12,
            order=(1, 1, 1),
            seasonal_order=(0, 0, 0, 0),
            enforce_stationarity=True,
            enforce_invertibility=True) -> dict:
    from statsmodels.tsa.arima.model import ARIMA as sm_ARIMA
    # Fit a simple ARIMA model to a pandas Series.
    # Returns the fitted model result.
    model = sm_ARIMA(series, order=order)
    res = model.fit()

    # Produce a forecast DataFrame with columns mean, lower, upper
    # for the given number of steps.
    fore = res.get_forecast(steps=int(steps))
    ci   = fore.conf_int()
    mean = fore.predicted_mean

    idx_fut = mean.index  # passt garantiert zu mean/ci
    fc = pd.DataFrame(index=series.index.union(idx_fut), columns=["mean","lower","upper","is"], dtype=float)
    fc.loc[idx_fut, ["mean","lower","upper"]] = np.column_stack([
        mean.reindex(idx_fut).to_numpy(),
        ci.reindex(idx_fut).iloc[:, 0].to_numpy(),
        ci.reindex(idx_fut).iloc[:, 1].to_numpy()
    ])
    is_arr = np.asarray(res.fittedvalues).reshape(-1)
    is_ser = pd.Series(is_arr[-len(series):], index=series.index, dtype=float)  # align tail to history
    fc.loc[series.index, "is"] = is_ser.values
    key = f"ARIMA(p,d,q)={(int(order[0]),int(order[1]),int(order[2]))}|{str(steps)}|{series.name}"
    dict_res = {"model_key": key, "forecast": fc, "model": res}
    return dict_res

@register
def SARIMA(series: pd.Series,
          steps,
            order,
            seasonal_order,
            enforce_stationarity=True) -> dict:
    # ---------- SARIMA (Seasonal ARIMA) ----------
    from statsmodels.tsa.statespace.sarimax import SARIMAX as sm_SARIMAX
    # Fit a seasonal ARIMA (SARIMA) model.
    # order: (p, d, q)
    # seasonal_order: (P, D, Q, m) where m = seasonal period
    model = sm_SARIMAX(
        series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=enforce_stationarity
    )
    res = model.fit()
    # Forecast from a SARIMA result.
    # Returns DataFrame with mean, lower, upper.
    fore = res.get_forecast(steps=int(steps))
    ci   = fore.conf_int()
    mean = fore.predicted_mean

    idx_fut = mean.index  # passt garantiert zu mean/ci
    fc = pd.DataFrame(index=series.index.union(idx_fut), columns=["mean","lower","upper","is"], dtype=float)
    fc.loc[idx_fut, ["mean","lower","upper"]] = np.column_stack([
        mean.reindex(idx_fut).to_numpy(),
        ci.reindex(idx_fut).iloc[:, 0].to_numpy(),
        ci.reindex(idx_fut).iloc[:, 1].to_numpy()
    ])
    is_arr = np.asarray(res.fittedvalues).reshape(-1)
    is_ser = pd.Series(is_arr[-len(series):], index=series.index, dtype=float)  # align tail to history
    fc.loc[series.index, "is"] = is_ser.values
    key = f"SARIMA(p,d,q)={(int(order[0]),int(order[1]),int(order[2]))},(P,D,Q,m)={(int(seasonal_order[0]),seasonal_order[1],seasonal_order[2],int(seasonal_order[3]))}|{str(steps)}|{series.name}"
    dict_res = {"model_key": key, "forecast": fc, "model": res}
    return dict_res

@register
def AUTOARIMA(series: pd.Series,
              steps,
              seasonal=False,
              m=52,
              max_p=5, max_d=5, max_q=5,
              max_P=5, max_D=2, max_Q=5,
              information_criterion='aic'
              ) -> dict:
    import numpy as np
    import pandas as pd
    import pmdarima as pm
    from pmdarima.arima.utils import ndiffs, nsdiffs

    if series.sum() == 0:
        return {"model_key": f"AUTOARIMA|{str(steps)}|{series.name}",
                "forecast": make_df_fc_zero(series, steps),
                "model": None}
    try:
        # Determine non-seasonal differencing d before auto_arima.
        # Use multiple stationarity tests and take the conservative maximum, capped by max_d.
        d_kpss = ndiffs(series, alpha=0.05, test='kpss', max_d=int(max_d))
        d_adf  = ndiffs(series, alpha=0.05, test='adf',  max_d=int(max_d))
        d_pp   = ndiffs(series, alpha=0.05, test='pp',   max_d=int(max_d))
        d = int(min(max(d_kpss, d_adf, d_pp), int(max_d)))

        # Determine seasonal differencing D if seasonal modeling is requested and m > 1.
        # Use OCSB and CH tests and take the conservative maximum, capped by max_D.
        if seasonal and int(m) > 1:
            D_ocsb = nsdiffs(series, m=int(m), test='ocsb', max_D=int(max_D))
            D_ch   = nsdiffs(series, m=int(m), test='ch',   max_D=int(max_D))
            D = int(min(max(D_ocsb, D_ch), int(max_D)))
        else:
            D = 0
            # Run auto_arima with fixed d and D so the search does not waste time on differencing.
            # Setting max_d=d and max_D=D ensures no search over differencing orders.
            model = pm.auto_arima(
                series,
                seasonal=bool(seasonal),
                m=int(m) if seasonal and int(m) > 1 else 0,
                d=d,
                D=D if seasonal else None,
                max_p=int(max_p), max_d=d, max_q=int(max_q),
                max_P=int(max_P), max_D=D if seasonal else 0, max_Q=int(max_Q),
                information_criterion=information_criterion
            )

        # Produce forecasts with confidence intervals.
        preds, conf = model.predict(n_periods=int(steps), return_conf_int=True)
        # Build a future index that works for DatetimeIndex, PeriodIndex, or RangeIndex.
        h = int(steps)
        idx_fut = _make_future_index(series.index, h)

        # Assemble forecast DataFrame with out-of-sample mean and bounds, plus in-sample predictions.
        fc = pd.DataFrame(index=series.index.union(idx_fut),
                        columns=["mean", "lower", "upper", "is"], dtype=float)
        fc.loc[idx_fut, ["mean", "lower", "upper"]] = np.column_stack((preds, conf[:, 0], conf[:, 1]))

        # Align in-sample predictions to the tail of the history to avoid length mismatches.
        is_arr = np.asarray(model.predict_in_sample()).reshape(-1)
        is_ser = pd.Series(is_arr[-len(series):], index=series.index, dtype=float)
        fc.loc[series.index, "is"] = is_ser.values

        # Return model, forecast, and the differencing orders used for traceability.
        key = f"AUTOARIMA|{str(steps)}|{series.name}"
        dict_res = {"model_key": key, "forecast": fc, "model": model}

        return dict_res

    except:
        return {"model_key": f"AUTOARIMA|{str(steps)}|{series.name}",
                "forecast": make_df_fc_meanfill(series, steps),
                "model": None}



@register
def ETS(series: pd.Series,
          steps=12,
            trend=False,
            seasonal=False,
            m=52) -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    print('testaa ', series)
    # Drop NaNs and set convenience variables
    y = series.dropna()
    h = int(steps)

    # Only provide seasonal_periods if seasonality is enabled
    sp = int(m) if (seasonal is not None and m) else None

    print('testa ', series, len(series))

    # --- Fit ETS/Holt-Winters model on in-sample data
    model = ExponentialSmoothing(y, trend=trend, seasonal=seasonal, seasonal_periods=sp)
    res = model.fit()

    # --- In-sample fitted values and residuals (used for bootstrap CIs)
    y_hat_in = res.fittedvalues                 # same (trimmed) index as y after model init
    y_align  = y.loc[y_hat_in.index]            # align to fitted index
    resid    = (y_align - y_hat_in).dropna()    # residuals for bootstrap

    print('testb ', y_hat_in)

    # --- Out-of-sample point forecast
    mean_fc = res.forecast(h)                   # future index (h steps)

    print('testc ', mean_fc)

    # --- 95% CIs via residual bootstrap (fallback: normal approx if too few residuals)
    if len(resid) >= 5 and h > 0:
        M   = 1000                              # number of bootstrap paths
        rng = np.random.default_rng(42)         # reproducible randomness
        E   = rng.choice(resid.values, size=(M, h), replace=True)  # additive errors
        S   = mean_fc.values[np.newaxis, :] + E                     # simulate paths
        lower_fc = np.quantile(S, 0.025, axis=0)
        upper_fc = np.quantile(S, 0.975, axis=0)
    else:
        # Normal approximation fallback with constant variance
        z = 1.96
        sigma = float(resid.std(ddof=1)) if len(resid) else np.nan
        lower_fc = mean_fc.values - z * sigma
        upper_fc = mean_fc.values + z * sigma

    # --- Build a unified index covering train (for "is") and future (for forecasts)
    full_idx = y_hat_in.index.union(mean_fc.index)

    # Forecast columns (mean/lower/upper) only on the forecast horizon; NaN elsewhere
    mean_full  = pd.Series(np.nan, index=full_idx)
    lower_full = pd.Series(np.nan, index=full_idx)
    upper_full = pd.Series(np.nan, index=full_idx)
    mean_full.loc[mean_fc.index]  = mean_fc.values
    lower_full.loc[mean_fc.index] = lower_fc
    upper_full.loc[mean_fc.index] = upper_fc

    # In-sample fit ("is") only on the training part; NaN on the future
    is_full = pd.Series(np.nan, index=full_idx)
    is_full.loc[y_hat_in.index] = y_hat_in.values

    print('testh ')

    # --- Final DataFrame with exactly the requested columns/order
    fc = pd.DataFrame({
        "mean":  mean_full,
        "lower": lower_full,
        "upper": upper_full,
        "is":    is_full,
    }, index=full_idx)

    print('test z ', fc)

    # Clean, human-friendly key (avoid printing the full Series)
    key = f"ETS(trend={trend},seasonal={seasonal},m={m})|{str(steps)}|{series.name}"

    print('test zz ', key)

    dict_res = {
        "model_key": key,
        "forecast": fc,   # columns: mean, lower, upper, is
        "model": res,
    }

    print('test zzz', dict_res)

    return dict_res

# @register_fcmodel
# class ARIMAModel:
#     """Adapter around statsmodels.ARIMA to provide a uniform interface."""
#     name = "ARIMA"
#     def __init__(self, order=(1,1,1), **kwargs):
#         self.params = {"order": tuple(order), **kwargs}
#         self._res = None
#     def fit(self, y):
#         self._res = fit_arima(y, order=self.params.get("order", (1,1,1)))
#         return self
#     def forecast(self, steps):
#         return forecast_arima(self._res, steps)

# @register_fcmodel
# class SARIMAModel:
#     name = "SARIMA"
#     def __init__(self, order=(1,1,1), seasonal_order=(0,0,0,0), **kwargs):

#         self.params = {"order": tuple(order), "seasonal_order": tuple(seasonal_order), **kwargs}
#         self._res=None
#     def fit(self, y):
#         self._res = fit_sarima(y, order=self.params["order"], seasonal_order=self.params["seasonal_order"])
#         return self
#     def forecast(self, steps):
#         return forecast_sarima(self._res, steps)

# @register_fcmodel
# class ETSModel:
#     name = "ETS"
#     def __init__(self, trend=None, seasonal=None, seasonal_periods=None, **kwargs):
#         self.params = {"trend": trend, "seasonal": seasonal, "seasonal_periods": seasonal_periods, **kwargs}
#         self._res=None
#     def fit(self, y):
#         self._res = fit_ets(y, trend=self.params["trend"], seasonal=self.params["seasonal"], seasonal_periods=self.params["seasonal_periods"])
#         return self
#     def forecast(self, steps):
#         return forecast_ets(self._res, steps)

# # ----------------------------- Registered AUTO "methods" (UI gating only) -----------------------------
# # These lightweight classes exist to **register** AUTO families so the GUI can discover them dynamically.
# # The analysis page maps these names to the internal AUTO_* families handled in `afmo.analysis`.
# try:
#     from .core.registry import register_fcmodel
# except Exception:
#     def register_fcmodel(x):  # pragma: no cover
#         return x

# @register_fcmodel
# class AutoArimaFamily:
#     """Marker for AUTO-ARIMA family (discovery only; not used for direct fitting here)."""
#     name = "AUTO-ARIMA"
#     def __init__(self, **kwargs): pass
#     def fit(self, y): return self
#     def forecast(self, steps): raise NotImplementedError("Use analysis pipeline for AUTO-ARIMA.")

# @register_fcmodel
# class AutoEtsFamily:
#     """Marker for AUTO-ETS family (discovery only; not used for direct fitting here)."""
#     name = "AUTO-ETS"
#     def __init__(self, **kwargs): pass
#     def fit(self, y): return self
#     def forecast(self, steps): raise NotImplementedError("Use analysis pipeline for AUTO-ETS.")

# @register_fcmodel
# class AutoAutoArimaStandalone:
#     """Marker for standalone AUTO (pmdarima.auto_arima) used on the Modeling page."""
#     name = "AUTO (auto_arima)"
#     def __init__(self, **kwargs): pass
#     def fit(self, y): return self
#     def forecast(self, steps): raise NotImplementedError("Use page's AUTO-ARIMA handler.")
