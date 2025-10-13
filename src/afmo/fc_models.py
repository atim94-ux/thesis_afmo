"""Utilities for AFMo (src/afmo/models.py)"""
import numpy as np
import pandas as pd

from afmo.helpers import make_df_fc_meanfill, choose_d_and_D

# import warnings, re

# warnings.filterwarnings(
#     "error",
#     category=FutureWarning,
#     message=r".*'force_all_finite' was renamed to 'ensure_all_finite'.*"
# )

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
from .core.registry import FC_MODELS, register_fc_model as register
from .core.registry import FC_MODELS, register_fc_model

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
    func = FC_MODELS.get(name)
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
def AUTOARIMA(y: pd.Series,
              steps,
              seasonal=True,
              m=52,
              max_p=5, max_d=2, max_q=5, #TODO
              max_P=2, max_D=2, max_Q=2,
              information_criterion='aic'
              ) -> dict:

    if y.sum() == 0:
        return {"model_key": f"AUTOARIMA|{str(steps)}|{y.name}",
                "forecast": make_df_fc_meanfill(y, steps),
                "model": None}
    if seasonal:
        from .helpers import has_seasonality
        seasonal = has_seasonality(y, m)
    try:
        # Determine non-seasonal differencing d before auto_arima.
        d, D = choose_d_and_D(y, seasonal, m, max_d, max_D)
        # Run auto_arima with fixed d and D so the search does not waste time on differencing.
        # Setting max_d=d and max_D=D ensures no search over differencing orders.
        import pmdarima as pm
        model = pm.auto_arima(
            y=y,
            seasonal=bool(seasonal),
            m=int(m) if seasonal else 1,
            d=d,
            D=D,
            max_p=int(max_p), max_q=int(max_q),
            max_P=int(max_P), max_Q=int(max_Q),
            information_criterion=information_criterion
        )

        # Produce forecasts with confidence intervals.
        preds, conf = model.predict(n_periods=int(steps), return_conf_int=True)
        # Build a future index that works for DatetimeIndex, PeriodIndex, or RangeIndex.
        h = int(steps)
        idx_fut = _make_future_index(y.index, h)

        # Assemble forecast DataFrame with out-of-sample mean and bounds, plus in-sample predictions.
        fc = pd.DataFrame(index=y.index.union(idx_fut),
                        columns=["mean", "lower", "upper", "is", "is_lower", "is_upper"], dtype=float)
        fc.loc[idx_fut, ["mean", "lower", "upper"]] = np.column_stack((preds, conf[:, 0], conf[:, 1]))
        # Align in-sample predictions to the tail of the history to avoid length mismatches.
        fitted, conf_in = model.predict_in_sample(return_conf_int=True, alpha=0.05)
        is_arr = np.asarray(fitted).reshape(-1)
        is_ser = pd.Series(is_arr[-len(y):], index=y.index, dtype=float)
        fc.loc[y.index, "is"] = is_ser.values
        fc.loc[y.index, "is_lower"] = conf_in[:, 0]
        fc.loc[y.index, "is_upper"] = conf_in[:, 1]

        # Return model, forecast, and the differencing orders used for traceability.
        key = f"AUTOARIMA|{str(steps)}|{y.name}"
        dict_res = {"model_key": key, "forecast": fc, "model": model}

        return dict_res

    except Exception as e:
        key = f"AUTOARIMA|{str(steps)}|{y.name}"
        dict_res = {"model_key": key, "forecast": make_df_fc_meanfill(y, steps), "model": None}
        return dict_res

@register
def ARIMA(y: pd.Series,
          steps=12,
          order=(1, 1, 1),
          seasonal_order=(0, 0, 0, 0),  # unused for plain ARIMA, kept for signature symmetry
          enforce_stationarity=True,   # unused here (SARIMAX option)
          enforce_invertibility=True) -> dict:
    from statsmodels.tsa.arima.model import ARIMA as sm_ARIMA

    # Fit ARIMA
    model = sm_ARIMA(y, order=order)
    res = model.fit()

    # --- Out-of-sample forecast (mean & 95% CI)
    fore = res.get_forecast(steps=int(steps))
    ci   = fore.conf_int(alpha=0.05)
    mean = fore.predicted_mean
    idx_fut = mean.index

    # Prepare result frame incl. in-sample CI columns
    fc = pd.DataFrame(
        index=y.index.union(idx_fut),
        columns=["mean", "lower", "upper", "is", "is_lower", "is_upper"],
        dtype=float
    )

    # Fill forecast horizon
    fc.loc[idx_fut, ["mean", "lower", "upper"]] = np.column_stack([
        mean.reindex(idx_fut).to_numpy(),
        ci.reindex(idx_fut).iloc[:, 0].to_numpy(),
        ci.reindex(idx_fut).iloc[:, 1].to_numpy(),
    ])

    # --- In-sample fitted values + 95% CI
    # Use get_prediction over the observed sample; skip diffuse burn-in if present
    burn = int(getattr(res, "loglikelihood_burn", 0))  # may be 0
    ins  = res.get_prediction(start=burn, end=len(y)-1)
    is_mean = ins.predicted_mean
    is_ci   = ins.conf_int(alpha=0.05)

    # Align to original index
    if len(is_mean) == len(y) - burn:
        is_mean.index = y.index[burn:]
        is_ci.index   = y.index[burn:]

    # Fill post-burn in-sample values directly from state-space prediction
    fc.loc[is_mean.index, "is"]       = is_mean.to_numpy()
    fc.loc[is_mean.index, "is_lower"] = is_ci.iloc[:, 0].to_numpy()
    fc.loc[is_mean.index, "is_upper"] = is_ci.iloc[:, 1].to_numpy()

    # Optional: fill the first `burn` points with a simple residual CI to avoid absurdly wide bands
    if burn > 0:
        fitted = pd.Series(np.asarray(res.fittedvalues).reshape(-1), index=y.index)
        resid  = (y - fitted).dropna()
        if len(resid) >= 2:
            z = 1.96
            sigma = float(resid.std(ddof=1))
            head_idx = y.index[:burn]
            fc.loc[head_idx, "is"]       = fitted.loc[head_idx].to_numpy()
            fc.loc[head_idx, "is_lower"] = (fitted.loc[head_idx] - z * sigma).to_numpy()
            fc.loc[head_idx, "is_upper"] = (fitted.loc[head_idx] + z * sigma).to_numpy()
        else:
            fc.loc[y.index[:burn], "is"] = fitted.loc[y.index[:burn]].to_numpy()
            # leave is_lower/is_upper as NaN if not enough residuals

    key = f"ARIMA(p,d,q)={(int(order[0]), int(order[1]), int(order[2]))}|{int(steps)}|{y.name}"
    return {"model_key": key, "forecast": fc, "model": res}


@register
def SARIMA(y: pd.Series,
           steps,
           order,
           seasonal_order,
           enforce_stationarity=True) -> dict:

    # if m=1, use ARIMA without Seasonality
    if seasonal_order[-1] <= 1:
        return ARIMA(y, steps, order, enforce_stationarity)
    
    import numpy as np
    import pandas as pd
    from statsmodels.tsa.statespace.sarimax import SARIMAX as sm_SARIMAX
    model = sm_SARIMAX(
        y,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=enforce_stationarity
    )
    res = model.fit(disp=False)

    # --- Out-of-sample forecast (mean & 95% CI)
    fore = res.get_forecast(steps=int(steps))
    ci   = fore.conf_int(alpha=0.05)
    mean = fore.predicted_mean
    idx_fut = mean.index

    fc = pd.DataFrame(index=y.index.union(idx_fut),
                      columns=["mean","lower","upper","is","is_lower","is_upper"],
                      dtype=float)

    fc.loc[idx_fut, ["mean","lower","upper"]] = np.column_stack([
        mean.reindex(idx_fut).to_numpy(),
        ci.reindex(idx_fut).iloc[:, 0].to_numpy(),
        ci.reindex(idx_fut).iloc[:, 1].to_numpy(),
    ])

    # --- In-sample fitted values + 95% CI (skip diffuse burn-in)
    burn = int(getattr(res, "loglikelihood_burn", 0))  # number of initial obs with diffuse init
    ins  = res.get_prediction(start=burn, end=len(y)-1)
    is_mean = ins.predicted_mean
    is_ci   = ins.conf_int(alpha=0.05)

    # align to y index
    if len(is_mean) == len(y) - burn:
        is_mean.index = y.index[burn:]
        is_ci.index   = y.index[burn:]

    # fill for post-burn observations directly from state-space CIs
    fc.loc[is_mean.index, "is"]       = is_mean.to_numpy()
    fc.loc[is_mean.index, "is_lower"] = is_ci.iloc[:, 0].to_numpy()
    fc.loc[is_mean.index, "is_upper"] = is_ci.iloc[:, 1].to_numpy()

    # --- Optional: fill the first `burn` points with a simple residual CI to avoid absurd extremes
    # (Normal approximation using overall residual std)
    if burn > 0:
        fitted = pd.Series(np.asarray(res.fittedvalues).reshape(-1), index=y.index)
        resid  = (y - fitted).dropna()
        if len(resid) >= 2:
            z = 1.96
            sigma = float(resid.std(ddof=1))
            fc.loc[y.index[:burn], "is"]       = fitted.loc[y.index[:burn]].to_numpy()
            fc.loc[y.index[:burn], "is_lower"] = (fitted.loc[y.index[:burn]] - z*sigma).to_numpy()
            fc.loc[y.index[:burn], "is_upper"] = (fitted.loc[y.index[:burn]] + z*sigma).to_numpy()
        else:
            # if too few residuals, at least set is to fitted and leave CIs as NaN
            fc.loc[y.index[:burn], "is"] = fitted.loc[y.index[:burn]].to_numpy()

    key = (
        f"SARIMA(p,d,q)={(int(order[0]),int(order[1]),int(order[2]))},"
        f"(P,D,Q,m)={(int(seasonal_order[0]),seasonal_order[1],seasonal_order[2],int(seasonal_order[3]))}"
        f"|{str(steps)}|{y.name}"
    )
    return {"model_key": key, "forecast": fc, "model": res}


@register
def ETS(y: pd.Series,
          steps=12,
            trend=False,
            seasonal=False,
            m=52) -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    # Drop NaNs and set convenience variables
    y = y.dropna()
    h = int(steps)

    # Only provide seasonal_periods if seasonality is enabled
    sp = int(m) if (seasonal is not None and m) else None

    # --- Fit ETS/Holt-Winters model on in-sample data
    model = ExponentialSmoothing(y, trend=trend, seasonal=seasonal, seasonal_periods=sp)
    res = model.fit()

    # --- In-sample fitted values and residuals (used for bootstrap CIs)
    y_hat_in = res.fittedvalues                 # same (trimmed) index as y after model init
    y_align  = y.loc[y_hat_in.index]            # align to fitted index
    resid    = (y_align - y_hat_in).dropna()    # residuals for bootstrap

    # --- Out-of-sample point forecast
    mean_fc = res.forecast(h)                   # future index (h steps)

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

    # --- In-sample 95% CIs for the fitted values
    if len(resid) >= 5:
        # Non-parametric: same residual distribution for each t (additive errors)
        q_lo = np.quantile(resid.values, 0.025)
        q_hi = np.quantile(resid.values, 0.975)
        is_lower = (y_hat_in + q_lo).rename("is_lower")
        is_upper = (y_hat_in + q_hi).rename("is_upper")
    else:
        # Fallback: normal approximation with constant variance
        z = 1.96
        sigma = float(resid.std(ddof=1)) if len(resid) else np.nan
        is_lower = (y_hat_in - z * sigma).rename("is_lower")
        is_upper = (y_hat_in + z * sigma).rename("is_upper")

    # --- (optional) align in-sample CIs to the unified index, NaN elsewhere
    is_lower_full = pd.Series(np.nan, index=full_idx, name="is_lower")
    is_upper_full = pd.Series(np.nan, index=full_idx, name="is_upper")
    is_lower_full.loc[y_hat_in.index] = is_lower.values
    is_upper_full.loc[y_hat_in.index] = is_upper.values

    # --- Final DataFrame with exactly the requested columns/order
    fc = pd.DataFrame({
        "mean":  mean_full,
        "lower": lower_full,
        "upper": upper_full,
        "is":    is_full,
        "is_lower": is_lower_full,
        "is_upper": is_upper_full
    }, index=full_idx)

    # Clean, human-friendly key (avoid printing the full Series)
    key = f"ETS(trend={trend},seasonal={seasonal},m={m})|{str(steps)}|{y.name}"

    dict_res = {
        "model_key": key,
        "forecast": fc,   # columns: mean, lower, upper, is
        "model": res,
    }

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
