"""Utilities for AFMo (src/afmo/models.py)"""
from __future__ import annotations
import logging
logger = logging.getLogger(__name__)
import numpy as np
import pandas as pd
try:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA
except:
    StatsForecast = None
    AutoARIMA = None

import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"

from afmo.helpers import make_df_fc_meanfill, choose_d_and_D, select_best_k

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
    
# Import the central registry and expose a short alias `register`
from .core.registry import FC_MODELS, register_fc_model as register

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
    except Exception as e:
        logger.warning(f"[FC] {name} failed for series '{getattr(y, 'name', '?')}': {type(e).__name__}: {e}")
        return {}

def get_fc_result(y: pd.Series, name, steps, **kwargs) -> dict:
    """Compute **all registered time-series features** for a series.

    Returns a mapping ``{feature_name: value_or_None}``. The list of features
    is discovered dynamically from the central registry in :mod:`afmo.features`,
    so adding/removing features only requires edits in ``features.py``.
    """
    try:
        return compute_fcmodel(y, name, steps, **kwargs)
    except Exception as e:
        logger.warning(f"[FC] get_fc_result failed for {name}: {type(e).__name__}: {e}")
        return {}
    
from joblib import Parallel, delayed
import threading
import time as _time

# Shared state for progress logging (thread-safe)
_fc_progress_lock = threading.Lock()
_fc_progress_state = {}

def _log_fc_progress(current: int, total: int, model_name: str, start_time: float = None):
    """Print progress line with optional ETA."""
    pct = int(100 * current / total) if total > 0 else 0
    
    # Calculate ETA if start_time provided
    eta_str = ""
    if start_time and current > 0:
        elapsed = _time.time() - start_time
        rate = current / elapsed
        remaining = (total - current) / rate if rate > 0 else 0
        if remaining > 60:
            eta_str = f" | ETA: {remaining/60:.1f}min"
        else:
            eta_str = f" | ETA: {remaining:.0f}s"
    
    print(f"[FC {model_name}] {current}/{total} ({pct}%){eta_str}")
    
def compute_fcmodels(Y: pd.DataFrame, name, steps, **kwargs) -> dict:
    func = FC_MODELS.get(name)
    if func is None:
        return {}
    try:
        n_series = len(Y.columns)
        
        # Only log for multiple series (skip single-series calls from meta-learning)
        log_enabled = n_series > 1
        
        if log_enabled:
            print(f"[FC {name}] Starting forecast for {n_series} series...")
        
        # Thread-safe progress tracking with timing
        start_time = _time.time()
        completed = [0]
        lock = threading.Lock()
        
        # Log every 10% or at least every 10 series
        log_interval = max(1, min(n_series // 10, 10))
        
        def _process_with_progress(col):
            result = func(y=Y[col], steps=steps, **kwargs)
            with lock:
                completed[0] += 1
                if log_enabled and (completed[0] % log_interval == 0 or completed[0] == n_series):
                    _log_fc_progress(completed[0], n_series, name, start_time)
            return result
        
        list_res = Parallel(n_jobs=-1, prefer="threads")(
            delayed(_process_with_progress)(col) for col in Y.columns
        )
        
        if log_enabled:
            elapsed = _time.time() - start_time
            print(f"[FC {name}] Completed {n_series} series in {elapsed:.1f}s ({elapsed/n_series:.2f}s/series)")
        
        return {str(col): res for col, res in zip(Y.columns, list_res)}
    except Exception as e:
        logger.warning(f"[FC] compute_fcmodels failed for {name}: {type(e).__name__}: {e}")
        return {}

def get_fc_results(Y: pd.DataFrame, name, steps, **kwargs) -> dict:
    # Filter out internal keys (__meta__, __user__) - extract user params if wrapped
    if '__user__' in kwargs:
        kwargs = kwargs.get('__user__', {})
    else:
        kwargs = {k: v for k, v in kwargs.items() if not k.startswith('_')}
    
    try:
        # LightGBM requires whole data set for training, so catch that
        if name == 'LightGBM':
            func = FC_MODELS.get(name)
            if func is None:
                return {}
            else:
                return func(Y, steps, **kwargs)
        elif name == 'AUTOARIMA':
            func = FC_MODELS.get(name)
            if func is None:
                return {}
            else:
                return func(Y, steps, **kwargs)
        elif len(Y.columns) == 1:
            return {Y.columns[0]: compute_fcmodel(Y[Y.columns[0]], name, steps, **kwargs)}
        else:
            return compute_fcmodels(Y, name, steps, **kwargs)
    except Exception as e:
        logger.warning(f"[FC] get_fc_results failed for {name}: {type(e).__name__}: {e}")
        return {}


import inspect
import warnings
from typing import Dict

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA as SFAutoARIMA

try:
    # Naive is used as optional fallback if the StatsForecast version supports it
    from statsforecast.models import Naive
except Exception:
    Naive = None

def AUTOARIMA_single(y: pd.Series,
              steps,
              seasonal=True,
              m=52,
              max_p=5, max_d=2, max_q=5,
              max_P=2, max_D=2, max_Q=2,
              information_criterion='aic',
              **kwargs
              ) -> dict:
    if y.sum() == 0:
        return {"model_key": f"AUTOARIMA|{str(steps)}|{y.name}",
                "forecast": make_df_fc_meanfill(y, steps),
                "model": None}
    try:
        import warnings
        from contextlib import redirect_stderr
        import io
        _stderr_buf = io.StringIO()
        with redirect_stderr(_stderr_buf):
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("ignore", category=FutureWarning)
                try:
                    from statsmodels.tools.sm_exceptions import ConvergenceWarning
                    warnings.simplefilter("ignore", category=ConvergenceWarning)
                except Exception:
                    pass
                if seasonal:
                    from .helpers import has_seasonality
                    seasonal = has_seasonality(y, m)
                # Determine non-seasonal differencing d before auto_arima.
                d, D = choose_d_and_D(y, seasonal, m, max_d, max_D)
                # Run auto_arima with fixed d and D so the search does not waste time on differencing.
                # Setting max_d=d and max_D=D ensures no search over differencing orders.
                import pmdarima as pm
                is_long = len(y) > 100
                model = pm.auto_arima(
                    y=y,
                    seasonal=bool(seasonal),
                    m=int(m) if seasonal else 1,
                    d=d,
                    D=D,
                    max_p=int(max_p), max_q=int(max_q),
                    max_P=int(max_P), max_Q=int(max_Q),
                    information_criterion=information_criterion,
                    suppress_warnings=True,
                    error_action='ignore',
                    stepwise=True,
                    n_fits=10,
                    approximation=is_long,
                    max_order=4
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
                dict_res = {"model_key": key, "forecast": fc, "model": None} # model

                return dict_res

    except Exception as e:
        print(f'AUTOARIMA exception for series {y.name}: {type(e).__name__}: {e}')
        key = f"AUTOARIMA|{str(steps)}|{y.name}"
        dict_res = {"model_key": key, "forecast": make_df_fc_meanfill(y, steps), "model": None}
        return dict_res
    
@register
def AUTOARIMA(
    Y: pd.DataFrame,
    steps,
    seasonal: bool = True,
    m: int = 52,
    max_p: int = 5, max_d: int = 2, max_q: int = 5,
    max_P: int = 2, max_D: int = 2, max_Q: int = 2,
    information_criterion: str = 'aic',
    **kwargs
) -> Dict[str, dict]:
    """
    Fast multi-series AutoARIMA using StatsForecast.
    - returns a dict mapping series name -> {"model_key", "forecast", "model"}
    - "forecast" is a DataFrame with index y.index ∪ future_index and columns:
      ["mean", "lower", "upper", "is", "is_lower", "is_upper"]
    - "model" is always None
    """

    # Fallback to old ARIMA implementation if Y contains a single time series
    if isinstance(Y, pd.Series):
        dict_res = AUTOARIMA_single(
            y=Y,
            steps=steps,
            seasonal=seasonal,
            m=m,
            max_p=max_p, max_d=max_d, max_q=max_q,
            max_P=max_P, max_D=max_D, max_Q=max_Q,
            information_criterion=information_criterion,
            **kwargs,
        )
        if dict_res:
            return dict_res

    results: Dict[str, dict] = {}

    if Y is None or Y.empty:
        return results

    panel_parts = []
    series_lengths: Dict[str, int] = {}
    series_valid_index: Dict[str, pd.Index] = {}

    for name, y in Y.items():
        # Ensure a clean float Series
        y_series = pd.Series(y, copy=False).astype(float)

        # Trim leading and trailing NaNs for ARIMA fitting
        first = y_series.first_valid_index()
        last = y_series.last_valid_index()

        if first is not None and last is not None:
            y_valid = y_series.loc[first:last]
        else:
            y_valid = y_series

        if y_valid.empty or not np.isfinite(y_valid.to_numpy()).any():
            # If a series is empty or entirely non-finite, we still create
            # an all-NaN forecast later and continue.
            series_lengths[name] = 0
            continue

        # Remember which original timestamps belong to the valid segment
        series_valid_index[name] = y_valid.index

        arr = y_valid.to_numpy(dtype=float)
        n = len(arr)

        series_lengths[name] = n
        ds_values = np.arange(n, dtype=int)

        panel_parts.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": ds_values,
                    "y": arr,
                }
            )
        )

    if not panel_parts:
        # All series were empty / invalid
        results = {}
        for name, y in Y.items():
            results[name] = {
                "model_key": f"AUTOARIMA|{str(steps)}|{y.name}",
                "forecast": make_df_fc_meanfill(y, steps),
                "model": None,
            }
        return results

    df_sf = pd.concat(panel_parts, ignore_index=True)

    max_series_len = max(series_lengths.values()) if series_lengths else 0
    is_long = max_series_len > 100

    autoarima_sig = inspect.signature(SFAutoARIMA)
    arima_kwargs = {}

    # Seasonality / season length
    season_length = int(m) if seasonal else 1
    if "season_length" in autoarima_sig.parameters:
        arima_kwargs["season_length"] = season_length
    elif "sp" in autoarima_sig.parameters:
        arima_kwargs["sp"] = season_length

    if "seasonal" in autoarima_sig.parameters:
        arima_kwargs["seasonal"] = bool(seasonal)

    # Order bounds
    if "max_p" in autoarima_sig.parameters:
        arima_kwargs["max_p"] = int(max_p)
    if "max_q" in autoarima_sig.parameters:
        arima_kwargs["max_q"] = int(max_q)
    if "max_P" in autoarima_sig.parameters:
        arima_kwargs["max_P"] = int(max_P)
    if "max_Q" in autoarima_sig.parameters:
        arima_kwargs["max_Q"] = int(max_Q)
    if "max_d" in autoarima_sig.parameters:
        arima_kwargs["max_d"] = int(max_d)
    if "max_D" in autoarima_sig.parameters:
        arima_kwargs["max_D"] = int(max_D)
    if "max_order" in autoarima_sig.parameters:
        # Hard cap on p+q+P+Q to keep things fast
        arima_kwargs["max_order"] = 4

    # Information criterion (map to ic / information_criterion)
    ic = str(information_criterion).lower()
    if ic not in ("aic", "aicc", "bic"):
        ic = "aicc"
    if "ic" in autoarima_sig.parameters:
        arima_kwargs["ic"] = ic
    elif "information_criterion" in autoarima_sig.parameters:
        arima_kwargs["information_criterion"] = ic

    # Fast search setup: stepwise + limited n_fits + approximation for long series
    if "stepwise" in autoarima_sig.parameters:
        arima_kwargs["stepwise"] = True
    if "approximation" in autoarima_sig.parameters:
        arima_kwargs["approximation"] = bool(is_long)
    if "n_fits" in autoarima_sig.parameters:
        arima_kwargs["n_fits"] = 10
    elif "nmodels" in autoarima_sig.parameters:
        arima_kwargs["nmodels"] = 10

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.filterwarnings(
            "ignore",
            message="possible convergence problem: minimize gave code 2",
            category=UserWarning,
            module="statsforecast.arima",
        )
        sf_autoarima = SFAutoARIMA(**arima_kwargs)

    sf_kwargs = {
        "models": [sf_autoarima],
        "freq": 1,        # integer ds index
        "n_jobs": -1,     # use all cores
    }

    sf_sig = inspect.signature(StatsForecast)
    if "verbose" in sf_sig.parameters:
        sf_kwargs["verbose"] = False

    # Optional per-series fallback (if supported by this StatsForecast version)
    if "fallback_model" in sf_sig.parameters and Naive is not None and season_length > 1:
        sf_kwargs["fallback_model"] = Naive()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.filterwarnings(
            "ignore",
            message="possible convergence problem: minimize gave code 2",
            category=UserWarning,
            module="statsforecast.arima",
        )
        sf = StatsForecast(**sf_kwargs)

    h = int(steps)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.filterwarnings(
            "ignore",
            message="possible convergence problem: minimize gave code 2",
            category=UserWarning,
            module="statsforecast.arima",
        )
        try:
            fcst_df = sf.forecast(df=df_sf, h=h, level=[95], fitted=True)
            insample_df = sf.forecast_fitted_values()
        except Exception:
            # Panel forecast failed (e.g. due to one problematic series).
            # To avoid falling back to mean forecast for *all* series,
            # try single-series AUTOARIMA_single first and only use the
            # mean-based fallback as a last resort per series.
            results = {}
            for name, y in Y.items():
                try:
                    single_res = AUTOARIMA_single(
                        y=y,
                        steps=steps,
                        seasonal=seasonal,
                        m=m,
                        max_p=max_p, max_d=max_d, max_q=max_q,
                        max_P=max_P, max_D=max_D, max_Q=max_Q,
                        information_criterion=information_criterion,
                        **kwargs,
                    )
                    if single_res and name in single_res:
                        # Use the single-series ARIMA result for this series
                        results[name] = single_res[name]
                        continue
                except Exception:
                    # Last resort: mean-based forecast for this series
                    results[name] = {
                        "model_key": f"AUTOARIMA|{str(steps)}|{y.name}",
                        "forecast": make_df_fc_meanfill(y, steps),
                        "model": None,
                    }
            return results

    model_cols = [c for c in fcst_df.columns if c not in ("unique_id", "ds")]
    if not model_cols:
        # No model columns produced by the panel run.
        # Again, avoid falling back to mean forecast for all series at once.
        results = {}
        for name, y in Y.items():
            try:
                single_res = AUTOARIMA_single(
                    y=y,
                    steps=steps,
                    seasonal=seasonal,
                    m=m,
                    max_p=max_p, max_d=max_d, max_q=max_q,
                    max_P=max_P, max_D=max_D, max_Q=max_Q,
                    information_criterion=information_criterion,
                    **kwargs,
                )
                if single_res and name in single_res:
                    results[name] = single_res[name]
                    continue
            except Exception:
                # If the single-series ARIMA also fails, use the mean-based fallback
                pass

            results[name] = {
                "model_key": f"AUTOARIMA|{str(steps)}|{y.name}",
                "forecast": make_df_fc_meanfill(y, steps),
                "model": None,
            }
        return results

    main_col = model_cols[0]
    lower_col = f"{main_col}-lo-95"
    upper_col = f"{main_col}-hi-95"

    for name, y in Y.items():
        idx_hist = y.index
        valid_idx = series_valid_index.get(name, idx_hist)

        # Build future index based on the last valid (fitted) timestamp
        idx_fut = _make_future_index(valid_idx, h)
        full_index = idx_hist.union(idx_fut)

        fc = pd.DataFrame(
            index=full_index,
            columns=["mean", "lower", "upper", "is", "is_lower", "is_upper"],
            dtype=float,
        )

        # Out-of-sample forecast
        df_oos = fcst_df[fcst_df["unique_id"] == name].copy()
        if not df_oos.empty:
            df_oos = df_oos.sort_values("ds").tail(h)
            if main_col in df_oos.columns:
                fc.loc[idx_fut, "mean"] = df_oos[main_col].to_numpy()
            if lower_col in df_oos.columns:
                fc.loc[idx_fut, "lower"] = df_oos[lower_col].to_numpy()
            if upper_col in df_oos.columns:
                fc.loc[idx_fut, "upper"] = df_oos[upper_col].to_numpy()

        # In-sample fitted values (only for the non-NaN segment used in fitting)
        df_is = insample_df[insample_df["unique_id"] == name].copy()
        if not df_is.empty and main_col in df_is.columns:
            df_is = df_is.sort_values("ds")

            is_vals = df_is[main_col].to_numpy()
            if len(is_vals) >= len(valid_idx):
                is_vals = is_vals[-len(valid_idx):]
            fc.loc[valid_idx, "is"] = is_vals

            if lower_col in df_is.columns:
                is_lower_vals = df_is[lower_col].to_numpy()
                if len(is_lower_vals) >= len(valid_idx):
                    is_lower_vals = is_lower_vals[-len(valid_idx):]
                fc.loc[valid_idx, "is_lower"] = is_lower_vals

            if upper_col in df_is.columns:
                is_upper_vals = df_is[upper_col].to_numpy()
                if len(is_upper_vals) >= len(valid_idx):
                    is_upper_vals = is_upper_vals[-len(valid_idx):]
                fc.loc[valid_idx, "is_upper"] = is_upper_vals

        key = f"AUTOARIMA|{str(steps)}|{name}"
        results[name] = {"model_key": key, "forecast": fc, "model": None}

    return results


# @register
# def AUTOARIMA(
#     Y: pd.DataFrame,
#     steps,
#     seasonal: bool = True,
#     m: int = 52,
#     max_p: int = 5, max_d: int = 2, max_q: int = 5,
#     max_P: int = 2, max_D: int = 2, max_Q: int = 2,
#     information_criterion: str = 'aic',
#     **kwargs
# ) -> Dict[str, dict]:
#     """
#     Fast multi-series AutoARIMA using StatsForecast.
#     - returns a dict mapping series name -> {"model_key", "forecast", "model"}
#     - "forecast" is a DataFrame with index y.index ∪ future_index and columns:
#       ["mean", "lower", "upper", "is", "is_lower", "is_upper"]
#     - "model" is always None
#     """

#     # Fallback to old ARIMA implementation if Y contains a single time series
#     if isinstance(Y, pd.Series):
#         dict_res = AUTOARIMA_single(
#             y=Y,
#             steps=steps,
#             seasonal=seasonal,
#             m=m,
#             max_p=max_p, max_d=max_d, max_q=max_q,
#             max_P=max_P, max_D=max_D, max_Q=max_Q,
#             information_criterion=information_criterion,
#             **kwargs,
#         )
#         if dict_res:
#             return dict_res

#     results: Dict[str, dict] = {}

#     if Y is None or Y.empty:
#         return results

#     panel_parts = []
#     series_lengths: Dict[str, int] = {}
#     series_valid_index: Dict[str, pd.Index] = {}

#     for name, y in Y.items():
#         # Ensure a clean float Series
#         y_series = pd.Series(y, copy=False).astype(float)

#         # Trim leading and trailing NaNs for ARIMA fitting
#         first = y_series.first_valid_index()
#         last = y_series.last_valid_index()

#         if first is not None and last is not None:
#             y_valid = y_series.loc[first:last]
#         else:
#             y_valid = y_series

#         if y_valid.empty or not np.isfinite(y_valid.to_numpy()).any():
#             # If a series is empty or entirely non-finite, we still create
#             # an all-NaN forecast later and continue.
#             series_lengths[name] = 0
#             continue

#         # Remember which original timestamps belong to the valid segment
#         series_valid_index[name] = y_valid.index

#         arr = y_valid.to_numpy(dtype=float)
#         n = len(arr)

#         series_lengths[name] = n
#         ds_values = np.arange(n, dtype=int)

#         panel_parts.append(
#             pd.DataFrame(
#                 {
#                     "unique_id": name,
#                     "ds": ds_values,
#                     "y": arr,
#                 }
#             )
#         )

#     if not panel_parts:
#         # All series were empty / invalid
#         results = {}
#         for name, y in Y.items():
#             results[name] = {
#                 "model_key": f"AUTOARIMA|{str(steps)}|{y.name}",
#                 "forecast": make_df_fc_meanfill(y, steps),
#                 "model": None,
#             }
#         return results

#     df_sf = pd.concat(panel_parts, ignore_index=True)

#     max_series_len = max(series_lengths.values()) if series_lengths else 0
#     is_long = max_series_len > 100

#     autoarima_sig = inspect.signature(SFAutoARIMA)
#     arima_kwargs = {}

#     # Seasonality / season length
#     season_length = int(m) if seasonal else 1
#     if "season_length" in autoarima_sig.parameters:
#         arima_kwargs["season_length"] = season_length
#     elif "sp" in autoarima_sig.parameters:
#         arima_kwargs["sp"] = season_length

#     if "seasonal" in autoarima_sig.parameters:
#         arima_kwargs["seasonal"] = bool(seasonal)

#     # Order bounds
#     if "max_p" in autoarima_sig.parameters:
#         arima_kwargs["max_p"] = int(max_p)
#     if "max_q" in autoarima_sig.parameters:
#         arima_kwargs["max_q"] = int(max_q)
#     if "max_P" in autoarima_sig.parameters:
#         arima_kwargs["max_P"] = int(max_P)
#     if "max_Q" in autoarima_sig.parameters:
#         arima_kwargs["max_Q"] = int(max_Q)
#     if "max_d" in autoarima_sig.parameters:
#         arima_kwargs["max_d"] = int(max_d)
#     if "max_D" in autoarima_sig.parameters:
#         arima_kwargs["max_D"] = int(max_D)
#     if "max_order" in autoarima_sig.parameters:
#         # Hard cap on p+q+P+Q to keep things fast
#         arima_kwargs["max_order"] = 4

#     # Information criterion (map to ic / information_criterion)
#     ic = str(information_criterion).lower()
#     if ic not in ("aic", "aicc", "bic"):
#         ic = "aicc"
#     if "ic" in autoarima_sig.parameters:
#         arima_kwargs["ic"] = ic
#     elif "information_criterion" in autoarima_sig.parameters:
#         arima_kwargs["information_criterion"] = ic

#     # Fast search setup: stepwise + limited n_fits + approximation for long series
#     if "stepwise" in autoarima_sig.parameters:
#         arima_kwargs["stepwise"] = True
#     if "approximation" in autoarima_sig.parameters:
#         arima_kwargs["approximation"] = bool(is_long)
#     if "n_fits" in autoarima_sig.parameters:
#         arima_kwargs["n_fits"] = 10
#     elif "nmodels" in autoarima_sig.parameters:
#         arima_kwargs["nmodels"] = 10

#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore", category=FutureWarning)
#         warnings.simplefilter("ignore", category=UserWarning)
#         warnings.filterwarnings(
#             "ignore",
#             message="possible convergence problem: minimize gave code 2",
#             category=UserWarning,
#             module="statsforecast.arima",
#         )
#         sf_autoarima = SFAutoARIMA(**arima_kwargs)

#     sf_kwargs = {
#         "models": [sf_autoarima],
#         "freq": 1,        # integer ds index
#         "n_jobs": -1,     # use all cores
#     }

#     sf_sig = inspect.signature(StatsForecast)
#     if "verbose" in sf_sig.parameters:
#         sf_kwargs["verbose"] = False

#     # Optional per-series fallback (if supported by this StatsForecast version)
#     if "fallback_model" in sf_sig.parameters and Naive is not None and season_length > 1:
#         sf_kwargs["fallback_model"] = Naive()

#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore", category=FutureWarning)
#         warnings.simplefilter("ignore", category=UserWarning)
#         warnings.filterwarnings(
#             "ignore",
#             message="possible convergence problem: minimize gave code 2",
#             category=UserWarning,
#             module="statsforecast.arima",
#         )
#         sf = StatsForecast(**sf_kwargs)

#     h = int(steps)

#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore", category=FutureWarning)
#         warnings.simplefilter("ignore", category=UserWarning)
#         warnings.filterwarnings(
#             "ignore",
#             message="possible convergence problem: minimize gave code 2",
#             category=UserWarning,
#             module="statsforecast.arima",
#         )
#         try:
#             fcst_df = sf.forecast(df=df_sf, h=h, level=[95], fitted=True)
#             insample_df = sf.forecast_fitted_values()
#         except Exception:
#             # Global failure: return NaN forecasts instead of raising.
#             results = {}
#             for name, y in Y.items():
#                 results[name] = {
#                     "model_key": f"AUTOARIMA|{str(steps)}|{y.name}",
#                     "forecast": make_df_fc_meanfill(y, steps),
#                     "model": None,
#                 }
#             return results

#     model_cols = [c for c in fcst_df.columns if c not in ("unique_id", "ds")]
#     if not model_cols:
#         # No model columns: still return empty forecasts
#         results = {}
#         for name, y in Y.items():
#             results[name] = {
#                 "model_key": f"AUTOARIMA|{str(steps)}|{y.name}",
#                 "forecast": make_df_fc_meanfill(y, steps),
#                 "model": None,
#             }
#         return results

#     main_col = model_cols[0]
#     lower_col = f"{main_col}-lo-95"
#     upper_col = f"{main_col}-hi-95"

#     for name, y in Y.items():
#         idx_hist = y.index
#         valid_idx = series_valid_index.get(name, idx_hist)

#         # Build future index based on the last valid (fitted) timestamp
#         idx_fut = _make_future_index(valid_idx, h)
#         full_index = idx_hist.union(idx_fut)

#         fc = pd.DataFrame(
#             index=full_index,
#             columns=["mean", "lower", "upper", "is", "is_lower", "is_upper"],
#             dtype=float,
#         )

#         # Out-of-sample forecast
#         df_oos = fcst_df[fcst_df["unique_id"] == name].copy()
#         if not df_oos.empty:
#             df_oos = df_oos.sort_values("ds").tail(h)
#             if main_col in df_oos.columns:
#                 fc.loc[idx_fut, "mean"] = df_oos[main_col].to_numpy()
#             if lower_col in df_oos.columns:
#                 fc.loc[idx_fut, "lower"] = df_oos[lower_col].to_numpy()
#             if upper_col in df_oos.columns:
#                 fc.loc[idx_fut, "upper"] = df_oos[upper_col].to_numpy()

#         # In-sample fitted values (only for the non-NaN segment used in fitting)
#         df_is = insample_df[insample_df["unique_id"] == name].copy()
#         if not df_is.empty and main_col in df_is.columns:
#             df_is = df_is.sort_values("ds")

#             is_vals = df_is[main_col].to_numpy()
#             if len(is_vals) >= len(valid_idx):
#                 is_vals = is_vals[-len(valid_idx):]
#             fc.loc[valid_idx, "is"] = is_vals

#             if lower_col in df_is.columns:
#                 is_lower_vals = df_is[lower_col].to_numpy()
#                 if len(is_lower_vals) >= len(valid_idx):
#                     is_lower_vals = is_lower_vals[-len(valid_idx):]
#                 fc.loc[valid_idx, "is_lower"] = is_lower_vals

#             if upper_col in df_is.columns:
#                 is_upper_vals = df_is[upper_col].to_numpy()
#                 if len(is_upper_vals) >= len(valid_idx):
#                     is_upper_vals = is_upper_vals[-len(valid_idx):]
#                 fc.loc[valid_idx, "is_upper"] = is_upper_vals

#         key = f"AUTOARIMA|{str(steps)}|{name}"
#         results[name] = {"model_key": key, "forecast": fc, "model": None}

#     return results


# @register
# def AUTOARIMA(Y: pd.DataFrame,
#               steps,
#               seasonal: bool = True,
#               m: int = 52,
#               max_p: int = 5, max_d: int = 2, max_q: int = 5,
#               max_P: int = 2, max_D: int = 2, max_Q: int = 2,
#               information_criterion: str = 'aic',
#               **kwargs) -> Dict[str, dict]:
#     """
#     Fast multi-series AutoARIMA using StatsForecast.
#     - returns a dict mapping series name -> {"model_key", "forecast", "model"}
#     - "forecast" is a DataFrame with index y.index ∪ future_index and columns:
#       ["mean", "lower", "upper", "is", "is_lower", "is_upper"]
#     - "model" is always None
#     """

#     # fallback to old ARIMA implementation if Y contains single time series
#     if isinstance(Y, pd.Series):
#         dict_res = AUTOARIMA_single(y=Y,
#                 steps=steps,
#                 seasonal=seasonal,
#                 m=m,
#                 max_p=max_p, max_d=max_d, max_q=max_q,
#                 max_P=max_P, max_D=max_D, max_Q=max_Q,
#                 information_criterion=information_criterion,
#                 **kwargs)
#         if dict_res:
#             return dict_res

#     results: Dict[str, dict] = {}

#     if Y is None or Y.empty:
#         return results

#     panel_parts = []
#     series_lengths: Dict[str, int] = {}

#     for name, y in Y.items():
#         # Ensure numpy float array; keep original index for later.
#         y_series = pd.Series(y, copy=False)
#         arr = y_series.to_numpy(dtype=float)
#         n = len(arr)

#         if n == 0 or not np.isfinite(arr).any():
#             # If a series is empty or entirely non-finite, we still create
#             # an all-NaN forecast later and continue.
#             series_lengths[name] = 0
#             continue

#         series_lengths[name] = n
#         ds_values = np.arange(n, dtype=int)

#         panel_parts.append(
#             pd.DataFrame(
#                 {
#                     "unique_id": name,
#                     "ds": ds_values,
#                     "y": arr,
#                 }
#             )
#         )

#     if not panel_parts:
#         # All series were empty / invalid
#         for name, y in Y.items():
#             idx_hist = y.index
#             idx_fut = _make_future_index(idx_hist, int(steps))
#             fc = pd.DataFrame(
#                 index=idx_hist.union(idx_fut),
#                 columns=["mean", "lower", "upper", "is", "is_lower", "is_upper"],
#                 dtype=float,
#             )
#             key = f"AUTOARIMA|{str(steps)}|{name}"
#             results[name] = {"model_key": key, "forecast": fc, "model": None}
#         return results

#     df_sf = pd.concat(panel_parts, ignore_index=True)

#     max_series_len = max(series_lengths.values()) if series_lengths else 0
#     is_long = max_series_len > 100

#     autoarima_sig = inspect.signature(SFAutoARIMA)
#     arima_kwargs = {}

#     # Seasonality / season length
#     season_length = int(m) if seasonal else 1
#     if "season_length" in autoarima_sig.parameters:
#         arima_kwargs["season_length"] = season_length
#     elif "sp" in autoarima_sig.parameters:
#         # Some older wrappers might use "sp" instead of "season_length"
#         arima_kwargs["sp"] = season_length

#     if "seasonal" in autoarima_sig.parameters:
#         arima_kwargs["seasonal"] = bool(seasonal)

#     # Order bounds
#     if "max_p" in autoarima_sig.parameters:
#         arima_kwargs["max_p"] = int(max_p)
#     if "max_q" in autoarima_sig.parameters:
#         arima_kwargs["max_q"] = int(max_q)
#     if "max_P" in autoarima_sig.parameters:
#         arima_kwargs["max_P"] = int(max_P)
#     if "max_Q" in autoarima_sig.parameters:
#         arima_kwargs["max_Q"] = int(max_Q)
#     if "max_d" in autoarima_sig.parameters:
#         arima_kwargs["max_d"] = int(max_d)
#     if "max_D" in autoarima_sig.parameters:
#         arima_kwargs["max_D"] = int(max_D)
#     if "max_order" in autoarima_sig.parameters:
#         # Hard cap on p+q+P+Q to keep things fast
#         arima_kwargs["max_order"] = 4

#     # Information criterion (map to ic / information_criterion)
#     ic = str(information_criterion).lower()
#     if ic not in ("aic", "aicc", "bic"):
#         ic = "aicc"
#     if "ic" in autoarima_sig.parameters:
#         arima_kwargs["ic"] = ic
#     elif "information_criterion" in autoarima_sig.parameters:
#         arima_kwargs["information_criterion"] = ic

#     # Fast search setup: stepwise + limited n_fits + approximation for long series
#     if "stepwise" in autoarima_sig.parameters:
#         arima_kwargs["stepwise"] = True
#     if "approximation" in autoarima_sig.parameters:
#         arima_kwargs["approximation"] = bool(is_long)
#     if "n_fits" in autoarima_sig.parameters:
#         arima_kwargs["n_fits"] = 10
#     elif "nmodels" in autoarima_sig.parameters:
#         # Some versions used "nmodels"
#         arima_kwargs["nmodels"] = 10

#     sf_autoarima = SFAutoARIMA(**arima_kwargs)

#     sf_kwargs = {
#         "models": [sf_autoarima],
#         "freq": 1,        # integer ds index
#         "n_jobs": -1,     # use all cores
#     }

#     sf_sig = inspect.signature(StatsForecast)
#     if "verbose" in sf_sig.parameters:
#         sf_kwargs["verbose"] = False

#     # Optional per-series fallback (if supported by this StatsForecast version)
#     if "fallback_model" in sf_sig.parameters and Naive is not None and season_length > 1:
#         sf_kwargs["fallback_model"] = Naive() # season_length=season_length

#     sf = StatsForecast(**sf_kwargs)

#     h = int(steps)

#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore", category=FutureWarning)
#         try:
#             fcst_df = sf.forecast(df=df_sf, h=h, level=[95], fitted=True)
#             insample_df = sf.forecast_fitted_values()
#         except Exception:
#             # Global failure: return NaN forecasts instead of raising.
#             for name, y in Y.items():
#                 idx_hist = y.index
#                 idx_fut = _make_future_index(idx_hist, h)
#                 fc = pd.DataFrame(
#                     index=idx_hist.union(idx_fut),
#                     columns=["mean", "lower", "upper", "is", "is_lower", "is_upper"],
#                     dtype=float,
#                 )
#                 key = f"AUTOARIMA|{str(steps)}|{name}"
#                 results[name] = {"model_key": key, "forecast": fc, "model": None}
#             return results

#     model_cols = [c for c in fcst_df.columns if c not in ("unique_id", "ds")]
#     if not model_cols:
#         # No model columns: still return empty forecasts
#         for name, y in Y.items():
#             idx_hist = y.index
#             idx_fut = _make_future_index(idx_hist, h)
#             fc = pd.DataFrame(
#                 index=idx_hist.union(idx_fut),
#                 columns=["mean", "lower", "upper", "is", "is_lower", "is_upper"],
#                 dtype=float,
#             )
#             key = f"AUTOARIMA|{str(steps)}|{name}"
#             results[name] = {"model_key": key, "forecast": fc, "model": None}
#         return results

#     main_col = model_cols[0]
#     lower_col = f"{main_col}-lo-95"
#     upper_col = f"{main_col}-hi-95"

#     for name, y in Y.items():
#         idx_hist = y.index
#         idx_fut = _make_future_index(idx_hist, h)
#         full_index = idx_hist.union(idx_fut)

#         fc = pd.DataFrame(
#             index=full_index,
#             columns=["mean", "lower", "upper", "is", "is_lower", "is_upper"],
#             dtype=float,
#         )

#         # out-of-sample forecast 
#         df_oos = fcst_df[fcst_df["unique_id"] == name].copy()
#         if not df_oos.empty:
#             df_oos = df_oos.sort_values("ds").tail(h)
#             if main_col in df_oos.columns:
#                 fc.loc[idx_fut, "mean"] = df_oos[main_col].to_numpy()
#             if lower_col in df_oos.columns:
#                 fc.loc[idx_fut, "lower"] = df_oos[lower_col].to_numpy()
#             if upper_col in df_oos.columns:
#                 fc.loc[idx_fut, "upper"] = df_oos[upper_col].to_numpy()

#         # in-sample fitted values
#         df_is = insample_df[insample_df["unique_id"] == name].copy()
#         if not df_is.empty and main_col in df_is.columns:
#             df_is = df_is.sort_values("ds")

#             is_vals = df_is[main_col].to_numpy()
#             if len(is_vals) >= len(idx_hist):
#                 is_vals = is_vals[-len(idx_hist):]
#             fc.loc[idx_hist, "is"] = is_vals

#             if lower_col in df_is.columns:
#                 is_lower_vals = df_is[lower_col].to_numpy()
#                 if len(is_lower_vals) >= len(idx_hist):
#                     is_lower_vals = is_lower_vals[-len(idx_hist):]
#                 fc.loc[idx_hist, "is_lower"] = is_lower_vals

#             if upper_col in df_is.columns:
#                 is_upper_vals = df_is[upper_col].to_numpy()
#                 if len(is_upper_vals) >= len(idx_hist):
#                     is_upper_vals = is_upper_vals[-len(idx_hist):]
#                 fc.loc[idx_hist, "is_upper"] = is_upper_vals

#         key = f"AUTOARIMA|{str(steps)}|{name}"
#         results[name] = {"model_key": key, "forecast": fc, "model": None}

#     return results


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
           order=(1, 1, 1),
           seasonal_order=(1, 1, 1, 12),
           enforce_stationarity=True) -> dict:

    # if m=1, use ARIMA without Seasonality
    if seasonal_order[-1] <= 1:
        return ARIMA(y, steps, order, enforce_stationarity)
    
    from statsmodels.tsa.statespace.sarimax import SARIMAX as sm_SARIMAX
    model = sm_SARIMAX(
        y,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=enforce_stationarity
    )
    res = model.fit(disp=False)

    # Out-of-sample forecast (mean & 95% CI)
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

    # In-sample fitted values + 95% CI (skip diffuse burn-in)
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
            trend=None,
            seasonal=None,
            m=52) -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    # Drop NaNs and set convenience variables
    y = y.dropna()
    h = int(steps)

    # Convert boolean to proper string values (backwards compatibility)
    if trend is True:
        trend = 'add'
    elif trend is False:
        trend = None
    
    if seasonal is True:
        seasonal = 'add'
    elif seasonal is False:
        seasonal = None

    # Only provide seasonal_periods if seasonality is enabled AND m >= 2
    # (statsmodels requires seasonal_periods > 1)
    if seasonal is not None and (m is None or int(m) < 2):
        seasonal = None  # Can't do seasonality without valid period
        sp = None
    else:
        sp = int(m) if (seasonal is not None and m) else None

    # Reset index to RangeIndex to avoid statsmodels warning about unsupported index
    # (happens when index is strings like 'M1', 'M2', ... or 'W1', 'W2', ...)
    original_index = y.index
    y_reset = y.reset_index(drop=True)

    # Fit ETS/Holt-Winters model on in-sample data
    model = ExponentialSmoothing(y_reset, trend=trend, seasonal=seasonal, seasonal_periods=sp)
    res = model.fit()

    # In-sample fitted values and residuals (used for bootstrap CIs)
    y_hat_in = res.fittedvalues                 # same (trimmed) index as y after model init
    y_align  = y.loc[y_hat_in.index]            # align to fitted index
    resid    = (y_align - y_hat_in).dropna()    # residuals for bootstrap

    # Out-of-sample point forecast
    mean_fc = res.forecast(h)

    # 95% CIs via residual bootstrap (fallback: normal approx if too few residuals)
    if len(resid) >= 5 and h > 0:
        M   = 1000
        rng = np.random.default_rng(42)
        E   = rng.choice(resid.values, size=(M, h), replace=True)
        S   = mean_fc.values[np.newaxis, :] + E
        lower_fc = np.quantile(S, 0.025, axis=0)
        upper_fc = np.quantile(S, 0.975, axis=0)
    else:
        # Normal approximation fallback with constant variance
        z = 1.96
        sigma = float(resid.std(ddof=1)) if len(resid) else np.nan
        lower_fc = mean_fc.values - z * sigma
        upper_fc = mean_fc.values + z * sigma

    # Build future index using original index type (not the reset RangeIndex)
    future_idx = _make_future_index(original_index, h)
    
    # Full index = original training index + future index
    full_idx = original_index.append(future_idx) if hasattr(original_index, 'append') else pd.Index(list(original_index) + list(future_idx))

    # Forecast columns (mean/lower/upper) only on the forecast horizon; NaN elsewhere
    mean_full  = pd.Series(np.nan, index=full_idx)
    lower_full = pd.Series(np.nan, index=full_idx)
    upper_full = pd.Series(np.nan, index=full_idx)
    mean_full.loc[future_idx]  = mean_fc.values
    lower_full.loc[future_idx] = lower_fc
    upper_full.loc[future_idx] = upper_fc

    # In-sample fit ("is") only on the training part; NaN on the future
    is_full = pd.Series(np.nan, index=full_idx)
    is_full.loc[original_index] = y_hat_in.values

    # In-sample 95% CIs for the fitted values
    if len(resid) >= 5:
        # Non-parametric: same residual distribution for each t (additive errors)
        q_lo = np.quantile(resid.values, 0.025)
        q_hi = np.quantile(resid.values, 0.975)
        is_lower_vals = y_hat_in.values + q_lo
        is_upper_vals = y_hat_in.values + q_hi
    else:
        # Fallback: normal approximation with constant variance
        z = 1.96
        sigma = float(resid.std(ddof=1)) if len(resid) else np.nan
        is_lower_vals = y_hat_in.values - z * sigma
        is_upper_vals = y_hat_in.values + z * sigma

    # (optional) align in-sample CIs to the unified index, NaN elsewhere
    is_lower_full = pd.Series(np.nan, index=full_idx, name="is_lower")
    is_upper_full = pd.Series(np.nan, index=full_idx, name="is_upper")
    is_lower_full.loc[original_index] = is_lower_vals
    is_upper_full.loc[original_index] = is_upper_vals

    # Final DataFrame with exactly the requested columns/order
    fc = pd.DataFrame({
        "mean":  mean_full,
        "lower": lower_full,
        "upper": upper_full,
        "is":    is_full,
        "is_lower": is_lower_full,
        "is_upper": is_upper_full
    }, index=full_idx)

    key = f"ETS(trend={trend},seasonal={seasonal},m={m})|{str(steps)}|{y.name}"

    dict_res = {
        "model_key": key,
        "forecast": fc,
        "model": res,
    }

    return dict_res

@register
def LightGBM(Y: pd.DataFrame,
             steps,
             seasonal: bool = True,
             m: int = 52,
             pretrained=None,
             *,
             Y_train: pd.DataFrame = None,
             **kwargs) -> dict:
    try:
        import lightgbm as lgb
        from lightgbm import LGBMRegressor
    except Exception as e:
        raise ImportError("LightGBM is not installed. Please run `pip install lightgbm`.") from e

    import time as _time
    import warnings
    import re

    warnings.filterwarnings('ignore', message='.*Only training set found, disabling early stopping.*', category=UserWarning)

    # Also accept synonyms forwarded via kwargs
    if pretrained is None:
        try:
            pretrained = kwargs.get("pretrained")
        except Exception:
            pass

    from .helpers import prep_X

    if isinstance(Y, pd.Series):
        Y = Y.to_frame()

    steps = int(steps)

    # ----------------------------
    # HPO config (minimal-invasive: defaults match previous behavior where possible)
    # ----------------------------
    hpo_n_iter = int(kwargs.get("hpo_n_iter", 20))                 # random search iterations
    hpo_n_windows = int(kwargs.get("hpo_n_windows", 5))            # rolling-origin windows
    hpo_val_frac = float(kwargs.get("hpo_val_frac", 0.2))          # validation fraction per window (by unique time points)
    hpo_min_train_frac = float(kwargs.get("hpo_min_train_frac", 0.6))  # enforce "long" training windows for short series
    hpo_seed = int(kwargs.get("hpo_seed", 42))
    hpo_stopping_rounds = int(kwargs.get("hpo_stopping_rounds", 200))
    hpo_n_estimators = int(kwargs.get("hpo_n_estimators", 5000))

    # Ignore Y_train completely; always use Y for fitting and prediction
    Y_to_pred = Y
    Y_fit = Y_to_pred

    # Split Y into sub-dataframes by substring "_split{n}" in column names
    def _extract_split_id(name: str):
        m_ = re.search(r"_split(\d+)", str(name))
        return int(m_.group(1)) if m_ else None

    split_to_cols: dict[int, list[str]] = {}
    unsplit_cols: list[str] = []

    for col in Y_fit.columns:
        sid = _extract_split_id(col)
        if sid is None:
            unsplit_cols.append(col)
        else:
            split_to_cols.setdefault(sid, []).append(col)

    # Fallback: if no split tags exist, treat the whole dataset as a single group
    if len(split_to_cols) == 0:
        split_to_cols = {None: list(Y_fit.columns)}
        unsplit_cols = []

    # ----------------------------
    # Helpers
    # ----------------------------
    def infer_future_index(idx: pd.Index, steps: int) -> pd.Index:
        if steps <= 0:
            return idx[:0]
        if isinstance(idx, pd.DatetimeIndex):
            freq = pd.infer_freq(idx)
            if freq is not None:
                start = idx[-1] + pd.tseries.frequencies.to_offset(freq)
                return pd.date_range(start=start, periods=steps, freq=freq)
            if len(idx) >= 2:
                delta = idx[-1] - idx[-2]
                if not isinstance(delta, pd.Timedelta) or delta <= pd.Timedelta(0):
                    delta = pd.Timedelta(days=1)
                return pd.date_range(start=idx[-1] + delta, periods=steps, freq=delta)
            return pd.date_range(start=idx[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
        if np.issubdtype(np.array(idx[-1]).dtype, np.number):
            start = int(idx[-1]) + 1
            return pd.Index(range(start, start + steps))
        return pd.RangeIndex(start=0, stop=steps, step=1)

    def build_design(y: pd.Series, xrow: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
        # Keep the original index (DatetimeIndex, RangeIndex, ...)
        df = pd.DataFrame(index=y.index)

        # keep short-term lags + some medium-term ones + yearly seasonality (m=52)
        base_lags = [1, 2, 3, 4, 8, 13, 26]  # weeks: 1m-ish, quarter-ish, half-year-ish
        if seasonal and m is not None and m > 1:
            base_lags += [m]
            if 2 * m < len(y):
                base_lags += [2 * m]

        lags = sorted({lag for lag in base_lags if lag < len(y)})
        for lag in lags:
            df[f"lag{lag}"] = y.shift(lag)

        roll_windows = [w for w in [4, 13, 26, m] if isinstance(w, int) and 2 <= w < len(y)]
        s = y.shift(1)  # avoid leakage
        for w in roll_windows:
            df[f"roll_mean_{w}"] = s.rolling(w).mean()
            df[f"roll_std_{w}"] = s.rolling(w).std()

        if isinstance(y.index, pd.DatetimeIndex):
            di = y.index

            # ISO week-of-year is the right seasonal clock for weekly data
            iso = di.isocalendar()
            woy = iso.week.astype(int)
            year = iso.year.astype(int)

            df["woy"] = woy
            # Use 52 as the cycle length
            df["woy_sin"] = np.sin(2 * np.pi * (df["woy"] / 52.0))
            df["woy_cos"] = np.cos(2 * np.pi * (df["woy"] / 52.0))

            # slow-moving trend proxy
            df["year"] = year

            df["week_anchor_dow"] = di.weekday

        if isinstance(xrow, pd.Series):
            for c, v in xrow.items():
                df[f"xf_{c}"] = v

        # Drop rows with undefined lag/rolling values
        df = df.dropna()
        y_aligned = y.reindex(df.index)
        return df, y_aligned


    def random_params(rng: np.random.Generator):
        return dict(
            num_leaves=int(rng.choice([31, 63, 127])),
            min_data_in_leaf=int(rng.choice([20, 50, 100, 200])),
            feature_fraction=float(rng.choice([0.6, 0.8, 1.0])),
            bagging_fraction=float(rng.choice([0.6, 0.8, 1.0])),
            bagging_freq=int(rng.choice([0, 1])),
            lambda_l1=float(rng.choice([0.0, 1e-3, 1e-2, 1e-1])),
            lambda_l2=float(rng.choice([0.0, 1e-3, 1e-2, 1e-1])),
            learning_rate=float(rng.choice([0.05, 0.1])),
        )

    def _cast_cluster_category(df: pd.DataFrame, use_cluster: bool, cluster_categories):
        # Ensure consistent categorical type for cluster feature if it exists
        if use_cluster and "xf_cluster" in df.columns and cluster_categories is not None:
            s = df["xf_cluster"]
            try:
                s = s.astype("Int64")
            except Exception:
                pass
            df["xf_cluster"] = pd.Categorical(s, categories=cluster_categories)

    def _sorted_unique_times(idx: pd.Index) -> pd.Index:
        # Keep time information when available (DatetimeIndex etc.)
        try:
            u = idx.unique()
        except Exception:
            u = pd.Index(pd.unique(idx))
        try:
            return u.sort_values()
        except Exception:
            return pd.Index(sorted(list(u)))

    def _rolling_origin_cuts(times: pd.Index, n_windows: int, val_frac: float, min_train_frac: float) -> tuple[list[int], int]:
        """
        Rolling-origin (expanding window) cut positions based on unique time points.
        - Validation length is computed on the time axis (not row count), so pooling across series is safe.
        - Windows are biased to be long via min_train_frac (important for short series).
        Returns: (cut_positions, val_len)
        """
        T = int(len(times))
        if T < 3:
            return [max(1, T - 1)], 1

        val_len = max(1, int(np.floor(T * float(val_frac))))
        val_len = min(val_len, max(1, T - 1))

        train_end_max = T - val_len
        train_end_min = max(1, int(np.floor(T * float(min_train_frac))))
        if train_end_min >= train_end_max:
            train_end_min = max(1, train_end_max - 1)

        if train_end_max <= 1:
            return [1], val_len

        cuts = np.linspace(train_end_min, train_end_max, num=max(1, int(n_windows)))
        cuts = [int(round(c)) for c in cuts]
        cuts = sorted(set([c for c in cuts if 1 <= c <= train_end_max]))
        if not cuts:
            cuts = [train_end_max]
        return cuts, val_len

    def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        m = np.isfinite(y_true) & np.isfinite(y_pred)
        if not m.any():
            return float("inf")
        err = y_true[m] - y_pred[m]
        return float(np.sqrt(np.mean(err * err)))

    def fit_models(X_full: pd.DataFrame,
                   y_full: pd.Series,
                   use_cluster: bool,
                   cluster_categories,
                   n_iter: int = 20,
                   seed: int = 42,
                   n_windows: int = 5,
                   val_frac: float = 0.2,
                   min_train_frac: float = 0.6):
        """
        Random-search HPO with rolling-origin evaluation (expanding window).
        - Rolling splits are defined on the *time index* (unique timestamps) so dates are preserved.
        - This is intentionally biased towards long windows for short series (min_train_frac).
        """
        rng = np.random.default_rng(seed)

        if X_full is None or len(X_full) == 0 or y_full is None or len(y_full) == 0:
            return None

        # Ensure y is aligned positionally to X (keep X index for time-aware splitting)
        if not isinstance(y_full, pd.Series):
            y_full = pd.Series(np.asarray(y_full, dtype=float), index=X_full.index)
        else:
            if len(y_full) != len(X_full):
                # Fallback: enforce positional alignment while keeping time index
                y_full = pd.Series(np.asarray(y_full.to_numpy(), dtype=float), index=X_full.index)

        _cast_cluster_category(X_full, use_cluster, cluster_categories)

        cat_cols = []
        if use_cluster and "xf_cluster" in X_full.columns:
            cat_cols = ["xf_cluster"]

        times = _sorted_unique_times(X_full.index)
        cut_positions, val_len = _rolling_origin_cuts(times, n_windows=n_windows, val_frac=val_frac, min_train_frac=min_train_frac)

        best = dict(score=float("inf"), params=None)

        # ----------------------------
        # HPO: evaluate each random parameter set across rolling-origin windows
        # ----------------------------
        for _ in range(int(n_iter)):
            params = random_params(rng)

            window_scores: list[float] = []
            for cut in cut_positions:
                train_times = times[:cut]
                val_times = times[cut:cut + val_len]

                train_mask = X_full.index.isin(train_times)
                val_mask = X_full.index.isin(val_times)

                X_tr = X_full.loc[train_mask]
                y_tr = y_full.loc[train_mask]
                X_va = X_full.loc[val_mask]
                y_va = y_full.loc[val_mask]

                # If validation is too small, fall back to training evaluation (matches previous guard)
                use_train_as_valid = (len(X_va) < 5)

                base = dict(objective="regression", metric="rmse", verbose=-1, **params)
                mdl = LGBMRegressor(**base, n_estimators=hpo_n_estimators, random_state=seed)

                eval_set = [(X_tr, y_tr)] if use_train_as_valid else [(X_va, y_va)]
                mdl.fit(
                    X_tr, y_tr,
                    eval_set=eval_set,
                    eval_metric="rmse",
                    categorical_feature=cat_cols if len(cat_cols) else "auto",
                    callbacks=[
                        lgb.early_stopping(stopping_rounds=hpo_stopping_rounds, verbose=False),
                        lgb.log_evaluation(period=0),
                    ],
                )

                if use_train_as_valid:
                    y_hat = mdl.predict(X_tr, num_iteration=getattr(mdl, "best_iteration_", None))
                    score = _rmse(y_tr.to_numpy(), y_hat)
                else:
                    y_hat = mdl.predict(X_va, num_iteration=getattr(mdl, "best_iteration_", None))
                    score = _rmse(y_va.to_numpy(), y_hat)

                window_scores.append(score)

            avg_score = float(np.mean(window_scores)) if window_scores else float("inf")
            if avg_score < best["score"]:
                best = dict(score=avg_score, params=params)

        if best["params"] is None:
            return None

        # ----------------------------
        # Final fit: use the most recent rolling split for early stopping / best_iteration
        # (keeps behavior close to previous single-split training, but with CV-selected params)
        # ----------------------------
        train_end_max = int(len(times) - val_len)
        train_end_max = max(1, train_end_max)

        train_times = times[:train_end_max]
        val_times = times[train_end_max:train_end_max + val_len]

        train_mask = X_full.index.isin(train_times)
        val_mask = X_full.index.isin(val_times)

        X_tr = X_full.loc[train_mask]
        y_tr = y_full.loc[train_mask]
        X_va = X_full.loc[val_mask]
        y_va = y_full.loc[val_mask]

        use_train_as_valid = (len(X_va) < 5)

        base = dict(objective="regression", metric="rmse", verbose=-1, **best["params"])
        point = LGBMRegressor(**base, n_estimators=hpo_n_estimators, random_state=seed)

        eval_set = [(X_tr, y_tr)] if use_train_as_valid else [(X_va, y_va)]
        point.fit(
            X_tr, y_tr,
            eval_set=eval_set,
            eval_metric="rmse",
            categorical_feature=cat_cols if len(cat_cols) else "auto",
            callbacks=[
                lgb.early_stopping(stopping_rounds=hpo_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

        # Report a comparable validation RMSE (last split, not the CV average)
        if use_train_as_valid:
            y_hat = point.predict(X_tr, num_iteration=getattr(point, "best_iteration_", None))
            val_rmse = _rmse(y_tr.to_numpy(), y_hat)
        else:
            y_hat = point.predict(X_va, num_iteration=getattr(point, "best_iteration_", None))
            val_rmse = _rmse(y_va.to_numpy(), y_hat)

        q_models = {}
        for q, key in [(0.05, "q05"), (0.95, "q95")]:
            qm = LGBMRegressor(
                objective="quantile",
                alpha=q,
                metric="quantile",
                n_estimators=hpo_n_estimators,
                random_state=seed,
                **best["params"],
            )
            qm.fit(
                X_tr, y_tr,
                eval_set=eval_set,
                categorical_feature=cat_cols if len(cat_cols) else "auto",
                callbacks=[
                    lgb.early_stopping(stopping_rounds=hpo_stopping_rounds, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )
            q_models[key] = dict(model=qm, best_iteration=getattr(qm, "best_iteration_", None))

        return dict(
            point=point,
            q05=q_models["q05"]["model"],
            q95=q_models["q95"]["model"],
            params=best["params"],
            best_iterations=dict(
                point=getattr(point, "best_iteration_", None),
                q05=q_models["q05"]["best_iteration"],
                q95=q_models["q95"]["best_iteration"],
            ),
            val_rmse=float(val_rmse),
        )

    def predict_insample(models, X_hist: pd.DataFrame, y_index: pd.Index, use_cluster: bool, cluster_categories):
        is_idx = X_hist.index
        pred_mean = pd.Series(np.nan, index=y_index, dtype=float)
        pred_lo   = pd.Series(np.nan, index=y_index, dtype=float)
        pred_up   = pd.Series(np.nan, index=y_index, dtype=float)

        _cast_cluster_category(X_hist, use_cluster, cluster_categories)

        m_iter = models.get("best_iterations", {})
        it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
        it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
        it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

        pred_mean.loc[is_idx] = models["point"].predict(X_hist, num_iteration=it_point)
        if "q05" in models and models["q05"] is not None:
            pred_lo.loc[is_idx] = models["q05"].predict(X_hist, num_iteration=it_q05)
        if "q95" in models and models["q95"] is not None:
            pred_up.loc[is_idx] = models["q95"].predict(X_hist, num_iteration=it_q95)
        return pred_mean, pred_lo, pred_up

    def predict_recursive_future(models,
                                y_hist: pd.Series,
                                X_row: pd.Series,
                                steps: int,
                                seasonal: bool,
                                m: int,
                                use_cluster: bool,
                                cluster_categories):
        fut_idx = infer_future_index(y_hist.index, steps)
        y_ext = y_hist.copy()

        m_iter = models.get("best_iterations", {})
        it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
        it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
        it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

        features_used = models.get("features_used")
        if features_used is None and hasattr(models["point"], "feature_name_"):
            features_used = list(models["point"].feature_name_)

        mean_list, lo_list, up_list = [], [], []

        for t in range(len(fut_idx)):
            df_t = pd.DataFrame(index=[fut_idx[t]])

            base_lags = [1, 2, 3, 7, 14, 28]
            if seasonal and m is not None and m > 1:
                base_lags += [m]
                if 2 * m < len(y_ext):
                    base_lags += [2 * m]
            lags = sorted({lag for lag in base_lags if lag < len(y_ext)})
            for lag in lags:
                df_t[f"lag{lag}"] = y_ext.iloc[-lag]

            roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y_ext)]
            for w in roll_windows:
                df_t[f"roll_mean_{w}"] = y_ext.iloc[-w:].mean()
                df_t[f"roll_std_{w}"] = y_ext.iloc[-w:].std()

            if isinstance(y_ext.index, pd.DatetimeIndex):
                d = fut_idx[t]
                dow, month = d.weekday(), d.month
                df_t["dow"] = dow
                df_t["month"] = month
                df_t["dow_sin"] = np.sin(2 * np.pi * (dow / 7))
                df_t["dow_cos"] = np.cos(2 * np.pi * (dow / 7))
                df_t["month_sin"] = np.sin(2 * np.pi * (month / 12))
                df_t["month_cos"] = np.cos(2 * np.pi * (month / 12))

            if isinstance(X_row, pd.Series):
                for c, v in X_row.items():
                    df_t[f"xf_{c}"] = v

            if features_used is not None:
                df_t = df_t.reindex(columns=features_used, fill_value=0.0)

            _cast_cluster_category(df_t, use_cluster, cluster_categories)

            if df_t.isna().all(axis=1).item():
                mean_list.append(np.nan)
                lo_list.append(np.nan)
                up_list.append(np.nan)
                continue

            mean_hat = models["point"].predict(df_t, num_iteration=it_point)[0]
            mean_list.append(mean_hat)

            lo_hat = models["q05"].predict(df_t, num_iteration=it_q05)[0] if "q05" in models and models["q05"] is not None else np.nan
            up_hat = models["q95"].predict(df_t, num_iteration=it_q95)[0] if "q95" in models and models["q95"] is not None else np.nan
            lo_list.append(lo_hat)
            up_list.append(up_hat)

            y_ext = pd.concat([y_ext, pd.Series([mean_hat], index=[fut_idx[t]])])

        return fut_idx, np.array(mean_list), np.array(lo_list), np.array(up_list)

    def assemble_df(y_index, fut_index, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up):
        full_index = y_index.append(fut_index)
        df = pd.DataFrame(index=full_index,
                          columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
                          dtype=object)
        df.loc[y_index, 'is'] = is_mean.reindex(y_index).astype(float).values
        if isinstance(is_lo, pd.Series):
            df.loc[y_index, 'is_lower'] = is_lo.reindex(y_index).astype(float).values
        else:
            df.loc[y_index, 'is_lower'] = np.nan
        if isinstance(is_up, pd.Series):
            df.loc[y_index, 'is_upper'] = is_up.reindex(y_index).astype(float).values
        else:
            df.loc[y_index, 'is_upper'] = np.nan
        df.loc[y_index, ['mean', 'lower', 'upper']] = np.nan

        to_scalar = lambda v: None if pd.isna(v) else float(v)
        df.loc[fut_index, 'mean'] = list(map(to_scalar, fc_mean))
        df.loc[fut_index, 'lower'] = list(map(to_scalar, fc_lo))
        df.loc[fut_index, 'upper'] = list(map(to_scalar, fc_up))
        df.loc[fut_index, ['is', 'is_lower', 'is_upper']] = None
        return df

    def resolve_pretrained_global():
        if pretrained is None:
            return None
        if hasattr(pretrained, "predict"):
            return {"point": pretrained}
        if isinstance(pretrained, dict):
            if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
                return pretrained
            if "global" in pretrained and isinstance(pretrained["global"], dict):
                return pretrained["global"]
            if "models_by_split" in pretrained and isinstance(pretrained["models_by_split"], dict):
                # Caller may have stored split models under a top-level bundle
                return None
        return None

    def resolve_pretrained_for_series(ts_name: str):
        if pretrained is None:
            return None
        if hasattr(pretrained, "predict"):
            return {"point": pretrained}
        if isinstance(pretrained, dict):
            if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
                return pretrained
            if ts_name in pretrained:
                return pretrained[ts_name]
        return None

    def resolve_pretrained_for_split(split_id):
        if pretrained is None:
            return None
        if isinstance(pretrained, dict):
            if "models_by_split" in pretrained and isinstance(pretrained["models_by_split"], dict):
                return pretrained["models_by_split"].get(split_id)
            return pretrained.get(split_id)
        return None

    def models_from_pretrained_bundle(bundle: dict):
        return {
            "point": bundle.get("point"),
            "q05": bundle.get("q05"),
            "q95": bundle.get("q95"),
            "params": bundle.get("params", getattr(bundle.get("point"), "get_params", lambda: {})()),
            "best_iterations": bundle.get("best_iterations", {
                "point": getattr(bundle.get("point", None), "best_iteration_", None),
                "q05": getattr(bundle.get("q05", None), "best_iteration_", None) if bundle.get("q05") is not None else None,
                "q95": getattr(bundle.get("q95", None), "best_iteration_", None) if bundle.get("q95") is not None else None,
            }),
            "val_rmse": bundle.get("val_rmse", np.nan),
            "features_used": bundle.get("features_used", None),
        }

    print('0000')

    # ----------------------------
    # Train per split: PCA, clustering, pooled LightGBM models
    # ----------------------------
    split_ctx = {}
    models_by_split_bundle = {}

    for sid, cols in split_to_cols.items():
        Y_grp = Y_fit[cols]

        X_all = prep_X(Y_grp)[3]
        if not isinstance(X_all, pd.DataFrame):
            raise TypeError("prep_X(Y)[3] must return a pandas.DataFrame with index=series.")

        use_cluster = True
        kmeans_model = None
        cluster_categories = None

        if use_cluster:
            try:
                from sklearn.cluster import KMeans
                X_train = X_all.copy()

                n_ser = len(X_train.index)
                list_df_cluster_train = []

                if n_ser >= 3:
                    if n_ser < 30:
                        range_cluster = np.arange(2, n_ser - 1)
                    else:
                        range_cluster = np.arange(max(2, int(np.ceil(n_ser / 100))),
                                                  int(np.ceil(n_ser / 10)))

                    for k in range_cluster:
                        k = int(k)
                        if k < 2 or k >= n_ser:
                            continue
                        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
                        labels = km.fit_predict(X_train.values)
                        df_cluster_k = pd.DataFrame(index=X_train.index, data={"cluster": labels})
                        list_df_cluster_train.append(df_cluster_k)

                    if len(list_df_cluster_train) > 0:
                        df_cluster_train, k_best = select_best_k(X_train, list_df_cluster_train)
                        k_best = int(k_best)

                        kmeans_model = KMeans(n_clusters=k_best, random_state=42, n_init="auto")
                        kmeans_model.fit(X_train.values)
                        cluster_categories = list(range(k_best))

                        X_all = X_all.copy()
                        X_all["cluster"] = pd.Series(kmeans_model.labels_, index=X_all.index)
                    else:
                        use_cluster = False
                else:
                    use_cluster = False
            except Exception:
                use_cluster = False
                kmeans_model = None
                cluster_categories = None

        pretrained_split = resolve_pretrained_for_split(sid)
        if pretrained_split is not None and isinstance(pretrained_split, dict) and pretrained_split.get("point", None) is not None:
            models = models_from_pretrained_bundle(pretrained_split)
        else:
            # Build pooled design matrix across series (keep time index; no reset_index)
            X_full_list = []
            y_full_arrs = []

            for ts in Y_grp.columns:
                y_fit_ts = Y_grp[ts].dropna()
                if y_fit_ts.empty:
                    continue

                if ts in X_all.index:
                    xrow_fit = X_all.loc[ts]
                else:
                    xrow_fit = pd.Series(dtype=float)

                X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)
                if len(X_hist_fit) < 5:
                    continue

                X_full_list.append(X_hist_fit)
                y_full_arrs.append(y_hist_fit.to_numpy(dtype=float, copy=False))

            if len(X_full_list) > 0:
                X_full = pd.concat(X_full_list, axis=0)
                y_full = pd.Series(np.concatenate(y_full_arrs, axis=0), index=X_full.index, dtype=float)

                if len(X_full) >= 5:
                    models = fit_models(
                        X_full, y_full,
                        use_cluster=use_cluster,
                        cluster_categories=cluster_categories,
                        n_iter=hpo_n_iter,
                        seed=hpo_seed,
                        n_windows=hpo_n_windows,
                        val_frac=hpo_val_frac,
                        min_train_frac=hpo_min_train_frac,
                    )
                    if models is not None:
                        models["features_used"] = list(X_full.columns)
                else:
                    models = None
            else:
                models = None

        split_ctx[sid] = dict(
            Y_cols=cols,
            X_all=X_all,
            use_cluster=use_cluster,
            cluster_categories=cluster_categories,
            models=models,
        )

        if models is not None and models.get("point", None) is not None:
            models_by_split_bundle[sid] = {
                "point": models.get("point"),
                "q05": models.get("q05"),
                "q95": models.get("q95"),
                "params": models.get("params"),
                "best_iterations": models.get("best_iterations"),
                "val_rmse": models.get("val_rmse"),
                "features_used": models.get("features_used"),
            }

    print('3333')

    # If there are unsplit columns and split tags exist, train a fallback model on unsplit columns only
    # This keeps behavior safe without mixing split-tagged and unsplit-tagged groups unexpectedly
    if len(unsplit_cols) > 0 and None not in split_to_cols:
        Y_unsplit = Y_fit[unsplit_cols]
        X_all_u = prep_X(Y_unsplit)[3]
        if not isinstance(X_all_u, pd.DataFrame):
            raise TypeError("prep_X(Y)[3] must return a pandas.DataFrame with index=series.")

        use_cluster_u = True
        kmeans_model_u = None
        cluster_categories_u = None

        if use_cluster_u:
            try:
                from sklearn.cluster import KMeans
                X_train = X_all_u.copy()

                n_ser = len(X_train.index)
                list_df_cluster_train = []

                if n_ser >= 3:
                    if n_ser < 30:
                        range_cluster = np.arange(2, n_ser - 1)
                    else:
                        range_cluster = np.arange(max(2, int(np.ceil(n_ser / 100))),
                                                  int(np.ceil(n_ser / 10)))

                    for k in range_cluster:
                        k = int(k)
                        if k < 2 or k >= n_ser:
                            continue
                        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
                        labels = km.fit_predict(X_train.values)
                        df_cluster_k = pd.DataFrame(index=X_train.index, data={"cluster": labels})
                        list_df_cluster_train.append(df_cluster_k)

                    if len(list_df_cluster_train) > 0:
                        df_cluster_train, k_best = select_best_k(X_train, list_df_cluster_train)
                        k_best = int(k_best)

                        kmeans_model_u = KMeans(n_clusters=k_best, random_state=42, n_init="auto")
                        kmeans_model_u.fit(X_train.values)
                        cluster_categories_u = list(range(k_best))

                        X_all_u = X_all_u.copy()
                        X_all_u["cluster"] = pd.Series(kmeans_model_u.labels_, index=X_all_u.index)
                    else:
                        use_cluster_u = False
                else:
                    use_cluster_u = False
            except Exception:
                use_cluster_u = False
                kmeans_model_u = None
                cluster_categories_u = None

        # Pooled design for unsplit columns (keep time index)
        X_full_list, y_full_arrs = [], []
        for ts in Y_unsplit.columns:
            y_fit_ts = Y_unsplit[ts].dropna()
            if y_fit_ts.empty:
                continue

            if ts in X_all_u.index:
                xrow_fit = X_all_u.loc[ts]
            else:
                xrow_fit = pd.Series(dtype=float)

            X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)
            if len(X_hist_fit) < 5:
                continue

            X_full_list.append(X_hist_fit)
            y_full_arrs.append(y_hist_fit.to_numpy(dtype=float, copy=False))

        models_u = None
        if len(X_full_list) > 0:
            X_full = pd.concat(X_full_list, axis=0)
            y_full = pd.Series(np.concatenate(y_full_arrs, axis=0), index=X_full.index, dtype=float)

            if len(X_full) >= 5:
                models_u = fit_models(
                    X_full, y_full,
                    use_cluster=use_cluster_u,
                    cluster_categories=cluster_categories_u,
                    n_iter=hpo_n_iter,
                    seed=hpo_seed,
                    n_windows=hpo_n_windows,
                    val_frac=hpo_val_frac,
                    min_train_frac=hpo_min_train_frac,
                )
                if models_u is not None:
                    models_u["features_used"] = list(X_full.columns)

        split_ctx["global"] = dict(
            Y_cols=unsplit_cols,
            X_all=X_all_u,
            use_cluster=use_cluster_u,
            cluster_categories=cluster_categories_u,
            models=models_u,
        )

        if models_u is not None and models_u.get("point", None) is not None:
            models_by_split_bundle["global"] = {
                "point": models_u.get("point"),
                "q05": models_u.get("q05"),
                "q95": models_u.get("q95"),
                "params": models_u.get("params"),
                "best_iterations": models_u.get("best_iterations"),
                "val_rmse": models_u.get("val_rmse"),
                "features_used": models_u.get("features_used"),
            }

    print('5555')

    # ----------------------------
    # Forecast loop (same output format as before)
    # ----------------------------
    results = {}
    n_series = len(Y_to_pred.columns)

    log_enabled = False
    start_time = _time.time()
    log_interval = max(1, min(n_series // 10, 10))

    for i, ts in enumerate(Y_to_pred.columns):
        y = Y_to_pred[ts].dropna()

        if log_enabled and ((i + 1) % log_interval == 0 or (i + 1) == n_series):
            _log_fc_progress(i + 1, n_series, "LightGBM", start_time)

        if y.empty:
            results[ts] = {
                "model_key": f"LightGBM|{str(steps)}|{ts}",
                "forecast": pd.DataFrame(columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper']),
                "model": None
            }
            continue

        sid = _extract_split_id(ts)
        if sid is None and (len(split_to_cols) > 0 and None not in split_to_cols):
            sid = "global"

        ctx = split_ctx.get(sid, None)
        if ctx is None:
            ctx = split_ctx.get(None, None)

        if ctx is None:
            fut_idx = infer_future_index(y.index, steps)
            empty = pd.DataFrame(index=y.index.append(fut_idx),
                                 columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
                                 dtype=object)
            empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
            empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
            results[ts] = {
                "model_key": f"LightGBM|{str(steps)}|{ts}",
                "forecast": empty,
                "model": None
            }
            continue

        X_all = ctx["X_all"]
        use_cluster = ctx["use_cluster"]
        cluster_categories = ctx["cluster_categories"]
        models = ctx["models"]

        if ts in X_all.index:
            xrow = X_all.loc[ts]
        else:
            xrow = pd.Series(dtype=float)

        X_hist, y_hist = build_design(y, xrow)

        if len(X_hist) < 5:
            fut_idx = infer_future_index(y.index, steps)
            empty = pd.DataFrame(index=y.index.append(fut_idx),
                                 columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
                                 dtype=object)
            empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
            empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
            results[ts] = {
                "model_key": f"LightGBM|{str(steps)}|{ts}",
                "forecast": empty,
                "model": None
            }
            continue

        # Prefer per-series pretrained if provided; otherwise use the split model
        pretrained_bundle = resolve_pretrained_for_series(ts)
        if pretrained_bundle is not None and isinstance(pretrained_bundle, dict) and pretrained_bundle.get("point", None) is not None:
            models_use = models_from_pretrained_bundle(pretrained_bundle)
        else:
            models_use = models

        if models_use is None or models_use.get("point", None) is None:
            fut_idx = infer_future_index(y.index, steps)
            empty = pd.DataFrame(index=y.index.append(fut_idx),
                                 columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
                                 dtype=object)
            empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
            empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
            results[ts] = {
                "model_key": f"LightGBM|{str(steps)}|{ts}",
                "forecast": empty,
                "model": None
            }
            continue

        X_hist2 = X_hist.copy()
        features_used = models_use.get("features_used")
        if features_used is not None:
            X_hist2 = X_hist2.reindex(columns=features_used, fill_value=0.0)

        _cast_cluster_category(X_hist2, use_cluster, cluster_categories)

        is_mean, is_lo, is_up = predict_insample(models_use, X_hist2, y.index, use_cluster, cluster_categories)
        fut_idx, fc_mean, fc_lo, fc_up = predict_recursive_future(models_use, y_hist, xrow, steps, seasonal, m, use_cluster, cluster_categories)
        df_fc = assemble_df(y.index, fut_idx, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up)

        model_bundle = {
            "point": models_use["point"],
            "q05": models_use.get("q05"),
            "q95": models_use.get("q95"),
            "params": models_use.get("params"),
            "best_iterations": models_use.get("best_iterations"),
            "val_rmse": models_use.get("val_rmse"),
            "features_used": models_use.get("features_used", list(X_hist2.columns)),
        }

        # Store all split models in a new sub-dict keyed by split id
        if len(models_by_split_bundle) > 0:
            model_bundle["models_by_split"] = models_by_split_bundle

        results[ts] = {
            "model_key": f"LightGBM|{str(steps)}|{ts}",
            "forecast": df_fc,
            "model": model_bundle
        }
    
    return results


# @register
# def LightGBM(Y: pd.DataFrame,
#              steps,
#              seasonal: bool = True,
#              m: int = 52,
#              pretrained=None,
#              *,
#              Y_train: pd.DataFrame = None,
#              **kwargs) -> dict:
#     try:
#         import lightgbm as lgb
#         from lightgbm import LGBMRegressor
#     except Exception as e:
#         raise ImportError("LightGBM is not installed. Please run `pip install lightgbm`.") from e

#     import time as _time
#     import warnings
#     import re
#     import numpy as np

#     warnings.filterwarnings('ignore', message='.*Only training set found, disabling early stopping.*', category=UserWarning)

#     # Also accept synonyms forwarded via kwargs
#     if pretrained is None:
#         try:
#             pretrained = kwargs.get("pretrained")
#         except Exception:
#             pass

#     from .helpers import prep_X

#     if isinstance(Y, pd.Series):
#         Y = Y.to_frame()

#     steps = int(steps)

#     # Ignore Y_train completely; always use Y for fitting and prediction
#     Y_to_pred = Y
#     Y_fit = Y_to_pred

#     # Split Y into sub-dataframes by substring "_split{n}" in column names
#     def _extract_split_id(name: str):
#         m_ = re.search(r"_split(\d+)", str(name))
#         return int(m_.group(1)) if m_ else None

#     split_to_cols: dict[int, list[str]] = {}
#     unsplit_cols: list[str] = []

#     for col in Y_fit.columns:
#         sid = _extract_split_id(col)
#         if sid is None:
#             unsplit_cols.append(col)
#         else:
#             split_to_cols.setdefault(sid, []).append(col)

#     # Fallback: if no split tags exist, treat the whole dataset as a single group
#     if len(split_to_cols) == 0:
#         split_to_cols = {None: list(Y_fit.columns)}
#         unsplit_cols = []

#     # ----------------------------
#     # Helpers
#     # ----------------------------
#     def infer_future_index(idx: pd.Index, steps: int) -> pd.Index:
#         if steps <= 0:
#             return idx[:0]
#         if isinstance(idx, pd.DatetimeIndex):
#             freq = pd.infer_freq(idx)
#             if freq is not None:
#                 start = idx[-1] + pd.tseries.frequencies.to_offset(freq)
#                 return pd.date_range(start=start, periods=steps, freq=freq)
#             if len(idx) >= 2:
#                 delta = idx[-1] - idx[-2]
#                 if not isinstance(delta, pd.Timedelta) or delta <= pd.Timedelta(0):
#                     delta = pd.Timedelta(days=1)
#                 return pd.date_range(start=idx[-1] + delta, periods=steps, freq=delta)
#             return pd.date_range(start=idx[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
#         if np.issubdtype(np.array(idx[-1]).dtype, np.number):
#             start = int(idx[-1]) + 1
#             return pd.Index(range(start, start + steps))
#         return pd.RangeIndex(start=0, stop=steps, step=1)

#     def build_design(y: pd.Series, xrow: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
#         df = pd.DataFrame(index=y.index)

#         base_lags = [1, 2, 3, 7, 14, 28]
#         if seasonal and m is not None and m > 1:
#             base_lags += [m]
#             if 2 * m < len(y):
#                 base_lags += [2 * m]
#         lags = sorted({lag for lag in base_lags if lag < len(y)})
#         for lag in lags:
#             df[f"lag{lag}"] = y.shift(lag)

#         roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y)]
#         s = y.shift(1)
#         for w in roll_windows:
#             df[f"roll_mean_{w}"] = s.rolling(w).mean()
#             df[f"roll_std_{w}"] = s.rolling(w).std()

#         if isinstance(y.index, pd.DatetimeIndex):
#             di = y.index
#             df["dow"] = di.weekday
#             df["month"] = di.month
#             df["dow_sin"] = np.sin(2 * np.pi * (df["dow"] / 7))
#             df["dow_cos"] = np.cos(2 * np.pi * (df["dow"] / 7))
#             df["month_sin"] = np.sin(2 * np.pi * (df["month"] / 12))
#             df["month_cos"] = np.cos(2 * np.pi * (df["month"] / 12))

#         # Static features (PCA + optional cluster)
#         if isinstance(xrow, pd.Series):
#             for c, v in xrow.items():
#                 df[f"xf_{c}"] = v

#         df = df.dropna()
#         y_aligned = y.reindex(df.index)
#         return df, y_aligned

#     def random_params(rng: np.random.Generator):
#         return dict(
#             num_leaves=int(rng.choice([31, 63, 127])),
#             min_data_in_leaf=int(rng.choice([20, 50, 100, 200])),
#             feature_fraction=float(rng.choice([0.6, 0.8, 1.0])),
#             bagging_fraction=float(rng.choice([0.6, 0.8, 1.0])),
#             bagging_freq=int(rng.choice([0, 1])),
#             lambda_l1=float(rng.choice([0.0, 1e-3, 1e-2, 1e-1])),
#             lambda_l2=float(rng.choice([0.0, 1e-3, 1e-2, 1e-1])),
#             learning_rate=float(rng.choice([0.05, 0.1])),
#         )

#     def _cast_cluster_category(df: pd.DataFrame, use_cluster: bool, cluster_categories):
#         # Ensure consistent categorical type for cluster feature if it exists
#         if use_cluster and "xf_cluster" in df.columns and cluster_categories is not None:
#             s = df["xf_cluster"]
#             try:
#                 s = s.astype("Int64")
#             except Exception:
#                 pass
#             df["xf_cluster"] = pd.Categorical(s, categories=cluster_categories)

#     def fit_models(X_tr, y_tr, X_va, y_va, use_cluster: bool, cluster_categories, n_iter=20, seed=42):
#         rng = np.random.default_rng(seed)
#         best = dict(score=np.inf, params=None, best_iteration=None, model=None)
#         use_train_as_valid = len(X_va) < 5

#         _cast_cluster_category(X_tr, use_cluster, cluster_categories)
#         _cast_cluster_category(X_va, use_cluster, cluster_categories)

#         cat_cols = []
#         if use_cluster and "xf_cluster" in X_tr.columns:
#             cat_cols = ["xf_cluster"]

#         for _ in range(n_iter):
#             params = random_params(rng)
#             base = dict(objective="regression", metric="rmse", verbose=-1, **params)
#             mdl = LGBMRegressor(**base, n_estimators=5000, random_state=seed)
#             eval_set = [(X_tr, y_tr)] if use_train_as_valid else [(X_va, y_va)]
#             mdl.fit(
#                 X_tr, y_tr,
#                 eval_set=eval_set,
#                 eval_metric="rmse",
#                 categorical_feature=cat_cols if len(cat_cols) else "auto",
#                 callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                            lgb.log_evaluation(period=0)]
#             )
#             score_key = "training" if use_train_as_valid else "valid_0"
#             score = mdl.best_score_[score_key]["rmse"]
#             if score < best["score"]:
#                 best = dict(score=score, params=params,
#                             best_iteration=mdl.best_iteration_, model=mdl)

#         q_models = {}
#         for q, key in [(0.05, "q05"), (0.95, "q95")]:
#             qm = LGBMRegressor(objective="quantile", alpha=q, metric="quantile",
#                                n_estimators=5000, random_state=seed, **best["params"])
#             eval_set = [(X_tr, y_tr)] if use_train_as_valid else [(X_va, y_va)]
#             qm.fit(
#                 X_tr, y_tr,
#                 eval_set=eval_set,
#                 categorical_feature=cat_cols if len(cat_cols) else "auto",
#                 callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                            lgb.log_evaluation(period=0)]
#             )
#             q_models[key] = dict(model=qm, best_iteration=qm.best_iteration_)

#         return dict(
#             point=best["model"],
#             q05=q_models["q05"]["model"],
#             q95=q_models["q95"]["model"],
#             params=best["params"],
#             best_iterations=dict(point=best["best_iteration"],
#                                  q05=q_models["q05"]["best_iteration"],
#                                  q95=q_models["q95"]["best_iteration"]),
#             val_rmse=float(best["score"]),
#         )

#     def predict_insample(models, X_hist: pd.DataFrame, y_index: pd.Index, use_cluster: bool, cluster_categories):
#         is_idx = X_hist.index
#         pred_mean = pd.Series(np.nan, index=y_index, dtype=float)
#         pred_lo   = pd.Series(np.nan, index=y_index, dtype=float)
#         pred_up   = pd.Series(np.nan, index=y_index, dtype=float)

#         _cast_cluster_category(X_hist, use_cluster, cluster_categories)

#         m_iter = models.get("best_iterations", {})
#         it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
#         it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
#         it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

#         pred_mean.loc[is_idx] = models["point"].predict(X_hist, num_iteration=it_point)
#         if "q05" in models and models["q05"] is not None:
#             pred_lo.loc[is_idx] = models["q05"].predict(X_hist, num_iteration=it_q05)
#         if "q95" in models and models["q95"] is not None:
#             pred_up.loc[is_idx] = models["q95"].predict(X_hist, num_iteration=it_q95)
#         return pred_mean, pred_lo, pred_up

#     def predict_recursive_future(models,
#                                 y_hist: pd.Series,
#                                 X_row: pd.Series,
#                                 steps: int,
#                                 seasonal: bool,
#                                 m: int,
#                                 use_cluster: bool,
#                                 cluster_categories):
#         fut_idx = infer_future_index(y_hist.index, steps)
#         y_ext = y_hist.copy()

#         m_iter = models.get("best_iterations", {})
#         it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
#         it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
#         it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

#         features_used = models.get("features_used")
#         if features_used is None and hasattr(models["point"], "feature_name_"):
#             features_used = list(models["point"].feature_name_)

#         mean_list, lo_list, up_list = [], [], []

#         for t in range(len(fut_idx)):
#             df_t = pd.DataFrame(index=[fut_idx[t]])

#             base_lags = [1, 2, 3, 7, 14, 28]
#             if seasonal and m is not None and m > 1:
#                 base_lags += [m]
#                 if 2 * m < len(y_ext):
#                     base_lags += [2 * m]
#             lags = sorted({lag for lag in base_lags if lag < len(y_ext)})
#             for lag in lags:
#                 df_t[f"lag{lag}"] = y_ext.iloc[-lag]

#             roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y_ext)]
#             for w in roll_windows:
#                 df_t[f"roll_mean_{w}"] = y_ext.iloc[-w:].mean()
#                 df_t[f"roll_std_{w}"] = y_ext.iloc[-w:].std()

#             if isinstance(y_ext.index, pd.DatetimeIndex):
#                 d = fut_idx[t]
#                 dow, month = d.weekday(), d.month
#                 df_t["dow"] = dow
#                 df_t["month"] = month
#                 df_t["dow_sin"] = np.sin(2 * np.pi * (dow / 7))
#                 df_t["dow_cos"] = np.cos(2 * np.pi * (dow / 7))
#                 df_t["month_sin"] = np.sin(2 * np.pi * (month / 12))
#                 df_t["month_cos"] = np.cos(2 * np.pi * (month / 12))

#             if isinstance(X_row, pd.Series):
#                 for c, v in X_row.items():
#                     df_t[f"xf_{c}"] = v

#             if features_used is not None:
#                 df_t = df_t.reindex(columns=features_used, fill_value=0.0)

#             _cast_cluster_category(df_t, use_cluster, cluster_categories)

#             if df_t.isna().all(axis=1).item():
#                 mean_list.append(np.nan)
#                 lo_list.append(np.nan)
#                 up_list.append(np.nan)
#                 continue

#             mean_hat = models["point"].predict(df_t, num_iteration=it_point)[0]
#             mean_list.append(mean_hat)

#             lo_hat = models["q05"].predict(df_t, num_iteration=it_q05)[0] if "q05" in models and models["q05"] is not None else np.nan
#             up_hat = models["q95"].predict(df_t, num_iteration=it_q95)[0] if "q95" in models and models["q95"] is not None else np.nan
#             lo_list.append(lo_hat)
#             up_list.append(up_hat)

#             y_ext = pd.concat([y_ext, pd.Series([mean_hat], index=[fut_idx[t]])])

#         return fut_idx, np.array(mean_list), np.array(lo_list), np.array(up_list)

#     def assemble_df(y_index, fut_index, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up):
#         full_index = y_index.append(fut_index)
#         df = pd.DataFrame(index=full_index,
#                           columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                           dtype=object)
#         df.loc[y_index, 'is'] = is_mean.reindex(y_index).astype(float).values
#         if isinstance(is_lo, pd.Series):
#             df.loc[y_index, 'is_lower'] = is_lo.reindex(y_index).astype(float).values
#         else:
#             df.loc[y_index, 'is_lower'] = np.nan
#         if isinstance(is_up, pd.Series):
#             df.loc[y_index, 'is_upper'] = is_up.reindex(y_index).astype(float).values
#         else:
#             df.loc[y_index, 'is_upper'] = np.nan
#         df.loc[y_index, ['mean', 'lower', 'upper']] = np.nan

#         to_scalar = lambda v: None if pd.isna(v) else float(v)
#         df.loc[fut_index, 'mean'] = list(map(to_scalar, fc_mean))
#         df.loc[fut_index, 'lower'] = list(map(to_scalar, fc_lo))
#         df.loc[fut_index, 'upper'] = list(map(to_scalar, fc_up))
#         df.loc[fut_index, ['is', 'is_lower', 'is_upper']] = None
#         return df

#     def resolve_pretrained_global():
#         if pretrained is None:
#             return None
#         if hasattr(pretrained, "predict"):
#             return {"point": pretrained}
#         if isinstance(pretrained, dict):
#             if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
#                 return pretrained
#             if "global" in pretrained and isinstance(pretrained["global"], dict):
#                 return pretrained["global"]
#             if "models_by_split" in pretrained and isinstance(pretrained["models_by_split"], dict):
#                 # Caller may have stored split models under a top-level bundle
#                 return None
#         return None

#     def resolve_pretrained_for_series(ts_name: str):
#         if pretrained is None:
#             return None
#         if hasattr(pretrained, "predict"):
#             return {"point": pretrained}
#         if isinstance(pretrained, dict):
#             if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
#                 return pretrained
#             if ts_name in pretrained:
#                 return pretrained[ts_name]
#         return None

#     def resolve_pretrained_for_split(split_id):
#         if pretrained is None:
#             return None
#         if isinstance(pretrained, dict):
#             if "models_by_split" in pretrained and isinstance(pretrained["models_by_split"], dict):
#                 return pretrained["models_by_split"].get(split_id)
#             return pretrained.get(split_id)
#         return None

#     def models_from_pretrained_bundle(bundle: dict):
#         return {
#             "point": bundle.get("point"),
#             "q05": bundle.get("q05"),
#             "q95": bundle.get("q95"),
#             "params": bundle.get("params", getattr(bundle.get("point"), "get_params", lambda: {})()),
#             "best_iterations": bundle.get("best_iterations", {
#                 "point": getattr(bundle.get("point", None), "best_iteration_", None),
#                 "q05": getattr(bundle.get("q05", None), "best_iteration_", None) if bundle.get("q05") is not None else None,
#                 "q95": getattr(bundle.get("q95", None), "best_iteration_", None) if bundle.get("q95") is not None else None,
#             }),
#             "val_rmse": bundle.get("val_rmse", np.nan),
#             "features_used": bundle.get("features_used", None),
#         }

#     # ----------------------------
#     # Train per split: PCA, clustering, pooled LightGBM models
#     # ----------------------------
#     split_ctx = {}
#     models_by_split_bundle = {}

#     for sid, cols in split_to_cols.items():
#         Y_grp = Y_fit[cols]

#         X_all = prep_X(Y_grp)[3]
#         if not isinstance(X_all, pd.DataFrame):
#             raise TypeError("prep_X(Y)[3] must return a pandas.DataFrame with index=series.")

#         use_cluster = True
#         kmeans_model = None
#         cluster_categories = None

#         if use_cluster:
#             try:
#                 from sklearn.cluster import KMeans
#                 X_train = X_all.copy()

#                 n_ser = len(X_train.index)
#                 list_df_cluster_train = []

#                 if n_ser >= 3:
#                     if n_ser < 30:
#                         range_cluster = np.arange(2, n_ser - 1)
#                     else:
#                         range_cluster = np.arange(max(2, int(np.ceil(n_ser / 100))),
#                                                   int(np.ceil(n_ser / 10)))

#                     for k in range_cluster:
#                         k = int(k)
#                         if k < 2 or k >= n_ser:
#                             continue
#                         km = KMeans(n_clusters=k, random_state=42, n_init="auto")
#                         labels = km.fit_predict(X_train.values)
#                         df_cluster_k = pd.DataFrame(index=X_train.index, data={"cluster": labels})
#                         list_df_cluster_train.append(df_cluster_k)

#                     if len(list_df_cluster_train) > 0:
#                         df_cluster_train, k_best = select_best_k(X_train, list_df_cluster_train)
#                         k_best = int(k_best)

#                         kmeans_model = KMeans(n_clusters=k_best, random_state=42, n_init="auto")
#                         kmeans_model.fit(X_train.values)
#                         cluster_categories = list(range(k_best))

#                         X_all = X_all.copy()
#                         X_all["cluster"] = pd.Series(kmeans_model.labels_, index=X_all.index)
#                     else:
#                         use_cluster = False
#                 else:
#                     use_cluster = False
#             except Exception:
#                 use_cluster = False
#                 kmeans_model = None
#                 cluster_categories = None

#         pretrained_split = resolve_pretrained_for_split(sid)
#         if pretrained_split is not None and isinstance(pretrained_split, dict) and pretrained_split.get("point", None) is not None:
#             models = models_from_pretrained_bundle(pretrained_split)
#         else:
#             X_tr_list, y_tr_list = [], []
#             X_va_list, y_va_list = [], []
#             val_frac = 0.2

#             for ts in Y_grp.columns:
#                 y_fit_ts = Y_grp[ts].dropna()
#                 if y_fit_ts.empty:
#                     continue

#                 if ts in X_all.index:
#                     xrow_fit = X_all.loc[ts]
#                 else:
#                     xrow_fit = pd.Series(dtype=float)

#                 X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)
#                 if len(X_hist_fit) < 5:
#                     continue

#                 n = len(X_hist_fit)
#                 v = max(1, int(np.floor(n * val_frac)))
#                 if n - v < 1:
#                     v = 1
#                 cut = n - v

#                 X_tr_list.append(X_hist_fit.iloc[:cut].reset_index(drop=True))
#                 y_tr_list.append(y_hist_fit.iloc[:cut].reset_index(drop=True))
#                 X_va_list.append(X_hist_fit.iloc[cut:].reset_index(drop=True))
#                 y_va_list.append(y_hist_fit.iloc[cut:].reset_index(drop=True))

#             if len(X_tr_list) > 0:
#                 X_tr = pd.concat(X_tr_list, axis=0, ignore_index=True)
#                 y_tr = pd.concat(y_tr_list, axis=0, ignore_index=True)
#                 X_va = pd.concat(X_va_list, axis=0, ignore_index=True) if len(X_va_list) else X_tr.iloc[:0].copy()
#                 y_va = pd.concat(y_va_list, axis=0, ignore_index=True) if len(y_va_list) else y_tr.iloc[:0].copy()

#                 if len(X_tr) >= 5:
#                     models = fit_models(X_tr, y_tr, X_va, y_va, use_cluster=use_cluster, cluster_categories=cluster_categories, n_iter=20, seed=42)
#                     models["features_used"] = list(X_tr.columns)
#                 else:
#                     models = None
#             else:
#                 models = None

#         split_ctx[sid] = dict(
#             Y_cols=cols,
#             X_all=X_all,
#             use_cluster=use_cluster,
#             cluster_categories=cluster_categories,
#             models=models,
#         )

#         if models is not None and models.get("point", None) is not None:
#             models_by_split_bundle[sid] = {
#                 "point": models.get("point"),
#                 "q05": models.get("q05"),
#                 "q95": models.get("q95"),
#                 "params": models.get("params"),
#                 "best_iterations": models.get("best_iterations"),
#                 "val_rmse": models.get("val_rmse"),
#                 "features_used": models.get("features_used"),
#             }

#     # If there are unsplit columns and split tags exist, train a fallback model on unsplit columns only
#     # This keeps behavior safe without mixing split-tagged and unsplit-tagged groups unexpectedly
#     if len(unsplit_cols) > 0 and None not in split_to_cols:
#         Y_unsplit = Y_fit[unsplit_cols]
#         X_all_u = prep_X(Y_unsplit)[3]
#         if not isinstance(X_all_u, pd.DataFrame):
#             raise TypeError("prep_X(Y)[3] must return a pandas.DataFrame with index=series.")

#         use_cluster_u = True
#         kmeans_model_u = None
#         cluster_categories_u = None

#         if use_cluster_u:
#             try:
#                 from sklearn.cluster import KMeans
#                 X_train = X_all_u.copy()

#                 n_ser = len(X_train.index)
#                 list_df_cluster_train = []

#                 if n_ser >= 3:
#                     if n_ser < 30:
#                         range_cluster = np.arange(2, n_ser - 1)
#                     else:
#                         range_cluster = np.arange(max(2, int(np.ceil(n_ser / 100))),
#                                                   int(np.ceil(n_ser / 10)))

#                     for k in range_cluster:
#                         k = int(k)
#                         if k < 2 or k >= n_ser:
#                             continue
#                         km = KMeans(n_clusters=k, random_state=42, n_init="auto")
#                         labels = km.fit_predict(X_train.values)
#                         df_cluster_k = pd.DataFrame(index=X_train.index, data={"cluster": labels})
#                         list_df_cluster_train.append(df_cluster_k)

#                     if len(list_df_cluster_train) > 0:
#                         df_cluster_train, k_best = select_best_k(X_train, list_df_cluster_train)
#                         k_best = int(k_best)

#                         kmeans_model_u = KMeans(n_clusters=k_best, random_state=42, n_init="auto")
#                         kmeans_model_u.fit(X_train.values)
#                         cluster_categories_u = list(range(k_best))

#                         X_all_u = X_all_u.copy()
#                         X_all_u["cluster"] = pd.Series(kmeans_model_u.labels_, index=X_all_u.index)
#                     else:
#                         use_cluster_u = False
#                 else:
#                     use_cluster_u = False
#             except Exception:
#                 use_cluster_u = False
#                 kmeans_model_u = None
#                 cluster_categories_u = None

#         X_tr_list, y_tr_list = [], []
#         X_va_list, y_va_list = [], []
#         val_frac = 0.2

#         for ts in Y_unsplit.columns:
#             y_fit_ts = Y_unsplit[ts].dropna()
#             if y_fit_ts.empty:
#                 continue

#             if ts in X_all_u.index:
#                 xrow_fit = X_all_u.loc[ts]
#             else:
#                 xrow_fit = pd.Series(dtype=float)

#             X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)
#             if len(X_hist_fit) < 5:
#                 continue

#             n = len(X_hist_fit)
#             v = max(1, int(np.floor(n * val_frac)))
#             if n - v < 1:
#                 v = 1
#             cut = n - v

#             X_tr_list.append(X_hist_fit.iloc[:cut].reset_index(drop=True))
#             y_tr_list.append(y_hist_fit.iloc[:cut].reset_index(drop=True))
#             X_va_list.append(X_hist_fit.iloc[cut:].reset_index(drop=True))
#             y_va_list.append(y_hist_fit.iloc[cut:].reset_index(drop=True))

#         models_u = None
#         if len(X_tr_list) > 0:
#             X_tr = pd.concat(X_tr_list, axis=0, ignore_index=True)
#             y_tr = pd.concat(y_tr_list, axis=0, ignore_index=True)
#             X_va = pd.concat(X_va_list, axis=0, ignore_index=True) if len(X_va_list) else X_tr.iloc[:0].copy()
#             y_va = pd.concat(y_va_list, axis=0, ignore_index=True) if len(y_va_list) else y_tr.iloc[:0].copy()

#             if len(X_tr) >= 5:
#                 models_u = fit_models(X_tr, y_tr, X_va, y_va, use_cluster=use_cluster_u, cluster_categories=cluster_categories_u, n_iter=20, seed=42)
#                 models_u["features_used"] = list(X_tr.columns)

#         split_ctx["global"] = dict(
#             Y_cols=unsplit_cols,
#             X_all=X_all_u,
#             use_cluster=use_cluster_u,
#             cluster_categories=cluster_categories_u,
#             models=models_u,
#         )

#         if models_u is not None and models_u.get("point", None) is not None:
#             models_by_split_bundle["global"] = {
#                 "point": models_u.get("point"),
#                 "q05": models_u.get("q05"),
#                 "q95": models_u.get("q95"),
#                 "params": models_u.get("params"),
#                 "best_iterations": models_u.get("best_iterations"),
#                 "val_rmse": models_u.get("val_rmse"),
#                 "features_used": models_u.get("features_used"),
#             }

#     # ----------------------------
#     # Forecast loop (same output format as before)
#     # ----------------------------
#     results = {}
#     n_series = len(Y_to_pred.columns)

#     log_enabled = False
#     start_time = _time.time()
#     log_interval = max(1, min(n_series // 10, 10))

#     for i, ts in enumerate(Y_to_pred.columns):
#         y = Y_to_pred[ts].dropna()

#         if log_enabled and ((i + 1) % log_interval == 0 or (i + 1) == n_series):
#             _log_fc_progress(i + 1, n_series, "LightGBM", start_time)

#         if y.empty:
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": pd.DataFrame(columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper']),
#                 "model": None
#             }
#             continue

#         sid = _extract_split_id(ts)
#         if sid is None and (len(split_to_cols) > 0 and None not in split_to_cols):
#             sid = "global"

#         ctx = split_ctx.get(sid, None)
#         if ctx is None:
#             ctx = split_ctx.get(None, None)

#         if ctx is None:
#             fut_idx = infer_future_index(y.index, steps)
#             empty = pd.DataFrame(index=y.index.append(fut_idx),
#                                  columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                                  dtype=object)
#             empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
#             empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": empty,
#                 "model": None
#             }
#             continue

#         X_all = ctx["X_all"]
#         use_cluster = ctx["use_cluster"]
#         cluster_categories = ctx["cluster_categories"]
#         models = ctx["models"]

#         if ts in X_all.index:
#             xrow = X_all.loc[ts]
#         else:
#             xrow = pd.Series(dtype=float)

#         X_hist, y_hist = build_design(y, xrow)

#         if len(X_hist) < 5:
#             fut_idx = infer_future_index(y.index, steps)
#             empty = pd.DataFrame(index=y.index.append(fut_idx),
#                                  columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                                  dtype=object)
#             empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
#             empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": empty,
#                 "model": None
#             }
#             continue

#         # Prefer per-series pretrained if provided; otherwise use the split model
#         pretrained_bundle = resolve_pretrained_for_series(ts)
#         if pretrained_bundle is not None and isinstance(pretrained_bundle, dict) and pretrained_bundle.get("point", None) is not None:
#             models_use = models_from_pretrained_bundle(pretrained_bundle)
#         else:
#             models_use = models

#         if models_use is None or models_use.get("point", None) is None:
#             fut_idx = infer_future_index(y.index, steps)
#             empty = pd.DataFrame(index=y.index.append(fut_idx),
#                                  columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                                  dtype=object)
#             empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
#             empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": empty,
#                 "model": None
#             }
#             continue

#         X_hist2 = X_hist.copy()
#         features_used = models_use.get("features_used")
#         if features_used is not None:
#             X_hist2 = X_hist2.reindex(columns=features_used, fill_value=0.0)

#         _cast_cluster_category(X_hist2, use_cluster, cluster_categories)

#         is_mean, is_lo, is_up = predict_insample(models_use, X_hist2, y.index, use_cluster, cluster_categories)
#         fut_idx, fc_mean, fc_lo, fc_up = predict_recursive_future(models_use, y_hist, xrow, steps, seasonal, m, use_cluster, cluster_categories)
#         df_fc = assemble_df(y.index, fut_idx, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up)

#         model_bundle = {
#             "point": models_use["point"],
#             "q05": models_use.get("q05"),
#             "q95": models_use.get("q95"),
#             "params": models_use.get("params"),
#             "best_iterations": models_use.get("best_iterations"),
#             "val_rmse": models_use.get("val_rmse"),
#             "features_used": models_use.get("features_used", list(X_hist2.columns)),
#         }

#         # Store all split models in a new sub-dict keyed by split id
#         if len(models_by_split_bundle) > 0:
#             model_bundle["models_by_split"] = models_by_split_bundle

#         results[ts] = {
#             "model_key": f"LightGBM|{str(steps)}|{ts}",
#             "forecast": df_fc,
#             "model": model_bundle
#         }

#     return results


# @register
# def LightGBM(Y: pd.DataFrame,
#              steps,
#              seasonal: bool = True,
#              m: int = 52,
#              pretrained=None,
#              *,
#              Y_train: pd.DataFrame = None,
#              **kwargs) -> dict:
#     try:
#         import lightgbm as lgb
#         from lightgbm import LGBMRegressor
#     except Exception as e:
#         raise ImportError("LightGBM is not installed. Please run `pip install lightgbm`.") from e

#     import time as _time
#     import warnings

#     warnings.filterwarnings('ignore', message='.*Only training set found, disabling early stopping.*', category=UserWarning)

#     # Also accept synonyms forwarded via kwargs
#     if pretrained is None:
#         try:
#             pretrained = kwargs.get("pretrained")
#         except Exception:
#             pass
#     if Y_train is None:
#         try:
#             Y_train = kwargs.get("Y_train")
#         except Exception:
#             pass

#     from .helpers import prep_X

#     if isinstance(Y, pd.Series):
#         Y = Y.to_frame()

#     steps = int(steps)

#     # Choose training target: prefer Y_train if provided, else use Y
#     Y_to_pred = Y
#     Y_fit = Y_train if Y_train is not None else Y_to_pred

#     X_all_fit = prep_X(Y_fit)[3]
#     if not isinstance(X_all_fit, pd.DataFrame):
#         raise TypeError("prep_X(Y)[3] must return a pandas.DataFrame with index=series.")

#     X_all_pred = X_all_fit
#     if Y_train is not None:
#         try:
#             X_all_pred = prep_X(Y_to_pred)[3]
#         except Exception:
#             X_all_pred = X_all_fit

#     # Align PCA columns train/pred (robustness)
#     try:
#         X_all_pred = X_all_pred.reindex(columns=X_all_fit.columns)
#     except Exception:
#         pass

#     use_cluster = Y_train is not None
#     kmeans_model = None
#     cluster_categories = None  # for consistent categorical dtype

#     if use_cluster:
#         try:
#             from sklearn.cluster import KMeans
#             X_train = X_all_fit.copy()

#             n_ser = len(X_train.index)
#             list_df_cluster_train = []

#             if n_ser >= 3:
#                 if n_ser < 30:
#                     range_cluster = np.arange(2, n_ser - 1)
#                 else:
#                     range_cluster = np.arange(max(2, int(np.ceil(n_ser / 100))),
#                                               int(np.ceil(n_ser / 10)))

#                 # build list of clusterings
#                 for k in range_cluster:
#                     k = int(k)
#                     if k < 2 or k >= n_ser:
#                         continue
#                     km = KMeans(n_clusters=k, random_state=42, n_init="auto")
#                     labels = km.fit_predict(X_train.values)
#                     df_cluster_k = pd.DataFrame(index=X_train.index, data={"cluster": labels})
#                     list_df_cluster_train.append(df_cluster_k)

#                 if len(list_df_cluster_train) > 0:
#                     # user-provided function
#                     df_cluster_train, k_best = select_best_k(X_train, list_df_cluster_train)
#                     k_best = int(k_best)

#                     kmeans_model = KMeans(n_clusters=k_best, random_state=42, n_init="auto")
#                     kmeans_model.fit(X_train.values)
#                     cluster_categories = list(range(k_best))

#                     # attach cluster to static matrices
#                     X_all_fit = X_all_fit.copy()
#                     X_all_fit["cluster"] = pd.Series(kmeans_model.labels_, index=X_all_fit.index)

#                     X_all_pred = X_all_pred.copy()
#                     # reindex pred to same PCA cols before predict
#                     Xp = X_all_pred.reindex(columns=X_train.columns)
#                     X_all_pred["cluster"] = pd.Series(kmeans_model.predict(Xp.values), index=X_all_pred.index)
#                 else:
#                     use_cluster = False
#             else:
#                 use_cluster = False

#         except Exception:
#             # If sklearn not available or anything goes wrong: disable clustering
#             use_cluster = False
#             kmeans_model = None
#             cluster_categories = None

#     def infer_future_index(idx: pd.Index, steps: int) -> pd.Index:
#         if steps <= 0:
#             return idx[:0]
#         if isinstance(idx, pd.DatetimeIndex):
#             freq = pd.infer_freq(idx)
#             if freq is not None:
#                 start = idx[-1] + pd.tseries.frequencies.to_offset(freq)
#                 return pd.date_range(start=start, periods=steps, freq=freq)
#             if len(idx) >= 2:
#                 delta = idx[-1] - idx[-2]
#                 if not isinstance(delta, pd.Timedelta) or delta <= pd.Timedelta(0):
#                     delta = pd.Timedelta(days=1)
#                 return pd.date_range(start=idx[-1] + delta, periods=steps, freq=delta)
#             return pd.date_range(start=idx[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
#         if np.issubdtype(np.array(idx[-1]).dtype, np.number):
#             start = int(idx[-1]) + 1
#             return pd.Index(range(start, start + steps))
#         return pd.RangeIndex(start=0, stop=steps, step=1)

#     def build_design(y: pd.Series, xrow: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
#         df = pd.DataFrame(index=y.index)

#         base_lags = [1, 2, 3, 7, 14, 28]
#         if seasonal and m is not None and m > 1:
#             base_lags += [m]
#             if 2 * m < len(y):
#                 base_lags += [2 * m]
#         lags = sorted({lag for lag in base_lags if lag < len(y)})
#         for lag in lags:
#             df[f"lag{lag}"] = y.shift(lag)

#         roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y)]
#         s = y.shift(1)
#         for w in roll_windows:
#             df[f"roll_mean_{w}"] = s.rolling(w).mean()
#             df[f"roll_std_{w}"] = s.rolling(w).std()

#         if isinstance(y.index, pd.DatetimeIndex):
#             di = y.index
#             df["dow"] = di.weekday
#             df["month"] = di.month
#             df["dow_sin"] = np.sin(2 * np.pi * (df["dow"] / 7))
#             df["dow_cos"] = np.cos(2 * np.pi * (df["dow"] / 7))
#             df["month_sin"] = np.sin(2 * np.pi * (df["month"] / 12))
#             df["month_cos"] = np.cos(2 * np.pi * (df["month"] / 12))

#         # static features (PCA + optional cluster)
#         if isinstance(xrow, pd.Series):
#             for c, v in xrow.items():
#                 df[f"xf_{c}"] = v

#         df = df.dropna()
#         y_aligned = y.reindex(df.index)
#         return df, y_aligned

#     def _cast_cluster_category(df: pd.DataFrame):
#         # ensure consistent categorical type for cluster feature if it exists
#         if use_cluster and "xf_cluster" in df.columns and cluster_categories is not None:
#             # robust cast (in case it's float from reindex fill)
#             s = df["xf_cluster"]
#             try:
#                 s = s.astype("Int64")
#             except Exception:
#                 pass
#             df["xf_cluster"] = pd.Categorical(s, categories=cluster_categories)

#     def fit_models(X_tr, y_tr, X_va, y_va, n_iter=20, seed=42):
#         try:
#             import optuna
#             from optuna.samplers import TPESampler
#         except Exception as e:
#             raise ImportError("Optuna is required for TPE. Please run `pip install optuna`.") from e

#         optuna.logging.set_verbosity(optuna.logging.WARNING)

#         use_train_as_valid = len(X_va) < 5

#         _cast_cluster_category(X_tr)
#         _cast_cluster_category(X_va)

#         cat_cols = []
#         if use_cluster and "xf_cluster" in X_tr.columns:
#             cat_cols = ["xf_cluster"]

#         n_trials_point = int(kwargs.get("tpe_trials_point", 80))
#         n_trials_interval = int(kwargs.get("tpe_trials_interval", 60))
#         tpe_startup_trials = int(kwargs.get("tpe_startup_trials", 25))
#         tpe_ei_candidates = int(kwargs.get("tpe_ei_candidates", 64))

#         def _clamp_num_leaves(params: dict) -> dict:
#             md = int(params.get("max_depth", -1))
#             if md > 0:
#                 max_leaves = 2 ** md
#                 params["num_leaves"] = int(min(int(params["num_leaves"]), int(max_leaves)))
#             return params

#         def suggest_params(trial: "optuna.trial.Trial") -> dict:
#             params = {
#                 "learning_rate": float(trial.suggest_float("learning_rate", 0.01, 0.2, log=True)),
#                 "num_leaves": int(trial.suggest_int("num_leaves", 16, 256, log=True)),
#                 "max_depth": int(trial.suggest_categorical("max_depth", [-1, 3, 4, 5, 6, 7, 8, 10, 12])),
#                 "min_data_in_leaf": int(trial.suggest_int("min_data_in_leaf", 50, 400, log=True)),
#                 "feature_fraction": float(trial.suggest_float("feature_fraction", 0.6, 1.0)),
#                 "bagging_fraction": float(trial.suggest_float("bagging_fraction", 0.6, 1.0)),
#                 "bagging_freq": int(trial.suggest_int("bagging_freq", 0, 10)),
#                 "lambda_l1": float(trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True)),
#                 "lambda_l2": float(trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True)),
#             }
#             return _clamp_num_leaves(params)

#         def _rmse(y_true, y_pred) -> float:
#             y_true = np.asarray(y_true, dtype=float)
#             y_pred = np.asarray(y_pred, dtype=float)
#             e = y_true - y_pred
#             return float(np.sqrt(np.mean(e * e)))

#         def _pinball(y_true, y_pred, q: float) -> float:
#             y_true = np.asarray(y_true, dtype=float)
#             y_pred = np.asarray(y_pred, dtype=float)
#             u = y_true - y_pred
#             return float(np.mean(np.maximum(q * u, (q - 1.0) * u)))

#         def objective_point(trial: "optuna.trial.Trial") -> float:
#             params = suggest_params(trial)
#             base = dict(objective="regression", metric="l1", verbose=-1, **params)
#             mdl = LGBMRegressor(**base, n_estimators=5000, random_state=seed)

#             X_eval, y_eval = (X_tr, y_tr) if use_train_as_valid else (X_va, y_va)

#             _cast_cluster_category(X_tr)
#             _cast_cluster_category(X_eval)

#             mdl.fit(
#                 X_tr, y_tr,
#                 eval_set=[(X_eval, y_eval)],
#                 eval_metric="l1",
#                 categorical_feature=cat_cols if len(cat_cols) else "auto",
#                 callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                         lgb.log_evaluation(period=0)]
#             )

#             it = getattr(mdl, "best_iteration_", None)
#             yhat = mdl.predict(X_eval, num_iteration=it)
#             return _rmse(y_eval, yhat)

#         def objective_interval(trial: "optuna.trial.Trial") -> float:
#             params = suggest_params(trial)

#             X_eval, y_eval = (X_tr, y_tr) if use_train_as_valid else (X_va, y_va)

#             _cast_cluster_category(X_tr)
#             _cast_cluster_category(X_eval)

#             q05 = LGBMRegressor(
#                 objective="quantile",
#                 alpha=0.05,
#                 metric="quantile",
#                 verbose=-1,
#                 n_estimators=5000,
#                 random_state=seed,
#                 **params
#             )
#             q95 = LGBMRegressor(
#                 objective="quantile",
#                 alpha=0.95,
#                 metric="quantile",
#                 verbose=-1,
#                 n_estimators=5000,
#                 random_state=seed,
#                 **params
#             )

#             q05.fit(
#                 X_tr, y_tr,
#                 eval_set=[(X_eval, y_eval)],
#                 categorical_feature=cat_cols if len(cat_cols) else "auto",
#                 callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                         lgb.log_evaluation(period=0)]
#             )
#             q95.fit(
#                 X_tr, y_tr,
#                 eval_set=[(X_eval, y_eval)],
#                 categorical_feature=cat_cols if len(cat_cols) else "auto",
#                 callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                         lgb.log_evaluation(period=0)]
#             )

#             it05 = getattr(q05, "best_iteration_", None)
#             it95 = getattr(q95, "best_iteration_", None)

#             lo = q05.predict(X_eval, num_iteration=it05)
#             up = q95.predict(X_eval, num_iteration=it95)

#             pb = 0.5 * (_pinball(y_eval, lo, 0.05) + _pinball(y_eval, up, 0.95))
#             crossing = float(np.mean(np.maximum(0.0, lo - up)))
#             return pb + 1.0 * crossing

#         sampler_point = TPESampler(
#             seed=seed,
#             n_startup_trials=tpe_startup_trials,
#             multivariate=True,
#             group=True,
#             n_ei_candidates=tpe_ei_candidates,
#         )
#         sampler_interval = TPESampler(
#             seed=seed + 1,
#             n_startup_trials=tpe_startup_trials,
#             multivariate=True,
#             group=True,
#             n_ei_candidates=tpe_ei_candidates,
#         )

#         study_point = optuna.create_study(direction="minimize", sampler=sampler_point)
#         study_point.optimize(objective_point, n_trials=n_trials_point, gc_after_trial=True)

#         study_interval = optuna.create_study(direction="minimize", sampler=sampler_interval)
#         study_interval.optimize(objective_interval, n_trials=n_trials_interval, gc_after_trial=True)

#         best_point_params = _clamp_num_leaves(dict(study_point.best_params))
#         best_interval_params = _clamp_num_leaves(dict(study_interval.best_params))

#         base_point = dict(objective="regression", metric="rmse", verbose=-1, **best_point_params)
#         mdl_point = LGBMRegressor(**base_point, n_estimators=5000, random_state=seed)

#         X_eval, y_eval = (X_tr, y_tr) if use_train_as_valid else (X_va, y_va)
#         _cast_cluster_category(X_tr)
#         _cast_cluster_category(X_eval)

#         mdl_point.fit(
#             X_tr, y_tr,
#             eval_set=[(X_eval, y_eval)],
#             eval_metric="rmse",
#             categorical_feature=cat_cols if len(cat_cols) else "auto",
#             callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                     lgb.log_evaluation(period=0)]
#         )
#         it_point = getattr(mdl_point, "best_iteration_", None)

#         q05 = LGBMRegressor(
#             objective="quantile",
#             alpha=0.05,
#             metric="quantile",
#             verbose=-1,
#             n_estimators=5000,
#             random_state=seed,
#             **best_interval_params
#         )
#         q95 = LGBMRegressor(
#             objective="quantile",
#             alpha=0.95,
#             metric="quantile",
#             verbose=-1,
#             n_estimators=5000,
#             random_state=seed,
#             **best_interval_params
#         )

#         q05.fit(
#             X_tr, y_tr,
#             eval_set=[(X_eval, y_eval)],
#             categorical_feature=cat_cols if len(cat_cols) else "auto",
#             callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                     lgb.log_evaluation(period=0)]
#         )
#         q95.fit(
#             X_tr, y_tr,
#             eval_set=[(X_eval, y_eval)],
#             categorical_feature=cat_cols if len(cat_cols) else "auto",
#             callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                     lgb.log_evaluation(period=0)]
#         )
#         it_q05 = getattr(q05, "best_iteration_", None)
#         it_q95 = getattr(q95, "best_iteration_", None)

#         yhat_eval = mdl_point.predict(X_eval, num_iteration=it_point)
#         val_rmse = _rmse(y_eval, yhat_eval)

#         return dict(
#             point=mdl_point,
#             q05=q05,
#             q95=q95,
#             params=best_point_params,
#             params_interval=best_interval_params,
#             best_iterations=dict(point=it_point, q05=it_q05, q95=it_q95),
#             val_rmse=float(val_rmse),
#         )



#     def predict_insample(models, X_hist: pd.DataFrame, y_index: pd.Index):
#         is_idx = X_hist.index
#         pred_mean = pd.Series(np.nan, index=y_index, dtype=float)
#         pred_lo   = pd.Series(np.nan, index=y_index, dtype=float)
#         pred_up   = pd.Series(np.nan, index=y_index, dtype=float)

#         _cast_cluster_category(X_hist)

#         m_iter = models.get("best_iterations", {})
#         it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
#         it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
#         it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

#         pred_mean.loc[is_idx] = models["point"].predict(X_hist, num_iteration=it_point)
#         if "q05" in models and models["q05"] is not None:
#             pred_lo.loc[is_idx] = models["q05"].predict(X_hist, num_iteration=it_q05)
#         if "q95" in models and models["q95"] is not None:
#             pred_up.loc[is_idx] = models["q95"].predict(X_hist, num_iteration=it_q95)
#         return pred_mean, pred_lo, pred_up

#     def predict_recursive_future(models,
#                                 y_hist: pd.Series,
#                                 X_row: pd.Series,
#                                 steps: int,
#                                 seasonal: bool,
#                                 m: int):
#         fut_idx = infer_future_index(y_hist.index, steps)
#         y_ext = y_hist.copy()

#         m_iter = models.get("best_iterations", {})
#         it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
#         it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
#         it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

#         features_used = models.get("features_used")
#         if features_used is None and hasattr(models["point"], "feature_name_"):
#             features_used = list(models["point"].feature_name_)

#         mean_list, lo_list, up_list = [], [], []

#         for t in range(len(fut_idx)):
#             df_t = pd.DataFrame(index=[fut_idx[t]])

#             base_lags = [1, 2, 3, 7, 14, 28]
#             if seasonal and m is not None and m > 1:
#                 base_lags += [m]
#                 if 2 * m < len(y_ext):
#                     base_lags += [2 * m]
#             lags = sorted({lag for lag in base_lags if lag < len(y_ext)})
#             for lag in lags:
#                 df_t[f"lag{lag}"] = y_ext.iloc[-lag]

#             roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y_ext)]
#             for w in roll_windows:
#                 df_t[f"roll_mean_{w}"] = y_ext.iloc[-w:].mean()
#                 df_t[f"roll_std_{w}"] = y_ext.iloc[-w:].std()

#             if isinstance(y_ext.index, pd.DatetimeIndex):
#                 d = fut_idx[t]
#                 dow, month = d.weekday(), d.month
#                 df_t["dow"] = dow
#                 df_t["month"] = month
#                 df_t["dow_sin"] = np.sin(2 * np.pi * (dow / 7))
#                 df_t["dow_cos"] = np.cos(2 * np.pi * (dow / 7))
#                 df_t["month_sin"] = np.sin(2 * np.pi * (month / 12))
#                 df_t["month_cos"] = np.cos(2 * np.pi * (month / 12))

#             if isinstance(X_row, pd.Series):
#                 for c, v in X_row.items():
#                     df_t[f"xf_{c}"] = v

#             if features_used is not None:
#                 # keep old behavior for missing numeric columns (lags/rollings)
#                 df_t = df_t.reindex(columns=features_used, fill_value=0.0)

#             _cast_cluster_category(df_t)

#             if df_t.isna().all(axis=1).item():
#                 mean_list.append(np.nan)
#                 lo_list.append(np.nan)
#                 up_list.append(np.nan)
#                 continue

#             mean_hat = models["point"].predict(df_t, num_iteration=it_point)[0]
#             mean_list.append(mean_hat)

#             lo_hat = models["q05"].predict(df_t, num_iteration=it_q05)[0] if "q05" in models and models["q05"] is not None else np.nan
#             up_hat = models["q95"].predict(df_t, num_iteration=it_q95)[0] if "q95" in models and models["q95"] is not None else np.nan
#             lo_list.append(lo_hat)
#             up_list.append(up_hat)

#             y_ext = pd.concat([y_ext, pd.Series([mean_hat], index=[fut_idx[t]])])

#         return fut_idx, np.array(mean_list), np.array(lo_list), np.array(up_list)

#     def assemble_df(y_index, fut_index, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up):
#         full_index = y_index.append(fut_index)
#         df = pd.DataFrame(index=full_index,
#                           columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                           dtype=object)
#         df.loc[y_index, 'is'] = is_mean.reindex(y_index).astype(float).values
#         if isinstance(is_lo, pd.Series):
#             df.loc[y_index, 'is_lower'] = is_lo.reindex(y_index).astype(float).values
#         else:
#             df.loc[y_index, 'is_lower'] = np.nan
#         if isinstance(is_up, pd.Series):
#             df.loc[y_index, 'is_upper'] = is_up.reindex(y_index).astype(float).values
#         else:
#             df.loc[y_index, 'is_upper'] = np.nan
#         df.loc[y_index, ['mean', 'lower', 'upper']] = np.nan

#         to_scalar = lambda v: None if pd.isna(v) else float(v)
#         df.loc[fut_index, 'mean'] = list(map(to_scalar, fc_mean))
#         df.loc[fut_index, 'lower'] = list(map(to_scalar, fc_lo))
#         df.loc[fut_index, 'upper'] = list(map(to_scalar, fc_up))
#         df.loc[fut_index, ['is', 'is_lower', 'is_upper']] = None
#         return df

#     def resolve_pretrained_global():
#         if pretrained is None:
#             return None
#         if hasattr(pretrained, "predict"):
#             return {"point": pretrained}
#         if isinstance(pretrained, dict):
#             if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
#                 return pretrained
#             if "global" in pretrained and isinstance(pretrained["global"], dict):
#                 return pretrained["global"]
#         return None

#     def resolve_pretrained_for_series(ts_name: str):
#         if pretrained is None:
#             return None
#         if hasattr(pretrained, "predict"):
#             return {"point": pretrained}
#         if isinstance(pretrained, dict):
#             if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
#                 return pretrained
#             if ts_name in pretrained:
#                 return pretrained[ts_name]
#         return None

#     def models_from_pretrained_bundle(bundle: dict):
#         return {
#             "point": bundle.get("point"),
#             "q05": bundle.get("q05"),
#             "q95": bundle.get("q95"),
#             "params": bundle.get("params", getattr(bundle.get("point"), "get_params", lambda: {})()),
#             "best_iterations": bundle.get("best_iterations", {
#                 "point": getattr(bundle.get("point", None), "best_iteration_", None),
#                 "q05": getattr(bundle.get("q05", None), "best_iteration_", None) if bundle.get("q05") is not None else None,
#                 "q95": getattr(bundle.get("q95", None), "best_iteration_", None) if bundle.get("q95") is not None else None,
#             }),
#             "val_rmse": bundle.get("val_rmse", np.nan),
#             "features_used": bundle.get("features_used", None),
#         }

#     models_global = None
#     pretrained_global = resolve_pretrained_global()

#     if pretrained_global is not None and pretrained_global.get("point", None) is not None:
#         models_global = models_from_pretrained_bundle(pretrained_global)
#     else:
#         X_tr_list, y_tr_list = [], []
#         X_va_list, y_va_list = [], []

#         val_frac = 0.2

#         for ts in Y_fit.columns:
#             y_fit_ts = Y_fit[ts].dropna()
#             if y_fit_ts.empty:
#                 continue

#             # static row for this series (PCA + maybe cluster)
#             if ts in X_all_fit.index:
#                 xrow_fit = X_all_fit.loc[ts]
#             else:
#                 xrow_fit = pd.Series(dtype=float)
#                 if use_cluster:
#                     xrow_fit = pd.Series({"cluster": 0})

#             X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)

#             if len(X_hist_fit) < 5:
#                 continue

#             # time-based split per series (best practice)
#             n = len(X_hist_fit)
#             v = max(1, int(np.floor(n * val_frac)))
#             if n - v < 1:
#                 v = 1
#             cut = n - v

#             X_tr_list.append(X_hist_fit.iloc[:cut].reset_index(drop=True))
#             y_tr_list.append(y_hist_fit.iloc[:cut].reset_index(drop=True))
#             X_va_list.append(X_hist_fit.iloc[cut:].reset_index(drop=True))
#             y_va_list.append(y_hist_fit.iloc[cut:].reset_index(drop=True))

#         if len(X_tr_list) > 0:
#             X_tr = pd.concat(X_tr_list, axis=0, ignore_index=True)
#             y_tr = pd.concat(y_tr_list, axis=0, ignore_index=True)
#             X_va = pd.concat(X_va_list, axis=0, ignore_index=True) if len(X_va_list) else X_tr.iloc[:0].copy()
#             y_va = pd.concat(y_va_list, axis=0, ignore_index=True) if len(y_va_list) else y_tr.iloc[:0].copy()

#             _cast_cluster_category(X_tr)
#             _cast_cluster_category(X_va)

#             if len(X_tr) >= 5:
#                 models_global = fit_models(X_tr, y_tr, X_va, y_va, n_iter=20, seed=42)
#                 models_global["features_used"] = list(X_tr.columns)
#             else:
#                 models_global = None

#     results = {}
#     n_series = len(Y_to_pred.columns)

#     log_enabled = False
#     start_time = _time.time()
#     log_interval = max(1, min(n_series // 10, 10))

#     for i, ts in enumerate(Y_to_pred.columns):
#         y = Y_to_pred[ts].dropna()

#         if log_enabled and ((i + 1) % log_interval == 0 or (i + 1) == n_series):
#             _log_fc_progress(i + 1, n_series, "LightGBM", start_time)

#         if y.empty:
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": pd.DataFrame(columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper']),
#                 "model": None
#             }
#             continue

#         # static row for prediction series (PCA + predicted cluster if available)
#         if ts in X_all_pred.index:
#             xrow = X_all_pred.loc[ts]
#         else:
#             xrow = pd.Series(dtype=float)
#             if use_cluster:
#                 xrow = pd.Series({"cluster": 0})

#         X_hist, y_hist = build_design(y, xrow)

#         if len(X_hist) < 5:
#             fut_idx = infer_future_index(y.index, steps)
#             empty = pd.DataFrame(index=y.index.append(fut_idx),
#                                  columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                                  dtype=object)
#             empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
#             empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": empty,
#                 "model": None
#             }
#             continue

#         # Prefer per-series pretrained if provided; otherwise use global model
#         pretrained_bundle = resolve_pretrained_for_series(ts)
#         if pretrained_bundle is not None and pretrained_bundle.get("point", None) is not None:
#             models = models_from_pretrained_bundle(pretrained_bundle)
#         else:
#             models = models_global

#         if models is None or models.get("point", None) is None:
#             fut_idx = infer_future_index(y.index, steps)
#             empty = pd.DataFrame(index=y.index.append(fut_idx),
#                                  columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                                  dtype=object)
#             empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
#             empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": empty,
#                 "model": None
#             }
#             continue

#         # Align features to what model was trained on
#         X_hist2 = X_hist.copy()
#         features_used = models.get("features_used")
#         if features_used is not None:
#             X_hist2 = X_hist2.reindex(columns=features_used, fill_value=0.0)

#         _cast_cluster_category(X_hist2)

#         is_mean, is_lo, is_up = predict_insample(models, X_hist2, y.index)
#         fut_idx, fc_mean, fc_lo, fc_up = predict_recursive_future(models, y_hist, xrow, steps, seasonal, m)
#         df_fc = assemble_df(y.index, fut_idx, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up)

#         model_bundle = {
#             "point": models["point"],
#             "q05": models.get("q05"),
#             "q95": models.get("q95"),
#             "params": models.get("params"),
#             "best_iterations": models.get("best_iterations"),
#             "val_rmse": models.get("val_rmse"),
#             "features_used": models.get("features_used", list(X_hist2.columns)),
#         }

#         results[ts] = {
#             "model_key": f"LightGBM|{str(steps)}|{ts}",
#             "forecast": df_fc,
#             "model": model_bundle
#         }

#     return results


# @register
# def LightGBM(Y: pd.DataFrame,
#              steps,
#              seasonal: bool = True,
#              m: int = 52,
#              pretrained=None,
#              *,
#              Y_train: pd.DataFrame = None,
#              **kwargs) -> dict:
#     try:
#         import lightgbm as lgb
#         from lightgbm import LGBMRegressor
#     except Exception as e:
#         raise ImportError("LightGBM is not installed. Please run `pip install lightgbm`.") from e

#     import time as _time
#     import warnings

#     warnings.filterwarnings('ignore', message='.*Only training set found, disabling early stopping.*', category=UserWarning)

#     # Also accept synonyms forwarded via kwargs
#     if pretrained is None:
#         try:
#             pretrained = kwargs.get("pretrained")
#         except Exception:
#             pass
#     if Y_train is None:
#         try:
#             Y_train = kwargs.get("Y_train")
#         except Exception:
#             pass

#     from .helpers import prep_X

#     if isinstance(Y, pd.Series):
#         Y = Y.to_frame()

#     steps = int(steps)

#     # Choose training target: prefer Y_train if provided, else use Y
#     Y_to_pred = Y
#     Y_fit = Y_train if Y_train is not None else Y_to_pred

#     # ----------------------------
#     # Static per-series PCA features
#     # ----------------------------
#     X_all_fit = prep_X(Y_fit)[3]
#     if not isinstance(X_all_fit, pd.DataFrame):
#         raise TypeError("prep_X(Y)[3] must return a pandas.DataFrame with index=series.")

#     X_all_pred = X_all_fit
#     if Y_train is not None:
#         try:
#             X_all_pred = prep_X(Y_to_pred)[3]
#         except Exception:
#             X_all_pred = X_all_fit

#     # Align PCA columns train/pred (robustness)
#     try:
#         X_all_pred = X_all_pred.reindex(columns=X_all_fit.columns)
#     except Exception:
#         pass

#     # ----------------------------
#     # Optional: KMeans clustering on Y_train only
#     # ----------------------------
#     use_cluster = Y_train is not None
#     kmeans_model = None
#     cluster_categories = None  # for consistent categorical dtype

#     if use_cluster:
#         try:
#             from sklearn.cluster import KMeans
#             X_train = X_all_fit.copy()

#             n_ser = len(X_train.index)
#             list_df_cluster_train = []

#             if n_ser >= 3:
#                 if n_ser < 30:
#                     range_cluster = np.arange(2, n_ser - 1)
#                 else:
#                     range_cluster = np.arange(max(2, int(np.ceil(n_ser / 100))),
#                                               int(np.ceil(n_ser / 10)))

#                 # build list of clusterings
#                 for k in range_cluster:
#                     k = int(k)
#                     if k < 2 or k >= n_ser:
#                         continue
#                     km = KMeans(n_clusters=k, random_state=42, n_init="auto")
#                     labels = km.fit_predict(X_train.values)
#                     df_cluster_k = pd.DataFrame(index=X_train.index, data={"cluster": labels})
#                     list_df_cluster_train.append(df_cluster_k)

#                 if len(list_df_cluster_train) > 0:
#                     # user-provided function
#                     df_cluster_train, k_best = select_best_k(X_train, list_df_cluster_train)
#                     k_best = int(k_best)

#                     kmeans_model = KMeans(n_clusters=k_best, random_state=42, n_init="auto")
#                     kmeans_model.fit(X_train.values)
#                     cluster_categories = list(range(k_best))

#                     # attach cluster to static matrices
#                     X_all_fit = X_all_fit.copy()
#                     X_all_fit["cluster"] = pd.Series(kmeans_model.labels_, index=X_all_fit.index)

#                     X_all_pred = X_all_pred.copy()
#                     # reindex pred to same PCA cols before predict
#                     Xp = X_all_pred.reindex(columns=X_train.columns)
#                     X_all_pred["cluster"] = pd.Series(kmeans_model.predict(Xp.values), index=X_all_pred.index)
#                 else:
#                     use_cluster = False
#             else:
#                 use_cluster = False

#         except Exception:
#             # If sklearn not available or anything goes wrong: disable clustering
#             use_cluster = False
#             kmeans_model = None
#             cluster_categories = None

#     # ----------------------------
#     # Helpers
#     # ----------------------------
#     def infer_future_index(idx: pd.Index, steps: int) -> pd.Index:
#         if steps <= 0:
#             return idx[:0]
#         if isinstance(idx, pd.DatetimeIndex):
#             freq = pd.infer_freq(idx)
#             if freq is not None:
#                 start = idx[-1] + pd.tseries.frequencies.to_offset(freq)
#                 return pd.date_range(start=start, periods=steps, freq=freq)
#             if len(idx) >= 2:
#                 delta = idx[-1] - idx[-2]
#                 if not isinstance(delta, pd.Timedelta) or delta <= pd.Timedelta(0):
#                     delta = pd.Timedelta(days=1)
#                 return pd.date_range(start=idx[-1] + delta, periods=steps, freq=delta)
#             return pd.date_range(start=idx[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
#         if np.issubdtype(np.array(idx[-1]).dtype, np.number):
#             start = int(idx[-1]) + 1
#             return pd.Index(range(start, start + steps))
#         return pd.RangeIndex(start=0, stop=steps, step=1)

#     def build_design(y: pd.Series, xrow: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
#         df = pd.DataFrame(index=y.index)

#         base_lags = [1, 2, 3, 7, 14, 28]
#         if seasonal and m is not None and m > 1:
#             base_lags += [m]
#             if 2 * m < len(y):
#                 base_lags += [2 * m]
#         lags = sorted({lag for lag in base_lags if lag < len(y)})
#         for lag in lags:
#             df[f"lag{lag}"] = y.shift(lag)

#         roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y)]
#         s = y.shift(1)
#         for w in roll_windows:
#             df[f"roll_mean_{w}"] = s.rolling(w).mean()
#             df[f"roll_std_{w}"] = s.rolling(w).std()

#         if isinstance(y.index, pd.DatetimeIndex):
#             di = y.index
#             df["dow"] = di.weekday
#             df["month"] = di.month
#             df["dow_sin"] = np.sin(2 * np.pi * (df["dow"] / 7))
#             df["dow_cos"] = np.cos(2 * np.pi * (df["dow"] / 7))
#             df["month_sin"] = np.sin(2 * np.pi * (df["month"] / 12))
#             df["month_cos"] = np.cos(2 * np.pi * (df["month"] / 12))

#         # static features (PCA + optional cluster)
#         if isinstance(xrow, pd.Series):
#             for c, v in xrow.items():
#                 df[f"xf_{c}"] = v

#         df = df.dropna()
#         y_aligned = y.reindex(df.index)
#         return df, y_aligned

#     def random_params(rng: np.random.Generator):
#         return dict(
#             num_leaves=int(rng.choice([31, 63, 127])),
#             min_data_in_leaf=int(rng.choice([20, 50, 100, 200])),
#             feature_fraction=float(rng.choice([0.6, 0.8, 1.0])),
#             bagging_fraction=float(rng.choice([0.6, 0.8, 1.0])),
#             bagging_freq=int(rng.choice([0, 1])),
#             lambda_l1=float(rng.choice([0.0, 1e-3, 1e-2, 1e-1])),
#             lambda_l2=float(rng.choice([0.0, 1e-3, 1e-2, 1e-1])),
#             learning_rate=float(rng.choice([0.05, 0.1])),
#         )

#     def _cast_cluster_category(df: pd.DataFrame):
#         # ensure consistent categorical type for cluster feature if it exists
#         if use_cluster and "xf_cluster" in df.columns and cluster_categories is not None:
#             # robust cast (in case it's float from reindex fill)
#             s = df["xf_cluster"]
#             try:
#                 s = s.astype("Int64")
#             except Exception:
#                 pass
#             df["xf_cluster"] = pd.Categorical(s, categories=cluster_categories)

#     def fit_models(X_tr, y_tr, X_va, y_va, n_iter=20, seed=42):
#         rng = np.random.default_rng(seed)
#         best = dict(score=np.inf, params=None, best_iteration=None, model=None)
#         use_train_as_valid = len(X_va) < 5

#         _cast_cluster_category(X_tr)
#         _cast_cluster_category(X_va)

#         cat_cols = []
#         if use_cluster and "xf_cluster" in X_tr.columns:
#             cat_cols = ["xf_cluster"]

#         for _ in range(n_iter):
#             params = random_params(rng)
#             base = dict(objective="regression", metric="rmse", verbose=-1, **params)
#             mdl = LGBMRegressor(**base, n_estimators=5000, random_state=seed)
#             eval_set = [(X_tr, y_tr)] if use_train_as_valid else [(X_va, y_va)]
#             mdl.fit(
#                 X_tr, y_tr,
#                 eval_set=eval_set,
#                 eval_metric="rmse",
#                 categorical_feature=cat_cols if len(cat_cols) else "auto",
#                 callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                            lgb.log_evaluation(period=0)]
#             )
#             score_key = "training" if use_train_as_valid else "valid_0"
#             score = mdl.best_score_[score_key]["rmse"]
#             if score < best["score"]:
#                 best = dict(score=score, params=params,
#                             best_iteration=mdl.best_iteration_, model=mdl)

#         q_models = {}
#         for q, key in [(0.05, "q05"), (0.95, "q95")]:
#             qm = LGBMRegressor(objective="quantile", alpha=q, metric="quantile",
#                                n_estimators=5000, random_state=seed, **best["params"])
#             eval_set = [(X_tr, y_tr)] if use_train_as_valid else [(X_va, y_va)]
#             qm.fit(
#                 X_tr, y_tr,
#                 eval_set=eval_set,
#                 categorical_feature=cat_cols if len(cat_cols) else "auto",
#                 callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                            lgb.log_evaluation(period=0)]
#             )
#             q_models[key] = dict(model=qm, best_iteration=qm.best_iteration_)

#         return dict(
#             point=best["model"],
#             q05=q_models["q05"]["model"],
#             q95=q_models["q95"]["model"],
#             params=best["params"],
#             best_iterations=dict(point=best["best_iteration"],
#                                  q05=q_models["q05"]["best_iteration"],
#                                  q95=q_models["q95"]["best_iteration"]),
#             val_rmse=float(best["score"]),
#         )

#     def predict_insample(models, X_hist: pd.DataFrame, y_index: pd.Index):
#         is_idx = X_hist.index
#         pred_mean = pd.Series(np.nan, index=y_index, dtype=float)
#         pred_lo   = pd.Series(np.nan, index=y_index, dtype=float)
#         pred_up   = pd.Series(np.nan, index=y_index, dtype=float)

#         _cast_cluster_category(X_hist)

#         m_iter = models.get("best_iterations", {})
#         it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
#         it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
#         it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

#         pred_mean.loc[is_idx] = models["point"].predict(X_hist, num_iteration=it_point)
#         if "q05" in models and models["q05"] is not None:
#             pred_lo.loc[is_idx] = models["q05"].predict(X_hist, num_iteration=it_q05)
#         if "q95" in models and models["q95"] is not None:
#             pred_up.loc[is_idx] = models["q95"].predict(X_hist, num_iteration=it_q95)
#         return pred_mean, pred_lo, pred_up

#     def predict_recursive_future(models,
#                                 y_hist: pd.Series,
#                                 X_row: pd.Series,
#                                 steps: int,
#                                 seasonal: bool,
#                                 m: int):
#         fut_idx = infer_future_index(y_hist.index, steps)
#         y_ext = y_hist.copy()

#         m_iter = models.get("best_iterations", {})
#         it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
#         it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
#         it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

#         features_used = models.get("features_used")
#         if features_used is None and hasattr(models["point"], "feature_name_"):
#             features_used = list(models["point"].feature_name_)

#         mean_list, lo_list, up_list = [], [], []

#         for t in range(len(fut_idx)):
#             df_t = pd.DataFrame(index=[fut_idx[t]])

#             base_lags = [1, 2, 3, 7, 14, 28]
#             if seasonal and m is not None and m > 1:
#                 base_lags += [m]
#                 if 2 * m < len(y_ext):
#                     base_lags += [2 * m]
#             lags = sorted({lag for lag in base_lags if lag < len(y_ext)})
#             for lag in lags:
#                 df_t[f"lag{lag}"] = y_ext.iloc[-lag]

#             roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y_ext)]
#             for w in roll_windows:
#                 df_t[f"roll_mean_{w}"] = y_ext.iloc[-w:].mean()
#                 df_t[f"roll_std_{w}"] = y_ext.iloc[-w:].std()

#             if isinstance(y_ext.index, pd.DatetimeIndex):
#                 d = fut_idx[t]
#                 dow, month = d.weekday(), d.month
#                 df_t["dow"] = dow
#                 df_t["month"] = month
#                 df_t["dow_sin"] = np.sin(2 * np.pi * (dow / 7))
#                 df_t["dow_cos"] = np.cos(2 * np.pi * (dow / 7))
#                 df_t["month_sin"] = np.sin(2 * np.pi * (month / 12))
#                 df_t["month_cos"] = np.cos(2 * np.pi * (month / 12))

#             if isinstance(X_row, pd.Series):
#                 for c, v in X_row.items():
#                     df_t[f"xf_{c}"] = v

#             if features_used is not None:
#                 # keep old behavior for missing numeric columns (lags/rollings)
#                 df_t = df_t.reindex(columns=features_used, fill_value=0.0)

#             _cast_cluster_category(df_t)

#             if df_t.isna().all(axis=1).item():
#                 mean_list.append(np.nan)
#                 lo_list.append(np.nan)
#                 up_list.append(np.nan)
#                 continue

#             mean_hat = models["point"].predict(df_t, num_iteration=it_point)[0]
#             mean_list.append(mean_hat)

#             lo_hat = models["q05"].predict(df_t, num_iteration=it_q05)[0] if "q05" in models and models["q05"] is not None else np.nan
#             up_hat = models["q95"].predict(df_t, num_iteration=it_q95)[0] if "q95" in models and models["q95"] is not None else np.nan
#             lo_list.append(lo_hat)
#             up_list.append(up_hat)

#             y_ext = pd.concat([y_ext, pd.Series([mean_hat], index=[fut_idx[t]])])

#         return fut_idx, np.array(mean_list), np.array(lo_list), np.array(up_list)

#     def assemble_df(y_index, fut_index, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up):
#         full_index = y_index.append(fut_index)
#         df = pd.DataFrame(index=full_index,
#                           columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                           dtype=object)
#         df.loc[y_index, 'is'] = is_mean.reindex(y_index).astype(float).values
#         if isinstance(is_lo, pd.Series):
#             df.loc[y_index, 'is_lower'] = is_lo.reindex(y_index).astype(float).values
#         else:
#             df.loc[y_index, 'is_lower'] = np.nan
#         if isinstance(is_up, pd.Series):
#             df.loc[y_index, 'is_upper'] = is_up.reindex(y_index).astype(float).values
#         else:
#             df.loc[y_index, 'is_upper'] = np.nan
#         df.loc[y_index, ['mean', 'lower', 'upper']] = np.nan

#         to_scalar = lambda v: None if pd.isna(v) else float(v)
#         df.loc[fut_index, 'mean'] = list(map(to_scalar, fc_mean))
#         df.loc[fut_index, 'lower'] = list(map(to_scalar, fc_lo))
#         df.loc[fut_index, 'upper'] = list(map(to_scalar, fc_up))
#         df.loc[fut_index, ['is', 'is_lower', 'is_upper']] = None
#         return df

#     def resolve_pretrained_global():
#         if pretrained is None:
#             return None
#         if hasattr(pretrained, "predict"):
#             return {"point": pretrained}
#         if isinstance(pretrained, dict):
#             if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
#                 return pretrained
#             if "global" in pretrained and isinstance(pretrained["global"], dict):
#                 return pretrained["global"]
#         return None

#     def resolve_pretrained_for_series(ts_name: str):
#         if pretrained is None:
#             return None
#         if hasattr(pretrained, "predict"):
#             return {"point": pretrained}
#         if isinstance(pretrained, dict):
#             if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
#                 return pretrained
#             if ts_name in pretrained:
#                 return pretrained[ts_name]
#         return None

#     def models_from_pretrained_bundle(bundle: dict):
#         return {
#             "point": bundle.get("point"),
#             "q05": bundle.get("q05"),
#             "q95": bundle.get("q95"),
#             "params": bundle.get("params", getattr(bundle.get("point"), "get_params", lambda: {})()),
#             "best_iterations": bundle.get("best_iterations", {
#                 "point": getattr(bundle.get("point", None), "best_iteration_", None),
#                 "q05": getattr(bundle.get("q05", None), "best_iteration_", None) if bundle.get("q05") is not None else None,
#                 "q95": getattr(bundle.get("q95", None), "best_iteration_", None) if bundle.get("q95") is not None else None,
#             }),
#             "val_rmse": bundle.get("val_rmse", np.nan),
#             "features_used": bundle.get("features_used", None),
#         }

#     # ----------------------------
#     # Train exactly once on pooled dataset (unless pretrained)
#     # ----------------------------
#     models_global = None
#     pretrained_global = resolve_pretrained_global()

#     if pretrained_global is not None and pretrained_global.get("point", None) is not None:
#         models_global = models_from_pretrained_bundle(pretrained_global)
#     else:
#         X_tr_list, y_tr_list = [], []
#         X_va_list, y_va_list = [], []

#         val_frac = 0.2

#         for ts in Y_fit.columns:
#             y_fit_ts = Y_fit[ts].dropna()
#             if y_fit_ts.empty:
#                 continue

#             # static row for this series (PCA + maybe cluster)
#             if ts in X_all_fit.index:
#                 xrow_fit = X_all_fit.loc[ts]
#             else:
#                 xrow_fit = pd.Series(dtype=float)
#                 if use_cluster:
#                     xrow_fit = pd.Series({"cluster": 0})

#             X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)

#             if len(X_hist_fit) < 5:
#                 continue

#             # time-based split per series (best practice)
#             n = len(X_hist_fit)
#             v = max(1, int(np.floor(n * val_frac)))
#             if n - v < 1:
#                 v = 1
#             cut = n - v

#             X_tr_list.append(X_hist_fit.iloc[:cut].reset_index(drop=True))
#             y_tr_list.append(y_hist_fit.iloc[:cut].reset_index(drop=True))
#             X_va_list.append(X_hist_fit.iloc[cut:].reset_index(drop=True))
#             y_va_list.append(y_hist_fit.iloc[cut:].reset_index(drop=True))

#         if len(X_tr_list) > 0:
#             X_tr = pd.concat(X_tr_list, axis=0, ignore_index=True)
#             y_tr = pd.concat(y_tr_list, axis=0, ignore_index=True)
#             X_va = pd.concat(X_va_list, axis=0, ignore_index=True) if len(X_va_list) else X_tr.iloc[:0].copy()
#             y_va = pd.concat(y_va_list, axis=0, ignore_index=True) if len(y_va_list) else y_tr.iloc[:0].copy()

#             _cast_cluster_category(X_tr)
#             _cast_cluster_category(X_va)

#             if len(X_tr) >= 5:
#                 models_global = fit_models(X_tr, y_tr, X_va, y_va, n_iter=20, seed=42)
#                 models_global["features_used"] = list(X_tr.columns)
#             else:
#                 models_global = None

#     # ----------------------------
#     # Forecast loop (same output format as before)
#     # ----------------------------
#     results = {}
#     n_series = len(Y_to_pred.columns)

#     log_enabled = False
#     start_time = _time.time()
#     log_interval = max(1, min(n_series // 10, 10))

#     for i, ts in enumerate(Y_to_pred.columns):
#         y = Y_to_pred[ts].dropna()

#         if log_enabled and ((i + 1) % log_interval == 0 or (i + 1) == n_series):
#             _log_fc_progress(i + 1, n_series, "LightGBM", start_time)

#         if y.empty:
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": pd.DataFrame(columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper']),
#                 "model": None
#             }
#             continue

#         # static row for prediction series (PCA + predicted cluster if available)
#         if ts in X_all_pred.index:
#             xrow = X_all_pred.loc[ts]
#         else:
#             xrow = pd.Series(dtype=float)
#             if use_cluster:
#                 xrow = pd.Series({"cluster": 0})

#         X_hist, y_hist = build_design(y, xrow)

#         if len(X_hist) < 5:
#             fut_idx = infer_future_index(y.index, steps)
#             empty = pd.DataFrame(index=y.index.append(fut_idx),
#                                  columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                                  dtype=object)
#             empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
#             empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": empty,
#                 "model": None
#             }
#             continue

#         # Prefer per-series pretrained if provided; otherwise use global model
#         pretrained_bundle = resolve_pretrained_for_series(ts)
#         if pretrained_bundle is not None and pretrained_bundle.get("point", None) is not None:
#             models = models_from_pretrained_bundle(pretrained_bundle)
#         else:
#             models = models_global

#         if models is None or models.get("point", None) is None:
#             fut_idx = infer_future_index(y.index, steps)
#             empty = pd.DataFrame(index=y.index.append(fut_idx),
#                                  columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                                  dtype=object)
#             empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
#             empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": empty,
#                 "model": None
#             }
#             continue

#         # Align features to what model was trained on
#         X_hist2 = X_hist.copy()
#         features_used = models.get("features_used")
#         if features_used is not None:
#             X_hist2 = X_hist2.reindex(columns=features_used, fill_value=0.0)

#         _cast_cluster_category(X_hist2)

#         is_mean, is_lo, is_up = predict_insample(models, X_hist2, y.index)
#         fut_idx, fc_mean, fc_lo, fc_up = predict_recursive_future(models, y_hist, xrow, steps, seasonal, m)
#         df_fc = assemble_df(y.index, fut_idx, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up)

#         model_bundle = {
#             "point": models["point"],
#             "q05": models.get("q05"),
#             "q95": models.get("q95"),
#             "params": models.get("params"),
#             "best_iterations": models.get("best_iterations"),
#             "val_rmse": models.get("val_rmse"),
#             "features_used": models.get("features_used", list(X_hist2.columns)),
#         }

#         results[ts] = {
#             "model_key": f"LightGBM|{str(steps)}|{ts}",
#             "forecast": df_fc,
#             "model": model_bundle
#         }

#     return results


# @register
# def LightGBM(Y: pd.DataFrame,
#              steps,
#              seasonal: bool = True,
#              m: int = 52,
#              pretrained=None,
#              *,
#              Y_train: pd.DataFrame = None,
#              **kwargs) -> dict:
#     try:
#         import lightgbm as lgb
#         from lightgbm import LGBMRegressor
#     except Exception as e:
#         raise ImportError("LightGBM is not installed. Please run `pip install lightgbm`.") from e

#     import time as _time
#     import warnings

#     warnings.filterwarnings('ignore', message='.*Only training set found, disabling early stopping.*', category=UserWarning)

#     if pretrained is None:
#         try:
#             pretrained = kwargs.get("pretrained")
#         except Exception:
#             pass
#     if Y_train is None:
#         try:
#             Y_train = kwargs.get("Y_train")
#         except Exception:
#             pass

#     from .helpers import prep_X

#     if isinstance(Y, pd.Series):
#         Y = Y.to_frame()

#     steps = int(steps)

#     Y_to_pred = Y
#     Y_fit = Y_train if Y_train is not None else Y_to_pred

#     X_all_fit = prep_X(Y_fit)[3]
#     if not isinstance(X_all_fit, pd.DataFrame):
#         raise TypeError("prep_X(Y)[3] must return a pandas.DataFrame with index=series.")

#     X_all_pred = X_all_fit
#     if Y_train is not None:
#         try:
#             X_all_pred = prep_X(Y_to_pred)[3]
#         except Exception:
#             X_all_pred = X_all_fit

#     try:
#         X_all_pred = X_all_pred.reindex(columns=X_all_fit.columns)
#     except Exception:
#         pass

#     use_cluster = Y_train is not None
#     kmeans_model = None
#     cluster_categories = None

#     if use_cluster:
#         try:
#             from sklearn.cluster import KMeans
#             X_train = X_all_fit.copy()

#             n_ser = len(X_train.index)
#             list_df_cluster_train = []

#             if n_ser >= 3:
#                 if n_ser < 30:
#                     range_cluster = np.arange(2, n_ser - 1)
#                 else:
#                     range_cluster = np.arange(max(2, int(np.ceil(n_ser / 100))),
#                                               int(np.ceil(n_ser / 10)))

#                 for k in range_cluster:
#                     k = int(k)
#                     if k < 2 or k >= n_ser:
#                         continue
#                     km = KMeans(n_clusters=k, random_state=42, n_init="auto")
#                     labels = km.fit_predict(X_train.values)
#                     df_cluster_k = pd.DataFrame(index=X_train.index, data={"cluster": labels})
#                     list_df_cluster_train.append(df_cluster_k)

#                 if len(list_df_cluster_train) > 0:
#                     df_cluster_train, k_best = select_best_k(X_train, list_df_cluster_train)
#                     k_best = int(k_best)

#                     kmeans_model = KMeans(n_clusters=k_best, random_state=42, n_init="auto")
#                     kmeans_model.fit(X_train.values)
#                     cluster_categories = list(range(k_best))

#                     X_all_fit = X_all_fit.copy()
#                     X_all_fit["cluster"] = pd.Series(kmeans_model.labels_, index=X_all_fit.index)

#                     X_all_pred = X_all_pred.copy()
#                     Xp = X_all_pred.reindex(columns=X_train.columns)
#                     X_all_pred["cluster"] = pd.Series(kmeans_model.predict(Xp.values), index=X_all_pred.index)
#                 else:
#                     use_cluster = False
#             else:
#                 use_cluster = False

#         except Exception:
#             use_cluster = False
#             kmeans_model = None
#             cluster_categories = None

#     def infer_future_index(idx: pd.Index, steps: int) -> pd.Index:
#         if steps <= 0:
#             return idx[:0]
#         if isinstance(idx, pd.DatetimeIndex):
#             freq = pd.infer_freq(idx)
#             if freq is not None:
#                 start = idx[-1] + pd.tseries.frequencies.to_offset(freq)
#                 return pd.date_range(start=start, periods=steps, freq=freq)
#             if len(idx) >= 2:
#                 delta = idx[-1] - idx[-2]
#                 if not isinstance(delta, pd.Timedelta) or delta <= pd.Timedelta(0):
#                     delta = pd.Timedelta(days=1)
#                 return pd.date_range(start=idx[-1] + delta, periods=steps, freq=delta)
#             return pd.date_range(start=idx[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
#         if np.issubdtype(np.array(idx[-1]).dtype, np.number):
#             start = int(idx[-1]) + 1
#             return pd.Index(range(start, start + steps))
#         return pd.RangeIndex(start=0, stop=steps, step=1)

#     def build_design(y: pd.Series, xrow: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
#         df = pd.DataFrame(index=y.index)

#         base_lags = [1, 2, 3, 7, 14, 28]
#         if seasonal and m is not None and m > 1:
#             base_lags += [m]
#             if 2 * m < len(y):
#                 base_lags += [2 * m]
#         lags = sorted({lag for lag in base_lags if lag < len(y)})
#         for lag in lags:
#             df[f"lag{lag}"] = y.shift(lag)

#         roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y)]
#         s = y.shift(1)
#         for w in roll_windows:
#             df[f"roll_mean_{w}"] = s.rolling(w).mean()
#             df[f"roll_std_{w}"] = s.rolling(w).std()

#         if isinstance(y.index, pd.DatetimeIndex):
#             di = y.index
#             df["dow"] = di.weekday
#             df["month"] = di.month
#             df["dow_sin"] = np.sin(2 * np.pi * (df["dow"] / 7))
#             df["dow_cos"] = np.cos(2 * np.pi * (df["dow"] / 7))
#             df["month_sin"] = np.sin(2 * np.pi * (df["month"] / 12))
#             df["month_cos"] = np.cos(2 * np.pi * (df["month"] / 12))

#         if isinstance(xrow, pd.Series):
#             for c, v in xrow.items():
#                 df[f"xf_{c}"] = v

#         df = df.dropna()
#         y_aligned = y.reindex(df.index)
#         return df, y_aligned

#     def random_params(rng: np.random.Generator):
#         return dict(
#             num_leaves=int(rng.choice([31, 63, 127])),
#             min_data_in_leaf=int(rng.choice([20, 50, 100, 200])),
#             feature_fraction=float(rng.choice([0.6, 0.8, 1.0])),
#             bagging_fraction=float(rng.choice([0.6, 0.8, 1.0])),
#             bagging_freq=int(rng.choice([0, 1])),
#             lambda_l1=float(rng.choice([0.0, 1e-3, 1e-2, 1e-1])),
#             lambda_l2=float(rng.choice([0.0, 1e-3, 1e-2, 1e-1])),
#             learning_rate=float(rng.choice([0.05, 0.1])),
#         )

#     def _cast_cluster_category(df: pd.DataFrame):
#         if use_cluster and "xf_cluster" in df.columns and cluster_categories is not None:
#             s = df["xf_cluster"]
#             try:
#                 s = s.astype("Int64")
#             except Exception:
#                 pass
#             df["xf_cluster"] = pd.Categorical(s, categories=cluster_categories)

#     def fit_models(X_tr, y_tr, X_va, y_va, n_iter=20, seed=42):
#         rng = np.random.default_rng(seed)
#         use_train_as_valid = len(X_va) < 5

#         _cast_cluster_category(X_tr)
#         _cast_cluster_category(X_va)

#         cat_cols = []
#         if use_cluster and "xf_cluster" in X_tr.columns:
#             cat_cols = ["xf_cluster"]

#         def _score_from_best_score(best_score_dict: dict, preferred: list[str]) -> float:
#             for k in preferred:
#                 if k in best_score_dict:
#                     return float(best_score_dict[k])
#             if len(best_score_dict):
#                 return float(next(iter(best_score_dict.values())))
#             return float("inf")

#         def _fit_with_random_search(objective: str, metric: str, alpha: float | None, preferred_metrics: list[str]):
#             best = dict(score=np.inf, params=None, best_iteration=None, model=None)

#             for _ in range(n_iter):
#                 params = random_params(rng)
#                 base = dict(objective=objective, metric=metric, verbose=-1, **params)
#                 if alpha is not None:
#                     base["alpha"] = float(alpha)

#                 mdl = LGBMRegressor(**base, n_estimators=5000, random_state=seed)
#                 eval_set = [(X_tr, y_tr)] if use_train_as_valid else [(X_va, y_va)]

#                 mdl.fit(
#                     X_tr, y_tr,
#                     eval_set=eval_set,
#                     eval_metric=metric,
#                     categorical_feature=cat_cols if len(cat_cols) else "auto",
#                     callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                                lgb.log_evaluation(period=0)]
#                 )

#                 score_key = "training" if use_train_as_valid else "valid_0"
#                 score = _score_from_best_score(mdl.best_score_.get(score_key, {}), preferred_metrics)

#                 if score < best["score"]:
#                     best = dict(score=score, params=params,
#                                 best_iteration=mdl.best_iteration_, model=mdl)

#             return best

#         best_point = _fit_with_random_search(
#             objective="regression",
#             metric="l1",
#             alpha=None,
#             preferred_metrics=["l1", "l2"],
#         )

#         best_q05 = _fit_with_random_search(
#             objective="quantile",
#             metric="quantile",
#             alpha=0.05,
#             preferred_metrics=["quantile", "l1"],
#         )

#         best_q95 = _fit_with_random_search(
#             objective="quantile",
#             metric="quantile",
#             alpha=0.95,
#             preferred_metrics=["quantile", "l1"],
#         )

#         return dict(
#             point=best_point["model"],
#             q05=best_q05["model"],
#             q95=best_q95["model"],
#             params=dict(point=best_point["params"], q05=best_q05["params"], q95=best_q95["params"]),
#             best_iterations=dict(point=best_point["best_iteration"],
#                                  q05=best_q05["best_iteration"],
#                                  q95=best_q95["best_iteration"]),
#             val_rmse=float(best_point["score"]),
#             val_quantile=dict(q05=float(best_q05["score"]), q95=float(best_q95["score"])),
#         )

#     def predict_insample(models, X_hist: pd.DataFrame, y_index: pd.Index):
#         is_idx = X_hist.index
#         pred_mean = pd.Series(np.nan, index=y_index, dtype=float)
#         pred_lo = pd.Series(np.nan, index=y_index, dtype=float)
#         pred_up = pd.Series(np.nan, index=y_index, dtype=float)

#         _cast_cluster_category(X_hist)

#         m_iter = models.get("best_iterations", {})
#         it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
#         it_q05 = m_iter.get("q05", getattr(models.get("q05", None), "best_iteration_", None))
#         it_q95 = m_iter.get("q95", getattr(models.get("q95", None), "best_iteration_", None))

#         pred_mean.loc[is_idx] = models["point"].predict(X_hist, num_iteration=it_point)
#         if "q05" in models and models["q05"] is not None:
#             pred_lo.loc[is_idx] = models["q05"].predict(X_hist, num_iteration=it_q05)
#         if "q95" in models and models["q95"] is not None:
#             pred_up.loc[is_idx] = models["q95"].predict(X_hist, num_iteration=it_q95)
#         return pred_mean, pred_lo, pred_up

#     def predict_recursive_future(models,
#                                 y_hist: pd.Series,
#                                 X_row: pd.Series,
#                                 steps: int,
#                                 seasonal: bool,
#                                 m: int):
#         fut_idx = infer_future_index(y_hist.index, steps)
#         y_ext = y_hist.copy()

#         m_iter = models.get("best_iterations", {})
#         it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
#         it_q05 = m_iter.get("q05", getattr(models.get("q05", None), "best_iteration_", None))
#         it_q95 = m_iter.get("q95", getattr(models.get("q95", None), "best_iteration_", None))

#         features_used = models.get("features_used")
#         if features_used is None and hasattr(models["point"], "feature_name_"):
#             features_used = list(models["point"].feature_name_)

#         mean_list, lo_list, up_list = [], [], []

#         for t in range(len(fut_idx)):
#             df_t = pd.DataFrame(index=[fut_idx[t]])

#             base_lags = [1, 2, 3, 7, 14, 28]
#             if seasonal and m is not None and m > 1:
#                 base_lags += [m]
#                 if 2 * m < len(y_ext):
#                     base_lags += [2 * m]
#             lags = sorted({lag for lag in base_lags if lag < len(y_ext)})
#             for lag in lags:
#                 df_t[f"lag{lag}"] = y_ext.iloc[-lag]

#             roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y_ext)]
#             for w in roll_windows:
#                 df_t[f"roll_mean_{w}"] = y_ext.iloc[-w:].mean()
#                 df_t[f"roll_std_{w}"] = y_ext.iloc[-w:].std()

#             if isinstance(y_ext.index, pd.DatetimeIndex):
#                 d = fut_idx[t]
#                 dow, month = d.weekday(), d.month
#                 df_t["dow"] = dow
#                 df_t["month"] = month
#                 df_t["dow_sin"] = np.sin(2 * np.pi * (dow / 7))
#                 df_t["dow_cos"] = np.cos(2 * np.pi * (dow / 7))
#                 df_t["month_sin"] = np.sin(2 * np.pi * (month / 12))
#                 df_t["month_cos"] = np.cos(2 * np.pi * (month / 12))

#             if isinstance(X_row, pd.Series):
#                 for c, v in X_row.items():
#                     df_t[f"xf_{c}"] = v

#             if features_used is not None:
#                 df_t = df_t.reindex(columns=features_used, fill_value=0.0)

#             _cast_cluster_category(df_t)

#             if df_t.isna().all(axis=1).item():
#                 mean_list.append(np.nan)
#                 lo_list.append(np.nan)
#                 up_list.append(np.nan)
#                 continue

#             mean_hat = models["point"].predict(df_t, num_iteration=it_point)[0]
#             mean_list.append(mean_hat)

#             lo_hat = models["q05"].predict(df_t, num_iteration=it_q05)[0] if "q05" in models and models["q05"] is not None else np.nan
#             up_hat = models["q95"].predict(df_t, num_iteration=it_q95)[0] if "q95" in models and models["q95"] is not None else np.nan
#             lo_list.append(lo_hat)
#             up_list.append(up_hat)

#             y_ext = pd.concat([y_ext, pd.Series([mean_hat], index=[fut_idx[t]])])

#         return fut_idx, np.array(mean_list), np.array(lo_list), np.array(up_list)

#     def assemble_df(y_index, fut_index, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up):
#         full_index = y_index.append(fut_index)
#         df = pd.DataFrame(index=full_index,
#                           columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                           dtype=object)
#         df.loc[y_index, 'is'] = is_mean.reindex(y_index).astype(float).values
#         if isinstance(is_lo, pd.Series):
#             df.loc[y_index, 'is_lower'] = is_lo.reindex(y_index).astype(float).values
#         else:
#             df.loc[y_index, 'is_lower'] = np.nan
#         if isinstance(is_up, pd.Series):
#             df.loc[y_index, 'is_upper'] = is_up.reindex(y_index).astype(float).values
#         else:
#             df.loc[y_index, 'is_upper'] = np.nan
#         df.loc[y_index, ['mean', 'lower', 'upper']] = np.nan

#         to_scalar = lambda v: None if pd.isna(v) else float(v)
#         df.loc[fut_index, 'mean'] = list(map(to_scalar, fc_mean))
#         df.loc[fut_index, 'lower'] = list(map(to_scalar, fc_lo))
#         df.loc[fut_index, 'upper'] = list(map(to_scalar, fc_up))
#         df.loc[fut_index, ['is', 'is_lower', 'is_upper']] = None
#         return df

#     def resolve_pretrained_global():
#         if pretrained is None:
#             return None
#         if hasattr(pretrained, "predict"):
#             return {"point": pretrained}
#         if isinstance(pretrained, dict):
#             if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
#                 return pretrained
#             if "global" in pretrained and isinstance(pretrained["global"], dict):
#                 return pretrained["global"]
#         return None

#     def resolve_pretrained_for_series(ts_name: str):
#         if pretrained is None:
#             return None
#         if hasattr(pretrained, "predict"):
#             return {"point": pretrained}
#         if isinstance(pretrained, dict):
#             if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
#                 return pretrained
#             if ts_name in pretrained:
#                 return pretrained[ts_name]
#         return None

#     def models_from_pretrained_bundle(bundle: dict):
#         params_in = bundle.get("params", getattr(bundle.get("point"), "get_params", lambda: {})())
#         if isinstance(params_in, dict) and not any(k in params_in for k in ["point", "q05", "q95"]):
#             # backward compatible: a single params dict was stored previously
#             params_in = dict(point=params_in, q05=params_in, q95=params_in)

#         return {
#             "point": bundle.get("point"),
#             "q05": bundle.get("q05"),
#             "q95": bundle.get("q95"),
#             "params": params_in,
#             "best_iterations": bundle.get("best_iterations", {
#                 "point": getattr(bundle.get("point", None), "best_iteration_", None),
#                 "q05": getattr(bundle.get("q05", None), "best_iteration_", None) if bundle.get("q05") is not None else None,
#                 "q95": getattr(bundle.get("q95", None), "best_iteration_", None) if bundle.get("q95") is not None else None,
#             }),
#             "val_rmse": bundle.get("val_rmse", np.nan),
#             "val_quantile": bundle.get("val_quantile", None),
#             "features_used": bundle.get("features_used", None),
#         }

#     models_global = None
#     pretrained_global = resolve_pretrained_global()

#     if pretrained_global is not None and pretrained_global.get("point", None) is not None:
#         models_global = models_from_pretrained_bundle(pretrained_global)
#     else:
#         X_tr_list, y_tr_list = [], []
#         X_va_list, y_va_list = [], []

#         val_frac = 0.2

#         for ts in Y_fit.columns:
#             y_fit_ts = Y_fit[ts].dropna()
#             if y_fit_ts.empty:
#                 continue

#             if ts in X_all_fit.index:
#                 xrow_fit = X_all_fit.loc[ts]
#             else:
#                 xrow_fit = pd.Series(dtype=float)
#                 if use_cluster:
#                     xrow_fit = pd.Series({"cluster": 0})

#             X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)

#             if len(X_hist_fit) < 5:
#                 continue

#             n = len(X_hist_fit)
#             v = max(1, int(np.floor(n * val_frac)))
#             if n - v < 1:
#                 v = 1
#             cut = n - v

#             X_tr_list.append(X_hist_fit.iloc[:cut].reset_index(drop=True))
#             y_tr_list.append(y_hist_fit.iloc[:cut].reset_index(drop=True))
#             X_va_list.append(X_hist_fit.iloc[cut:].reset_index(drop=True))
#             y_va_list.append(y_hist_fit.iloc[cut:].reset_index(drop=True))

#         if len(X_tr_list) > 0:
#             X_tr = pd.concat(X_tr_list, axis=0, ignore_index=True)
#             y_tr = pd.concat(y_tr_list, axis=0, ignore_index=True)
#             X_va = pd.concat(X_va_list, axis=0, ignore_index=True) if len(X_va_list) else X_tr.iloc[:0].copy()
#             y_va = pd.concat(y_va_list, axis=0, ignore_index=True) if len(y_va_list) else y_tr.iloc[:0].copy()

#             _cast_cluster_category(X_tr)
#             _cast_cluster_category(X_va)

#             if len(X_tr) >= 5:
#                 models_global = fit_models(X_tr, y_tr, X_va, y_va, n_iter=20, seed=42)
#                 models_global["features_used"] = list(X_tr.columns)
#             else:
#                 models_global = None

#     results = {}
#     n_series = len(Y_to_pred.columns)

#     log_enabled = False
#     start_time = _time.time()
#     log_interval = max(1, min(n_series // 10, 10))

#     for i, ts in enumerate(Y_to_pred.columns):
#         y = Y_to_pred[ts].dropna()

#         if log_enabled and ((i + 1) % log_interval == 0 or (i + 1) == n_series):
#             _log_fc_progress(i + 1, n_series, "LightGBM", start_time)

#         if y.empty:
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": pd.DataFrame(columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper']),
#                 "model": None
#             }
#             continue

#         if ts in X_all_pred.index:
#             xrow = X_all_pred.loc[ts]
#         else:
#             xrow = pd.Series(dtype=float)
#             if use_cluster:
#                 xrow = pd.Series({"cluster": 0})

#         X_hist, y_hist = build_design(y, xrow)

#         if len(X_hist) < 5:
#             fut_idx = infer_future_index(y.index, steps)
#             empty = pd.DataFrame(index=y.index.append(fut_idx),
#                                  columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                                  dtype=object)
#             empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
#             empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": empty,
#                 "model": None
#             }
#             continue

#         pretrained_bundle = resolve_pretrained_for_series(ts)
#         if pretrained_bundle is not None and pretrained_bundle.get("point", None) is not None:
#             models = models_from_pretrained_bundle(pretrained_bundle)
#         else:
#             models = models_global

#         if models is None or models.get("point", None) is None:
#             fut_idx = infer_future_index(y.index, steps)
#             empty = pd.DataFrame(index=y.index.append(fut_idx),
#                                  columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                                  dtype=object)
#             empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
#             empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": empty,
#                 "model": None
#             }
#             continue

#         X_hist2 = X_hist.copy()
#         features_used = models.get("features_used")
#         if features_used is not None:
#             X_hist2 = X_hist2.reindex(columns=features_used, fill_value=0.0)

#         _cast_cluster_category(X_hist2)

#         is_mean, is_lo, is_up = predict_insample(models, X_hist2, y.index)
#         fut_idx, fc_mean, fc_lo, fc_up = predict_recursive_future(models, y_hist, xrow, steps, seasonal, m)
#         df_fc = assemble_df(y.index, fut_idx, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up)

#         model_bundle = {
#             "point": models["point"],
#             "q05": models.get("q05"),
#             "q95": models.get("q95"),
#             "params": models.get("params"),
#             "best_iterations": models.get("best_iterations"),
#             "val_rmse": models.get("val_rmse"),
#             "val_quantile": models.get("val_quantile", None),
#             "features_used": models.get("features_used", list(X_hist2.columns)),
#         }

#         results[ts] = {
#             "model_key": f"LightGBM|{str(steps)}|{ts}",
#             "forecast": df_fc,
#             "model": model_bundle
#         }

#     return results


# def LightGBM(Y: pd.DataFrame,
#              steps,
#              seasonal: bool = True,
#              m: int = 52,
#              pretrained=None,
#              **kwargs) -> dict:
#     try:
#         import lightgbm as lgb
#         from lightgbm import LGBMRegressor
#     except Exception as e:
#         raise ImportError("LightGBM is not installed. Please run `pip install lightgbm`.") from e
    
#     # Also accept synonyms forwarded via kwargs (no boolean 'or' on DataFrames!)
#     if pretrained is None:
#         try:
#             v = kwargs.get("pretrained")
#             pretrained = v
#         except:
#             pass

#     from .helpers import prep_X

#     if isinstance(Y, pd.Series):
#         Y = Y.to_frame()

#     steps = int(steps)
#     X_all = prep_X(Y)[3]
#     if not isinstance(X_all, pd.DataFrame):
#         raise TypeError("prep_X(Y)[3] must return a pandas.DataFrame with index=series.")

#     def infer_future_index(idx: pd.Index, steps: int) -> pd.Index:
#         if steps <= 0:
#             return idx[:0]
#         if isinstance(idx, pd.DatetimeIndex):
#             freq = pd.infer_freq(idx)
#             if freq is not None:
#                 start = idx[-1] + pd.tseries.frequencies.to_offset(freq)
#                 return pd.date_range(start=start, periods=steps, freq=freq)
#             if len(idx) >= 2:
#                 delta = idx[-1] - idx[-2]
#                 if not isinstance(delta, pd.Timedelta) or delta <= pd.Timedelta(0):
#                     delta = pd.Timedelta(days=1)
#                 return pd.date_range(start=idx[-1] + delta, periods=steps, freq=delta)
#             return pd.date_range(start=idx[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
#         if np.issubdtype(np.array(idx[-1]).dtype, np.number):
#             start = int(idx[-1]) + 1
#             return pd.Index(range(start, start + steps))
#         return pd.RangeIndex(start=0, stop=steps, step=1)

#     def build_design(y: pd.Series, xrow: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
#         df = pd.DataFrame(index=y.index)

#         base_lags = [1, 2, 3, 7, 14, 28]
#         if seasonal and m is not None and m > 1:
#             base_lags += [m]
#             if 2 * m < len(y):
#                 base_lags += [2 * m]
#         lags = sorted({lag for lag in base_lags if lag < len(y)})
#         for lag in lags:
#             df[f"lag{lag}"] = y.shift(lag)

#         roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y)]
#         s = y.shift(1)
#         for w in roll_windows:
#             df[f"roll_mean_{w}"] = s.rolling(w).mean()
#             df[f"roll_std_{w}"] = s.rolling(w).std()

#         if isinstance(y.index, pd.DatetimeIndex):
#             di = y.index
#             df["dow"] = di.weekday
#             df["month"] = di.month
#             df["dow_sin"] = np.sin(2 * np.pi * (df["dow"] / 7))
#             df["dow_cos"] = np.cos(2 * np.pi * (df["dow"] / 7))
#             df["month_sin"] = np.sin(2 * np.pi * (df["month"] / 12))
#             df["month_cos"] = np.cos(2 * np.pi * (df["month"] / 12))

#         if isinstance(xrow, pd.Series):
#             for c, v in xrow.items():
#                 df[f"xf_{c}"] = v

#         df = df.dropna()
#         y_aligned = y.reindex(df.index)
#         return df, y_aligned

#     def time_split(X: pd.DataFrame, y: pd.Series, val_frac: float = 0.2):
#         n = len(X)
#         v = max(1, int(np.floor(n * val_frac)))
#         if n - v < 1:
#             v = 1
#         X_tr, y_tr = X.iloc[: n - v], y.iloc[: n - v]
#         X_va, y_va = X.iloc[n - v :], y.iloc[n - v :]
#         return X_tr, y_tr, X_va, y_va

#     def random_params(rng: np.random.Generator):
#         return dict(
#             num_leaves=int(rng.choice([31, 63, 127])),
#             min_data_in_leaf=int(rng.choice([20, 50, 100, 200])),
#             feature_fraction=float(rng.choice([0.6, 0.8, 1.0])),
#             bagging_fraction=float(rng.choice([0.6, 0.8, 1.0])),
#             bagging_freq=int(rng.choice([0, 1])),
#             lambda_l1=float(rng.choice([0.0, 1e-3, 1e-2, 1e-1])),
#             lambda_l2=float(rng.choice([0.0, 1e-3, 1e-2, 1e-1])),
#             learning_rate=float(rng.choice([0.05, 0.1])),
#         )

#     def fit_models(X_tr, y_tr, X_va, y_va, n_iter=20, seed=42):
#         rng = np.random.default_rng(seed)
#         best = dict(score=np.inf, params=None, best_iteration=None, model=None)
#         use_train_as_valid = len(X_va) < 5

#         for _ in range(n_iter):
#             params = random_params(rng)
#             base = dict(objective="regression", metric="rmse", verbose=-1, **params)
#             mdl = LGBMRegressor(**base, n_estimators=5000, random_state=seed)
#             eval_set = [(X_tr, y_tr)] if use_train_as_valid else [(X_va, y_va)]
#             mdl.fit(
#                 X_tr, y_tr,
#                 eval_set=eval_set,
#                 eval_metric="rmse",
#                 callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                            lgb.log_evaluation(period=0)]
#             )
#             score_key = "training" if use_train_as_valid else "valid_0"
#             score = mdl.best_score_[score_key]["rmse"]
#             if score < best["score"]:
#                 best = dict(score=score, params=params,
#                             best_iteration=mdl.best_iteration_, model=mdl)

#         q_models = {}
#         for q, key in [(0.05, "q05"), (0.95, "q95")]:
#             qm = LGBMRegressor(objective="quantile", alpha=q, metric="quantile",
#                                n_estimators=5000, random_state=seed, **best["params"])
#             eval_set = [(X_tr, y_tr)] if use_train_as_valid else [(X_va, y_va)]
#             qm.fit(
#                 X_tr, y_tr,
#                 eval_set=eval_set,
#                 callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False),
#                            lgb.log_evaluation(period=0)]
#             )
#             q_models[key] = dict(model=qm, best_iteration=qm.best_iteration_)

#         return dict(
#             point=best["model"],
#             q05=q_models["q05"]["model"],
#             q95=q_models["q95"]["model"],
#             params=best["params"],
#             best_iterations=dict(point=best["best_iteration"],
#                                  q05=q_models["q05"]["best_iteration"],
#                                  q95=q_models["q95"]["best_iteration"]),
#             val_rmse=float(best["score"]),
#         )

#     def predict_insample(models, X_hist: pd.DataFrame, y_index: pd.Index):
#         is_idx = X_hist.index
#         pred_mean = pd.Series(np.nan, index=y_index, dtype=float)
#         pred_lo   = pd.Series(np.nan, index=y_index, dtype=float)
#         pred_up   = pd.Series(np.nan, index=y_index, dtype=float)

#         m_iter = models.get("best_iterations", {})
#         it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
#         it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
#         it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

#         pred_mean.loc[is_idx] = models["point"].predict(X_hist, num_iteration=it_point)
#         if "q05" in models and models["q05"] is not None:
#             pred_lo.loc[is_idx] = models["q05"].predict(X_hist, num_iteration=it_q05)
#         if "q95" in models and models["q95"] is not None:
#             pred_up.loc[is_idx] = models["q95"].predict(X_hist, num_iteration=it_q95)
#         return pred_mean, pred_lo, pred_up

#     def predict_recursive_future(models,
#                                  y_hist: pd.Series,
#                                  X_row: pd.Series,
#                                  steps: int,
#                                  seasonal: bool,
#                                  m: int):
#         fut_idx = infer_future_index(y_hist.index, steps)
#         y_ext = y_hist.copy()

#         # best-iteration lookup stays unchanged
#         m_iter = models.get("best_iterations", {})
#         it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
#         it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
#         it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

#         # capture the exact training columns to force alignment later
#         features_used = models.get("features_used")
#         if features_used is None and hasattr(models["point"], "feature_name_"):
#             # fallback to model’s stored feature names if available
#             features_used = list(models["point"].feature_name_)

#         mean_list, lo_list, up_list = [], [], []

#         for t in range(len(fut_idx)):
#             df_t = pd.DataFrame(index=[fut_idx[t]])

#             # use the same seasonal/lag rules as in build_design (strictly <, not <=)
#             base_lags = [1, 2, 3, 7, 14, 28]
#             if seasonal and m is not None and m > 1:
#                 base_lags += [m]
#                 if 2 * m < len(y_ext):  # mirror training condition
#                     base_lags += [2 * m]
#             lags = sorted({lag for lag in base_lags if lag < len(y_ext)})  # strictly <
#             for lag in lags:
#                 df_t[f"lag{lag}"] = y_ext.iloc[-lag]

#             # mirror rolling-window rules from training (strictly <, not <=)
#             roll_windows = [w for w in [7, 28, m] if isinstance(w, int) and 2 <= w < len(y_ext)]
#             for w in roll_windows:
#                 df_t[f"roll_mean_{w}"] = y_ext.iloc[-w:].mean()
#                 df_t[f"roll_std_{w}"] = y_ext.iloc[-w:].std()

#             # calendar features are deterministic from the target index
#             if isinstance(y_ext.index, pd.DatetimeIndex):
#                 d = fut_idx[t]
#                 dow, month = d.weekday(), d.month
#                 df_t["dow"] = dow
#                 df_t["month"] = month
#                 df_t["dow_sin"] = np.sin(2 * np.pi * (dow / 7))
#                 df_t["dow_cos"] = np.cos(2 * np.pi * (dow / 7))
#                 df_t["month_sin"] = np.sin(2 * np.pi * (month / 12))
#                 df_t["month_cos"] = np.cos(2 * np.pi * (month / 12))

#             # exogenous features get the same constant row as in training
#             if isinstance(X_row, pd.Series):
#                 for c, v in X_row.items():
#                     df_t[f"xf_{c}"] = v

#             # force the exact same columns and order as training; fill missing with zeros
#             if features_used is not None:
#                 df_t = df_t.reindex(columns=features_used, fill_value=0.0)

#             # handle the degenerate case where all features are NaN (shouldn’t happen after reindex)
#             if df_t.isna().all(axis=1).item():
#                 mean_list.append(np.nan)
#                 lo_list.append(np.nan)
#                 up_list.append(np.nan)
#                 continue

#             # predict with the same iterations that were early-stopped on
#             mean_hat = models["point"].predict(df_t, num_iteration=it_point)[0]
#             mean_list.append(mean_hat)

#             lo_hat = models["q05"].predict(df_t, num_iteration=it_q05)[0] if "q05" in models and models["q05"] is not None else np.nan
#             up_hat = models["q95"].predict(df_t, num_iteration=it_q95)[0] if "q95" in models and models["q95"] is not None else np.nan
#             lo_list.append(lo_hat)
#             up_list.append(up_hat)

#             # recursive update for next-step features
#             y_ext = pd.concat([y_ext, pd.Series([mean_hat], index=[fut_idx[t]])])

#         return fut_idx, np.array(mean_list), np.array(lo_list), np.array(up_list)

#     def assemble_df(y_index, fut_index, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up):
#         full_index = y_index.append(fut_index)
#         df = pd.DataFrame(index=full_index,
#                           columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                           dtype=object)
#         df.loc[y_index, 'is'] = is_mean.reindex(y_index).astype(float).values
#         if isinstance(is_lo, pd.Series):
#             df.loc[y_index, 'is_lower'] = is_lo.reindex(y_index).astype(float).values
#         else:
#             df.loc[y_index, 'is_lower'] = np.nan
#         if isinstance(is_up, pd.Series):
#             df.loc[y_index, 'is_upper'] = is_up.reindex(y_index).astype(float).values
#         else:
#             df.loc[y_index, 'is_upper'] = np.nan
#         df.loc[y_index, ['mean', 'lower', 'upper']] = np.nan

#         to_scalar = lambda v: None if pd.isna(v) else float(v)
#         df.loc[fut_index, 'mean'] = list(map(to_scalar, fc_mean))
#         df.loc[fut_index, 'lower'] = list(map(to_scalar, fc_lo))
#         df.loc[fut_index, 'upper'] = list(map(to_scalar, fc_up))
#         df.loc[fut_index, ['is', 'is_lower', 'is_upper']] = None
#         return df

#     def resolve_pretrained_for_series(ts_name: str):
#         if pretrained is None:
#             return None
#         if hasattr(pretrained, "predict"):
#             return {"point": pretrained}
#         if isinstance(pretrained, dict):
#             if "point" in pretrained or "q05" in pretrained or "q95" in pretrained:
#                 return pretrained
#             if ts_name in pretrained:
#                 return pretrained[ts_name]
#         return None

#     results = {}
#     for ts in Y.columns:
#         y = Y[ts].dropna()
#         if y.empty:
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": pd.DataFrame(columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper']),
#                 "model": None
#             }
#             continue

#         xrow = X_all.loc[ts] if ts in X_all.index else pd.Series(dtype=float)
#         X_hist, y_hist = build_design(y, xrow)

#         if len(X_hist) < 5:
#             fut_idx = infer_future_index(y.index, steps)
#             empty = pd.DataFrame(index=y.index.append(fut_idx),
#                                  columns=['is', 'is_lower', 'is_upper', 'mean', 'lower', 'upper'],
#                                  dtype=object)
#             empty.loc[y.index, ['mean', 'lower', 'upper']] = np.nan
#             empty.loc[fut_idx, ['is', 'is_lower', 'is_upper']] = None
#             results[ts] = {
#                 "model_key": f"LightGBM|{str(steps)}|{ts}",
#                 "forecast": empty,
#                 "model": None
#             }
#             continue

#         pretrained_bundle = resolve_pretrained_for_series(ts)
#         if pretrained_bundle is None or "point" not in pretrained_bundle:
#             X_tr, y_tr, X_va, y_va = time_split(X_hist, y_hist, val_frac=0.2)
#             models = fit_models(X_tr, y_tr, X_va, y_va, n_iter=20, seed=42)
#         else:
#             models = {
#                 "point": pretrained_bundle["point"],
#                 "q05": pretrained_bundle.get("q05"),
#                 "q95": pretrained_bundle.get("q95"),
#                 "params": getattr(pretrained_bundle.get("point"), "get_params", lambda: {})(),
#                 "best_iterations": {
#                     "point": getattr(pretrained_bundle["point"], "best_iteration_", None),
#                     "q05": getattr(pretrained_bundle.get("q05", None), "best_iteration_", None)
#                            if pretrained_bundle.get("q05") is not None else None,
#                     "q95": getattr(pretrained_bundle.get("q95", None), "best_iteration_", None)
#                            if pretrained_bundle.get("q95") is not None else None,
#                 },
#                 "val_rmse": np.nan,
#             }

#         is_mean, is_lo, is_up = predict_insample(models, X_hist, y.index)
#         fut_idx, fc_mean, fc_lo, fc_up = predict_recursive_future(models, y_hist, xrow, steps, seasonal, m)
#         df_fc = assemble_df(y.index, fut_idx, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up)

#         model_bundle = {
#             "point": models["point"],
#             "q05": models.get("q05"),
#             "q95": models.get("q95"),
#             "params": models.get("params"),
#             "best_iterations": models.get("best_iterations"),
#             "val_rmse": models.get("val_rmse"),
#             "features_used": list(X_hist.columns),
#         }

#         results[ts] = {
#             "model_key": f"LightGBM|{str(steps)}|{ts}",
#             "forecast": df_fc,
#             "model": model_bundle
#         }

#     return results