"""Utilities for AFMo (src/afmo/models.py)"""
from __future__ import annotations
import logging
logger = logging.getLogger(__name__)
import numpy as np
import pandas as pd
from typing import Dict
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA as SFAutoARIMA
import pmdarima as pm
try:
    # Naive is used as optional fallback if the StatsForecast version supports it
    from statsforecast.models import Naive
except Exception:
    Naive = None
# os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"
from joblib import Parallel, delayed
import threading
import time as _time
import inspect
import warnings
from contextlib import redirect_stderr
import io

# Shared state for progress logging (thread-safe)
_fc_progress_lock = threading.Lock()
_fc_progress_state = {}

from afmo.helpers import make_df_fc_meanfill, choose_d_and_D
# Import the central registry and expose a short alias `register`
from .core.registry import FC_MODELS, register_fc_model as register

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
                "Cannot infer frequency from DatetimeIndex. Set it via df.asfreq('D') (or true freq) before forecasting."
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

def compute_fcmodel(y: pd.Series, name, steps, **kwargs) -> dict:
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
    try:
        return compute_fcmodel(y, name, steps, **kwargs)
    except Exception as e:
        logger.warning(f"[FC] get_fc_result failed for {name}: {type(e).__name__}: {e}")
        return {}
    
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
        # print(f'AUTOARIMA exception for series {y.name}: {type(e).__name__}: {e}')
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
    """

    def _clean_series(s: pd.Series) -> pd.Series:
        s = pd.to_numeric(pd.Series(s, copy=False), errors="coerce")
        s = s.replace([np.inf, -np.inf], np.nan).astype(float)
        return s

    def _safe_future_index(base_idx: pd.Index, h_: int) -> pd.Index:
        try:
            return _make_future_index(base_idx, h_)
        except Exception:
            # conservative fallback
            if isinstance(base_idx, pd.RangeIndex) and len(base_idx) > 0:
                start = int(base_idx.stop)
                return pd.RangeIndex(start=start, stop=start + h_, step=1)
            return pd.RangeIndex(start=0, stop=h_, step=1)

    def _safe_assign(fc_df: pd.DataFrame, idx: pd.Index, col: str, vals) -> None:
        if col not in fc_df.columns:
            return
        idx_use = pd.Index(idx)
        if len(idx_use) == 0:
            return
        idx_use = idx_use[idx_use.isin(fc_df.index)]  # keeps order from idx
        if len(idx_use) == 0:
            return
        arr = np.asarray(vals, dtype=float).reshape(-1)
        n_ = min(len(idx_use), len(arr))
        if n_ <= 0:
            return
        fc_df.loc[idx_use[:n_], col] = arr[:n_]

    def _seasonal_naive_future(y_hist_clean: pd.Series, valid_idx_: pd.Index, h_: int, season_len_: int) -> np.ndarray:
        if h_ <= 0:
            return np.array([], dtype=float)

        src = y_hist_clean
        if valid_idx_ is not None and len(valid_idx_) > 0:
            src = y_hist_clean.reindex(valid_idx_)
        src = src.dropna()

        if src.empty:
            return np.zeros(h_, dtype=float)

        arr = src.to_numpy(dtype=float)
        if season_len_ > 1 and len(arr) >= season_len_:
            reps = int(np.ceil(h_ / season_len_))
            out = np.tile(arr[-season_len_:], reps)[:h_]
        else:
            out = np.full(h_, arr[-1], dtype=float)
        return out.astype(float)

    def _repair_fc_active_cells(
        fc_df: pd.DataFrame,
        y_hist_clean: pd.Series,
        idx_hist_: pd.Index,
        idx_fut_: pd.Index,
        valid_idx_: pd.Index,
        season_len_: int
    ) -> pd.DataFrame:
        cols = ["mean", "lower", "upper", "is", "is_lower", "is_upper"]
        fc_df = fc_df.copy()

        # ensure required columns exist
        for c in cols:
            if c not in fc_df.columns:
                fc_df[c] = np.nan
            fc_df[c] = pd.to_numeric(fc_df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

        fut_idx = pd.Index(idx_fut_)
        fut_idx = fut_idx[fut_idx.isin(fc_df.index)]

        is_idx = pd.Index(valid_idx_)
        is_idx = is_idx[is_idx.isin(fc_df.index)]

        # OOS: mean/lower/upper must be finite on future index
        if len(fut_idx) > 0:
            mean_f = fc_df.loc[fut_idx, "mean"]

            if mean_f.notna().any():
                mean_f = mean_f.interpolate(limit_direction="both").ffill().bfill()
            else:
                mean_f = pd.Series(
                    _seasonal_naive_future(y_hist_clean, valid_idx_, len(fut_idx), season_len_),
                    index=fut_idx,
                    dtype=float,
                )

            if mean_f.isna().any():
                mean_f = mean_f.fillna(
                    pd.Series(
                        _seasonal_naive_future(y_hist_clean, valid_idx_, len(fut_idx), season_len_),
                        index=fut_idx,
                        dtype=float,
                    )
                )
            fc_df.loc[fut_idx, "mean"] = mean_f.to_numpy()

            lower_f = fc_df.loc[fut_idx, "lower"].fillna(mean_f)
            upper_f = fc_df.loc[fut_idx, "upper"].fillna(mean_f)

            # final finite safety for OOS interval
            if lower_f.isna().any() or upper_f.isna().any():
                fb = pd.Series(
                    _seasonal_naive_future(y_hist_clean, valid_idx_, len(fut_idx), season_len_),
                    index=fut_idx,
                    dtype=float,
                )
                lower_f = lower_f.fillna(fb)
                upper_f = upper_f.fillna(fb)

            swap = lower_f > upper_f
            if swap.any():
                tmp = lower_f[swap].copy()
                lower_f.loc[swap] = upper_f.loc[swap]
                upper_f.loc[swap] = tmp

            fc_df.loc[fut_idx, "lower"] = lower_f.to_numpy()
            fc_df.loc[fut_idx, "upper"] = upper_f.to_numpy()

        # IS: is/is_lower/is_upper must be finite on fitted valid index
        if len(is_idx) > 0:
            is_s = fc_df.loc[is_idx, "is"]
            y_ref = y_hist_clean.reindex(is_idx)

            if is_s.notna().any():
                is_s = is_s.interpolate(limit_direction="both")
            is_s = is_s.fillna(y_ref)
            is_s = is_s.interpolate(limit_direction="both").ffill().bfill()

            if is_s.isna().any():
                src = y_hist_clean.dropna()
                const = float(src.iloc[-1]) if not src.empty else 0.0
                is_s = is_s.fillna(const)

            fc_df.loc[is_idx, "is"] = is_s.to_numpy()

            is_l = fc_df.loc[is_idx, "is_lower"].fillna(is_s)
            is_u = fc_df.loc[is_idx, "is_upper"].fillna(is_s)

            swap_is = is_l > is_u
            if swap_is.any():
                tmp = is_l[swap_is].copy()
                is_l.loc[swap_is] = is_u.loc[swap_is]
                is_u.loc[swap_is] = tmp

            fc_df.loc[is_idx, "is_lower"] = is_l.to_numpy()
            fc_df.loc[is_idx, "is_upper"] = is_u.to_numpy()

        return fc_df

    # fallback to single-series implementation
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

    # robust horizon
    try:
        h = int(steps)
    except Exception:
        h = 0
    h = max(h, 0)

    panel_parts = []
    series_lengths: Dict[str, int] = {}
    series_valid_index: Dict[str, pd.Index] = {}
    series_clean: Dict[str, pd.Series] = {}

    season_len = int(m) if seasonal else 1
    season_len = max(season_len, 1)

    def _fallback_result(name: str, y: pd.Series) -> dict:
        idx_hist = y.index
        valid_idx = series_valid_index.get(name, idx_hist)
        base_for_future = valid_idx if len(valid_idx) > 0 else idx_hist
        idx_fut = _safe_future_index(base_for_future, h)
        full_index = idx_hist.union(idx_fut)

        try:
            fc_fb = make_df_fc_meanfill(y, h)
            if not isinstance(fc_fb, pd.DataFrame):
                raise TypeError("make_df_fc_meanfill did not return DataFrame")
            fc_fb = fc_fb.reindex(full_index)
        except Exception:
            fc_fb = pd.DataFrame(
                index=full_index,
                columns=["mean", "lower", "upper", "is", "is_lower", "is_upper"],
                dtype=float,
            )

        y_clean = series_clean.get(name, _clean_series(y))
        fc_fb = _repair_fc_active_cells(
            fc_df=fc_fb,
            y_hist_clean=y_clean,
            idx_hist_=idx_hist,
            idx_fut_=idx_fut,
            valid_idx_=valid_idx,
            season_len_=season_len,
        )

        return {
            "model_key": f"AUTOARIMA|{str(steps)}|{name}",
            "forecast": fc_fb,
            "model": None,
        }

    def _sanitize_single_result(name: str, y: pd.Series, entry: dict) -> dict:
        if not isinstance(entry, dict):
            return _fallback_result(name, y)

        fc0 = entry.get("forecast")
        if not isinstance(fc0, pd.DataFrame):
            return _fallback_result(name, y)

        idx_hist = y.index
        valid_idx = series_valid_index.get(name, idx_hist)
        base_for_future = valid_idx if len(valid_idx) > 0 else idx_hist
        idx_fut = _safe_future_index(base_for_future, h)
        full_index = idx_hist.union(idx_fut)

        fc0 = fc0.reindex(full_index)

        y_clean = series_clean.get(name, _clean_series(y))
        fc0 = _repair_fc_active_cells(
            fc_df=fc0,
            y_hist_clean=y_clean,
            idx_hist_=idx_hist,
            idx_fut_=idx_fut,
            valid_idx_=valid_idx,
            season_len_=season_len,
        )

        out = dict(entry)
        out["model_key"] = out.get("model_key", f"AUTOARIMA|{str(steps)}|{name}")
        out["forecast"] = fc0
        out["model"] = None
        return out

    for name, y in Y.items():
        # Ensure a clean float Series
        y_series = _clean_series(y)
        series_clean[name] = y_series

        # Trim leading and trailing NaNs for ARIMA fitting
        first = y_series.first_valid_index()
        last = y_series.last_valid_index()

        if first is not None and last is not None:
            y_valid = y_series.loc[first:last]
        else:
            y_valid = y_series

        # Interpolate internal gaps for robust fitting
        y_valid_fit = y_valid.interpolate(limit_direction="both").ffill().bfill()

        if y_valid_fit.empty or not np.isfinite(y_valid_fit.to_numpy()).any():
            series_lengths[name] = 0
            continue

        # Remember which original timestamps belong to the valid segment
        series_valid_index[name] = y_valid_fit.index

        arr = y_valid_fit.to_numpy(dtype=float)
        n = len(arr)
        if n == 0 or not np.isfinite(arr).any():
            series_lengths[name] = 0
            continue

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
            results[name] = _fallback_result(name, y)
        return results

    df_sf = pd.concat(panel_parts, ignore_index=True)

    max_series_len = max(series_lengths.values()) if series_lengths else 0
    is_long = max_series_len > 100

    autoarima_sig = inspect.signature(SFAutoARIMA)
    arima_kwargs = {}

    # Seasonality / season length
    if "season_length" in autoarima_sig.parameters:
        arima_kwargs["season_length"] = season_len
    elif "sp" in autoarima_sig.parameters:
        arima_kwargs["sp"] = season_len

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
    if "fallback_model" in sf_sig.parameters and Naive is not None and season_len > 1:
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
            # Try single-series first; robust fallback per series.
            results = {}
            for name, y in Y.items():
                used_single = False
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
                        results[name] = _sanitize_single_result(name, y, single_res[name])
                        used_single = True
                except Exception:
                    used_single = False

                if not used_single:
                    results[name] = _fallback_result(name, y)

            return results

    model_cols = [c for c in fcst_df.columns if c not in ("unique_id", "ds")]
    if not model_cols:
        # No model columns from panel run -> single-series fallback per series.
        results = {}
        for name, y in Y.items():
            used_single = False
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
                    results[name] = _sanitize_single_result(name, y, single_res[name])
                    used_single = True
            except Exception:
                used_single = False

            if not used_single:
                results[name] = _fallback_result(name, y)

        return results

    main_col = model_cols[0]
    lower_col = f"{main_col}-lo-95"
    upper_col = f"{main_col}-hi-95"

    for name, y in Y.items():
        idx_hist = y.index
        valid_idx = series_valid_index.get(name, idx_hist)

        # Build future index based on the last valid (fitted) timestamp
        base_for_future = valid_idx if len(valid_idx) > 0 else idx_hist
        idx_fut = _safe_future_index(base_for_future, h)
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
                _safe_assign(fc, idx_fut, "mean", df_oos[main_col].to_numpy())
            if lower_col in df_oos.columns:
                _safe_assign(fc, idx_fut, "lower", df_oos[lower_col].to_numpy())
            if upper_col in df_oos.columns:
                _safe_assign(fc, idx_fut, "upper", df_oos[upper_col].to_numpy())

        # In-sample fitted values (only for the non-NaN segment used in fitting)
        df_is = insample_df[insample_df["unique_id"] == name].copy()
        if not df_is.empty and main_col in df_is.columns:
            df_is = df_is.sort_values("ds")

            is_vals = df_is[main_col].to_numpy()
            if len(is_vals) >= len(valid_idx):
                is_vals = is_vals[-len(valid_idx):]
            _safe_assign(fc, valid_idx, "is", is_vals)

            if lower_col in df_is.columns:
                is_lower_vals = df_is[lower_col].to_numpy()
                if len(is_lower_vals) >= len(valid_idx):
                    is_lower_vals = is_lower_vals[-len(valid_idx):]
                _safe_assign(fc, valid_idx, "is_lower", is_lower_vals)

            if upper_col in df_is.columns:
                is_upper_vals = df_is[upper_col].to_numpy()
                if len(is_upper_vals) >= len(valid_idx):
                    is_upper_vals = is_upper_vals[-len(valid_idx):]
                _safe_assign(fc, valid_idx, "is_upper", is_upper_vals)

        # Robust repair only in active regions (structural NaNs remain untouched)
        y_clean = series_clean.get(name, _clean_series(y))
        fc = _repair_fc_active_cells(
            fc_df=fc,
            y_hist_clean=y_clean,
            idx_hist_=idx_hist,
            idx_fut_=idx_fut,
            valid_idx_=valid_idx,
            season_len_=season_len,
        )

        key = f"AUTOARIMA|{str(steps)}|{name}"
        results[name] = {"model_key": key, "forecast": fc, "model": None}

    return results

@register
def ARIMA(y: pd.Series,
          steps=12,
          order=(1, 1, 1),
          seasonal_order=(0, 0, 0, 0),  # unused for plain ARIMA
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
    """
    LightGBM forecasting with point + quantile models and interval post-processing.
    """
    try:
        import lightgbm as lgb
        from lightgbm import LGBMRegressor
    except Exception as e:
        raise ImportError("LightGBM is not installed. Please run `pip install lightgbm`.") from e

    import re

    warnings.filterwarnings(
        "ignore",
        message=".*Only training set found, disabling early stopping.*",
        category=UserWarning,
    )

    # Also accept synonyms forwarded via kwargs
    if pretrained is None:
        try:
            pretrained = kwargs.get("pretrained")
        except Exception:
            pass

    # Restore previous meta-feature pipeline (no `meta` input needed)
    from .helpers import prep_X  # expects prep_X(Y)[3] -> DataFrame(index=series)

    if isinstance(Y, pd.Series):
        Y = Y.to_frame()

    steps = int(steps)

    # ----------------------------
    # HPO config
    # ----------------------------
    hpo_n_iter = int(kwargs.get("hpo_n_iter", 20))                    # random search iterations
    hpo_n_windows = int(kwargs.get("hpo_n_windows", 5))               # rolling-origin windows
    hpo_val_frac = float(kwargs.get("hpo_val_frac", 0.2))             # validation fraction by unique time points
    hpo_min_train_frac = float(kwargs.get("hpo_min_train_frac", 0.6)) # long train windows for short series
    hpo_seed = int(kwargs.get("hpo_seed", 42))
    hpo_stopping_rounds = int(kwargs.get("hpo_stopping_rounds", 200))
    hpo_n_estimators = int(kwargs.get("hpo_n_estimators", 5000))

    # Interval pipeline config
    interval_pipeline = bool(kwargs.get("interval_pipeline", True))
    interval_alpha_low = float(kwargs.get("interval_alpha_low", 0.025))
    interval_alpha_up = float(kwargs.get("interval_alpha_up", 0.975))
    interval_coverage = max(1e-6, min(0.999999, interval_alpha_up - interval_alpha_low))
    interval_alpha = 1.0 - interval_coverage
    interval_calib_horizon = int(kwargs.get("interval_calib_horizon", max(steps, 26)))
    interval_calib_max_anchors_per_series = int(kwargs.get("interval_calib_max_anchors_per_series", 6))
    interval_calib_min_samples_per_h = int(kwargs.get("interval_calib_min_samples_per_h", 20))
    interval_use_cqr_radius = bool(kwargs.get("interval_use_cqr_radius", True))
    interval_enforce_monotone_halfwidth = bool(kwargs.get("interval_enforce_monotone_halfwidth", True))

    # Robustness / behavior toggles
    # Meta features are used again (xf_*).
    use_series_meta_features = bool(kwargs.get("use_series_meta_features", True))

    # Per-series target scaling to reduce scale dominance in pooled training.
    target_scaling_method = str(kwargs.get("target_scaling_method", "median_abs"))  # "median_abs" | "mean_abs"
    target_scaling_eps = float(kwargs.get("target_scaling_eps", 1e-6))

    # Propagate quantile paths recursively.
    interval_propagate_quantile_paths = bool(kwargs.get("interval_propagate_quantile_paths", True))

    # hard cap for interval width relative to historical range
    clip_interval_to_hist_range = bool(kwargs.get("clip_interval_to_hist_range", True))

    # robust range definition for interval width cap
    clip_interval_q_low = float(kwargs.get("clip_interval_q_low", 0.025))
    clip_interval_q_high = float(kwargs.get("clip_interval_q_high", 0.975))
    clip_interval_range_factor = float(kwargs.get("clip_interval_range_factor", 1.5))

    # Fixed cluster size requested by user
    #fixed_cluster_size = 5
    if len(Y.columns) < 350:
        fixed_cluster_size = 13
    else:
        fixed_cluster_size = 40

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

    # Helpers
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

    # Robust per-series scaling (fit/predict in scaled space, denormalize at the end).
    def _compute_scale(y: pd.Series) -> float:
        try:
            arr = np.asarray(y.to_numpy(dtype=float, copy=False), dtype=float)
        except Exception:
            arr = np.asarray(y, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return 1.0
        if target_scaling_method.lower() == "mean_abs":
            s = float(np.mean(np.abs(arr)))
        else:
            s = float(np.median(np.abs(arr)))
        if (not np.isfinite(s)) or (s < float(target_scaling_eps)):
            return 1.0
        return s

    def _scale_series(y: pd.Series, scale: float) -> pd.Series:
        sc = float(scale) if (scale is not None and np.isfinite(scale) and scale > 0) else 1.0
        return y.astype(float) / sc

    def _descale_array(a: np.ndarray, scale: float) -> np.ndarray:
        sc = float(scale) if (scale is not None and np.isfinite(scale) and scale > 0) else 1.0
        return np.asarray(a, dtype=float) * sc


    def _hist_range(y_raw: pd.Series, q_low: float, q_high: float, factor: float) -> float:
        """Robust historical range: (p_high - p_low) * factor, ignoring NaNs/inf."""
        try:
            arr = np.asarray(y_raw.to_numpy(dtype=float, copy=False), dtype=float)
        except Exception:
            arr = np.asarray(y_raw, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return float("nan")

        q_low = float(np.clip(q_low, 0.0, 1.0))
        q_high = float(np.clip(q_high, 0.0, 1.0))
        if q_high <= q_low:
            q_low, q_high = 0.025, 0.975

        lo = float(np.quantile(arr, q_low))
        hi = float(np.quantile(arr, q_high))
        r = (hi - lo) * float(factor)
        if not np.isfinite(r) or r <= 0.0:
            return float("nan")
        return float(r)

    def _clip_interval_width(mean, lo, up, width_cap: float):
        """
        Clip interval width to at most `width_cap` while keeping the center at `mean`.
        Supports numpy arrays and pandas Series (returns the same container types).
        """
        if width_cap is None or (not np.isfinite(width_cap)) or float(width_cap) <= 0.0:
            return lo, up

        mean_a = mean.to_numpy(dtype=float) if isinstance(mean, pd.Series) else np.asarray(mean, dtype=float)
        lo_a = lo.to_numpy(dtype=float) if isinstance(lo, pd.Series) else np.asarray(lo, dtype=float)
        up_a = up.to_numpy(dtype=float) if isinstance(up, pd.Series) else np.asarray(up, dtype=float)

        width = up_a - lo_a
        msk = np.isfinite(mean_a) & np.isfinite(lo_a) & np.isfinite(up_a) & (width > float(width_cap))
        if not np.any(msk):
            return lo, up

        half = float(width_cap) / 2.0
        lo_new = lo_a.copy()
        up_new = up_a.copy()
        lo_new[msk] = mean_a[msk] - half
        up_new[msk] = mean_a[msk] + half

        if isinstance(lo, pd.Series):
            lo_out = pd.Series(lo_new, index=lo.index, dtype=float)
        else:
            lo_out = lo_new
        if isinstance(up, pd.Series):
            up_out = pd.Series(up_new, index=up.index, dtype=float)
        else:
            up_out = up_new

        return lo_out, up_out


    def _feature_spec(y_len: int) -> tuple[list[int], list[int]]:
        # Central feature spec so training and recursive prediction match exactly.
        base_lags = [1, 2, 3, 4, 8, 13, 26]
        if seasonal and m is not None and m > 1:
            base_lags += [m]
            if 2 * m < int(y_len):
                base_lags += [2 * m]

        lags = sorted({lag for lag in base_lags if lag < int(y_len)})
        roll_windows = [w for w in [4, 13, 26, m] if isinstance(w, int) and 2 <= w < int(y_len)]
        return lags, roll_windows

    def build_design(y: pd.Series, xrow: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
        df = pd.DataFrame(index=y.index)

        lags, roll_windows = _feature_spec(len(y))
        for lag in lags:
            df[f"lag{lag}"] = y.shift(lag)

        s = y.shift(1)  # avoid leakage
        for w in roll_windows:
            df[f"roll_mean_{w}"] = s.rolling(w).mean()
            df[f"roll_std_{w}"] = s.rolling(w).std()

        if isinstance(y.index, pd.DatetimeIndex):
            di = y.index
            iso = di.isocalendar()
            woy = iso.week.astype(int)
            year = iso.year.astype(int)

            df["woy"] = woy
            df["woy_sin"] = np.sin(2 * np.pi * (df["woy"] / 52.0))
            df["woy_cos"] = np.cos(2 * np.pi * (df["woy"] / 52.0))
            df["year"] = year
            df["week_anchor_dow"] = di.weekday

        # Meta features re-enabled (xf_*)
        if use_series_meta_features and isinstance(xrow, pd.Series):
            for c, v in xrow.items():
                df[f"xf_{c}"] = v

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

    def _sorted_unique_times(idx: pd.Index) -> pd.Index:
        try:
            u = idx.unique()
        except Exception:
            u = pd.Index(pd.unique(idx))
        try:
            return u.sort_values()
        except Exception:
            return pd.Index(sorted(list(u)))

    def _rolling_origin_cuts(times: pd.Index, n_windows: int, val_frac: float, min_train_frac: float) -> tuple[list[int], int]:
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
        msk = np.isfinite(y_true) & np.isfinite(y_pred)
        if not msk.any():
            return float("inf")
        err = y_true[msk] - y_pred[msk]
        return float(np.sqrt(np.mean(err * err)))

    def _build_fixed_clusters(X_meta: pd.DataFrame, k_fixed: int = 5, seed: int = 42) -> pd.Series:
        if not isinstance(X_meta, pd.DataFrame) or len(X_meta.index) == 0:
            return pd.Series(dtype=int)

        n_ser = int(len(X_meta.index))
        if n_ser < k_fixed:
            return pd.Series(0, index=X_meta.index, dtype=int)

        try:
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=int(k_fixed), random_state=seed, n_init="auto")
            labels = km.fit_predict(X_meta.values)
            return pd.Series(labels.astype(int), index=X_meta.index, dtype=int)
        except Exception:
            return pd.Series(0, index=X_meta.index, dtype=int)

    def _safe_quantile(values, q: float, default: float = 0.0) -> float:
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return float(default)
        return float(np.quantile(arr, q))

    def _expand_vector(vec, n: int, default: float = 0.0) -> np.ndarray:
        arr = np.asarray(vec if vec is not None else [], dtype=float)
        if n <= 0:
            return np.zeros(0, dtype=float)
        if arr.size == 0:
            return np.full(n, float(default), dtype=float)
        if arr.size >= n:
            return arr[:n].astype(float)
        return np.concatenate([arr.astype(float), np.repeat(float(arr[-1]), n - arr.size)])

    def _compute_anchor_positions(n_obs: int, horizon: int, max_anchors: int) -> list[int]:
        n_obs = int(n_obs)
        horizon = int(horizon)
        max_anchors = max(1, int(max_anchors))

        latest_anchor = n_obs - horizon - 1
        if latest_anchor < 8:
            return []

        earliest_anchor = max(8, int(np.floor(n_obs * 0.5)))
        if earliest_anchor > latest_anchor:
            earliest_anchor = latest_anchor

        if max_anchors == 1:
            return [int(latest_anchor)]

        raw = np.linspace(earliest_anchor, latest_anchor, num=max_anchors)
        anchors = sorted(set(int(round(v)) for v in raw))
        anchors = [a for a in anchors if 8 <= a <= latest_anchor]
        if not anchors:
            anchors = [int(latest_anchor)]
        return anchors

    def fit_models(X_full: pd.DataFrame,
                   y_full: pd.Series,
                   n_iter: int = 20,
                   seed: int = 42,
                   n_windows: int = 5,
                   val_frac: float = 0.2,
                   min_train_frac: float = 0.6):
        rng = np.random.default_rng(seed)

        if X_full is None or len(X_full) == 0 or y_full is None or len(y_full) == 0:
            return None

        if not isinstance(y_full, pd.Series):
            y_full = pd.Series(np.asarray(y_full, dtype=float), index=X_full.index)
        else:
            if len(y_full) != len(X_full):
                y_full = pd.Series(np.asarray(y_full.to_numpy(), dtype=float), index=X_full.index)

        times = _sorted_unique_times(X_full.index)
        cut_positions, val_len = _rolling_origin_cuts(times, n_windows=n_windows, val_frac=val_frac, min_train_frac=min_train_frac)

        best = dict(score=float("inf"), params=None)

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

                use_train_as_valid = (len(X_va) < 5)

                base = dict(objective="regression", metric="rmse", verbose=-1, **params)
                mdl = LGBMRegressor(**base, n_estimators=hpo_n_estimators, random_state=seed)

                eval_set = [(X_tr, y_tr)] if use_train_as_valid else [(X_va, y_va)]
                mdl.fit(
                    X_tr, y_tr,
                    eval_set=eval_set,
                    eval_metric="rmse",
                    categorical_feature="auto",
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
            categorical_feature="auto",
            callbacks=[
                lgb.early_stopping(stopping_rounds=hpo_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

        if use_train_as_valid:
            y_hat = point.predict(X_tr, num_iteration=getattr(point, "best_iteration_", None))
            val_rmse = _rmse(y_tr.to_numpy(), y_hat)
        else:
            y_hat = point.predict(X_va, num_iteration=getattr(point, "best_iteration_", None))
            val_rmse = _rmse(y_va.to_numpy(), y_hat)

        q_models = {}
        for q, key in [(interval_alpha_low, "q05"), (interval_alpha_up, "q95")]:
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
                categorical_feature="auto",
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
            final_split=dict(
                train_times=list(train_times),
                val_times=list(val_times),
                val_len=int(val_len),
            ),
            scaling=dict(method=target_scaling_method, eps=float(target_scaling_eps)),
            interval_propagate_quantile_paths=bool(interval_propagate_quantile_paths),
        )

    def predict_insample(models, X_hist: pd.DataFrame, y_index: pd.Index):
        is_idx = X_hist.index
        pred_mean = pd.Series(np.nan, index=y_index, dtype=float)
        pred_lo   = pd.Series(np.nan, index=y_index, dtype=float)
        pred_up   = pd.Series(np.nan, index=y_index, dtype=float)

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

    def _one_step_features(y_ext: pd.Series, next_time, xrow: pd.Series, features_used: list[str] | None):
        df_t = pd.DataFrame(index=[next_time])

        lags, roll_windows = _feature_spec(len(y_ext))
        for lag in lags:
            df_t[f"lag{lag}"] = float(y_ext.iloc[-lag])

        for w in roll_windows:
            tail = y_ext.iloc[-w:]
            df_t[f"roll_mean_{w}"] = float(tail.mean())
            df_t[f"roll_std_{w}"] = float(tail.std())

        if isinstance(y_ext.index, pd.DatetimeIndex):
            d = pd.Timestamp(next_time)
            iso = d.isocalendar()
            woy = int(iso.week)
            year = int(iso.year)
            df_t["woy"] = woy
            df_t["woy_sin"] = np.sin(2 * np.pi * (woy / 52.0))
            df_t["woy_cos"] = np.cos(2 * np.pi * (woy / 52.0))
            df_t["year"] = year
            df_t["week_anchor_dow"] = int(d.weekday())

        if use_series_meta_features and isinstance(xrow, pd.Series):
            for c, v in xrow.items():
                df_t[f"xf_{c}"] = v

        if features_used is not None:
            df_t = df_t.reindex(columns=features_used, fill_value=0.0)

        return df_t

    def predict_recursive_future(models, y_hist: pd.Series, X_row: pd.Series, steps: int, seasonal: bool, m: int):
        fut_idx = infer_future_index(y_hist.index, steps)

        y_ext_mean = y_hist.copy()
        y_ext_lo = y_hist.copy()
        y_ext_up = y_hist.copy()

        m_iter = models.get("best_iterations", {})
        it_point = m_iter.get("point", getattr(models["point"], "best_iteration_", None))
        it_q05   = m_iter.get("q05",   getattr(models.get("q05", None), "best_iteration_", None))
        it_q95   = m_iter.get("q95",   getattr(models.get("q95", None), "best_iteration_", None))

        features_used = models.get("features_used")
        if features_used is None and hasattr(models["point"], "feature_name_"):
            features_used = list(models["point"].feature_name_)

        mean_list, lo_list, up_list = [], [], []

        for t in range(len(fut_idx)):
            nxt = fut_idx[t]

            df_mean = _one_step_features(y_ext_mean, nxt, X_row, features_used)
            if df_mean.isna().all(axis=1).item():
                mean_hat = np.nan
            else:
                mean_hat = models["point"].predict(df_mean, num_iteration=it_point)[0]
            mean_list.append(mean_hat)

            if interval_propagate_quantile_paths:
                df_lo = _one_step_features(y_ext_lo, nxt, X_row, features_used)
                df_up = _one_step_features(y_ext_up, nxt, X_row, features_used)
            else:
                df_lo = df_mean
                df_up = df_mean

            if "q05" in models and models.get("q05", None) is not None and (not df_lo.isna().all(axis=1).item()):
                lo_hat = models["q05"].predict(df_lo, num_iteration=it_q05)[0]
            else:
                lo_hat = np.nan

            if "q95" in models and models.get("q95", None) is not None and (not df_up.isna().all(axis=1).item()):
                up_hat = models["q95"].predict(df_up, num_iteration=it_q95)[0]
            else:
                up_hat = np.nan

            lo_list.append(lo_hat)
            up_list.append(up_hat)

            if np.isfinite(mean_hat):
                y_ext_mean = pd.concat([y_ext_mean, pd.Series([float(mean_hat)], index=[nxt])])
            else:
                y_ext_mean = pd.concat([y_ext_mean, pd.Series([float(y_ext_mean.iloc[-1])], index=[nxt])])

            if interval_propagate_quantile_paths:
                if np.isfinite(lo_hat):
                    y_ext_lo = pd.concat([y_ext_lo, pd.Series([float(lo_hat)], index=[nxt])])
                elif np.isfinite(mean_hat):
                    y_ext_lo = pd.concat([y_ext_lo, pd.Series([float(mean_hat)], index=[nxt])])
                else:
                    y_ext_lo = pd.concat([y_ext_lo, pd.Series([float(y_ext_lo.iloc[-1])], index=[nxt])])

                if np.isfinite(up_hat):
                    y_ext_up = pd.concat([y_ext_up, pd.Series([float(up_hat)], index=[nxt])])
                elif np.isfinite(mean_hat):
                    y_ext_up = pd.concat([y_ext_up, pd.Series([float(mean_hat)], index=[nxt])])
                else:
                    y_ext_up = pd.concat([y_ext_up, pd.Series([float(y_ext_up.iloc[-1])], index=[nxt])])
            else:
                y_ext_lo = y_ext_mean
                y_ext_up = y_ext_mean

        return fut_idx, np.array(mean_list, dtype=float), np.array(lo_list, dtype=float), np.array(up_list, dtype=float)

    def _build_interval_calibration(models, series_names: list[str], Y_grp: pd.DataFrame, X_all: pd.DataFrame, horizon: int):
        if not interval_pipeline:
            return None
        if models is None or models.get("point", None) is None:
            return None
        if horizon <= 0:
            return None

        h = int(horizon)
        err_lo = [[] for _ in range(h)]
        err_up = [[] for _ in range(h)]
        nc_s   = [[] for _ in range(h)]

        final_split = models.get("final_split", None)
        train_times_idx = None
        val_times_idx = None
        if isinstance(final_split, dict):
            try:
                train_times_idx = pd.Index(final_split.get("train_times", []))
                val_times_idx = pd.Index(final_split.get("val_times", []))
            except Exception:
                train_times_idx = None
                val_times_idx = None

        for ts in series_names:
            if ts not in Y_grp.columns:
                continue
            y_full_raw = Y_grp[ts].dropna()
            if len(y_full_raw) < max(12, h + 6):
                continue

            if train_times_idx is not None and len(train_times_idx) > 0:
                y_train_part = y_full_raw.loc[y_full_raw.index.isin(train_times_idx)]
                scale_ts = _compute_scale(y_train_part if len(y_train_part) > 0 else y_full_raw)
            else:
                scale_ts = _compute_scale(y_full_raw)
            y_full = _scale_series(y_full_raw, scale_ts)

            xrow = X_all.loc[ts] if ts in X_all.index else pd.Series(dtype=float)

            anchors = []

            if train_times_idx is not None and val_times_idx is not None and len(val_times_idx) > 0:
                idx = y_full.index
                train_pos = np.where(idx.isin(train_times_idx))[0]
                if train_pos.size > 0:
                    candidates = []
                    for a in train_pos:
                        y_true_slice = y_full.iloc[a + 1:a + 1 + h]
                        if len(y_true_slice) == 0:
                            continue
                        ok = 0
                        for tstamp in y_true_slice.index:
                            if tstamp in val_times_idx:
                                ok += 1
                            else:
                                break
                        if ok > 0:
                            candidates.append(int(a))
                    if candidates:
                        anchors = candidates[-int(interval_calib_max_anchors_per_series):]

            if not anchors:
                anchors = _compute_anchor_positions(len(y_full), h, interval_calib_max_anchors_per_series)

            if not anchors:
                continue

            for a in anchors:
                y_hist = y_full.iloc[:a + 1]
                y_true_full = y_full.iloc[a + 1:a + 1 + h]
                h_eff = int(len(y_true_full))
                if h_eff <= 0:
                    continue

                if val_times_idx is not None and len(val_times_idx) > 0:
                    ok = 0
                    for tstamp in y_true_full.index:
                        if tstamp in val_times_idx:
                            ok += 1
                        else:
                            break
                    if ok <= 0:
                        continue
                    y_true = y_true_full.iloc[:ok]
                    h_eff = int(len(y_true))
                else:
                    y_true = y_true_full

                _, _, lo_hat, up_hat = predict_recursive_future(models=models, y_hist=y_hist, X_row=xrow, steps=h_eff, seasonal=seasonal, m=m)

                for k in range(h_eff):
                    yt = float(y_true.iloc[k]) if np.isfinite(y_true.iloc[k]) else np.nan
                    lq = float(lo_hat[k]) if np.isfinite(lo_hat[k]) else np.nan
                    uq = float(up_hat[k]) if np.isfinite(up_hat[k]) else np.nan
                    if not (np.isfinite(yt) and np.isfinite(lq) and np.isfinite(uq)):
                        continue
                    if lq > uq:
                        lq, uq = uq, lq
                    err_lo[k].append(yt - lq)
                    err_up[k].append(yt - uq)
                    nc_s[k].append(max(lq - yt, yt - uq, 0.0))

        flat_err_lo = [v for arr in err_lo for v in arr]
        flat_err_up = [v for arr in err_up for v in arr]
        flat_nc_s = [v for arr in nc_s for v in arr]

        global_corr_lo = _safe_quantile(flat_err_lo, interval_alpha_low, default=0.0)
        global_corr_up = _safe_quantile(flat_err_up, interval_alpha_up, default=0.0)
        global_radius = _safe_quantile(flat_nc_s, 1.0 - interval_alpha, default=0.0) if interval_use_cqr_radius else 0.0

        corr_lo = np.zeros(h, dtype=float)
        corr_up = np.zeros(h, dtype=float)
        cqr_radius = np.zeros(h, dtype=float)
        n_h = np.zeros(h, dtype=int)

        for k in range(h):
            n_h[k] = int(min(len(err_lo[k]), len(err_up[k])))

            corr_lo[k] = _safe_quantile(err_lo[k], interval_alpha_low, default=global_corr_lo) if len(err_lo[k]) >= interval_calib_min_samples_per_h else global_corr_lo
            corr_up[k] = _safe_quantile(err_up[k], interval_alpha_up, default=global_corr_up) if len(err_up[k]) >= interval_calib_min_samples_per_h else global_corr_up

            if interval_use_cqr_radius:
                cqr_radius[k] = _safe_quantile(nc_s[k], 1.0 - interval_alpha, default=global_radius) if len(nc_s[k]) >= interval_calib_min_samples_per_h else global_radius
            else:
                cqr_radius[k] = 0.0

        return {
            "horizon": h,
            "alpha_low": float(interval_alpha_low),
            "alpha_up": float(interval_alpha_up),
            "coverage": float(interval_coverage),
            "corr_lo": corr_lo.tolist(),
            "corr_up": corr_up.tolist(),
            "cqr_radius": cqr_radius.tolist(),
            "sample_count": n_h.tolist(),
            "calib_source": "final_holdout_split" if (val_times_idx is not None and len(val_times_idx) > 0) else "anchor_fallback",
        }

    def _apply_interval_pipeline(fc_mean: np.ndarray, fc_lo: np.ndarray, fc_up: np.ndarray, interval_calibration: dict | None):
        mean = np.asarray(fc_mean, dtype=float).copy()
        lo = np.asarray(fc_lo, dtype=float).copy()
        up = np.asarray(fc_up, dtype=float).copy()

        n = len(mean)
        if n == 0:
            return mean, lo, up

        if interval_calibration is not None and isinstance(interval_calibration, dict):
            corr_lo = _expand_vector(interval_calibration.get("corr_lo"), n, default=0.0)
            corr_up = _expand_vector(interval_calibration.get("corr_up"), n, default=0.0)
            cqr_radius = _expand_vector(interval_calibration.get("cqr_radius"), n, default=0.0)

            lo = lo + corr_lo
            up = up + corr_up

            if interval_use_cqr_radius:
                rad = np.maximum(0.0, cqr_radius)
                lo = lo - rad
                up = up + rad

        swap_mask = np.isfinite(lo) & np.isfinite(up) & (lo > up)
        if np.any(swap_mask):
            lo_tmp = lo.copy()
            lo[swap_mask] = up[swap_mask]
            up[swap_mask] = lo_tmp[swap_mask]

        m1 = np.isfinite(mean) & np.isfinite(lo)
        lo[m1] = np.minimum(lo[m1], mean[m1])
        m2 = np.isfinite(mean) & np.isfinite(up)
        up[m2] = np.maximum(up[m2], mean[m2])

        if interval_enforce_monotone_halfwidth:
            valid = np.isfinite(mean) & np.isfinite(lo) & np.isfinite(up)
            if np.any(valid):
                hw = np.maximum(mean - lo, up - mean)
                hw_mon = hw.copy()
                last = 0.0
                for i in range(n):
                    if np.isfinite(hw_mon[i]):
                        last = max(last, float(hw_mon[i]))
                        hw_mon[i] = last
                idx = np.where(valid)[0]
                lo[idx] = mean[idx] - hw_mon[idx]
                up[idx] = mean[idx] + hw_mon[idx]

        return mean, lo, up

    def assemble_df(y_index, fut_index, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up):
        full_index = y_index.append(fut_index)
        df = pd.DataFrame(index=full_index, columns=["is", "is_lower", "is_upper", "mean", "lower", "upper"], dtype=object)

        df.loc[y_index, "is"] = is_mean.reindex(y_index).astype(float).values
        df.loc[y_index, "is_lower"] = is_lo.reindex(y_index).astype(float).values if isinstance(is_lo, pd.Series) else np.nan
        df.loc[y_index, "is_upper"] = is_up.reindex(y_index).astype(float).values if isinstance(is_up, pd.Series) else np.nan
        df.loc[y_index, ["mean", "lower", "upper"]] = np.nan

        to_scalar = lambda v: None if pd.isna(v) else float(v)
        df.loc[fut_index, "mean"] = list(map(to_scalar, fc_mean))
        df.loc[fut_index, "lower"] = list(map(to_scalar, fc_lo))
        df.loc[fut_index, "upper"] = list(map(to_scalar, fc_up))
        df.loc[fut_index, ["is", "is_lower", "is_upper"]] = None
        return df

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
            "interval_calibration": bundle.get("interval_calibration", None),
            "final_split": bundle.get("final_split", None),
            "scaling": bundle.get("scaling", dict(method=target_scaling_method, eps=float(target_scaling_eps))),
            "interval_propagate_quantile_paths": bundle.get("interval_propagate_quantile_paths", bool(interval_propagate_quantile_paths)),
        }

    def _bundle_from_models_dict(models_dict: dict):
        if models_dict is None:
            return None
        return {
            "point": models_dict.get("point"),
            "q05": models_dict.get("q05"),
            "q95": models_dict.get("q95"),
            "params": models_dict.get("params"),
            "best_iterations": models_dict.get("best_iterations"),
            "val_rmse": models_dict.get("val_rmse"),
            "features_used": models_dict.get("features_used"),
            "interval_calibration": models_dict.get("interval_calibration"),
            "final_split": models_dict.get("final_split"),
            "scaling": models_dict.get("scaling"),
            "interval_propagate_quantile_paths": models_dict.get("interval_propagate_quantile_paths"),
        }

    # Train per split: cluster -> pooled model per cluster
    split_ctx = {}
    models_by_split_bundle = {}

    for sid, cols in split_to_cols.items():
        Y_grp = Y_fit[cols]

        # Previous behavior: compute meta features via prep_X(Y_grp)[3]
        X_all = prep_X(Y_grp)[3]
        if not isinstance(X_all, pd.DataFrame):
            raise TypeError("prep_X(Y)[3] must return a pandas.DataFrame with index=series.")

        cluster_labels = _build_fixed_clusters(X_all, k_fixed=fixed_cluster_size, seed=hpo_seed)

        pretrained_split = resolve_pretrained_for_split(sid)
        pretrained_models_by_cluster = None

        if isinstance(pretrained_split, dict):
            if "models_by_cluster" in pretrained_split and isinstance(pretrained_split["models_by_cluster"], dict):
                pretrained_models_by_cluster = {}
                for cl, bundle in pretrained_split["models_by_cluster"].items():
                    if isinstance(bundle, dict) and bundle.get("point", None) is not None:
                        pretrained_models_by_cluster[int(cl)] = models_from_pretrained_bundle(bundle)
            elif pretrained_split.get("point", None) is not None:
                pretrained_models_by_cluster = {0: models_from_pretrained_bundle(pretrained_split)}

        if pretrained_models_by_cluster is not None:
            models_by_cluster = pretrained_models_by_cluster
        else:
            models_by_cluster = {}
            labels_in_group = sorted(pd.unique(cluster_labels.reindex(cols).dropna()).tolist())

            for cl in labels_in_group:
                series_in_cluster = [ts for ts in cols if (ts in cluster_labels.index and int(cluster_labels.loc[ts]) == int(cl))]
                if len(series_in_cluster) == 0:
                    continue

                X_full_list = []
                y_full_arrs = []

                for ts in series_in_cluster:
                    y_fit_ts_raw = Y_grp[ts].dropna()
                    if y_fit_ts_raw.empty:
                        continue

                    scale_ts = _compute_scale(y_fit_ts_raw)
                    y_fit_ts = _scale_series(y_fit_ts_raw, scale_ts)

                    xrow_fit = X_all.loc[ts] if ts in X_all.index else pd.Series(dtype=float)

                    X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)
                    if len(X_hist_fit) < 5:
                        continue

                    X_full_list.append(X_hist_fit)
                    y_full_arrs.append(y_hist_fit.to_numpy(dtype=float, copy=False))

                if len(X_full_list) == 0:
                    continue

                X_full = pd.concat(X_full_list, axis=0)
                y_full = pd.Series(np.concatenate(y_full_arrs, axis=0), index=X_full.index, dtype=float)

                if len(X_full) < 5:
                    continue

                models_cl = fit_models(X_full, y_full, n_iter=hpo_n_iter, seed=hpo_seed, n_windows=hpo_n_windows, val_frac=hpo_val_frac, min_train_frac=hpo_min_train_frac)
                if models_cl is not None:
                    models_cl["features_used"] = list(X_full.columns)
                    models_cl["interval_calibration"] = _build_interval_calibration(models=models_cl, series_names=series_in_cluster, Y_grp=Y_grp, X_all=X_all, horizon=interval_calib_horizon)
                    models_by_cluster[int(cl)] = models_cl

            # Fallback: train one model on all series if no cluster model exists
            if len(models_by_cluster) == 0:
                X_full_list = []
                y_full_arrs = []

                for ts in cols:
                    y_fit_ts_raw = Y_grp[ts].dropna()
                    if y_fit_ts_raw.empty:
                        continue

                    scale_ts = _compute_scale(y_fit_ts_raw)
                    y_fit_ts = _scale_series(y_fit_ts_raw, scale_ts)

                    xrow_fit = X_all.loc[ts] if ts in X_all.index else pd.Series(dtype=float)

                    X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)
                    if len(X_hist_fit) < 5:
                        continue

                    X_full_list.append(X_hist_fit)
                    y_full_arrs.append(y_hist_fit.to_numpy(dtype=float, copy=False))

                if len(X_full_list) > 0:
                    X_full = pd.concat(X_full_list, axis=0)
                    y_full = pd.Series(np.concatenate(y_full_arrs, axis=0), index=X_full.index, dtype=float)

                    if len(X_full) >= 5:
                        models_fallback = fit_models(X_full, y_full, n_iter=hpo_n_iter, seed=hpo_seed, n_windows=hpo_n_windows, val_frac=hpo_val_frac, min_train_frac=hpo_min_train_frac)
                        if models_fallback is not None:
                            models_fallback["features_used"] = list(X_full.columns)
                            models_fallback["interval_calibration"] = _build_interval_calibration(models=models_fallback, series_names=list(cols), Y_grp=Y_grp, X_all=X_all, horizon=interval_calib_horizon)
                            models_by_cluster[0] = models_fallback

        split_ctx[sid] = dict(
            Y_cols=cols,
            X_all=X_all,
            cluster_labels=cluster_labels,
            models_by_cluster=models_by_cluster,
            fixed_cluster_size=fixed_cluster_size,
        )

        if len(models_by_cluster) > 0:
            models_by_split_bundle[sid] = {
                "fixed_cluster_size": fixed_cluster_size,
                "models_by_cluster": {
                    int(cl): _bundle_from_models_dict(md)
                    for cl, md in models_by_cluster.items()
                    if md is not None and md.get("point", None) is not None
                }
            }

    # Unsplit columns fallback group "global"
    if len(unsplit_cols) > 0 and None not in split_to_cols:
        Y_unsplit = Y_fit[unsplit_cols]

        X_all_u = prep_X(Y_unsplit)[3]
        if not isinstance(X_all_u, pd.DataFrame):
            raise TypeError("prep_X(Y)[3] must return a pandas.DataFrame with index=series.")

        cluster_labels_u = _build_fixed_clusters(X_all_u, k_fixed=fixed_cluster_size, seed=hpo_seed)

        models_by_cluster_u = {}
        labels_in_group_u = sorted(pd.unique(cluster_labels_u.reindex(unsplit_cols).dropna()).tolist())

        for cl in labels_in_group_u:
            series_in_cluster = [ts for ts in unsplit_cols if (ts in cluster_labels_u.index and int(cluster_labels_u.loc[ts]) == int(cl))]
            if len(series_in_cluster) == 0:
                continue

            X_full_list, y_full_arrs = [], []

            for ts in series_in_cluster:
                y_fit_ts_raw = Y_unsplit[ts].dropna()
                if y_fit_ts_raw.empty:
                    continue

                scale_ts = _compute_scale(y_fit_ts_raw)
                y_fit_ts = _scale_series(y_fit_ts_raw, scale_ts)

                xrow_fit = X_all_u.loc[ts] if ts in X_all_u.index else pd.Series(dtype=float)

                X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)
                if len(X_hist_fit) < 5:
                    continue

                X_full_list.append(X_hist_fit)
                y_full_arrs.append(y_hist_fit.to_numpy(dtype=float, copy=False))

            if len(X_full_list) == 0:
                continue

            X_full = pd.concat(X_full_list, axis=0)
            y_full = pd.Series(np.concatenate(y_full_arrs, axis=0), index=X_full.index, dtype=float)

            if len(X_full) < 5:
                continue

            models_cl = fit_models(X_full, y_full, n_iter=hpo_n_iter, seed=hpo_seed, n_windows=hpo_n_windows, val_frac=hpo_val_frac, min_train_frac=hpo_min_train_frac)
            if models_cl is not None:
                models_cl["features_used"] = list(X_full.columns)
                models_cl["interval_calibration"] = _build_interval_calibration(models=models_cl, series_names=series_in_cluster, Y_grp=Y_unsplit, X_all=X_all_u, horizon=interval_calib_horizon)
                models_by_cluster_u[int(cl)] = models_cl

        if len(models_by_cluster_u) == 0:
            X_full_list, y_full_arrs = [], []

            for ts in unsplit_cols:
                y_fit_ts_raw = Y_unsplit[ts].dropna()
                if y_fit_ts_raw.empty:
                    continue

                scale_ts = _compute_scale(y_fit_ts_raw)
                y_fit_ts = _scale_series(y_fit_ts_raw, scale_ts)

                xrow_fit = X_all_u.loc[ts] if ts in X_all_u.index else pd.Series(dtype=float)

                X_hist_fit, y_hist_fit = build_design(y_fit_ts, xrow_fit)
                if len(X_hist_fit) < 5:
                    continue

                X_full_list.append(X_hist_fit)
                y_full_arrs.append(y_hist_fit.to_numpy(dtype=float, copy=False))

            if len(X_full_list) > 0:
                X_full = pd.concat(X_full_list, axis=0)
                y_full = pd.Series(np.concatenate(y_full_arrs, axis=0), index=X_full.index, dtype=float)

                if len(X_full) >= 5:
                    models_fallback_u = fit_models(X_full, y_full, n_iter=hpo_n_iter, seed=hpo_seed, n_windows=hpo_n_windows, val_frac=hpo_val_frac, min_train_frac=hpo_min_train_frac)
                    if models_fallback_u is not None:
                        models_fallback_u["features_used"] = list(X_full.columns)
                        models_fallback_u["interval_calibration"] = _build_interval_calibration(models=models_fallback_u, series_names=list(unsplit_cols), Y_grp=Y_unsplit, X_all=X_all_u, horizon=interval_calib_horizon)
                        models_by_cluster_u[0] = models_fallback_u

        split_ctx["global"] = dict(
            Y_cols=unsplit_cols,
            X_all=X_all_u,
            cluster_labels=cluster_labels_u,
            models_by_cluster=models_by_cluster_u,
            fixed_cluster_size=fixed_cluster_size,
        )

        if len(models_by_cluster_u) > 0:
            models_by_split_bundle["global"] = {
                "fixed_cluster_size": fixed_cluster_size,
                "models_by_cluster": {
                    int(cl): _bundle_from_models_dict(md)
                    for cl, md in models_by_cluster_u.items()
                    if md is not None and md.get("point", None) is not None
                }
            }

    # Forecast loop
    results = {}
    n_series = len(Y_to_pred.columns)

    log_enabled = False
    start_time = _time.time()
    log_interval = max(1, min(n_series // 10, 10))

    for i, ts in enumerate(Y_to_pred.columns):
        y_raw = Y_to_pred[ts].dropna()

        if log_enabled and ((i + 1) % log_interval == 0 or (i + 1) == n_series):
            _log_fc_progress(i + 1, n_series, "LightGBM", start_time)

        if y_raw.empty:
            results[ts] = {"model_key": f"LightGBM|{str(steps)}|{ts}", "forecast": pd.DataFrame(columns=["is", "is_lower", "is_upper", "mean", "lower", "upper"]), "model": None}
            continue

        sid = _extract_split_id(ts)
        if sid is None and (len(split_to_cols) > 0 and None not in split_to_cols):
            sid = "global"

        ctx = split_ctx.get(sid, None) or split_ctx.get(None, None)

        if ctx is None:
            fut_idx = infer_future_index(y_raw.index, steps)
            empty = pd.DataFrame(index=y_raw.index.append(fut_idx), columns=["is", "is_lower", "is_upper", "mean", "lower", "upper"], dtype=object)
            empty.loc[y_raw.index, ["mean", "lower", "upper"]] = np.nan
            empty.loc[fut_idx, ["is", "is_lower", "is_upper"]] = None
            results[ts] = {"model_key": f"LightGBM|{str(steps)}|{ts}", "forecast": empty, "model": None}
            continue

        X_all = ctx["X_all"]
        cluster_labels = ctx["cluster_labels"]
        models_by_cluster = ctx["models_by_cluster"]

        xrow = X_all.loc[ts] if ts in X_all.index else pd.Series(dtype=float)

        scale_ts = _compute_scale(y_raw)
        y = _scale_series(y_raw, scale_ts)

        X_hist, y_hist = build_design(y, xrow)

        if len(X_hist) < 5:
            fut_idx = infer_future_index(y_raw.index, steps)
            empty = pd.DataFrame(index=y_raw.index.append(fut_idx), columns=["is", "is_lower", "is_upper", "mean", "lower", "upper"], dtype=object)
            empty.loc[y_raw.index, ["mean", "lower", "upper"]] = np.nan
            empty.loc[fut_idx, ["is", "is_lower", "is_upper"]] = None
            results[ts] = {"model_key": f"LightGBM|{str(steps)}|{ts}", "forecast": empty, "model": None}
            continue

        cluster_label = int(cluster_labels.loc[ts]) if ts in cluster_labels.index else 0
        models = models_by_cluster.get(cluster_label)

        if (models is None or models.get("point", None) is None) and len(models_by_cluster) > 0:
            for _, md in models_by_cluster.items():
                if md is not None and md.get("point", None) is not None:
                    models = md
                    break

        pretrained_bundle = resolve_pretrained_for_series(ts)
        if pretrained_bundle is not None and isinstance(pretrained_bundle, dict):
            if pretrained_bundle.get("point", None) is not None:
                models_use = models_from_pretrained_bundle(pretrained_bundle)
            elif "models_by_cluster" in pretrained_bundle and isinstance(pretrained_bundle["models_by_cluster"], dict):
                pb = pretrained_bundle["models_by_cluster"].get(cluster_label)
                models_use = models_from_pretrained_bundle(pb) if isinstance(pb, dict) and pb.get("point", None) is not None else models
            else:
                models_use = models
        else:
            models_use = models

        if models_use is None or models_use.get("point", None) is None:
            fut_idx = infer_future_index(y_raw.index, steps)
            empty = pd.DataFrame(index=y_raw.index.append(fut_idx), columns=["is", "is_lower", "is_upper", "mean", "lower", "upper"], dtype=object)
            empty.loc[y_raw.index, ["mean", "lower", "upper"]] = np.nan
            empty.loc[fut_idx, ["is", "is_lower", "is_upper"]] = None
            results[ts] = {"model_key": f"LightGBM|{str(steps)}|{ts}", "forecast": empty, "model": None}
            continue

        X_hist2 = X_hist.reindex(columns=models_use.get("features_used", list(X_hist.columns)), fill_value=0.0)

        # Predict in scaled space
        is_mean_s, is_lo_s, is_up_s = predict_insample(models_use, X_hist2, y_raw.index)
        fut_idx, fc_mean_s, fc_lo_s, fc_up_s = predict_recursive_future(models_use, y_hist, xrow, steps, seasonal, m)

        # Interval post-processing in scaled space
        fc_mean_s, fc_lo_s, fc_up_s = _apply_interval_pipeline(fc_mean_s, fc_lo_s, fc_up_s, models_use.get("interval_calibration"))

        # Descale
        is_mean = is_mean_s * float(scale_ts)
        is_lo = is_lo_s * float(scale_ts) if isinstance(is_lo_s, pd.Series) else is_lo_s
        is_up = is_up_s * float(scale_ts) if isinstance(is_up_s, pd.Series) else is_up_s
        fc_mean = _descale_array(fc_mean_s, scale_ts)
        fc_lo = _descale_array(fc_lo_s, scale_ts)
        fc_up = _descale_array(fc_up_s, scale_ts)

        # Clip interval widths to the historical range of this series (max-min).
        if clip_interval_to_hist_range:
            r_hist = _hist_range(
                y_raw,
                q_low=clip_interval_q_low,
                q_high=clip_interval_q_high,
                factor=clip_interval_range_factor,
            )
            if np.isfinite(r_hist) and r_hist > 0:
                is_lo, is_up = _clip_interval_width(is_mean, is_lo, is_up, r_hist)
                fc_lo, fc_up = _clip_interval_width(fc_mean, fc_lo, fc_up, r_hist)

        df_fc = assemble_df(y_raw.index, fut_idx, is_mean, is_lo, is_up, fc_mean, fc_lo, fc_up)

        model_bundle = {
            "point": models_use["point"],
            "q05": models_use.get("q05"),
            "q95": models_use.get("q95"),
            "params": models_use.get("params"),
            "best_iterations": models_use.get("best_iterations"),
            "val_rmse": models_use.get("val_rmse"),
            "features_used": models_use.get("features_used", list(X_hist2.columns)),
            "interval_calibration": models_use.get("interval_calibration"),
            "cluster_label": int(cluster_label),
            "fixed_cluster_size": fixed_cluster_size,
            "final_split": models_use.get("final_split"),
            "scaling": models_use.get("scaling", dict(method=target_scaling_method, eps=float(target_scaling_eps))),
            "interval_propagate_quantile_paths": models_use.get("interval_propagate_quantile_paths", bool(interval_propagate_quantile_paths)),
            "uses_meta_features": bool(use_series_meta_features),
        }

        if len(models_by_split_bundle) > 0:
            model_bundle["models_by_split"] = models_by_split_bundle

        results[ts] = {"model_key": f"LightGBM|{str(steps)}|{ts}", "forecast": df_fc, "model": model_bundle}

    return results