"""Subpage: Forecast section (extracted from 02_Forecast_&_Accuracy.py)"""

def run_forecast_section():
    import _bootstrap  # ensure src/ is on sys.path if not installed
    import streamlit as st
    import pandas as pd
    import numpy as np
    from utils.theme_utils import theme_header
    from afmo.fc_models import get_fcmodel_values

    # Page header with theme & session controls
    theme_header("Forecast & Accuracy", key="hdr_forecast")

    from utils.state_utils import ensure_state
    from afmo.plot import forecast_plot as _plot_fc

    ensure_state()

    # # Make sure global keys exist
    # st.session_state.setdefault("models", {})

    # # Initialize active column on first visit so UI shows immediately
    # if st.session_state.get("active_col") is None:
    #     _df0 = get_train_df()
    #     if isinstance(_df0, pd.DataFrame) and not _df0.empty:
    #         st.session_state["active_col"] = _df0.columns[0]
    # st.session_state.setdefault("forecasts", {})
    # st.session_state.setdefault("oos_forecasts", {})  # forecasts aligned to held-out test index (Test Mode)

    # Helper: selected series list from Data page (fallback to single selection here)
    def _get_selected_series_list(df: pd.DataFrame, fallback: str) -> list[str]:
        sel = st.session_state.get('selected_cols', [])
        if isinstance(sel, list) and len(sel) > 0:
            return [c for c in sel if c in df.columns]
        return [fallback]
    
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
    
    # transform string frequencies such as W-MON to integer frequencies
    freq = st.session_state.get("freq")          
    y_idx = st.session_state.get("data", pd.DataFrame()).index if "data" in st.session_state else None
    m_default = infer_m_from_freq(freq, y_index=y_idx, default=1)

    # # Utility: store OOS forecast aligned to held-out test set (only in Test Mode)
    # def _maybe_store_oos_forecast(model_key: str, fc: pd.DataFrame, series: str):
    #     # Forecast page: Test Mode disabled, do nothing here
    #     return
    #     df_te = get_test_df()
    #     if df_te is None or series not in df_te.columns:
    #         return
    #     y_test = df_te[series].dropna()
    #     if len(y_test) == 0 or len(fc) != len(y_test):
    #         return
    #     fc_aligned = fc.copy()
    #     fc_aligned.index = y_test.index
    #     st.session_state["oos_forecasts"][model_key] = fc_aligned

    st.title("Forecast")

    # df_train = get_train_df()
    # df_test = get_test_df()

    # get uploaded data set
    data = st.session_state['data']

    if data is None:
        st.warning("Please load data on the Import page first.")
        return

    # --- Series selection (now multi-select; synced with Data page) ---
    default_fallback = st.session_state.get("active_col")
    if default_fallback not in data.columns:
        default_fallback = list(data.columns)[0]
    # pull from Data page (if any), else fallback
    sel_series = _get_selected_series_list(data, default_fallback)
    sel_series = st.multiselect(
        "Target series",
        options=list(data.columns),
        default=sel_series,
        key="forecast_series_multiselect",
    )
    if not sel_series:
        st.warning("Select at least one series.")
        return
    # keep global state in sync so Evaluation/Data stay consistent
    st.session_state["selected_cols"] = sel_series
    sel_series = _get_selected_series_list(data, default_fallback)

    st.markdown("---")

    # --- Global controls ---
    left, right = st.columns([1, 1])
    with left:
        from afmo.core.registry import FC_MODELS
        available_modes = [n for n in FC_MODELS.keys()] #  if n in {"AUTO (auto_arima)", "SARIMA", "ARIMA", "ETS"}
        if not available_modes:
            available_modes = ["AUTOARIMA"]
        mode = st.selectbox(
            "Forecast Method",
            available_modes,
            index=0,
            key="forecast_mode"
        )
    with right:
        c_h = st.number_input("Forecast horizon (steps)", min_value=2, max_value=10000, value=int(st.session_state.get("fc_horizon", 12)), step=1, key="forecast_horizon")

    # --- AUTO-ARIMA ---
    if mode == "AUTOARIMA":
        with st.expander("AUTO-ARIMA settings", expanded=True):
            seasonal = st.checkbox("Allow seasonality", value=False, key="auto_seasonal")
            m = st.number_input("Seasonal period m (if seasonal)", 1, 365, int(m_default), step=1, key="auto_m")
            max_p = st.number_input("max p", 0, 10, 5, step=1, key="auto_max_p")
            max_d = st.number_input("max d", 0, 5, 2, step=1, key="auto_max_d")
            max_q = st.number_input("max q", 0, 10, 5, step=1, key="auto_max_q")
            max_P = st.number_input("max P", 0, 10, 2, step=1, key="auto_max_P")
            max_D = st.number_input("max D", 0, 5, 1, step=1, key="auto_max_D")
            max_Q = st.number_input("max Q", 0, 10, 2, step=1, key="auto_max_Q")
            ic = st.selectbox("Information criterion", ["aic", "bic", "hqic", "oob"], index=0, key="auto_ic")

        if st.button("Fit AUTO-ARIMA & Forecast", key="btn_auto_arima", disabled=False):
            for series in sel_series:
                with st.spinner(f"Fitting AUTO-ARIMA for {series}…"):
                    y_train = data[series].dropna()

                    dict_res = get_fcmodel_values(name="AUTOARIMA", y=y_train, steps=int(c_h), seasonal=seasonal,
                        m=int(m) if seasonal and m > 0 else 1,
                        max_p=int(max_p), max_d=int(max_d), max_q=int(max_q),
                        max_P=int(max_P), max_D=int(max_D), max_Q=int(max_Q),
                        information_criterion=ic)
                    key = dict_res["model_key"]
                    fc = dict_res["forecast"]
                    res = dict_res["model"]

                    # model = pm.auto_arima(
                    #     y_train,
                    #     seasonal=seasonal,
                    #     m=int(m) if seasonal and m > 0 else 0,
                    #     max_p=int(max_p), max_d=int(max_d), max_q=int(max_q),
                    #     max_P=int(max_P), max_D=int(max_D), max_Q=int(max_Q),
                    #     information_criterion=ic,
                    #     error_action="ignore", suppress_warnings=True, stepwise=True,
                    # )
                    # preds, conf = model.predict(n_periods=int(c_h), return_conf_int=True)
                    # # Build a future index robust to DatetimeIndex/PeriodIndex/RangeIndex

                    # h = int(c_h)
                    # idx = _make_future_index(y_train.index, h)
                    # fc = pd.DataFrame({"mean": preds, "lower": conf[:, 0], "upper": conf[:, 1]}, index=idx)
                    # key = f"AUTO | {series}"

                    st.session_state["model_name"][key] = mode
                    st.session_state["model_params"][key] = {
                        'seasonal': seasonal,
                        'm': m,
                        'max_p': max_p,
                        'max_d': max_d,
                        'max_q': max_q,
                        'max_P': max_P,
                        'max_D': max_D,
                        'max_Q': max_Q,
                        'information_criterion': ic
                    }
                    st.session_state["models"][key] = res
                    st.session_state["forecasts"][key] = fc.copy()
                    #_maybe_store_oos_forecast(key, fc, series)
                    st.success(f"Stored forecast: {key}")
                if st.session_state.get("_active_page") == "Forecast & Accuracy":
                    st.plotly_chart(
                    _plot_fc(data, series, fc, title=key),
                    use_container_width=True
                )

    # --- SARIMA ---
    if mode == "SARIMA":
        with st.expander("SARIMA settings", expanded=True):
            p = st.number_input("p", 0, 10, 1, step=1, key="sarima_p")
            d = st.number_input("d", 0, 5, 1, step=1, key="sarima_d")
            q = st.number_input("q", 0, 10, 1, step=1, key="sarima_q")
            P = st.number_input("P", 0, 10, 0, step=1, key="sarima_P")
            D = st.number_input("D", 0, 5, 0, step=1, key="sarima_D")
            Q = st.number_input("Q", 0, 10, 0, step=1, key="sarima_Q")
            m = st.number_input("m (seasonal period)", 0, 365, int(m_default), step=1, key="sarima_m")

        if st.button("Fit SARIMA & Forecast", key="btn_sarima"):
            for series in sel_series:
                with st.spinner(f"Fitting SARIMA for {series}…"):
                    y_train = data[series].dropna()

                    dict_res = get_fcmodel_values(name="SARIMA", y=y_train, steps=int(c_h), order=(int(p), int(d), int(q)), seasonal_order=(int(P), int(D), int(Q), int(m)))
                    key = dict_res["model_key"]
                    fc = dict_res["forecast"]               
                    res = dict_res["model"]

                    # res = fit_sarima(y_train, order=(int(p), int(d), int(q)), seasonal_order=(int(P), int(D), int(Q), int(m)))
                    # fc = forecast_sarima(res, steps=int(c_h))
                    # key = f"SARIMA(p,d,q)={(int(p),int(d),int(q))} (P,D,Q,m)={(int(P),int(D),int(Q),int(m))} | {series}"

                    st.session_state["models"][key] = res
                    st.session_state["model_name"][key] = mode
                    st.session_state["model_params"][key] = {
                        'order': (p, d, q),
                        'seasonal_order': (P, D, Q, m)
                    }
                    st.session_state["forecasts"][key] = fc.copy()
                    #_maybe_store_oos_forecast(key, fc, series)
                    st.success(f"Stored forecast: {key}")
                if st.session_state.get("_active_page") == "Forecast & Accuracy":
                    st.plotly_chart(
                    _plot_fc(data, series, fc, title=key),
                    use_container_width=True
                )

    # --- ARIMA ---
    if mode == "ARIMA":
        with st.expander("ARIMA settings", expanded=True):
            p = st.number_input("p", 0, 10, 1, step=1, key="arima_p")
            d = st.number_input("d", 0, 5, 1, step=1, key="arima_d")
            q = st.number_input("q", 0, 10, 1, step=1, key="arima_q")

        if st.button("Fit ARIMA & Forecast", key="btn_arima"):
            for series in sel_series:
                with st.spinner(f"Fitting ARIMA for {series}…"):
                    y_train = data[series].dropna()
                    dict_res = get_fcmodel_values(name="ARIMA", y=y_train, steps=int(c_h), order=(int(p), int(d), int(q)))
                    key = dict_res["model_key"]
                    fc = dict_res["forecast"]
                    res = dict_res["model"]

                    st.session_state["models"][key] = res
                    st.session_state["model_name"][key] = mode
                    st.session_state["model_params"][key] = {
                        'order': (p, d, q)
                    }
                    st.session_state["forecasts"][key] = fc.copy()
                    #_maybe_store_oos_forecast(key, fc, series)
                    st.success(f"Stored forecast: {key}")
                if st.session_state.get("_active_page") == "Forecast & Accuracy":
                    st.plotly_chart(
                        _plot_fc(data, series, fc, title=key),
                        use_container_width=True
                    )

    # --- ETS ---
    if mode == "ETS":
        with st.expander("ETS settings", expanded=True):
            st.caption("AUTO will pick a suitable ETS configuration.")
            trend = st.selectbox("Trend", [None, "add", "mul"], index=0, key="ets_trend")
            seasonal = st.selectbox("Seasonal", [None, "add", "mul"], index=0, key="ets_seasonal")
            m = st.number_input("Seasonal period m", 0, 365, int(m_default), step=1, key="ets_m")

        # c1, c2 = st.columns(2)
        # with c1:
        if st.button("Fit ETS (AUTO) & Forecast", key="btn_ets_auto"):
            for series in sel_series:
                with st.spinner(f"Fitting ETS (AUTO) for {series}…"):
                    y_train = data[series].dropna()

                    dict_res = get_fcmodel_values(name="ETS", y=y_train, steps=int(c_h), trend=trend, seasonal=seasonal, m=m)
                    key = dict_res["model_key"]
                    fc = dict_res["forecast"]
                    res = dict_res["model"]

                    # res = fit_ets(y_train, trend=None, seasonal=None, seasonal_periods=None)
                    # fc = forecast_ets(res, steps=int(c_h))
                    # key = f"ETS(AUTO) | {series}"

                    st.session_state["models"][key] = res
                    st.session_state["model_name"][key] = mode
                    st.session_state["model_params"][key] = {
                        'trend': trend,
                        'seasonal': seasonal,
                        'm': m
                    }
                    st.session_state["forecasts"][key] = fc.copy()
                    #_maybe_store_oos_forecast(key, fc, series)
                    st.success(f"Stored forecast: {key}")
                if st.session_state.get("_active_page") == "Forecast & Accuracy":
                    st.plotly_chart(
                    _plot_fc(data, series, fc, title=key),
                    use_container_width=True
                )
            # with c2:
            #     if st.button("Fit ETS & Forecast", key="btn_ets"):
            #         for series in sel_series:
            #             with st.spinner(f"Fitting ETS for {series}…"):
            #                 y_train = df_train[series].dropna()

            #                 sp = int(m) if int(m) > 0 else None
            #                 res = fit_ets(y_train, trend=trend, seasonal=seasonal, seasonal_periods=sp)
            #                 fc = forecast_ets(res, steps=int(c_h))
            #                 key = f"ETS(trend={trend},seasonal={seasonal},m={sp}) | {series}"

            #                 st.session_state["models"][key] = res
            #                 st.session_state["forecasts"][key] = fc.copy()
            #                 _maybe_store_oos_forecast(key, fc, series)
            #                 st.success(f"Stored forecast: {key}")
            #             st.plotly_chart(
            #                 _plot_fc(df_train, series, fc, title=key),
            #                 use_container_width=True
            #             )

    # fcs = st.session_state.get("forecasts", {})
    # if not fcs:
    #     st.caption("No saved forecasts yet. Fit a model above to store its forecast.")
    # else:
    #     keys = list(fcs.keys())
    #     # Let user pick one or more to display
    #     sel_keys = st.multiselect("Select forecasts to display", options=keys, default=keys[: min(3, len(keys))])
    #     if sel_keys:
    #         for key in sel_keys:
    #             fc = fcs.get(key)
    #             # Parse series from key suffix " | series"
    #             series = key.split("|")[-1].strip() if "|" in key else st.session_state.get("active_col")
    #             if series and series in data.columns and fc is not None and isinstance(fc, pd.DataFrame):
    #                 st.plotly_chart(_plot_fc(data, series, fc, title=key), use_container_width=True)
    #             else:
    #                 st.warning(f"Cannot display: {key} (series missing or forecast empty).")
    #     # Optional: allow clearing explicitly
    #     with st.expander("Danger zone"):
    #         if st.button("Clear all saved forecasts", type="secondary"):
    #             st.session_state["forecasts"] = {}
    #             st.success("Cleared saved forecasts.")

    st.markdown("---")

    # Quick list of saved forecast keys (for transparency)
    _keys = list(st.session_state.get("forecasts", {}).keys())
    if _keys:
        with st.expander("Saved forecast keys", expanded=False):
            st.write(", ".join(sorted(_keys)))
    st.subheader("Previously fitted forecasts")
    _fcs = st.session_state.get("forecasts", {})
    if _fcs:
        # Display all stored forecasts (as they were created), using the current df_train for context
        for _key, _fc in _fcs.items():
            try:
                _series = _key.split("|")[-1].strip() if "|" in _key else st.session_state.get("active_col")
                if _series and _series in data.columns and isinstance(_fc, pd.DataFrame) and not _fc.empty and st.session_state.get("_active_page") == "Forecast":
                    st.plotly_chart(_plot_fc(data, _series, _fc, title=_key), use_container_width=True)
            except Exception as _e:
                st.warning(f"Could not render stored forecast '{_key}': {_e}")
    else:
        st.caption("No stored forecasts yet. Fit a model above to create them.")
