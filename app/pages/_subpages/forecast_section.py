"""Subpage: Forecast section"""

def run_forecast_section():
    import _bootstrap
    import streamlit as st
    import pandas as pd
    import numpy as np
    from utils.theme_utils import theme_header
    from utils.io_utils import _get_selected_series_list, infer_m_from_freq
    from afmo.fc_models import get_fc_result, get_fc_results

    # Page header with theme & session controls
    theme_header("Forecast & Accuracy", key="hdr_forecast")

    from utils.state_utils import ensure_state
    from afmo.plot import forecast_plot as _plot_fc

    ensure_state()
    
    # transform string frequencies such as W-MON to integer frequencies
    freq = st.session_state.get("freq")
    _data = st.session_state.get("data")
    y_idx = _data.index if isinstance(_data, pd.DataFrame) else None
    m_default = infer_m_from_freq(freq, y_index=y_idx, default=1)

    st.title("Forecast")

    # get uploaded data set
    data = st.session_state['data']

    if data is None:
        st.warning("Please load data on the Import page first.")
        return

    # Series selection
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

    # Global controls
    left, right = st.columns([1, 1])
    with left:
        from afmo.core.registry import FC_MODELS
        available_modes = ["AUTOARIMA", "LightGBM"]
        #available_modes = [n for n in FC_MODELS.keys()] # [:-1] # exclude LightGBM for now
        # if not available_modes:
        #     available_modes = ["AUTOARIMA"]
        mode = st.selectbox(
            "Forecast Method",
            available_modes,
            index=0,
            key="forecast_mode"
        )
    with right:
        c_h = st.number_input("Forecast horizon (steps)", min_value=2, max_value=10000, value=int(st.session_state.get("fc_horizon", 12)), step=1, key="forecast_horizon")

    # AUTO-ARIMA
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

                    dict_res = get_fc_result(name="AUTOARIMA", y=y_train, steps=int(c_h), seasonal=seasonal,
                        m=int(m) if seasonal and m > 0 else 1,
                        max_p=int(max_p), max_d=int(max_d), max_q=int(max_q),
                        max_P=int(max_P), max_D=int(max_D), max_Q=int(max_Q),
                        information_criterion=ic)
                    key = dict_res["model_key"]
                    fc = dict_res["forecast"]
                    res = dict_res["model"]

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
                    st.success(f"Stored forecast: {key}")
                if st.session_state.get("_active_page") == "Forecast & Accuracy":
                    st.plotly_chart(
                    _plot_fc(data, series, fc, title=key),
                    use_container_width=True
                )

    # SARIMA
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

                    dict_res = get_fc_result(name="SARIMA", y=y_train, steps=int(c_h), order=(int(p), int(d), int(q)), seasonal_order=(int(P), int(D), int(Q), int(m)))
                    key = dict_res["model_key"]
                    fc = dict_res["forecast"]               
                    res = dict_res["model"]

                    st.session_state["models"][key] = res
                    st.session_state["model_name"][key] = mode
                    st.session_state["model_params"][key] = {
                        'order': (p, d, q),
                        'seasonal_order': (P, D, Q, m)
                    }
                    st.session_state["forecasts"][key] = fc.copy()
                    st.success(f"Stored forecast: {key}")
                if st.session_state.get("_active_page") == "Forecast & Accuracy":
                    st.plotly_chart(
                    _plot_fc(data, series, fc, title=key),
                    use_container_width=True
                )

    # ARIMA
    if mode == "ARIMA":
        with st.expander("ARIMA settings", expanded=True):
            p = st.number_input("p", 0, 10, 1, step=1, key="arima_p")
            d = st.number_input("d", 0, 5, 1, step=1, key="arima_d")
            q = st.number_input("q", 0, 10, 1, step=1, key="arima_q")

        if st.button("Fit ARIMA & Forecast", key="btn_arima"):
            for series in sel_series:
                with st.spinner(f"Fitting ARIMA for {series}…"):
                    y_train = data[series].dropna()
                    dict_res = get_fc_result(name="ARIMA", y=y_train, steps=int(c_h), order=(int(p), int(d), int(q)))
                    key = dict_res["model_key"]
                    fc = dict_res["forecast"]
                    res = dict_res["model"]

                    st.session_state["models"][key] = res
                    st.session_state["model_name"][key] = mode
                    st.session_state["model_params"][key] = {
                        'order': (p, d, q)
                    }
                    st.session_state["forecasts"][key] = fc.copy()
                    st.success(f"Stored forecast: {key}")
                if st.session_state.get("_active_page") == "Forecast & Accuracy":
                    st.plotly_chart(
                        _plot_fc(data, series, fc, title=key),
                        use_container_width=True
                    )

    # ETS
    if mode == "ETS":
        with st.expander("ETS settings", expanded=True):
            st.caption("AUTO will pick a suitable ETS configuration.")
            trend = st.selectbox("Trend", [None, "add", "mul"], index=0, key="ets_trend")
            seasonal = st.selectbox("Seasonal", [None, "add", "mul"], index=0, key="ets_seasonal")
            m = st.number_input("Seasonal period m", 0, 365, int(m_default), step=1, key="ets_m")

        if st.button("Fit ETS (AUTO) & Forecast", key="btn_ets_auto"):
            for series in sel_series:
                with st.spinner(f"Fitting ETS (AUTO) for {series}…"):
                    y_train = data[series].dropna()

                    dict_res = get_fc_result(name="ETS", y=y_train, steps=int(c_h), trend=trend, seasonal=seasonal, m=m)
                    key = dict_res["model_key"]
                    fc = dict_res["forecast"]
                    res = dict_res["model"]

                    st.session_state["models"][key] = res
                    st.session_state["model_name"][key] = mode
                    st.session_state["model_params"][key] = {
                        'trend': trend,
                        'seasonal': seasonal,
                        'm': m
                    }
                    st.session_state["forecasts"][key] = fc.copy()
                    st.success(f"Stored forecast: {key}")
                if st.session_state.get("_active_page") == "Forecast & Accuracy":
                    st.plotly_chart(
                    _plot_fc(data, series, fc, title=key),
                    use_container_width=True
                )
                    
    # LightGBM
    if mode == "LightGBM":
        with st.expander("LightGBM settings", expanded=True):
            st.caption("Hyperparameters will be selected automatically.")
            m = st.number_input("Seasonal period m", 0, 365, int(m_default), step=1, key="lgbm_m")

        if st.button("Fit LightGBM (AUTO) & Forecast", key="btn_ets_auto"):
            for series in sel_series:
                with st.spinner(f"Fitting LightGBM (AUTO) for {series}…"):
                    y_train = data[series].dropna()

                    dict_res = get_fc_results(name="LightGBM", Y=data, steps=int(c_h), m=m)[y_train.name]
                    key = dict_res["model_key"]
                    fc = dict_res["forecast"]
                    res = dict_res["model"]

                    st.session_state["models"][key] = res
                    st.session_state["model_name"][key] = mode
                    st.session_state["model_params"][key] = {
                        'm': m
                    }
                    st.session_state["forecasts"][key] = fc.copy()
                    st.success(f"Stored forecast: {key}")
                if st.session_state.get("_active_page") == "Forecast & Accuracy":
                    st.plotly_chart(
                    _plot_fc(data, series, fc, title=key),
                    use_container_width=True
                )

    st.markdown("---")

    # Quick list of saved forecast keys
    _keys = list(st.session_state.get("forecasts", {}).keys())
    if _keys:
        with st.expander("Saved forecast keys", expanded=False):
            st.write(", ".join(sorted(_keys)))
    st.subheader("Previously fitted forecasts")
    _fcs = st.session_state.get("forecasts", {})
    if _fcs:
        # Display all stored forecasts (as they were created)
        for _key, _fc in _fcs.items():
            try:
                _series = _key.split("|")[-1].strip() if "|" in _key else st.session_state.get("active_col")
                if _series and _series in data.columns and isinstance(_fc, pd.DataFrame) and not _fc.empty and st.session_state.get("_active_page") == "Forecast":
                    st.plotly_chart(_plot_fc(data, _series, _fc, title=_key), use_container_width=True)
            except Exception as _e:
                st.warning(f"Could not render stored forecast '{_key}': {_e}")
    else:
        st.caption("No stored forecasts yet. Fit a model above to create them.")
