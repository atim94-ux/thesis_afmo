
"""Subpage: Evaluation section."""

def run_evaluation_section():
    import streamlit as st
    import pandas as pd
    from utils.state_utils import ensure_state
    from afmo.predictors import get_pred_value

    ensure_state()

    def _parse_model_key(key: str):
        """Return (horizon:int, series_name:str) from a model key like 'ARIMA(...) | 12 | series'."""
        parts = [p.strip() for p in key.split("|")]
        if len(parts) >= 2:
            try:
                h = int(parts[-2])
            except Exception:
                h = int(st.session_state.get("fc_horizon", 12))
            s = parts[-1]
            return h, s
        # Fallbacks
        return int(st.session_state.get("fc_horizon", 12)), (st.session_state.get("active_col") or "")

    def _render_eval_results(sel_models, label):
        if "predictions" not in st.session_state:
            return
        for model in sel_models:
            pred_map = st.session_state["predictions"].get(model, {})
            if label in pred_map:
                dict_res = pred_map[label]
                st.subheader(model)
                try:
                    table = pd.DataFrame({k: v.iloc[0] for k, v in dict_res.items()}).T
                except Exception:
                    table = pd.DataFrame(dict_res)
                table.index.name = "metric"
                st.dataframe(table, use_container_width=True)

    # Data & available models
    data = st.session_state.get("data", None)
    if data is None or not isinstance(data, pd.DataFrame) or data.empty:
        st.title("Evaluation")
        st.info("Load data and run at least one forecast first.")
        return

    models = st.session_state.get("models", {})
    if not models:
        st.title("Evaluation")
        st.info("No fitted models found. Go to Forecast and fit a model.")
        return

    st.title("Evaluation")

    # Model multi-select
    model_keys = list(models.keys())
    sel_models = st.multiselect(
        "Target models",
        options=model_keys,
        default=model_keys,
        key="forecast_models_multiselect"
    )
    if not sel_models:
        st.warning("Select at least one model.")
        return

    # Persist active tab via radio
    tab_options = ["In-sample (fitted values)", "Backtest", "Rolling CV", "Past Scores", "Similarity CV", "Cl_KMeans_CV", "Cl_Hier_CV", "Cl_Density_CV", "AUTO"]
    active_tab = st.radio(
        "View",
        tab_options,
        index=tab_options.index(st.session_state.get("active_eval_tab", tab_options[0])),
        horizontal=True,
        key="eval_view_switch"
    )
    st.session_state.active_eval_tab = active_tab

    # Convenience handles
    model_name_map = st.session_state.get("model_name", {})
    model_params_map = st.session_state.get("model_params", {})
    forecasts_map = st.session_state.get("forecasts", {})
    st.session_state.setdefault("predictions", {})

    # In-sample
    if active_tab == "In-sample (fitted values)":
        st.subheader("In-sample (fitted values)")
        if st.button("Perform In-sample fit", key="btn_insample", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name]
                y_pred = forecasts_map.get(model, {}).get("is")
                if y_pred is None:
                    continue
                dict_res, _ = get_pred_value(
                    name='insample',
                    y=y,
                    model_name=model_name_map.get(model, ""),
                    model_params=model_params_map.get(model, {}),
                    fc_horizon=int(h)
                )
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"In-sample fit": dict_res})
        _render_eval_results(sel_models, "In-sample fit")

    # Backtest
    if active_tab == "Backtest":
        st.subheader("Backtest with holdout k")
        if st.button("Perform Backtest", key="btn_backtest", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name].iloc[:-int(h)]
                dict_res, _ = get_pred_value(
                    name='backtest_k',
                    y=y,
                    model_name=model_name_map.get(model, ""),
                    model_params=model_params_map.get(model, {}),
                    fc_horizon=int(h)
                )
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"Backtest": dict_res})
        _render_eval_results(sel_models, "Backtest")

    # Rolling CV
    if active_tab == "Rolling CV":
        st.subheader("Rolling origin CV")
        if st.button("Perform RollingCV", key="btn_rolling_cv", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name]
                dict_res, _ = get_pred_value(
                    name='rolling_cv',
                    y=y,
                    model_name=model_name_map.get(model, ""),
                    model_params=model_params_map.get(model, {}),
                    fc_horizon=int(h)
                )
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"RollingCV": dict_res})
        _render_eval_results(sel_models, "RollingCV")

    # Past Scores
    if active_tab == "Past Scores":
        st.subheader("Forecast accuracy scores and metrics of past data set")
        if st.button("Perform Calculation of past scores", key="btn_past_scores", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name]
                dict_res, _ = get_pred_value(
                    name='sim_cv_global_quantiles',
                    Y=data,
                    y=y,
                    model_name=model_name_map.get(model, ""),
                    model_params=model_params_map.get(model, {}),
                    fc_horizon=int(h)
                )
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"PastScores": dict_res})
        _render_eval_results(sel_models, "PastScores")

    # Simulated CV
    if active_tab == "Similarity CV":
        st.subheader("Feature-based Similarity CV based on cross-validated data set")
        if st.button("Perform SimCV", key="btn_sim_cv", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name]
                dict_res, _ = get_pred_value(
                    name='sim_cv',
                    Y=data,
                    y=y,
                    model_name=model_name_map.get(model, ""),
                    model_params=model_params_map.get(model, {}),
                    fc_horizon=int(h)
                )
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"SimCV": dict_res})
        _render_eval_results(sel_models, "SimCV")

        
    # Clustering KMeans CV
    if active_tab == "Cl_KMeans_CV":
        st.subheader("Feature-based KMeans Clustering based on cross-validated data set")
        if st.button("Perform Clustering KMeans CV", key="btn_cl_kmeans_cv", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name]
                dict_res, _ = get_pred_value(
                    name='cl_kmeans_cv',
                    Y=data,
                    y=y,
                    model_name=model_name_map.get(model, ""),
                    model_params=model_params_map.get(model, {}),
                    fc_horizon=int(h)
                )
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"ClKMeansCV": dict_res})
        _render_eval_results(sel_models, "ClKMeansCV")

        # Clustering KMeans CV
    if active_tab == "Cl_Hier_CV":
        st.subheader("Feature-based Hierarchical Clustering based on cross-validated data set")
        if st.button("Perform Clustering Hierarchical CV", key="btn_cl_hier_cv", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name]
                dict_res, _ = get_pred_value(
                    name='cl_hier_cv',
                    Y=data,
                    y=y,
                    model_name=model_name_map.get(model, ""),
                    model_params=model_params_map.get(model, {}),
                    fc_horizon=int(h)
                )
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"ClHierCV": dict_res})
        _render_eval_results(sel_models, "ClHierCV")

    # Clustering KMeans CV
    if active_tab == "Cl_Density_CV":
        st.subheader("Feature-based Density Clustering based on cross-validated data set")
        if st.button("Perform Clustering Density CV", key="btn_cl_density_cv", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name]
                dict_res, _ = get_pred_value(
                    name='cl_density_cv',
                    Y=data,
                    y=y,
                    model_name=model_name_map.get(model, ""),
                    model_params=model_params_map.get(model, {}),
                    fc_horizon=int(h)
                )
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"ClDensityCV": dict_res})
        _render_eval_results(sel_models, "ClDensityCV")

    # AUTO (BestMethod)
    if active_tab == "AUTO":
        st.subheader("Select best performing based evaluation method based on cross-validated data set.")
        if st.button("Perform BestMethod", key="btn_best", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name]#.iloc[:-int(h)]
                dict_res, _ = get_pred_value(
                    name='best_method',
                    Y=data,
                    y=y,
                    model_name=model_name_map.get(model, ""),
                    model_params=model_params_map.get(model, {}),
                    fc_horizon=int(h)
                )
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"BestMethod": dict_res})
        _render_eval_results(sel_models, "BestMethod")
