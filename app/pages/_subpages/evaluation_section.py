
"""Subpage: Evaluation section."""
import os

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
    tab_options = ["Baseline", "Rolling CV", "Nearest Neighbours", "KMeans Clustering", "Agglomerative Clustering",
                   "Density Clustering", "Meta-Learning"] # "In-sample (fitted values)", "Backtest", , "AUTO"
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

    # Past Scores
    if active_tab == "Baseline":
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
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"Baseline": dict_res})
        _render_eval_results(sel_models, "Baseline")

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

    # Simulated CV
    if active_tab == "Nearest Neighbours":
        st.subheader("Feature-based Nearest Neighbours based on cross-validated data set")
        if st.button("Perform Nearest Neighbours", key="btn_sim_cv", disabled=False):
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
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"Nearest Neighbour": dict_res})
        _render_eval_results(sel_models, "Nearest Neighbour")


    # Clustering KMeans CV
    if active_tab == "KMeans Clustering":
        st.subheader("Feature-based KMeans Clustering based on cross-validated data set")
        if st.button("Perform KMeans Clustering", key="btn_cl_kmeans_cv", disabled=False):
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
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"KMeans": dict_res})
        _render_eval_results(sel_models, "KMeans")

    # Clustering Agglomerative
    if active_tab == "Agglomerative Clustering":
        st.subheader("Feature-based Agglomerative Clustering based on cross-validated data set")
        if st.button("Perform Agglomerative Clustering", key="btn_cl_hier_cv", disabled=False):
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
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"Agglomerative": dict_res})
        _render_eval_results(sel_models, "Agglomerative")

    # Clustering Density
    if active_tab == "Density Clustering":
        st.subheader("Feature-based Density Clustering based on cross-validated data set")
        if st.button("Perform Density Clustering", key="btn_cl_density_cv", disabled=False):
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
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"Density": dict_res})
        _render_eval_results(sel_models, "Density")

    # MetaL
    if active_tab == "Meta-Learning":
        st.subheader("Feature-based LightGBM Meta-Learning based on cross-validated data set")
        if st.button("Perform LightGBM Meta Learning", key="btn_meta", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name]
                dict_res, _ = get_pred_value(
                    name='meta_lightgbm',
                    Y=data,
                    y=y,
                    model_name=model_name_map.get(model, ""),
                    model_params=model_params_map.get(model, {}),
                    fc_horizon=int(h)
                )
                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"Meta LightGBM": dict_res})
        _render_eval_results(sel_models, "Meta LightGBM")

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

    # Hatim's version of Meta Learning
    if False:
        if active_tab == "Meta-Learning":
            st.subheader("Meta-Learning")
            pre_trained_mode_string = "Load pretrained"
            train_new_mode_string = "Train new"
            
            if st.session_state.get("_switch_to_load_pretrained", False):
                st.session_state["ml_mode"] = pre_trained_mode_string
                st.session_state["_switch_to_load_pretrained"] = False
            
            # Initialize ml_mode if not set
            if "ml_mode" not in st.session_state:
                st.session_state["ml_mode"] = train_new_mode_string
            
            ml_mode = st.radio("Mode", [train_new_mode_string, pre_trained_mode_string], 
                            horizontal=True, key="ml_mode")

            if ml_mode == pre_trained_mode_string:
                newly_trained_path = st.session_state.get("_newly_trained_model_path")
                if newly_trained_path and os.path.exists(newly_trained_path):
                    # Auto-load the newly trained model
                    st.success(f"Auto-loading newly trained model: {os.path.basename(newly_trained_path)}")
                    # Store the path directly (preferred method)
                    st.session_state["meta_model_file_path"] = newly_trained_path
                    # Clear the flag
                    st.session_state["_newly_trained_model_path"] = None
                    # Auto-trigger loading
                    st.session_state["_auto_load_meta_model"] = True
                
                # File uploader for manual uploads
                uploaded_file = st.file_uploader(
                    "Upload Meta-Learning model file",
                    type=["pkl", "joblib"],
                    key="meta_model_file_uploader"
                )
                if uploaded_file is not None:
                    # Store uploaded file data
                    st.session_state["meta_model_file"] = uploaded_file
                    st.session_state["meta_model_file_path"] = None
                
                # Show status and load button
                model_path = st.session_state.get("meta_model_file_path")
                model_file = st.session_state.get("meta_model_file")
                
                if model_path or model_file:
                    if model_path:
                        st.success(f"Meta-Learning model loaded: {os.path.basename(model_path)}")
                        # Show download button for the loaded model
                        with open(model_path, "rb") as f:
                            st.download_button(
                                label="Download Meta-Model",
                                data=f,
                                file_name=os.path.basename(model_path),
                                mime="application/octet-stream",
                                key="download_meta_model_loaded"
                            )
                    else:
                        st.success("Meta-Learning model file uploaded.")
                    
                    # Auto-load if flag is set, or show manual load button
                    auto_load = st.session_state.get("_auto_load_meta_model", False)
                    if auto_load or st.button("Load Meta-Learning Model", key="btn_load_meta_model", disabled=False):
                        st.session_state["_auto_load_meta_model"] = False
                        for model in sel_models:
                            h, series_name = _parse_model_key(model)
                            y = data[series_name]
                            
                            # Use path if available, otherwise use uploaded file
                            if model_path:
                                # Use path directly
                                meta_params = model_params_map.get(model, {})
                                if "__meta__" not in meta_params:
                                    meta_params["__meta__"] = {}
                                meta_params["__meta__"]["meta_model_path"] = model_path
                                
                                dict_res, _ = get_pred_value(
                                    name='meta_learning_regressor',
                                    df=data,
                                    y=y,
                                    model_name=model_name_map.get(model, ""),
                                    model_params=meta_params,
                                    fc_horizon=int(h)
                                )
                            else:
                                # Use uploaded file
                                dict_res, _ = get_pred_value(
                                    name='meta_learning_regressor',
                                    df=data,
                                    y=y,
                                    model_name=model_name_map.get(model, ""),
                                    model_params=model_params_map.get(model, {}),
                                    fc_horizon=int(h),
                                    meta_model_file=model_file
                                )
                            st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"MetaLearning": dict_res})
                        st.rerun()
                    _render_eval_results(sel_models, "MetaLearning")
            else:
                st.subheader("Train a New Meta-Learning Model")
                st.info(
                    "This process will train a new meta-model using the entire dataset. "
                    "The trained model can then be used to generate evaluation metrics for all target series."
                )

                # Always show train button (cleared after training completes)
                if st.button("Train Meta-Model", key="btn_train_meta", disabled=False):
                        from afmo.meta_trainer import train_and_save_meta_model

                        # Create progress UI elements
                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        # Use the first model as reference for model family
                        if sel_models:
                            model = sel_models[0]
                            h, series_name = _parse_model_key(model)

                            # Progress callback for UI updates
                            def update_progress(current, total, message):
                                progress = current / total if total > 0 else 0
                                progress_bar.progress(progress)
                                status_text.text(f"{message} ({int(progress*100)}%)")

                            status_text.text("Starting meta-model training...")

                            # Train the meta-model using entire dataset
                            # Pass model_params from session (e.g., order/seasonal_order for SARIMA)
                            results = train_and_save_meta_model(
                                data=data,
                                target_model_family=model_name_map.get(model, "ARIMA"),
                                target_output_name=f"meta_model_{model}",
                                horizon=int(h),
                                ground_truth_mode="fast",
                                n_windows=3,
                                n_jobs=-1,  # Use all CPU cores
                                progress_callback=update_progress,
                                model_params=model_params_map.get(model, {})
                            )

                            # Store training results
                            st.session_state["meta_training_results"] = results
                            model_path = results.get('model_path')
                            st.session_state["meta_model_path"] = model_path

                            # Clear training state so user can train again
                            st.session_state["meta_model_trained"] = False
                            
                            # Set flags to switch to "Load pretrained" and auto-load the model
                            if model_path and os.path.exists(model_path):
                                st.session_state["_newly_trained_model_path"] = model_path
                                st.session_state["_switch_to_load_pretrained"] = True
                                st.session_state["_auto_load_meta_model"] = True

                            st.rerun()  # Refresh to switch tabs and load model
