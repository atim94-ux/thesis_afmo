
"""Subpage: Evaluation section (reconstructed clean version)."""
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
    tab_options = ["In-sample (fitted values)", "Backtest", "Rolling CV", "Similarity CV", "Cl_KMeans_CV", "Cl_Hier_CV",
                   "Cl_Density_CV", "Meta-Learning", "AUTO"]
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

    # --- Meta-Learning
    if active_tab == "Meta-Learning":
        st.subheader("Meta-Learning")
        pre_trained_mode_string = "Load pretrained"
        train_new_mode_string = "Train new"
        ml_mode = st.radio("Mode", [train_new_mode_string, pre_trained_mode_string], horizontal=True, key="ml_mode")

        if ml_mode == pre_trained_mode_string:
            if "meta_model_file" not in st.session_state:
                uploaded_file = st.file_uploader(
                    "Upload Meta-Learning model file",
                    type=["pkl", "joblib"],
                    key="meta_model_file_uploader"
                )
                if uploaded_file is not None:
                    st.session_state["meta_model_file"] = uploaded_file
            if "meta_model_file" in st.session_state:
                st.success("Meta-Learning model file uploaded.")
                if st.button("Load Meta-Learning Model", key="btn_load_meta_model", disabled=False):
                    for model in sel_models:
                        h, series_name = _parse_model_key(model)
                        y = data[series_name]
                        dict_res, _ = get_pred_value(
                            name='meta_learning_regressor',
                            df=data,
                            y=y,
                            model_name=model_name_map.get(model, ""),
                            model_params=model_params_map.get(model, {}),
                            fc_horizon=int(h),
                            meta_model_file=st.session_state["meta_model_file"]
                        )
                        st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"MetaLearning": dict_res})
                _render_eval_results(sel_models, "MetaLearning")
        else:
            st.subheader("Train a New Meta-Learning Model")
            st.info(
                "This process will train a new meta-model using the entire dataset. "
                "The trained model can then be used to generate evaluation metrics for all target series."
            )

            # Check if we have a trained model
            meta_model_trained = st.session_state.get("meta_model_trained", False)
            meta_training_results = st.session_state.get("meta_training_results", {})
            model_path = meta_training_results.get('model_path')

            if not meta_model_trained:
                # Show train button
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
                            status_text.text(f"⏳ {message} ({int(progress*100)}%)")
                        
                        status_text.text("🚀 Starting meta-model training...")

                        # Train the meta-model using entire dataset
                        results = train_and_save_meta_model(
                            data=data,
                            target_model_family=model_name_map.get(model, "ARIMA"),
                            target_output_name=f"meta_model_{model}",
                            horizon=int(h),
                            ground_truth_mode="fast",
                            n_windows=3,
                            n_jobs=-1,  # Use all CPU cores
                            progress_callback=update_progress
                        )

                        # Store training results
                        st.session_state["meta_training_results"] = results
                        st.session_state["meta_model_trained"] = True
                        st.session_state["meta_model_path"] = results.get('model_path')

                        # Automatically generate predictions for all target series
                        model_path = results.get('model_path')
                        if model_path and os.path.exists(model_path):
                            for model in sel_models:
                                h, series_name = _parse_model_key(model)
                                y = data[series_name]

                                # Create model params with meta-model path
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
                                st.session_state.setdefault("predictions", {}).setdefault(model, {}).update({"MetaLearning": dict_res})

                        st.rerun()  # Refresh to show download button and results
            else:
                # Show download button for trained model
                if model_path and os.path.exists(model_path):
                    with open(model_path, "rb") as f:
                        st.download_button(
                            label="Download Trained Meta-Model",
                            data=f,
                            file_name=os.path.basename(model_path),
                            mime="application/octet-stream",
                            key="download_meta_model"
                        )

            # Show evaluation results if available
            _render_eval_results(sel_models, "MetaLearning")

    # AUTO (BestMethod)
    if active_tab == "AUTO":
        st.subheader("Select best performing based evaluation method based on cross-validated data set.")
        if st.button("Perform BestMethod", key="btn_best", disabled=False):
            for model in sel_models:
                h, series_name = _parse_model_key(model)
                y = data[series_name].iloc[:-int(h)]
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
