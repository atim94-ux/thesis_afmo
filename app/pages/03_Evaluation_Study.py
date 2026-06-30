from utils import handle_warnings
import streamlit as st
import os

from utils.state_utils import ensure_state
from utils.theme_utils import theme_header
from utils.persist_utils import pack_study_results, unpack_study_results

from afmo.plots.build import build_all
from afmo.plots import PlotCollector
from afmo.plots.registry import PlotKind
from afmo.study import run_experiment, run_experiment_split
from afmo.helpers import freq_to_periods_per_year

st.session_state["_active_page"] = "Study"

def _header_export_button() -> None:
    """Render 'Download all plots' in the header (using the current collector)."""
    collector: PlotCollector | None = st.session_state.get("plot_collector")
    if not collector or not collector.all():
        st.button("Download all plots", disabled=True, help="No plots collected yet.")
        return
    try:
        zip_bytes = collector.as_zip_bytes(formats=("png","pdf"))
        st.download_button("Download all plots", data=zip_bytes, file_name="plots.zip", mime="application/zip")
    except Exception as e:
        st.button("Download all plots", disabled=True, help=f"Export error: {e}")


def _strip_plot_titles_from_collector(collector: PlotCollector) -> None:
    """Remove figure/axes titles from all collected plots.

    This affects both the on-page rendering *and* exported images/PDFs (since it mutates the underlying figure objects).
    """
    for art in collector.all():
        fig = getattr(art, "fig", None)
        if fig is None:
            continue

        # Matplotlib
        if getattr(art, "lib", None) == "mpl":
            try:
                # Figure-level title
                try:
                    if getattr(fig, "_suptitle", None) is not None:
                        fig._suptitle.set_text("")
                except Exception:
                    pass
                try:
                    fig.suptitle("")
                except Exception:
                    pass

                # Axes-level titles
                for ax in getattr(fig, "axes", []) or []:
                    try:
                        ax.set_title("")
                    except Exception:
                        pass
            except Exception:
                # Best-effort only
                pass

        # Plotly (or other objects with update_layout)
        else:
            try:
                fig.update_layout(title=None)
            except Exception:
                pass
            try:
                fig.update_layout(title_text=None)
            except Exception:
                pass
            try:
                fig.update_layout(title={"text": ""})
            except Exception:
                pass


def _render_study_results(dict_res: dict, show_plot_titles: bool = True) -> None:
    st.markdown("---")
    st.subheader("Plots")

    selected_kinds = [
        PlotKind.FEATURES_HIST,
        PlotKind.FC_EVAL_HIST,
        PlotKind.PRED_HIST,
        PlotKind.SCATTER_FEATURES,
        PlotKind.SCATTER_CLUSTER,
        PlotKind.SCATTER_BEST,
        PlotKind.SCATTER_PRED,
        PlotKind.SCATTER_PRED_EVAL,
        PlotKind.HIST_CLUSTER,
        PlotKind.LINE_FEATURES,
        PlotKind.VIOLIN_PRED,
        PlotKind.VIOLIN_PRED_EVAL,
        PlotKind.VIOLIN_PRED_EVAL_DETAIL,
        PlotKind.PRED_EVAL_HIST,
        PlotKind.BEST_METHOD_DIST,
        PlotKind.BEST_METHOD_QUADRANT,
        PlotKind.BEST_METHOD_DELTA_VIOLIN,
        PlotKind.BEST_METHOD_DELTA_VIOLIN_BY_FC,
        PlotKind.ASSOC_HEATMAPS
    ]

    collector = build_all(dict_res, kinds=selected_kinds, splits=("train","val","test"))
    from afmo.plots.utils import apply_pretty_names_to_collector
    # Apply pretty names across all plot titles, axis titles, legend entries, annotations, tick labels, etc.
    apply_pretty_names_to_collector(
        collector,
        case_insensitive=True,   # replace regardless of case
        whole_words=False        # also replace substrings
    )

    # Optionally remove titles from all plots (captions + figure/axes titles).
    if not show_plot_titles:
        _strip_plot_titles_from_collector(collector)
    st.session_state["plot_collector"] = collector

    # Section labels
    section_label = {
        PlotKind.FEATURES_HIST: "Feature histograms",
        PlotKind.FC_EVAL_HIST: "Forecast-eval histograms",
        PlotKind.PRED_HIST: "Prediction histograms",
        PlotKind.SCATTER_FEATURES: "Scatter of Features",
        PlotKind.SCATTER_CLUSTER: "Clustering assignment",
        PlotKind.SCATTER_BEST: "Scatter of best predictors",
        PlotKind.SCATTER_PRED: "Scatter of Predictions",
        PlotKind.SCATTER_PRED_EVAL: "Scatter of Predictions vs. Eval",
        PlotKind.HIST_CLUSTER: "Histogram of clusters",
        PlotKind.LINE_FEATURES: "Line plots of octant time series",
        PlotKind.VIOLIN_PRED: "Prediction violins (mean/lower/upper)",
        PlotKind.PRED_EVAL_HIST: "Prediction-eval histograms",
        PlotKind.VIOLIN_PRED_EVAL: "Prediction-eval violins",
        PlotKind.VIOLIN_PRED_EVAL_DETAIL: "Prediction-eval detailed",
        PlotKind.BEST_METHOD_DIST: "Best method frequency",
        PlotKind.BEST_METHOD_QUADRANT: "Best-method evaluation",
        PlotKind.BEST_METHOD_DELTA_VIOLIN: "Δ Prediction evaluation: best_method vs. predictor",
        PlotKind.BEST_METHOD_DELTA_VIOLIN_BY_FC: "Δ Prediction evaluation: best_method vs. predictor per fc_eval metric",
        PlotKind.ASSOC_HEATMAPS: "Association heatmaps (ρ in [-1, 1])",
    }

    # Render grouped by kind with one-time 3-column layout per section
    for kind in selected_kinds:
        arts = [a for a in collector.all() if a.kind == kind.value]
        if not arts:
            continue
        st.markdown("### " + section_label.get(kind, kind.value))
        col_train, col_val, col_test = st.columns(3, gap="large")
        slot = {"train": col_train, "val": col_val, "test": col_test}
        for art in arts:
            c = slot.get(art.split, col_train)
            if show_plot_titles:
                c.caption(f"{art.title}")
            if art.lib == "plotly":
                c.plotly_chart(art.fig, use_container_width=True)
            else:
                c.pyplot(art.fig, use_container_width=True)


def _show_study_results(dict_res: dict, show_plot_titles: bool = True) -> None:
    """Keep non-plot sections from the old page and render plots via the unified path."""
    # Preserve packed results in session for potential reuse
    pack = st.session_state.get("study_results_pack")
    if pack is None:
        st.session_state["study_results_pack"] = pack_study_results(dict_res)

    # Render the unified plots
    _render_study_results(dict_res, show_plot_titles=show_plot_titles)

# Always restore raw Python types
def _load_study_results_from_session() -> dict | None:
    # If already a plain dict, just return it
    res = st.session_state.get("study_results", None)
    if isinstance(res, dict):
        return res

    # Otherwise try to unpack from the packed payload
    packed = st.session_state.get("study_results_pack", None)
    if packed is None:
        return None
    try:
        res = unpack_study_results(packed)
        # keep both forms in session for later reuse
        st.session_state["study_results"] = res
        st.session_state["study_results_pack"] = packed
        return res
    except Exception as e:
        st.warning(f"Failed to unpack study results: {e}")
        return None


def _page():
    try:
        from utils.persist_utils import pack_study_results, unpack_study_results
    except Exception:
        try:
            from afmo.utils.persist_utils import pack_study_results, unpack_study_results
        except Exception:
            pack_study_results = lambda x: x
            unpack_study_results = lambda x: x

    ensure_state()

    header_slot = st.empty()

    st.title("Study Evaluation")

    # Page config
    splitting = False
    show_plot_titles = False
    model_name = "AUTOARIMA"  # "AUTOARIMA"  #, "LightGBM"
    seasonal = False # True

    # Plot colors (hardcoded)
    face_color = "#6C7CC3" # "#4A6173" # "#4D0013"
    edge_color = "#4E598C" #66506A # "#344450" # "#2A000B"
    median_color = "#F0F2F9" #F4F1F4 # "#E8EDF0" # "#F7D9E0"  # Median line color for violin plots
    use_grayscale_multi = False  # Use different gray shades when a plot needs multiple colors (e.g., violin_pred)
    
    from afmo.plots.style import set_plot_style
    set_plot_style(
        face_color=face_color,
        edge_color=edge_color,
        median_color=median_color,
        use_grayscale_multi=use_grayscale_multi,
    )

    if "data" not in st.session_state or "freq" not in st.session_state:
        st.warning("Please load data & frequency first.")
    disabled_btn = not ("data" in st.session_state and "freq" in st.session_state)

    if st.button("Perform evaluation study", key="btn_study", disabled=disabled_btn):
        # Set splitting True to calculate only parts of the study.
        m = freq_to_periods_per_year(st.session_state["freq"])
        if splitting:
            # test how much splits must be done
            if st.session_state.get("study_results", None) is None:
                # run for train
                with st.spinner("Running evaluation study..."):
                    dict_res = run_experiment_split(
                        df=st.session_state["data"],
                        split_name='train',
                        freq=m,
                        fc_horizon=26,
                        n=5,
                        model_name=model_name,
                        model_params={'m': m, 'seasonal': seasonal}
                    )
            elif 'val' not in list(st.session_state["study_results"]["splits"].keys()):
                # run for val
                with st.spinner("Running evaluation study..."):
                    dict_res = st.session_state["study_results"]
                    dict_res["splits"]["val"] = run_experiment_split(
                        df=st.session_state["data"],
                        split_name='val',
                        out=st.session_state["study_results"],
                        freq=m,
                        fc_horizon=26,
                        n=5,
                        model_name=model_name,
                        model_params={'m': m, 'seasonal': seasonal}
                    )["splits"]["val"]
            elif 'test' not in list(st.session_state["study_results"]["splits"].keys()):  
                # run for test
                with st.spinner("Running evaluation study..."):
                    dict_res = st.session_state["study_results"]
                    dict_res["splits"]["test"] = run_experiment_split(
                        df=st.session_state["data"],
                        split_name='test',
                        out=st.session_state["study_results"],
                        freq=m,
                        fc_horizon=26,
                        n=5,
                        model_name=model_name,
                        model_params={'m': m, 'seasonal': seasonal}
                    )["splits"]["test"]
            else:
                dict_res = st.session_state["study_results"]
        else:
            with st.spinner("Running evaluation study..."):
                # Progress display elements below spinner
                status_container = st.empty()
                progress_bar = st.progress(0.0)
                
                def update_progress(phase: str, message: str, progress: float):
                    """Callback to update UI progress."""
                    status_container.text(f"[{phase}] {message}")
                    progress_bar.progress(min(progress, 1.0))
                
                status_container.text("Initializing...")
                # set dir for evaluation summary (plots will be saved there)
                save_dir = os.path.join(os.getcwd(), "results") # os.getcwd() # r"C:\Users\alina\reliableforecastingmodel\research\paper\thesis_alina\figures"
                dict_res = run_experiment(
                    df=st.session_state["data"],
                    freq=m,
                    fc_horizon=26,
                    n=5,
                    model_name=model_name,
                    model_params={'m': m, 'seasonal': seasonal, '_fc_eval_summary_dir': save_dir},
                    progress_callback=update_progress
                )
                
                # Clear progress elements after completion
                status_container.empty()
                progress_bar.empty()

        # Store both raw and packed forms in session
        st.session_state["study_results"] = dict_res
        try:
            st.session_state["study_results_pack"] = pack_study_results(dict_res)
        except Exception as e:
            st.warning(f"Packing study results failed, using raw only: {e}")
            st.session_state["study_results_pack"] = None
        # Show progress to the user
        if 'test' in st.session_state["study_results"]["splits"]:
            st.info("Study is finished. Save results or press plot button.")
        elif 'val' in st.session_state["study_results"]["splits"]:
            st.info("Study has been run for train and val data only. Press perform Button again to calculate for all data.")
        else:
            st.info("Study has been run for train data only. Press perform Button again to calculate for train and val data.")
        # Rerun
        st.rerun()

    if st.session_state.get("study_results", None) is not None:
        st.session_state["study_results"] = unpack_study_results(st.session_state.get("study_results_pack", None))
        if 'test' in st.session_state["study_results"]["splits"]:
            st.info("Study is finished. Save results or press plot button.")
        elif 'val' in st.session_state["study_results"]["splits"]:
            st.info("Study has been run for train and val data only. Press perform Button again to calculate for all data.")
        else:
            st.info("Study has been run for train data only. Press perform Button again to calculate for train and val data.")

    results = st.session_state.get("study_results", None)
    if results is None:
        try:
            results = _load_study_results_from_session()
        except:
            with header_slot.container():
                theme_header("Evaluate study", key="evaluate_study", right_extra=_header_export_button)
            st.info("No study results in session. Please run a study first on 'Perform evaluation study'.")
            return

    if st.session_state.get("study_results", None) is not None:
        if st.button("Plot results", key="btn_plot", disabled=disabled_btn):
            with st.spinner("Plot study results ..."):
                # build plots
                _show_study_results(results, show_plot_titles=show_plot_titles)

    if st.session_state.get("study_results", None) is not None:
        # Render header in reserved slot - button active
        with header_slot.container():
            theme_header("Evaluate study", key="evaluate_study", right_extra=_header_export_button)

_page()