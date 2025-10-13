import streamlit as st

from utils.state_utils import ensure_state
from utils.theme_utils import theme_header
from utils.persist_utils import pack_study_results, unpack_study_results

# Unified plot build + collector
from afmo.plots.build import build_all
from afmo.plots import PlotCollector
from afmo.plots.registry import PlotKind

from afmo.study import run_experiment
from afmo.helpers import freq_to_periods_per_year

st.session_state["_active_page"] = "Study"

# def _run_study(df, freq_label: str, *, n: int, fc_horizon: int, model_name: str, model_params: dict):
#     if df is None or getattr(df, "empty", True):
#         st.warning("No data loaded. Please import data on the Data page first.")
#         return None
#     if not freq_label:
#         st.warning("No frequency set. Please set frequency on the Data page.")
#         return None
#     with st.spinner("Running evaluation study..."):
#         out = run_experiment(
#             df=df,
#             freq=freq_to_periods_per_year(freq_label),
#             fc_horizon=fc_horizon,
#             n=n,
#             model_name=model_name,
#             model_params=model_params
#         )
#     return out


def _header_export_button() -> None:
    """Render 'Download all plots' in the header (using the current collector)."""
    collector: PlotCollector | None = st.session_state.get("plot_collector")
    # print('collector', collector)
    # print('collector2', not collector.all())
    if not collector or not collector.all():
        st.button("Download all plots", disabled=True, help="No plots collected yet.")
        return
    try:
        zip_bytes = collector.as_zip_bytes(formats=("png","pdf"))
        st.download_button("Download all plots", data=zip_bytes, file_name="plots.zip", mime="application/zip")
    except Exception as e:
        st.button("Download all plots", disabled=True, help=f"Export error: {e}")


def _render_study_results(dict_res: dict) -> None:
    st.markdown("---")
    st.subheader("Plots")

    selected_kinds = [
        PlotKind.FEATURES_HIST,
        PlotKind.FC_EVAL_HIST,
        PlotKind.PRED_HIST,
        PlotKind.PRED_EVAL_HIST,
        PlotKind.ASSOC_HEATMAPS,
        PlotKind.PREDICTORS_VS_FEATURES,
        PlotKind.BEST_METHOD_DIST,
        PlotKind.BEST_METHOD_QUADRANT,
        PlotKind.VIOLIN_PRED_EVAL,
        #PlotKind.PRED_FEATURE_SUMMARY,
    ]

    collector = build_all(dict_res, kinds=selected_kinds, splits=("train","val","test"))
    st.session_state["plot_collector"] = collector

    # Section labels
    section_label = {
        PlotKind.FEATURES_HIST: "Feature histograms",
        PlotKind.FC_EVAL_HIST: "Forecast-eval histograms",
        PlotKind.PRED_HIST: "Prediction histograms",
        PlotKind.PRED_EVAL_HIST: "Prediction-eval histograms",
        PlotKind.ASSOC_HEATMAPS: "Association heatmaps (ρ in [-1, 1])",
        PlotKind.PREDICTORS_VS_FEATURES: "Predictors vs Features (per pred_metric × fc_metric)",
        PlotKind.BEST_METHOD_DIST: "Best method frequency",
        PlotKind.BEST_METHOD_QUADRANT: "Best-method evaluation (quadrant)",
        PlotKind.VIOLIN_PRED_EVAL: "Prediction-eval violins",
        #PlotKind.PRED_FEATURE_SUMMARY: "Best/Worst features (mean ρ)",
    }

    # Render grouped by kind (consistent ordering) with one-time 3-column layout per section
    for kind in selected_kinds:
        arts = [a for a in collector.all() if a.kind == kind.value]
        if not arts:
            continue
        st.markdown("### " + section_label.get(kind, kind.value))
        col_train, col_val, col_test = st.columns(3, gap="large")
        slot = {"train": col_train, "val": col_val, "test": col_test}
        for art in arts:
            c = slot.get(art.split, col_train)
            c.caption(f"{art.title}")
            if art.lib == "plotly":
                c.plotly_chart(art.fig, use_container_width=True)
            else:
                c.pyplot(art.fig, use_container_width=True)


def _show_study_results(dict_res: dict) -> None:
    """Keep non-plot sections from the old page and render plots via the unified path."""
    # Preserve packed results in session for potential reuse
    pack = st.session_state.get("study_results_pack")
    if pack is None:
        st.session_state["study_results_pack"] = pack_study_results(dict_res)

    # Render the unified plots
    _render_study_results(dict_res)

def _page():
    ensure_state()

    # 1) Reserve a top-of-page slot for the header
    header_slot = st.empty()

    st.title("Study Evaluation")
    if "data" not in st.session_state or "freq" not in st.session_state:
        st.warning("Please load data & frequency first.")
    disabled_btn = not ("data" in st.session_state and "freq" in st.session_state)

    # Let the user choose whether AUTOARIMA should be seasonal
    # Uses a toggle so it is immediately visible and easy to change
    TOGGLE_KEY = "study_toggle_seasonal"
    if disabled_btn:
        st.toggle(
            "Seasonal model (AUTOARIMA)",
            value=st.session_state.get(TOGGLE_KEY, False),
            key="study_toggle_seasonal_preview",
            disabled=True,
            help="Controls auto_arima(seasonal=...). Turn on for seasonal ARIMA."
        )
        seasonal_choice = False
    else:
        seasonal_choice = st.toggle(
            "Seasonal model (AUTOARIMA)",
            value=st.session_state.get(TOGGLE_KEY, False),
            key=TOGGLE_KEY,
            help="Controls auto_arima(seasonal=...). Turn on for seasonal ARIMA."
        )

    if st.button("Perform evaluation study", key="btn_study", disabled=disabled_btn):
        from afmo.study import run_experiment
        from afmo.helpers import freq_to_periods_per_year
        with st.spinner("Running evaluation study..."):
            dict_res = run_experiment(
                df=st.session_state["data"],
                freq=freq_to_periods_per_year(st.session_state["freq"]),
                fc_horizon=12,
                n=5,
                model_name='AUTOARIMA',
                model_params={'m': freq_to_periods_per_year(st.session_state["freq"]),
                'seasonal': seasonal_choice
                }
            )
        st.session_state["study_results"] = dict_res
        st.session_state["study_results_pack"] = pack_study_results(dict_res)
        st.rerun()

    if st.session_state.get("study_results") is None:
        with header_slot.container():
            theme_header("Evaluate study", key="evaluate_study", right_extra=_header_export_button)
        st.info("No study results in session. Please run a study first on 'Run study'.")
        return

    # build plots
    _show_study_results(st.session_state["study_results"])

    # Render header in reserved splot - button active
    with header_slot.container():
        theme_header("Evaluate study", key="evaluate_study", right_extra=_header_export_button)

_page()