"""Utilities for AFMo (app/pages/03_Evaluation_Study.py)"""
import _bootstrap  # ensure src/ is on sys.path if not installed
import streamlit as st
import pandas as pd
from typing import Optional
from utils.state_utils import ensure_state, get_current_dataframe
from utils.plot_utils import build_figs, render_split
from afmo.io import load_dataframe_multi, to_csv_bytes
from afmo.plot import history_plot
from afmo.features import get_feature_values
from afmo.study import run_experiment
from afmo.helpers import freq_to_periods_per_year
from utils.theme_utils import theme_header

from utils.persist_utils import pack_study_results, unpack_study_results

theme_header("Data", key="hdr_import")

# Defaults in ensure_state
# In utils.state_utils.ensure_state():
#   if "study_results" not in ss: ss["study_results"] = None
#   if "study_results_pack" not in ss: ss["study_results_pack"] = None

st.title('Evaluation Study')

def _show_study_results(dict_res: dict) -> None:
    """Render study results and figures."""
    st.subheader("AFMo Study — Visual Diagnostics")
    figs_nested = build_figs(dict_res)  # Achtung: build_figs sollte ein '_'-Prefix-Arg nutzen, um Cache-Hashing zu vermeiden
    col_train, col_val, col_test = st.columns(3, gap="large")
    render_split(col_train, "train", figs_nested.get("train", {}))
    render_split(col_val, "val", figs_nested.get("val", {}))
    render_split(col_test, "test", figs_nested.get("test", {}))
    # ... Export-Expander wie gehabt ...

# Auto-restore from packed session if available
if st.session_state.get("study_results") is None and st.session_state.get("study_results_pack") is not None:
    try:
        restored = unpack_study_results(st.session_state["study_results_pack"])
        st.session_state["study_results"] = restored
        st.info("Restored study results from packed session state.")
    except Exception as e:
        st.warning(f"Could not restore packed study results: {e}")

# Show existing results if present
if st.session_state.get("study_results") is not None:
    _show_study_results(st.session_state["study_results"])

# Trigger a new run
disabled_btn = st.session_state.get("data") is None
if disabled_btn:
    st.caption("Load data first to enable the study.")

if st.button("Perform evaluation study", key="btn_study", disabled=disabled_btn):
    with st.spinner("Running evaluation study..."):
        dict_res = run_experiment(
            df=st.session_state["data"],
            freq=freq_to_periods_per_year(st.session_state["freq"]),
            fc_horizon=12,
            n=5,
            model_name='AUTOARIMA',
            model_params={}
        )
    # store raw and packed into session
    st.session_state["study_results"] = dict_res
    st.session_state["study_results_pack"] = pack_study_results(dict_res)

    _show_study_results(dict_res)