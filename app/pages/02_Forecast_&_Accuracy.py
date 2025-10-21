"""Forecast & Accuracy page (wrapper) — delegates to subpages.
This keeps the UI identical while the code lives in pages/_subpages/.
"""
import _bootstrap  # ensure app/ and src/ are on sys.path
import streamlit as st

from pages._subpages.forecast_section import run_forecast_section
from pages._subpages.evaluation_section import run_evaluation_section

st.session_state["_active_page"] = "Forecast"

# Render the two sections exactly like before (no new Streamlit pages created)
run_forecast_section()
run_evaluation_section()
