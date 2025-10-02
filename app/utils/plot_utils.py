# TODO dies muss in den Kern
"""Shim for legacy imports: utils.plot_utils

Provides a compatible `history_plot` for Streamlit pages. Uses plotly and works with
pandas Series or DataFrame input.

Optional helpers included (lightweight):
  - forecast_plot(history, forecast_df, ...)
  - residuals_plot(y_true, y_pred, ...)

You can replace this file with your original implementation any time.
"""
from __future__ import annotations
import pandas as pd
import plotly.graph_objects as go
from typing import Optional, Union, Sequence
from afmo.plot import make_plotly_figures_nested

def _coerce_series(y: Union[pd.Series, pd.DataFrame], series: Optional[str] = None) -> tuple[pd.Index, dict[str, pd.Series]]:
    if isinstance(y, pd.Series):
        return y.index, {y.name or "series": y.dropna()}
    if not isinstance(y, pd.DataFrame):
        raise TypeError("history_plot expects a pandas Series or DataFrame")
    df = y.copy()
    # pick numeric columns
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if series is not None:
        if series in df.columns:
            num_cols = [series]
        else:
            raise KeyError(f"Column '{series}' not in DataFrame")
    if not num_cols:
        raise ValueError("No numeric columns found for plotting")
    series_map = {c: df[c].dropna() for c in num_cols}
    # Use index from the first series
    first = series_map[num_cols[0]]
    return first.index, series_map

def history_plot(y: Union[pd.Series, pd.DataFrame], series: Optional[str] = None, title: Optional[str] = None, height: int = 300):
    """Return a Plotly Figure showing the history.

    Parameters
    ----------
    y : pd.Series or pd.DataFrame
        Time series or table with time index and numeric columns.
    series : str, optional
        If DataFrame, choose a specific column to plot. If None and multiple columns are numeric,
        all will be plotted (one line per series).
    title : str, optional
    height : int
    """
    idx, series_map = _coerce_series(y, series=series)
    fig = go.Figure()
    for name, s in series_map.items():
        # align on union index; reindex s to idx to avoid gaps
        s_aligned = s.reindex(idx)
        fig.add_trace(go.Scatter(x=s_aligned.index, y=s_aligned.values, mode="lines", name=str(name)))
    fig.update_layout(
        title=title or ("History" if series is None else f"History – {series}"),
        xaxis_title="Date",
        yaxis_title="Value",
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    return fig

def forecast_plot(history: pd.Series, forecast_df: pd.DataFrame, title: Optional[str] = None, height: int = 320):
    """Plot history + forecast with optional mean/lower/upper columns in forecast_df."""
    if not isinstance(history, pd.Series):
        raise TypeError("history must be a pandas Series")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.index, y=history.values, mode="lines", name="history"))
    if "mean" in forecast_df.columns:
        x = forecast_df.index if isinstance(forecast_df.index, pd.DatetimeIndex) else list(range(len(history), len(history)+len(forecast_df)))
        fig.add_trace(go.Scatter(x=x, y=forecast_df["mean"].values, mode="lines", name="forecast"))
        if "lower" in forecast_df.columns and "upper" in forecast_df.columns:
            fig.add_trace(go.Scatter(
                x=list(x)+list(x)[::-1],
                y=list(forecast_df["upper"].values)+list(forecast_df["lower"].values)[::-1],
                fill="toself", mode="lines", line=dict(width=0), name="95% CI", opacity=0.2
            ))
    else:
        # If it's a plain Series/array-like
        x = forecast_df.index if isinstance(forecast_df, pd.Series) else list(range(len(history), len(history)+len(forecast_df)))
        y = forecast_df.values if hasattr(forecast_df, "values") else forecast_df
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="forecast"))
    fig.update_layout(title=title or "Forecast", height=height)
    return fig

def residuals_plot(y_true: Sequence[float], y_pred: Sequence[float], title: Optional[str] = None, height: int = 280):
    import numpy as np
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    e = y_true - y_pred[:len(y_true)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=e, mode="lines", name="residuals"))
    fig.update_layout(title=title or "Residuals", height=height, xaxis_title="Index", yaxis_title="Error")
    return fig

import streamlit as st
from typing import Dict, Any
import plotly.graph_objects as go

# import your code that builds `out` and the figure factory
# from your_module import out, make_plotly_figures_nested

st.set_page_config(page_title="AFMo Study Plots", layout="wide")

@st.cache_resource(show_spinner=False)
def build_figs(_out_dict: dict) -> Dict[str, Dict[str, Any]]:
    """Cache figure construction; underscore tells Streamlit not to hash the dict deeply."""
    return make_plotly_figures_nested(_out_dict)

def _render_simple_mapping(container, title: str, mapping: Dict[str, go.Figure]):
    """Render a flat mapping of name -> Plotly figure."""
    if not mapping:
        return
    with container.expander(title, expanded=False):
        for key in sorted(mapping.keys(), key=lambda x: str(x)):
            container.plotly_chart(mapping[key], use_container_width=True)

def _render_pred_eval(container, mapping: Dict[str, Dict[str, go.Figure]]):
    """Render the nested pred_eval mapping: pred_metric -> metric -> figure."""
    if not mapping:
        return
    with container.expander("pred_eval", expanded=False):
        for pred_metric in sorted(mapping.keys(), key=lambda x: str(x)):
            submap = mapping[pred_metric]
            container.markdown(f"**pred_metric: `{pred_metric}`**")
            for metric in sorted(submap.keys(), key=lambda x: str(x)):
                container.plotly_chart(submap[metric], use_container_width=True)

def _render_best_method(container, mapping: Dict[str, go.Figure]):
    """Render best_method distribution if present."""
    if not mapping:
        return
    with container.expander("best_method", expanded=True):
        if "distribution" in mapping:
            container.plotly_chart(mapping["distribution"], use_container_width=True)

def _render_best_method_eval(container, mapping: Dict[str, go.Figure]):
    """Render best_method_eval content such as the quadrant plot."""
    if not mapping:
        return
    with container.expander("best_method_eval", expanded=True):
        if "quadrant" in mapping:
            container.plotly_chart(mapping["quadrant"], use_container_width=True)

def render_split(col, split_name: str, figs_for_split: Dict[str, Any]):
    """Render all plot families for a split into a given column."""
    col.header(split_name.capitalize())

    # features: dict[feature] -> fig
    _render_simple_mapping(col, "features", figs_for_split.get("features", {}))

    # fc_eval: dict[metric] -> fig
    _render_simple_mapping(col, "fc_eval", figs_for_split.get("fc_eval", {}))

    # pred: dict[metric] -> fig (colored by predictor)
    _render_simple_mapping(col, "pred", figs_for_split.get("pred", {}))

    # pred_eval: dict[pred_metric][metric] -> fig
    _render_pred_eval(col, figs_for_split.get("pred_eval", {}))

    # best_method: distribution
    _render_best_method(col, figs_for_split.get("best_method", {}))

    # test-only: best_method_eval -> quadrant
    if split_name == "test":
        _render_best_method_eval(col, figs_for_split.get("best_method_eval", {}))