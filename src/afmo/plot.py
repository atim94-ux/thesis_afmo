"""Utilities for AFMo (src/afmo/plot.py)"""
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, Any

def history_plot(df: pd.DataFrame, columns: list) -> go.Figure:
    """
    Robust line plot for one or more series.
    - Only plots columns that exist and have at least 2 finite points
    - Coerces to numeric and drops NaNs
    - Downsamples if necessary to avoid rendering issues
    """
    fig = go.Figure()
    if df is None or df.empty or not columns:
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        return fig

    # Ensure DatetimeIndex or an ordered numeric index
    x_index = df.index
    # Downsample index if very long to reduce canvas load
    max_points = 20000  # safe upper bound for smooth plotting
    step = max(1, int(len(x_index) / max_points))

    plotted = False
    for col in columns:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.shape[0] < 2:
            continue
        s = s.iloc[::step]  # position-based indexing into DataFrame
        xi = s.index
        yi = s.values
        if len(yi) < 2:
            continue
        fig.add_scatter(x=xi, y=yi, mode="lines", name=str(col))
        plotted = True

    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    if not plotted:
        # Add a small annotation instead of returning an empty/invalid canvas
        fig.add_annotation(text="No plottable data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    return fig


def forecast_plot(df: pd.DataFrame, base_col: str, fc: pd.DataFrame, title: str = "Forecast") -> go.Figure:
    # Plot history from `df[base_col]` plus a forecast DataFrame `fc`
    # with columns: mean[, lower, upper] and a DatetimeIndex.
    fig = go.Figure()
    if base_col in df.columns:
        fig.add_scatter(x=df.index, y=df[base_col], mode="lines", name=f"History: {base_col}")
    if "mean" in fc.columns:
        fig.add_scatter(x=fc.index, y=fc["mean"], mode="lines", name="Forecast")
    if {"lower", "upper"}.issubset(fc.columns):
        fig.add_scatter(
            x=list(fc.index) + list(fc.index[::-1]),
            y=list(fc["lower"]) + list(fc["upper"][::-1]),
            fill="toself",
            opacity=0.2,
            name="Interval",
            mode="lines",
            showlegend=True,
        )
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=40, b=10))
    return fig

def _flatten_features(out: dict, split: str) -> pd.DataFrame:
    """Return long-form DataFrame with columns [ts, feature, value]."""
    df = out["splits"][split]["features"]
    df_long = df.copy()
    df_long = df_long.assign(ts=df_long.index)
    df_long = df_long.melt(id_vars="ts", var_name="feature", value_name="value")
    return df_long

def _flatten_fc_eval(out: dict, split: str) -> pd.DataFrame:
    """Return long-form DataFrame with columns [ts, metric, value]."""
    fc_eval = out["splits"][split]["fc_eval"]
    rows = []
    for metric, per_ts in fc_eval.items():
        for ts, val in per_ts.items():
            rows.append({"ts": ts, "metric": metric, "value": val})
    return pd.DataFrame(rows)

def _flatten_pred(out: dict, split: str) -> pd.DataFrame:
    """
    Return long-form DataFrame with columns [ts, predictor, metric, value].
    Uses the 'mean' from each prediction band.
    """
    pred = out["splits"][split]["pred"]
    rows = []
    for predictor, per_ts in pred.items():
        for ts, per_metric in per_ts.items():
            for metric, band in per_metric.items():
                if isinstance(band, dict) and "mean" in band:
                    rows.append({"ts": ts, "predictor": predictor, "metric": metric, "value": band["mean"]})
    return pd.DataFrame(rows)

def _flatten_pred_eval(out: dict, split: str) -> pd.DataFrame:
    """Return long-form DataFrame with columns [ts, predictor, pred_metric, metric, value]."""
    pred_eval = out["splits"][split]["pred_eval"]
    rows = []
    for predictor, per_pred_metric in pred_eval.items():
        for pred_metric, per_metric in per_pred_metric.items():
            for metric, per_ts in per_metric.items():
                for ts, val in per_ts.items():
                    rows.append({
                        "ts": ts,
                        "predictor": predictor,
                        "pred_metric": pred_metric,
                        "metric": metric,
                        "value": val
                    })
    return pd.DataFrame(rows)

def _flatten_best_method(out: dict, split: str) -> pd.DataFrame:
    """Return DataFrame with columns [ts, best_method]."""
    bm = out["splits"][split]["best_method"]
    return pd.DataFrame([{"ts": ts, "best_method": method} for ts, method in bm.items()])

def make_plotly_figures_nested(out: dict, splits=("train", "val", "test")) -> Dict[str, Dict[str, Any]]:
    """
    Build a nested dict of Plotly figures:
      figs[split]["features"][<feature>] = histogram
      figs[split]["fc_eval"][<metric>] = histogram
      figs[split]["pred"][<metric>] = histogram (means), colored by predictor
      figs[split]["pred_eval"][<pred_metric>][<metric>] = histogram, colored by predictor
      figs[split]["best_method"]["distribution"] = bar chart
      figs["test"]["best_method_eval"]["quadrant"] = scatter with thresholds
    """
    figs: Dict[str, Dict[str, Any]] = {}

    for split in splits:
        figs[split] = {}

        # features per feature
        try:
            df_feat = _flatten_features(out, split)
            if not df_feat.empty:
                figs[split]["features"] = {}
                for feature, d in df_feat.groupby("feature"):
                    fig = px.histogram(d, x="value", nbins=40, opacity=0.85,
                                       title=f"Feature histogram — {split} — feature: {feature}")
                    fig.update_layout(bargap=0.02, xaxis_title="value", yaxis_title="count")
                    figs[split]["features"][str(feature)] = fig
        except KeyError:
            pass

        # fc_eval per metric
        try:
            df_fce = _flatten_fc_eval(out, split)
            if not df_fce.empty:
                figs[split]["fc_eval"] = {}
                for metric, d in df_fce.groupby("metric"):
                    fig = px.histogram(d, x="value", nbins=40, opacity=0.85,
                                       title=f"fc_eval histogram — {split} — metric: {metric}")
                    fig.update_layout(bargap=0.02, xaxis_title="value", yaxis_title="count")
                    figs[split]["fc_eval"][str(metric)] = fig
        except KeyError:
            pass

        # pred per forecast metric, colored by predictor
        try:
            df_pred = _flatten_pred(out, split)
            if not df_pred.empty:
                figs[split]["pred"] = {}
                for metric, d in df_pred.groupby("metric"):
                    fig = px.histogram(d, x="value", color="predictor", nbins=40, opacity=0.75,
                                       title=f"pred histogram (mean) — {split} — metric: {metric}")
                    fig.update_layout(bargap=0.02, xaxis_title="mean value", yaxis_title="count")
                    figs[split]["pred"][str(metric)] = fig
        except KeyError:
            pass

        # pred_eval per pred_metric × metric, colored by predictor
        try:
            df_pe = _flatten_pred_eval(out, split)
            if not df_pe.empty:
                figs[split]["pred_eval"] = {}
                for (pred_metric, metric), d in df_pe.groupby(["pred_metric", "metric"]):
                    figs[split]["pred_eval"].setdefault(str(pred_metric), {})
                    fig = px.histogram(d, x="value", color="predictor", nbins=40, opacity=0.75,
                                       title=f"pred_eval histogram — {split} — pred_metric: {pred_metric} — metric: {metric}")
                    fig.update_layout(bargap=0.02, xaxis_title="value", yaxis_title="count")
                    figs[split]["pred_eval"][str(pred_metric)][str(metric)] = fig
        except KeyError:
            pass

        # best_method distribution
        try:
            df_bm = _flatten_best_method(out, split)
            if not df_bm.empty:
                counts = df_bm["best_method"].value_counts().reset_index()
                counts.columns = ["best_method", "count"]
                fig = px.bar(counts, x="best_method", y="count", text="count",
                             title=f"best_method frequency — {split}")
                fig.update_traces(textposition="outside")
                fig.update_layout(xaxis_title="best_method", yaxis_title="count")
                figs[split].setdefault("best_method", {})
                figs[split]["best_method"]["distribution"] = fig
        except KeyError:
            pass

    # quadrant only for test, if available
    try:
        quad = out["splits"]["test"]["best_method_eval"]["summary"]["quadrant"]
        x_vals: dict = quad["x_values"]
        y_vals: dict = quad["y_values"]
        correct: dict = quad["correct_values"]
        x_thr = quad.get("x_thresh_default", 0.5)
        y_thr = quad.get("y_thresh_default", None)

        rows = []
        for ts, x in x_vals.items():
            y = y_vals.get(ts)
            if y is None:
                continue
            c = bool(correct.get(ts, False))
            rows.append({"ts": ts, "x": float(x), "y": float(y), "correct": "correct" if c else "wrong"})
        dfq = pd.DataFrame(rows)
        if not dfq.empty:
            figq = px.scatter(dfq, x="x", y="y", color="correct", hover_name="ts",
                              title="Quadrant best_method_eval — test",
                              labels={"x": quad.get("x_metric", "x"), "y": quad.get("y_metric", "y")})
            figq.add_shape(type="line", x0=x_thr, x1=x_thr, y0=dfq["y"].min(), y1=dfq["y"].max(), line=dict(dash="dash"))
            if y_thr is not None:
                figq.add_shape(type="line", x0=dfq["x"].min(), x1=dfq["x"].max(), y0=y_thr, y1=y_thr, line=dict(dash="dash"))
            figq.update_layout(xaxis_title=f"{quad.get('x_metric','x')} (higher = earlier match)",
                               yaxis_title=f"{quad.get('y_metric','y')} (higher = more confidence)")
            figs.setdefault("test", {}).setdefault("best_method_eval", {})
            figs["test"]["best_method_eval"]["quadrant"] = figq
    except KeyError:
        pass

    return figs


# def make_plotly_figures_nested(out: dict, splits=("train", "val", "test")) -> Dict[str, Dict[str, Any]]:
#     """
#     Build a nested dict of Plotly figures:
#       figs[split]["features"][<feature>] = histogram figure
#       figs[split]["fc_eval"][<metric>] = histogram figure
#       figs[split]["pred"][<metric>] = histogram (mean values), colored by predictor
#       figs[split]["pred_eval"][<pred_metric>][<metric>] = histogram, colored by predictor
#       figs[split]["best_method"]["distribution"] = bar chart of frequencies
#       figs["test"]["best_method_eval"]["quadrant"] = quadrant scatter (if available)
#     Only non-empty plots are created.
#     """
#     figs: Dict[str, Dict[str, Any]] = {}

#     for split in splits:
#         figs[split] = {}

#         # features: one histogram per feature
#         try:
#             df_feat = _flatten_features(out, split)
#             if not df_feat.empty:
#                 figs[split]["features"] = {}
#                 for feature, d in df_feat.groupby("feature"):
#                     d = d.rename(columns={'value': feature}, errors='raise')
#                     fig = px.histogram(d, x=feature, nbins=40, opacity=0.85,
#                                        title=f"Feature histogram — {split} — feature: {feature}")
#                     fig.update_layout(bargap=0.02, xaxis_title="value", yaxis_title="count")
#                     figs[split]["features"][str(feature)] = fig
#         except KeyError:
#             pass

#         # fc_eval: one histogram per metric
#         try:
#             df_fce = _flatten_fc_eval(out, split)
#             if not df_fce.empty:
#                 figs[split]["fc_eval"] = {}
#                 for metric, d in df_fce.groupby("metric"):
#                     d = d.rename(columns={'value': metric}, errors='raise')
#                     fig = px.histogram(d, x=metric, nbins=40, opacity=0.85,
#                                        title=f"fc_eval histogram — {split} — metric: {metric}")
#                     fig.update_layout(bargap=0.02, xaxis_title="value", yaxis_title="count")
#                     figs[split]["fc_eval"][str(metric)] = fig
#         except KeyError:
#             pass

#         # pred: one histogram per forecast metric, colored by predictor
#         try:
#             df_pred = _flatten_pred(out, split)
#             if not df_pred.empty:
#                 figs[split]["pred"] = {}
#                 for metric, d in df_pred.groupby("metric"):
#                     d = d.rename(columns={'value': metric}, errors='raise')
#                     fig = px.histogram(d, x=metric, color="predictor", nbins=40, opacity=0.75,
#                                        title=f"pred histogram (mean) — {split} — metric: {metric}")
#                     fig.update_layout(bargap=0.02, xaxis_title="mean value", yaxis_title="count")
#                     figs[split]["pred"][str(metric)] = fig
#         except KeyError:
#             pass

#         # pred_eval: one histogram per (pred_metric × metric), colored by predictor
#         try:
#             df_pe = _flatten_pred_eval(out, split)
#             if not df_pe.empty:
#                 figs[split]["pred_eval"] = {}
#                 for (pred_metric, metric), d in df_pe.groupby(["pred_metric", "metric"]):
#                     # ensure nested dict exists
#                     if str(pred_metric) not in figs[split]["pred_eval"]:
#                         figs[split]["pred_eval"][str(pred_metric)] = {}
#                     d = d.rename(columns={'value': pred_metric}, errors='raise')
#                     fig = px.histogram(d, x=pred_metric, color="predictor", nbins=40, opacity=0.75,
#                                        title=f"pred_eval histogram — {split} — pred_metric: {pred_metric} — metric: {metric}")
#                     fig.update_layout(bargap=0.02, xaxis_title="value", yaxis_title="count")
#                     figs[split]["pred_eval"][str(pred_metric)][str(metric)] = fig
#         except KeyError:
#             pass

#         # best_method: frequency bar
#         try:
#             df_bm = _flatten_best_method(out, split)
#             if not df_bm.empty:
#                 counts = df_bm["best_method"].value_counts().reset_index()
#                 counts.columns = ["best_method", "count"]
#                 fig = px.bar(counts, x="best_method", y="count", text="count",
#                              title=f"best_method frequency — {split}")
#                 fig.update_traces(textposition="outside")
#                 fig.update_layout(xaxis_title="best_method", yaxis_title="count")
#                 figs[split].setdefault("best_method", {})
#                 figs[split]["best_method"]["distribution"] = fig
#         except KeyError:
#             pass

#     # quadrant only for test if available
#     try:
#         quad = out["splits"]["test"]["best_method_eval"]["summary"]["quadrant"]
#         x_vals: dict = quad["x_values"]
#         y_vals: dict = quad["y_values"]
#         correct: dict = quad["correct_values"]
#         x_thr = quad.get("x_thresh_default", 0.5)
#         y_thr = quad.get("y_thresh_default", None)

#         rows = []
#         for ts, x in x_vals.items():
#             y = y_vals.get(ts)
#             if y is None:
#                 continue
#             c = bool(correct.get(ts, False))
#             rows.append({"ts": ts, "x": float(x), "y": float(y), "correct": "correct" if c else "wrong"})
#         dfq = pd.DataFrame(rows)
#         if not dfq.empty:
#             figq = px.scatter(dfq, x="x", y="y", color="correct", hover_name="ts",
#                               title="Quadrant best_method_eval — test",
#                               labels={"x": quad.get("x_metric", "x"), "y": quad.get("y_metric", "y")})
#             figq.add_shape(type="line", x0=x_thr, x1=x_thr, y0=dfq["y"].min(), y1=dfq["y"].max(), line=dict(dash="dash"))
#             if y_thr is not None:
#                 figq.add_shape(type="line", x0=dfq["x"].min(), x1=dfq["x"].max(), y0=y_thr, y1=y_thr, line=dict(dash="dash"))
#             figq.update_layout(xaxis_title=f"{quad.get('x_metric','x')} (higher = earlier match)",
#                                yaxis_title=f"{quad.get('y_metric','y')} (higher = more confidence)")
#             figs.setdefault("test", {}).setdefault("best_method_eval", {})
#             figs["test"]["best_method_eval"]["quadrant"] = figq
#     except KeyError:
#         pass

#     return figs


# def plot_best_method_quadrant(out: dict) -> Dict[str, go.Figure]:
#     """
#     Build a dictionary of Plotly figures keyed by a descriptive name.
#     Histograms are fully separated by their categories:
#       features: one per feature
#       fc_eval: one per metric
#       pred: one per forecast metric (colored by predictor)
#       pred_eval: one per pred_metric × metric (colored by predictor)
#       best_method: one bar chart per split
#       quadrant: one scatter for test split
#     """
#     figs: Dict[str, go.Figure] = {}
#     figs.update(make_quadrant_best_method_eval(out))
#     return figs

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# central place to keep consistent sizes and styling
_MPL_SIZES = dict(title=15, label=12, tick=11)

def _style_axes(ax, *, title: str, xlabel: str, ylabel: str, grid: bool = False):
    ax.set_title(title, fontsize=_MPL_SIZES["title"])
    ax.set_xlabel(xlabel, fontsize=_MPL_SIZES["label"])
    ax.set_ylabel(ylabel, fontsize=_MPL_SIZES["label"])
    ax.tick_params(labelsize=_MPL_SIZES["tick"])
    ax.set_facecolor("white")
    ax.grid(grid, alpha=0.25)
    if ax.figure is not None:
        ax.figure.set_facecolor("white")

def make_plotly_figures_nested(out: dict, splits: Tuple[str, ...] = ("train", "val", "test")) -> Dict[str, Dict[str, Any]]:
    """
    Returns the same nested dict structure as before, but all figures are Matplotlib figures:
      figs[split]["features"][<feature>] = histogram figure
      figs[split]["fc_eval"][<metric>] = histogram figure
      figs[split]["pred"][<metric>] = histogram (mean values), colored by predictor
      figs[split]["pred_eval"][<pred_metric>][<metric>] = histogram, colored by predictor
      figs[split]["best_method"]["distribution"] = bar chart of frequencies
      figs["test"]["best_method_eval"]["quadrant"] = quadrant scatter (if available)
    """
    figs: Dict[str, Dict[str, Any]] = {}

    for split in splits:
        figs[split] = {}

        # features: one histogram per feature
        try:
            df_feat = _flatten_features(out, split)
            if not df_feat.empty:
                figs[split]["features"] = {}
                for feature, d in df_feat.groupby("feature"):
                    d = d.rename(columns={"value": feature}, errors="raise")
                    vals = d[feature].dropna().to_numpy()
                    if vals.size == 0:
                        continue
                    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor="white")
                    ax.hist(vals, bins=40, alpha=0.9)
                    _style_axes(
                        ax,
                        title=f"Feature histogram — {split} — feature: {feature}",
                        xlabel=str(feature),
                        ylabel="count",
                    )
                    fig.tight_layout()
                    figs[split]["features"][str(feature)] = fig
        except KeyError:
            pass

        # fc_eval: one histogram per metric
        try:
            df_fce = _flatten_fc_eval(out, split)
            if not df_fce.empty:
                figs[split]["fc_eval"] = {}
                for metric, d in df_fce.groupby("metric"):
                    d = d.rename(columns={"value": metric}, errors="raise")
                    vals = d[metric].dropna().to_numpy()
                    if vals.size == 0:
                        continue
                    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor="white")
                    ax.hist(vals, bins=40, alpha=0.9)
                    _style_axes(
                        ax,
                        title=f"fc_eval histogram — {split} — metric: {metric}",
                        xlabel=str(metric),
                        ylabel="count",
                    )
                    fig.tight_layout()
                    figs[split]["fc_eval"][str(metric)] = fig
        except KeyError:
            pass

        # pred: one histogram per forecast metric, colored by predictor
        try:
            df_pred = _flatten_pred(out, split)
            if not df_pred.empty:
                figs[split]["pred"] = {}
                for metric, d in df_pred.groupby("metric"):
                    d = d.rename(columns={"value": metric}, errors="raise")
                    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor="white")
                    drawn = False
                    for predictor, dd in d.groupby("predictor"):
                        vals = dd[metric].dropna().to_numpy()
                        if vals.size == 0:
                            continue
                        ax.hist(vals, bins=40, alpha=0.6, label=str(predictor))
                        drawn = True
                    if not drawn:
                        plt.close(fig)
                        continue
                    _style_axes(
                        ax,
                        title=f"pred histogram (mean) — {split} — metric: {metric}",
                        xlabel=f"mean {metric}",
                        ylabel="count",
                    )
                    ax.legend(title="predictor", fontsize=_MPL_SIZES["tick"])
                    fig.tight_layout()
                    figs[split]["pred"][str(metric)] = fig
        except KeyError:
            pass

        # pred_eval: one histogram per (pred_metric × metric), colored by predictor
        try:
            df_pe = _flatten_pred_eval(out, split)
            if not df_pe.empty:
                figs[split]["pred_eval"] = {}
                for (pred_metric, metric), d in df_pe.groupby(["pred_metric", "metric"]):
                    figs[split]["pred_eval"].setdefault(str(pred_metric), {})
                    d = d.rename(columns={"value": pred_metric}, errors="raise")
                    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor="white")
                    drawn = False
                    for predictor, dd in d.groupby("predictor"):
                        vals = dd[pred_metric].dropna().to_numpy()
                        if vals.size == 0:
                            continue
                        ax.hist(vals, bins=40, alpha=0.6, label=str(predictor))
                        drawn = True
                    if not drawn:
                        plt.close(fig)
                        continue
                    _style_axes(
                        ax,
                        title=f"pred_eval histogram — {split} — pred_metric: {pred_metric} — metric: {metric}",
                        xlabel=str(pred_metric),
                        ylabel="count",
                    )
                    ax.legend(title="predictor", fontsize=_MPL_SIZES["tick"])
                    fig.tight_layout()
                    figs[split]["pred_eval"][str(pred_metric)][str(metric)] = fig
        except KeyError:
            pass

        # best_method: frequency bar
        try:
            df_bm = _flatten_best_method(out, split)
            if not df_bm.empty:
                counts = df_bm["best_method"].value_counts().reset_index()
                counts.columns = ["best_method", "count"]
                if not counts.empty:
                    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor="white")
                    xs = np.arange(len(counts))
                    ax.bar(xs, counts["count"].to_numpy())
                    ax.set_xticks(xs, counts["best_method"].astype(str).tolist(), rotation=30, ha="right")
                    for x, y in zip(xs, counts["count"].to_numpy()):
                        ax.text(x, y, str(int(y)), ha="center", va="bottom", fontsize=_MPL_SIZES["tick"])
                    _style_axes(
                        ax,
                        title=f"best_method frequency — {split}",
                        xlabel="best_method",
                        ylabel="count",
                    )
                    fig.tight_layout()
                    figs[split].setdefault("best_method", {})
                    figs[split]["best_method"]["distribution"] = fig
        except KeyError:
            pass

    # quadrant only for test if available
    try:
        quad = out["splits"]["test"]["best_method_eval"]["summary"]["quadrant"]
        x_vals: dict = quad["x_values"]
        y_vals: dict = quad["y_values"]
        correct: dict = quad["correct_values"]
        x_thr = quad.get("x_thresh_default", 0.5)
        y_thr = quad.get("y_thresh_default", None)

        rows = []
        for ts, x in x_vals.items():
            y = y_vals.get(ts)
            if y is None:
                continue
            rows.append({"ts": ts, "x": float(x), "y": float(y), "correct": bool(correct.get(ts, False))})
        dfq = pd.DataFrame(rows)
        if not dfq.empty:
            fig, ax = plt.subplots(figsize=(7, 5.2), facecolor="white")
            for lbl, dd in dfq.groupby("correct"):
                ax.scatter(dd["x"].to_numpy(), dd["y"].to_numpy(), label=("correct" if lbl else "wrong"), alpha=0.9)
            ax.axvline(x_thr, linestyle="--", color="k", linewidth=1)
            if y_thr is not None:
                ax.axhline(y_thr, linestyle="--", color="k", linewidth=1)
            _style_axes(
                ax,
                title="Quadrant best_method_eval — test",
                xlabel=f"{quad.get('x_metric','x')} (higher = earlier match)",
                ylabel=f"{quad.get('y_metric','y')} (higher = more confidence)",
                grid=True,
            )
            ax.legend(title="label", fontsize=_MPL_SIZES["tick"])
            fig.tight_layout()
            figs.setdefault("test", {}).setdefault("best_method_eval", {})
            figs["test"]["best_method_eval"]["quadrant"] = fig
    except KeyError:
        pass

    return figs


def plot_best_method_quadrant(out: dict) -> Dict[str, Any]:
    """
    Returns a dict with a single Matplotlib figure for the test split quadrant scatter, if available.
    """
    out_figs: Dict[str, Any] = {}

    try:
        quad = out["splits"]["test"]["best_method_eval"]["summary"]["quadrant"]
        x_vals: dict = quad["x_values"]
        y_vals: dict = quad["y_values"]
        correct: dict = quad["correct_values"]
        x_thr = quad.get("x_thresh_default", 0.5)
        y_thr = quad.get("y_thresh_default", None)

        rows = []
        for ts, x in x_vals.items():
            y = y_vals.get(ts)
            if y is None:
                continue
            rows.append({"ts": ts, "x": float(x), "y": float(y), "correct": bool(correct.get(ts, False))})
        dfq = pd.DataFrame(rows)
        if not dfq.empty:
            fig, ax = plt.subplots(figsize=(7, 5.2), facecolor="white")
            for lbl, dd in dfq.groupby("correct"):
                ax.scatter(dd["x"].to_numpy(), dd["y"].to_numpy(), label=("correct" if lbl else "wrong"), alpha=0.9)
            ax.axvline(x_thr, linestyle="--", color="k", linewidth=1)
            if y_thr is not None:
                ax.axhline(y_thr, linestyle="--", color="k", linewidth=1)
            _style_axes(
                ax,
                title="Quadrant best_method_eval — test",
                xlabel=f"{quad.get('x_metric','x')} (higher = earlier match)",
                ylabel=f"{quad.get('y_metric','y')} (higher = more confidence)",
                grid=True,
            )
            ax.legend(title="label", fontsize=_MPL_SIZES["tick"])
            fig.tight_layout()
            out_figs["Quadrant best_method_eval — test"] = fig
    except KeyError:
        pass

    return out_figs

# === New: builders that return figures for the Evaluation page (decoupled from Streamlit layout) ===
def make_assoc_heatmaps_for_split(dict_res: dict, split_name: str):
    """
    Build Seaborn/Matplotlib heatmap figures for one split.
    Returns a list of (title, matplotlib_figure) tuples.
    Titles already include whether it's Spearman or Partial Spearman and the sub-block.
    Also includes: predictors_vs_features (rows=Feature, cols=Predictor) per (pred_metric × fc_metric).
    """
    import numpy as _np
    import pandas as _pd
    try:
        import seaborn as sns  # type: ignore
        import matplotlib.pyplot as plt  # type: ignore
        HAS_SNS = True
    except Exception:
        import matplotlib.pyplot as plt  # type: ignore
        HAS_SNS = False

    def _mk_heatmap_fig(M, rows, cols, title):
        if M.size == 0 or len(rows) == 0 or len(cols) == 0 or _np.all(_np.isnan(M)):
            return None
        fig = plt.figure(figsize=(min(10, 2 + 0.32*len(cols)), min(10, 2 + 0.32*len(rows))), facecolor="white")
        ax = fig.gca(); ax.set_facecolor("white")
        if HAS_SNS:
            df = _pd.DataFrame(M, index=rows, columns=cols, dtype=float)
            sns.heatmap(df, ax=ax, vmin=-1.0, vmax=1.0, center=0.0, cmap="RdBu_r",
                        cbar=True, square=False, xticklabels=True, yticklabels=True,
                        annot=True)
        else:
            im = ax.imshow(M, aspect="auto", interpolation="nearest", vmin=-1.0, vmax=1.0, cmap="RdBu_r")
            fig.colorbar(im, ax=ax)
            ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right")
            ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
        ax.set_title(title)
        return fig

    def _build_fc_eval_features(assoc_method: dict):
        fc_block = (assoc_method or {}).get("fc_eval") or {}
        fc_metrics = sorted(fc_block.keys())
        features = sorted({feat for fc_metric in fc_metrics
                           for feat in (((fc_block.get(fc_metric) or {}).get("features")) or {}).keys()})
        if not features or not fc_metrics:
            return [], [], _np.empty((0,0))
        M = _np.full((len(features), len(fc_metrics)), _np.nan, dtype=float)
        for j, fc_metric in enumerate(fc_metrics):
            feats = (((fc_block.get(fc_metric) or {}).get("features")) or {})
            for i, feat in enumerate(features):
                res = feats.get(feat) or {}
                val = res.get("rho")
                M[i, j] = float(val) if isinstance(val, (int, float)) else _np.nan
        return features, fc_metrics, M

    def _build_pred_vs_features_per_fc(assoc_method: dict):
        out = {}
        block = (assoc_method or {}).get("pred_vs_features") or (assoc_method or {}).get("pred_eval_vs_features") or {}
        for predictor, feat_map in (block or {}).items():
            feats_all = sorted(set(feat_map.keys()))
            pred_metrics_all = sorted({pm for feat, d1 in feat_map.items() for pm in (d1 or {}).keys()})
            fc_metrics_all = sorted({fc for feat, d1 in feat_map.items() for pm, d2 in (d1 or {}).items() for fc in (d2 or {}).keys()})
            mats = {}
            for fc in fc_metrics_all:
                import numpy as _np
                M = _np.full((len(feats_all), len(pred_metrics_all)), _np.nan, dtype=float)
                for i, feat in enumerate(feats_all):
                    d1 = feat_map.get(feat) or {}
                    for j, pm in enumerate(pred_metrics_all):
                        res = (d1.get(pm) or {}).get(fc) or {}
                        v = res.get("rho")
                        M[i, j] = float(v) if isinstance(v, (int, float)) else _np.nan
                mats[fc] = M
            out[predictor] = {"features": feats_all, "pred_metrics": pred_metrics_all, "fc_metrics": fc_metrics_all, "matrices": mats}
        return out

    def _build_pred_vs_fc(assoc_method: dict):
        import numpy as _np
        block = (assoc_method or {}).get("pred_vs_fc") or (assoc_method or {}).get("pred_eval_vs_fc_eval") or {}
        result = {}
        for predictor, pm_map in (block or {}).items():
            pred_metrics = sorted(pm_map.keys())
            fc_metrics = sorted({fc for pm in pred_metrics for fc in ((pm_map.get(pm) or {}).keys())})
            if not pred_metrics or not fc_metrics:
                result[predictor] = ([], [], _np.empty((0,0)))
                continue
            M = _np.full((len(pred_metrics), len(fc_metrics)), _np.nan, dtype=float)
            for i, pm in enumerate(pred_metrics):
                d1 = pm_map.get(pm) or {}
                for j, fc in enumerate(fc_metrics):
                    res = (d1.get(fc) or {})
                    v = res.get("rho")
                    M[i, j] = float(v) if isinstance(v, (int, float)) else _np.nan
            result[predictor] = (pred_metrics, fc_metrics, M)
        return result

    # def _build_predictors_vs_features_by_pm_fc(assoc_method: dict):
    #     """
    #     Build matrices per (pred_metric, fc_metric): rows=features, cols=predictors.
    #     Source: assoc_method["pred_vs_features"] (fallback to "pred_eval_vs_features").
    #     Returns list of tuples: (pm, fc, features, predictors, M)
    #     """
    #     block = (assoc_method or {}).get("pred_vs_features") or (assoc_method or {}).get("pred_eval_vs_features") or {}
    #     if not block:
    #         return []
    #     import numpy as _np
    #     predictors = sorted(block.keys())
    #     # collect global pred_metrics and fc_metrics
    #     pred_metrics = set(); fc_metrics = set()
    #     for pred, feat_map in (block or {}).items():
    #         for feat, pm_map in (feat_map or {}).items():
    #             for pm, fc_map in (pm_map or {}).items():
    #                 pred_metrics.add(pm)
    #                 for fc in (fc_map or {}).keys():
    #                     fc_metrics.add(fc)
    #     pred_metrics = sorted(pred_metrics); fc_metrics = sorted(fc_metrics)
    #     out = []
    #     for pm in pred_metrics:
    #         for fc in fc_metrics:
    #             # determine features appearing for this (pm, fc)
    #             feats_set = set()
    #             for pred, feat_map in (block or {}).items():
    #                 for feat, pm_map in (feat_map or {}).items():
    #                     res = (((pm_map or {}).get(pm) or {}).get(fc) or {})
    #                     if isinstance(res, dict) and ("rho" in res):
    #                         feats_set.add(feat)
    #             features = sorted(feats_set)
    #             if not features or not predictors:
    #                 continue
    #             M = _np.full((len(features), len(predictors)), _np.nan, dtype=float)
    #             for j, pred in enumerate(predictors):
    #                 feat_map = block.get(pred) or {}
    #                 for i, feat in enumerate(features):
    #                     res = ((((feat_map.get(feat) or {}).get(pm) or {}).get(fc) or {}) or {})
    #                     v = res.get("rho")
    #                     if isinstance(v, (int, float)):
    #                         M[i, j] = float(v)
    #             if not _np.isfinite(M).any():
    #                 continue
    #             out.append((pm, fc, features, predictors, M))
    #     return out

    figures = []
    splits = (dict_res or {}).get("splits", {}) or {}
    if split_name not in splits:
        return figures
    assoc = (splits.get(split_name) or {}).get("assoc") or {}
    if not assoc:
        return figures


    figures = []
    splits = (dict_res or {}).get("splits", {}) or {}
    if split_name not in splits:
        return figures
    assoc = (splits.get(split_name) or {}).get("assoc") or {}
    if not assoc:
        return figures

    # Spearman blocks
    sp = assoc.get("spearman") or {}
    rows, cols, M = _build_fc_eval_features(sp)
    fig = _mk_heatmap_fig(M, rows, cols, "Spearman — fc_eval → features (ρ)")
    if fig is not None: figures.append(("Spearman — fc_eval → features (ρ)", fig))
    pvf = _build_pred_vs_features_per_fc(sp)
    for predictor, bundle in pvf.items():
        feats = bundle["features"]; pms = bundle["pred_metrics"]; fcs = bundle["fc_metrics"]
        for fc in fcs:
            M = bundle["matrices"].get(fc)
            if M is None or getattr(M, "size", 0) == 0: continue
            title = f"Spearman — pred_vs_features — {predictor} — {fc} (ρ)"
            fig = _mk_heatmap_fig(M, feats, pms, title)
            if fig is not None: figures.append((title, fig))
    pvfc = _build_pred_vs_fc(sp)
    for predictor, (rows, cols, M) in pvfc.items():
        if getattr(M, "size", 0) == 0: continue
        title = f"Spearman — pred_vs_fc — {predictor} (ρ)"
        fig = _mk_heatmap_fig(M, rows, cols, title)
        if fig is not None: figures.append((title, fig))
    # # predictors vs features per (pred_metric × fc_metric)
    # pvf2 = _build_predictors_vs_features_by_pm_fc(sp)
    # for pm, fc, feats, preds, M in pvf2:
    #     _title = f"Spearman — predictors_vs_features — rows=Feature, cols=Predictor — {pm} × {fc} (ρ)"
    #     _fig = _mk_heatmap_fig(M, feats, preds, _title)
    #     if _fig is not None: figures.append((_title, _fig))

    # Partial Spearman blocks
    ps = assoc.get("partial_spearman") or {}
    rows, cols, M = _build_fc_eval_features(ps)
    fig = _mk_heatmap_fig(M, rows, cols, "Partial Spearman — fc_eval → features (ρ)")
    if fig is not None: figures.append(("Partial Spearman — fc_eval → features (ρ)", fig))
    pvf = _build_pred_vs_features_per_fc(ps)
    for predictor, bundle in pvf.items():
        feats = bundle["features"]; pms = bundle["pred_metrics"]; fcs = bundle["fc_metrics"]
        for fc in fcs:
            M = bundle["matrices"].get(fc)
            if M is None or getattr(M, "size", 0) == 0: continue
            title = f"Partial Spearman — pred_vs_features — {predictor} — {fc} (ρ)"
            fig = _mk_heatmap_fig(M, feats, pms, title)
            if fig is not None: figures.append((title, fig))
    pvfc = _build_pred_vs_fc(ps)
    for predictor, (rows, cols, M) in pvfc.items():
        if getattr(M, "size", 0) == 0: continue
        title = f"Partial Spearman — pred_vs_fc — {predictor} (ρ)"
        fig = _mk_heatmap_fig(M, rows, cols, title)
        if fig is not None: figures.append((title, fig))
    # # predictors vs features per (pred_metric × fc_metric)
    # pvf2 = _build_predictors_vs_features_by_pm_fc(ps)
    # for pm, fc, feats, preds, M in pvf2:
    #     _title = f"Partial Spearman — predictors_vs_features — rows=Feature, cols=Predictor — {pm} × {fc} (ρ)"
    #     _fig = _mk_heatmap_fig(M, feats, preds, _title)
    #     if _fig is not None: figures.append((_title, _fig))

    return figures

def _build_predictors_vs_features_by_pm_fc(assoc_method: dict):
    """
    Build matrices per (pred_metric, fc_metric): rows=features, cols=predictors.
    Source: assoc_method["pred_vs_features"] (fallback to "pred_eval_vs_features").
    Returns list of tuples: (pm, fc, features, predictors, M)
    """
    import numpy as _np
    block = (assoc_method or {}).get("pred_vs_features") or (assoc_method or {}).get("pred_eval_vs_features") or {}
    if not block:
        return []
    predictors = sorted(block.keys())
    # collect global pred_metrics and fc_metrics
    pred_metrics = set(); fc_metrics = set()
    for pred, feat_map in (block or {}).items():
        for feat, pm_map in (feat_map or {}).items():
            for pm, fc_map in (pm_map or {}).items():
                pred_metrics.add(pm)
                for fc in (fc_map or {}).keys():
                    fc_metrics.add(fc)
    pred_metrics = sorted(pred_metrics); fc_metrics = sorted(fc_metrics)
    out = []
    for pm in pred_metrics:
        for fc in fc_metrics:
            # determine features appearing for this (pm, fc)
            feats_set = set()
            for pred, feat_map in (block or {}).items():
                for feat, pm_map in (feat_map or {}).items():
                    res = (((pm_map or {}).get(pm) or {}).get(fc) or {})
                    if isinstance(res, dict) and ("rho" in res):
                        feats_set.add(feat)
            features = sorted(feats_set)
            if not features or not predictors:
                continue
            M = _np.full((len(features), len(predictors)), _np.nan, dtype=float)
            for j, pred in enumerate(predictors):
                feat_map = block.get(pred) or {}
                for i, feat in enumerate(features):
                    res = ((((feat_map.get(feat) or {}).get(pm) or {}).get(fc) or {}) or {})
                    v = res.get("rho")
                    if isinstance(v, (int, float)):
                        M[i, j] = float(v)
            if not _np.isfinite(M).any():
                continue
            out.append((pm, fc, features, predictors, M))
    return out

    # figures = []
    # splits = (dict_res or {}).get("splits", {}) or {}
    # if split_name not in splits:
    #     return figures
    # assoc = (splits.get(split_name) or {}).get("assoc") or {}
    # if not assoc:
    #     return figures

    # # Spearman blocks
    # sp = assoc.get("spearman") or {}
    # rows, cols, M = _build_fc_eval_features(sp)
    # fig = _mk_heatmap_fig(M, rows, cols, "Spearman — fc_eval → features (ρ)")
    # if fig is not None: figures.append(("Spearman — fc_eval → features (ρ)", fig))
    # pvf = _build_pred_vs_features_per_fc(sp)
    # for predictor, bundle in pvf.items():
    #     feats = bundle["features"]; pms = bundle["pred_metrics"]; fcs = bundle["fc_metrics"]
    #     for fc in fcs:
    #         M = bundle["matrices"].get(fc)
    #         if M is None or getattr(M, "size", 0) == 0: continue
    #         title = f"Spearman — pred_vs_features — {predictor} — {fc} (ρ)"
    #         fig = _mk_heatmap_fig(M, feats, pms, title)
    #         if fig is not None: figures.append((title, fig))
    # pvfc = _build_pred_vs_fc(sp)
    # for predictor, (rows, cols, M) in pvfc.items():
    #     if getattr(M, "size", 0) == 0: continue
    #     title = f"Spearman — pred_vs_fc — {predictor} (ρ)"
    #     fig = _mk_heatmap_fig(M, rows, cols, title)
    #     if fig is not None: figures.append((title, fig))
    # # NEW: predictors vs features per (pred_metric × fc_metric)
    # pvf2 = _build_predictors_vs_features_by_pm_fc(sp)
    # for pm, fc, feats, preds, M in pvf2:
    #     _title = f"Spearman — predictors_vs_features — rows=Feature, cols=Predictor — {pm} × {fc} (ρ)"
    #     _fig = _mk_heatmap_fig(M, feats, preds, _title)
    #     if _fig is not None: figures.append((_title, _fig))

    # # Partial Spearman blocks
    # ps = assoc.get("partial_spearman") or {}
    # rows, cols, M = _build_fc_eval_features(ps)
    # fig = _mk_heatmap_fig(M, rows, cols, "Partial Spearman — fc_eval → features (ρ)")
    # if fig is not None: figures.append(("Partial Spearman — fc_eval → features (ρ)", fig))
    # pvf = _build_pred_vs_features_per_fc(ps)
    # for predictor, bundle in pvf.items():
    #     feats = bundle["features"]; pms = bundle["pred_metrics"]; fcs = bundle["fc_metrics"]
    #     for fc in fcs:
    #         M = bundle["matrices"].get(fc)
    #         if M is None or getattr(M, "size", 0) == 0: continue
    #         title = f"Partial Spearman — pred_vs_features — {predictor} — {fc} (ρ)"
    #         fig = _mk_heatmap_fig(M, feats, pms, title)
    #         if fig is not None: figures.append((title, fig))
    # pvfc = _build_pred_vs_fc(ps)
    # for predictor, (rows, cols, M) in pvfc.items():
    #     if getattr(M, "size", 0) == 0: continue
    #     title = f"Partial Spearman — pred_vs_fc — {predictor} (ρ)"
    #     fig = _mk_heatmap_fig(M, rows, cols, title)
    #     if fig is not None: figures.append((title, fig))
    # # NEW: predictors vs features per (pred_metric × fc_metric)
    # pvf2 = _build_predictors_vs_features_by_pm_fc(ps)
    # for pm, fc, feats, preds, M in pvf2:
    #     _title = f"Partial Spearman — predictors_vs_features — rows=Feature, cols=Predictor — {pm} × {fc} (ρ)"
    #     _fig = _mk_heatmap_fig(M, feats, preds, _title)
    #     if _fig is not None: figures.append((_title, _fig))

    # return figures


def make_pred_eval_violins_for_split(dict_res: dict, split_name: str):
    """
    Build Seaborn/Matplotlib violin figures (only body + median line) for one split.
    Returns a list of (title, matplotlib_figure) tuples.
    """
    import numpy as _np
    import pandas as _pd
    try:
        import seaborn as sns  # type: ignore
        import matplotlib.pyplot as plt  # type: ignore
        HAS_SNS = True
    except Exception:
        import matplotlib.pyplot as plt  # type: ignore
        HAS_SNS = False

    splits = (dict_res or {}).get("splits", {}) or {}
    if split_name not in splits:
        return []
    pred_eval = (splits.get(split_name) or {}).get("pred_eval") or {}
    if not pred_eval:
        return []

    # Collect predictors, pred_metrics, and fc_metrics
    predictors = sorted(pred_eval.keys())
    pred_metrics = sorted({pm for p in predictors for pm in (pred_eval.get(p) or {}).keys()})
    fc_metrics = sorted({fc for p in predictors for pm, d1 in ((pred_eval.get(p) or {}).items()) for fc in (d1 or {}).keys()})

    figures = []
    for pm in pred_metrics:
        for fc in fc_metrics:
            rows = []
            order = []
            for pred in predictors:
                ts_map = ((pred_eval.get(pred) or {}).get(pm) or {}).get(fc) or {}
                vals = []
                for _, v in (ts_map or {}).items():
                    try:
                        fv = float(v)
                    except Exception:
                        continue
                    if _np.isfinite(fv):
                        vals.append(fv)
                if vals:
                    order.append(pred)
                    for v in vals:
                        rows.append({"predictor": pred, "value": v})
            if not rows or not order:
                continue
            df_long = _pd.DataFrame(rows)
            # Build the figure
            fig = plt.figure(figsize=(min(10, 4 + 0.4*len(order)), 5), facecolor="white") # 2 instead of 4
            ax = fig.gca(); ax.set_facecolor("white")
            if HAS_SNS:
                import seaborn as sns  # type: ignore
                sns.violinplot(
                    data=df_long,
                    x="predictor", y="value",
                    #order=order,
                    inner=None,
                    cut=0,
                    scale="width",
                    width=0.8,
                    linewidth=0.8,
                    ax=ax,
                )
            else:
                # Fallback: use matplotlib violinplot
                parts = ax.violinplot([df_long[df_long["predictor"]==p]["value"].values for p in order],
                                      showmedians=False, showextrema=False)
                for pc in parts["bodies"]:
                    pc.set_facecolor("#2196f3")
                    pc.set_edgecolor("#0d47a1")
                    pc.set_alpha(0.55)
            # Median lines
            med = df_long.groupby("predictor")["value"].median()
            for i, pred in enumerate(order):
                y = med.get(pred, float("nan"))
                if not (y == y):  # NaN
                    continue
                ax.plot([i-0.22, i+0.22], [y, y], color="black", linewidth=2.2, solid_capstyle="butt")
            ax.set_title(f"{pm} × {fc}")
            ax.set_xlabel("Predictor")
            ax.set_ylabel("Value")
            ax.grid(False)
            try:
                import seaborn as sns  # type: ignore
                sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
            except Exception:
                pass
            figures.append((f"{pm} × {fc}", fig))
    return figures



# ================================================================
# NEW: Predictor–Feature relationship plots (matplotlib, export-ready)
# ------------------------------------------------
# These figures visualize how predictor performance (PRED_METRICS)
# relates to time-series FEATURES. They DO NOT change study.py.
# They strictly consume dict_res produced by afmo.study.run_experiment().
# Each builder returns: List[Tuple[str, matplotlib.figure.Figure]]
# where the title is human-readable and in English.
# ================================================================


def _extract_pred_vs_features_matrix(dict_res: dict, split_name: str, mode: str = "spearman"):
    """
    Build dictionaries to assemble matrices of rho(feature, pred_eval)
    for each predictor and for each fc_metric AND an aggregated "__ALL__" view.

    Returns (features_by_pred, pred_metrics_by_pred, fc_metrics_by_pred, matrices_by_pred):
      - features_by_pred[predictor] -> List[str]
      - pred_metrics_by_pred[predictor] -> List[str]
      - fc_metrics_by_pred[predictor] -> List[str]   (does not include "__ALL__")
      - matrices_by_pred[predictor] -> Dict[fc_metric or "__ALL__", 2D ndarray [n_features x n_pred_metrics]]
    """
    import numpy as _np

    split = ((dict_res or {}).get("splits") or {}).get(split_name) or {}
    assoc = (split.get("assoc") or {})
    block = (assoc.get(mode) or {}).get("pred_vs_features") or {}

    features_by_pred = {}
    pred_metrics_by_pred = {}
    fc_metrics_by_pred = {}
    matrices_by_pred = {}

    for predictor, feat_map in (block or {}).items():
        feats_all = sorted(set(feat_map.keys()))
        pred_metrics_all = sorted({pm for _feat, d1 in (feat_map or {}).items() for pm in (d1 or {}).keys()})
        fc_metrics_all = sorted({fc for _feat, d1 in (feat_map or {}).items() for _pm, d2 in (d1 or {}).items() for fc in (d2 or {}).keys()})
        if not feats_all or not pred_metrics_all:
            continue
        features_by_pred[predictor] = feats_all
        pred_metrics_by_pred[predictor] = pred_metrics_all
        fc_metrics_by_pred[predictor] = fc_metrics_all

        mats = {}

        # Per-fc matrices
        for fc in (fc_metrics_all or []):
            M = _np.full((len(feats_all), len(pred_metrics_all)), _np.nan, dtype=float)
            for i, feat in enumerate(feats_all):
                d1 = (feat_map.get(feat) or {})
                for j, pm in enumerate(pred_metrics_all):
                    res = (d1.get(pm) or {})
                    r = (res.get(fc) or {})
                    v = r.get("rho")
                    try:
                        fv = float(v)
                        if _np.isfinite(fv):
                            M[i, j] = fv
                    except Exception:
                        pass
            mats[fc] = M

        # Aggregated matrix across all fc-metrics
        M_all = _np.full((len(feats_all), len(pred_metrics_all)), _np.nan, dtype=float)
        for i, feat in enumerate(feats_all):
            d1 = (feat_map.get(feat) or {})
            for j, pm in enumerate(pred_metrics_all):
                res = (d1.get(pm) or {})
                vals = []
                for _fc, _res in (res or {}).items():
                    v = (_res or {}).get("rho")
                    try:
                        fv = float(v)
                        if _np.isfinite(fv):
                            vals.append(fv)
                    except Exception:
                        pass
                if vals:
                    M_all[i, j] = float(_np.mean(vals))
        mats["__ALL__"] = M_all

        matrices_by_pred[predictor] = mats

    return features_by_pred, pred_metrics_by_pred, fc_metrics_by_pred, matrices_by_pred
def make_pred_feature_heatmaps_for_split(dict_res: dict, split_name: str, mode: str = "spearman"):
    """
    Create one Matplotlib heatmap per predictor (aggregated across all fc_metrics).
    - Rows: FEATURES
    - Columns: PRED_METRICS (for predictors)
    - Cell: Spearman/Partial Spearman rho between feature value and predictor metric value across series.
    Returns: List[(title, fig)]
    """
    import numpy as _np
    import matplotlib.pyplot as plt  # type: ignore

    feats_by_pred, pms_by_pred, _fc_by_pred, M_by_pred = _extract_pred_vs_features_matrix(dict_res, split_name, mode=mode)
    out = []
    for predictor, mats in (M_by_pred or {}).items():
        # Prefer aggregated view if available; else fall back to any one fc metric
        M = mats.get("__ALL__")
        if M is None and mats:
            # pick the first stable key
            some_fc = sorted(mats.keys())[0]
            M = mats[some_fc]
        feats = feats_by_pred.get(predictor, [])
        pms = pms_by_pred.get(predictor, [])
        if M is None or M.size == 0 or len(feats) == 0 or len(pms) == 0 or _np.all(_np.isnan(M)):
            # generate an empty placeholder plot to keep layout predictable
            fig = plt.figure(figsize=(6, 3), facecolor="white")
            ax = fig.gca(); ax.set_facecolor("white")
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.set_axis_off()
            out.append((f"{mode.title()} — Predictor vs Features — {predictor} — {split_name}", fig))
            continue

        # Heatmap
        h, w = M.shape
        fig = plt.figure(figsize=(min(12, 2.5 + 0.35*w), min(12, 2.5 + 0.35*h)), facecolor="white")
        ax = fig.gca(); ax.set_facecolor("white")
        im = ax.imshow(M, aspect="auto", interpolation="nearest", vmin=-1.0, vmax=1.0, cmap="RdBu_r")
        ax.set_xticks(list(range(len(pms))), labels=[str(c) for c in pms], rotation=45, ha="right")
        ax.set_yticks(list(range(len(feats))), labels=[str(r) for r in feats])
        ax.set_title(f"{mode.title()} — Predictor vs Features — {predictor} — {split_name}")
        cb = fig.colorbar(im, ax=ax)
        cb.set_label("ρ")
        out.append((f"{mode.title()} — Predictor vs Features — {predictor} — {split_name}", fig))
    return out


def make_pred_feature_summarybars_for_split(dict_res: dict, split_name: str, mode: str = "spearman", topk: int = 8):
    """
    For each predictor, compute the mean rho across all (pred_metric × fc_metric) pairs for every feature,
    then plot the Top-K positive and Top-K negative features as a horizontal bar chart.
    Returns: List[(title, fig)]
    """
    import numpy as _np
    import matplotlib.pyplot as plt  # type: ignore

    feats_by_pred, pms_by_pred, fc_by_pred, M_by_pred = _extract_pred_vs_features_matrix(dict_res, split_name, mode=mode)
    out = []

    for predictor, mats in (M_by_pred or {}).items():
        # Build an aggregate vector per feature by averaging across pred_metrics and fc-metrics
        feats = feats_by_pred.get(predictor, [])
        if not feats:
            continue

        # Stack across matrices to aggregate across fc_metrics, then average across pred_metrics
        stacks = []
        for fc, M in (mats or {}).items():
            if M is None or not hasattr(M, "shape") or M.size == 0:
                continue
            stacks.append(M)
        if not stacks:
            continue

        T = _np.stack(stacks, axis=2)  # [n_features x n_pred_metrics x n_fc]
        # Average across pred_metrics and fc dimensions, ignoring NaNs
        agg = _np.nanmean(_np.nanmean(T, axis=2), axis=1)  # [n_features]

        # Select top/bottom features
        idx = _np.arange(len(feats))
        good = idx[_np.argsort(-agg)][:max(0, int(topk))]
        bad = idx[_np.argsort(agg)][:max(0, int(topk))]
        sel = list(bad[::-1]) + list(good)  # negatives (more negative) on top, then positives
        if not sel:
            continue

        vals = [float(agg[i]) if _np.isfinite(agg[i]) else 0.0 for i in sel]
        labels = [str(feats[i]) for i in sel]

        # Plot
        h = max(3.0, 0.45 * len(sel))
        fig = plt.figure(figsize=(8.5, h), facecolor="white")
        ax = fig.gca(); ax.set_facecolor("white")
        y = _np.arange(len(sel))
        ax.barh(y, vals)
        ax.set_yticks(y, labels=labels)
        ax.set_xlabel("Mean ρ across metrics")
        ax.set_title(f"{mode.title()} — Best/Worst features for {predictor} — {split_name}")
        ax.axvline(0.0, color="black", linewidth=0.8)
        fig.tight_layout()
        out.append((f"{mode.title()} — Best/Worst features — {predictor} — {split_name}", fig))

    return out
