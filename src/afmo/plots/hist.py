from __future__ import annotations
from typing import Iterable, Tuple, Any, Dict
from .base import PlotArtifact, Split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import get_plot_style

# central place to keep consistent sizes and styling
_MPL_SIZES = dict(title=15, label=12, tick=11)


def _mpl_hist_style_kwargs() -> Dict[str, Any]:
    """Return Matplotlib kwargs for hist/bar styling from the global plot style."""
    style = get_plot_style()
    kw: Dict[str, Any] = {}
    if style.face_color is not None:
        kw["color"] = style.face_color
    if style.edge_color is not None:
        kw["edgecolor"] = style.edge_color
    return kw


def _apply_violin_style(parts) -> None:
    """Apply global violin styling (bodies + median line) if configured."""
    style = get_plot_style()
    try:
        for pc in parts.get("bodies", []) or []:
            if style.face_color is not None:
                pc.set_facecolor(style.face_color)
            if style.edge_color is not None:
                pc.set_edgecolor(style.edge_color)
            pc.set_alpha(0.7)
    except Exception:
        pass

    try:
        med = parts.get("cmedians", None)
        if med is not None and style.median_color is not None:
            med.set_color(style.median_color)
            med.set_linewidth(2)
    except Exception:
        pass

    # Style extrema/mean lines to match the configured edge color
    try:
        if style.edge_color is not None:
            for key in ("cbars", "cmins", "cmaxes", "cmeans"):
                obj = parts.get(key, None)
                if obj is not None:
                    obj.set_color(style.edge_color)
                    try:
                        obj.set_linewidth(1.5)
                    except Exception:
                        pass
    except Exception:
        pass
def _style_axes(ax, *, title: str, xlabel: str, ylabel: str, grid: bool = False):
    ax.set_title(title, fontsize=_MPL_SIZES["title"])
    ax.set_xlabel(xlabel, fontsize=_MPL_SIZES["label"])
    ax.set_ylabel(ylabel, fontsize=_MPL_SIZES["label"])
    ax.tick_params(labelsize=_MPL_SIZES["tick"])
    ax.set_facecolor("white")
    ax.grid(grid, alpha=0.25)
    if ax.figure is not None:
        ax.figure.set_facecolor("white")

def _flatten_features(out: dict, split: str) -> pd.DataFrame:
    """Return long-form DataFrame with columns [ts, feature, value]."""
    df = out["splits"][split]["X_sel"]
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

def _flatten_best_method(out: dict, split: str, suffix: str = '') -> pd.DataFrame:
    """Return DataFrame with columns [ts, best_method]."""
    bm = out["splits"][split][f"best_method{suffix}"]
    return pd.DataFrame([{"ts": ts, "best_method": method} for ts, method in bm.items()])

def _flatten_predicted_best_method(out: dict, split: str, suffix: str = '') -> pd.DataFrame:
    """Return DataFrame with columns [ts, best_method_pred] from pred_ranks (lower is better).
    Tie-breaker: pick lexicographically first predictor among ties.
    """
    rd = out["splits"][split][f"rank_deviation{suffix}"]
    pr = (rd or {}).get("per_ts", {}).get("pred_ranks", {})
    rows = []
    for ts, ranks in (pr or {}).items():
        if not isinstance(ranks, dict) or not ranks:
            continue
        vals = [(p, float(v)) for p, v in ranks.items() if v is not None and np.isfinite(v)]
        if not vals:
            continue
        min_val = min(v for _, v in vals)
        tied = sorted([p for p, v in vals if abs(v - min_val) < 1e-12], key=str)
        rows.append({"ts": ts, "best_method_pred": tied[0]})
    return pd.DataFrame(rows)

def _all_predictors_available(out: dict, split: str) -> list[str]:
    """Collect all predictor names present in this split, robust across multiple sources."""
    preds = set()
    # primary: predictors actually run
    try:
        preds |= set((out["splits"][split]["pred"] or {}).keys())
    except Exception:
        pass
    # any seen in real ranks
    try:
        rr = ((out["splits"][split].get("rank_deviation") or {}).get("per_ts") or {}).get("real_ranks", {})
        for _ts, d in (rr or {}).items():
            if isinstance(d, dict):
                preds |= set(d.keys())
    except Exception:
        pass
    # any that appeared as best_method
    try:
        bm = (out["splits"][split].get("best_method") or {})
        preds |= set(bm.values())
    except Exception:
        pass
    return sorted(preds, key=str)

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

    from matplotlib.ticker import PercentFormatter
    from afmo.core.registry import PREDICTORS
    predictors = list(PREDICTORS.keys())
    predictors.remove('best_method')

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
                    scale = 0.85
                    fig, ax = plt.subplots(figsize=(scale*7, scale*4.5), facecolor="white")

                    weights = np.ones(len(vals)) / len(vals)
                    ax.hist(vals, bins=40, alpha=0.9, weights=weights, **_mpl_hist_style_kwargs())
                    plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=1))
                    _style_axes(
                        ax,
                        title=f"Feature: {feature}",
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
                    weights = np.ones(len(vals)) / len(vals)
                    scale = 0.85
                    fig, ax = plt.subplots(figsize=(scale*7, scale*4.5), facecolor="white")
                    ax.set_xlim(0, 1)
                    plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=1))
                    ax.hist(vals, bins=40, alpha=0.9, weights=weights, **_mpl_hist_style_kwargs())
                    _style_axes(
                        ax,
                        title=f"Forecast accuracy: {metric} ({out['config']['model_name']})",
                        xlabel=str(metric),
                        ylabel="count",
                    )
                    fig.tight_layout()
                    figs[split]["fc_eval"][str(metric)] = fig
        except KeyError:
            pass

        try:
            df_bm_actual = _flatten_best_method(out, split, '')
        except:
            df_bm_actual = None

        list_ranking_approaches = {'': 'Nearest Neighbour', '_lightgbm': 'LightGBM'}
        for ranker, name_ranker in list_ranking_approaches.items():

            try:
                df_bm = _flatten_best_method(out, split, '')
                #all_preds = _all_predictors_available(out, split)
                all_preds = predictors

                # start with zeros for all predictors, then fill actual counts
                base_counts = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                if not df_bm.empty:
                    vc = df_bm["best_method"].value_counts()
                    base_counts = base_counts.add(vc, fill_value=0).astype(int)
                    base_counts = base_counts.reindex(all_preds)

                scale = 0.85
                fig, ax = plt.subplots(figsize=(scale*7, scale*4.5), facecolor="white")
                xs = np.arange(len(base_counts))
                ys = base_counts.to_numpy()
                total = ys.sum()
                if total > 0:
                    ys_perc = ys / total * 100
                else:
                    ys_perc = ys  # all zeros

                ax.bar(xs, ys_perc, **_mpl_hist_style_kwargs())
                ax.set_xticks(xs, base_counts.index.astype(str).tolist(), rotation=30, ha="right")

                # Option 1: label with absolute counts
                for x, y in zip(xs, ys):
                    if y > 0:
                        ax.text(x, ys_perc[np.where(xs == x)[0][0]], str(int(y)),
                                ha="center", va="bottom", fontsize=_MPL_SIZES["tick"])

                # Show y-axis in percent
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

                _style_axes(
                    ax,
                    title=f"Actual best predictor ({out['config']['model_name']} Forecast, {name_ranker} Ranker)",
                    xlabel="Predictor",
                    ylabel="Percentage [%]",
                )

                fig.tight_layout()
                figs.setdefault(split, {})
                figs[split].setdefault("best_method", {})
                figs[split]["best_method"][f"distribution_actual{ranker}"] = fig
            except KeyError:
                pass

            try:
                df_bm = _flatten_predicted_best_method(out, split, ranker)
                #all_preds = _all_predictors_available(out, split)
                all_preds = predictors
                # zeros for all predictors, then fill actual predicted counts
                base_counts = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                if df_bm is not None and not df_bm.empty:
                    vc = df_bm[f"best_method_pred"].value_counts()
                    base_counts = base_counts.add(vc, fill_value=0).astype(int)
                    base_counts = base_counts.reindex(all_preds)

                ys = base_counts.to_numpy()
                total = ys.sum()
                if total > 0:
                    ys_perc = ys / total * 100
                else:
                    ys_perc = ys  # all zeros

                scale = 0.85
                fig, ax = plt.subplots(figsize=(scale*7, scale*4.5), facecolor="white")
                xs = np.arange(len(base_counts))

                ax.bar(xs, ys_perc, **_mpl_hist_style_kwargs())
                ax.set_xticks(xs, base_counts.index.astype(str).tolist(), rotation=30, ha="right")

                # Option 1: label with absolute counts
                for x, y in zip(xs, ys):
                    if y > 0:
                        ax.text(x, ys_perc[np.where(xs == x)[0][0]], str(int(y)),
                                ha="center", va="bottom", fontsize=_MPL_SIZES["tick"])

                # Show y-axis in percent
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

                _style_axes(
                    ax,
                    title=f"Predicted best predictor({out['config']['model_name']} Forecast, {name_ranker} Ranker)",
                    xlabel="Predictor",
                    ylabel="Percentage [%]",
                )
                fig.tight_layout()
                figs.setdefault(split, {})
                figs[split].setdefault("best_method", {})
                figs[split]["best_method"][f"distribution_pred{ranker}"] = fig
            except KeyError:
                pass

            try:
                df_bm = _flatten_predicted_best_method(out, split, ranker)
                #all_preds = _all_predictors_available(out, split)
                all_preds = predictors
                # zeros for all predictors, then fill actual predicted counts
                base_counts = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                if df_bm is not None and not df_bm.empty:
                    vc = df_bm["best_method_pred"].value_counts()
                    base_counts = base_counts.add(vc, fill_value=0).astype(int)
                    base_counts = base_counts.reindex(all_preds)

                ys = base_counts.to_numpy()
                total = ys.sum()
                if total > 0:
                    ys_perc = ys / total * 100
                else:
                    ys_perc = ys  # all zeros

                scale = 0.85
                fig, ax = plt.subplots(figsize=(scale*7, scale*4.5), facecolor="white")
                xs = np.arange(len(base_counts))

                ax.bar(xs, ys_perc, **_mpl_hist_style_kwargs())
                ax.set_xticks(xs, base_counts.index.astype(str).tolist(), rotation=30, ha="right")

                # Option 1: label with absolute counts
                for x, y in zip(xs, ys):
                    if y > 0:
                        ax.text(x, ys_perc[np.where(xs == x)[0][0]], str(int(y)),
                                ha="center", va="bottom", fontsize=_MPL_SIZES["tick"])

                # Show y-axis in percent
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

                _style_axes(
                    ax,
                    title=f"Predicted best predictor ({out['config']['model_name']} Forecast, {name_ranker} Ranker)",
                    xlabel="Predictor",
                    ylabel="Percentage [%]",
                )
                fig.tight_layout()
                figs.setdefault(split, {})
                figs[split].setdefault("best_method", {})
                figs[split]["best_method"][f"distribution_pred{ranker}"] = fig
            except KeyError:
                pass

            try:
                #df_bm_actual = _flatten_best_method(out, split, ranker)
                df_bm_pred = _flatten_predicted_best_method(out, split, ranker)

                all_preds = predictors

                base_actual = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                base_pred   = pd.Series(0, index=pd.Index(all_preds, dtype=object))

                if df_bm_actual is not None and not df_bm_actual.empty:
                    vc_a = df_bm_actual["best_method"].value_counts()
                    base_actual = base_actual.add(vc_a, fill_value=0).astype(int)
                    base_actual = base_actual.reindex(all_preds)

                if df_bm_pred is not None and not df_bm_pred.empty:
                    vc_p = df_bm_pred["best_method_pred"].value_counts()
                    base_pred = base_pred.add(vc_p, fill_value=0).astype(int)
                    base_pred = base_pred.reindex(all_preds)

                ys_actual = base_actual.to_numpy(dtype=float)
                ys_pred   = base_pred.to_numpy(dtype=float)

                total_actual = ys_actual.sum()
                total_pred   = ys_pred.sum()

                if total_actual > 0:
                    perc_actual = ys_actual / total_actual * 100.0
                else:
                    perc_actual = np.zeros_like(ys_actual)

                if total_pred > 0:
                    perc_pred = ys_pred / total_pred * 100.0
                else:
                    perc_pred = np.zeros_like(ys_pred)

                # Difference in percentage points (for bar height)
                diff_perc = perc_pred - perc_actual
                # Difference in absolute counts (for text labels)
                diff_counts = (base_pred - base_actual).to_numpy(dtype=int)

                scale = 0.85
                fig, ax = plt.subplots(figsize=(scale*7, scale*4.5), facecolor="white")
                xs = np.arange(len(all_preds))

                # Bars can be positive or negative (percentage point difference)
                ax.bar(xs, diff_perc, **_mpl_hist_style_kwargs())
                ax.axhline(0.0, linewidth=1.0)  # zero line

                # Fix y-axis to -100% .. +100%
                ax.set_ylim(-100, 100)
                ax.set_yticks(np.linspace(-100, 100, 9))

                ax.set_xticks(xs, [str(p) for p in all_preds], rotation=30, ha="right")

                # Text label: show deviation in counts, not in percentage
                for x, y_pp, y_cnt in zip(xs, diff_perc, diff_counts):
                    if y_cnt != 0:
                        ax.text(
                            x,
                            y_pp,
                            f"{y_cnt:+d}",  # e.g. +5 or -3
                            ha="center",
                            va="bottom" if y_pp >= 0 else "top",
                            fontsize=_MPL_SIZES["tick"],
                        )

                # Format y-axis as percentage (values are percentage points)
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

                _style_axes(
                    ax,
                    title=f"Deviation best predictor ({out['config']['model_name']} Forecast, {name_ranker} Ranker)",
                    xlabel="Predictor",
                    ylabel="Pred - actual [%]",
                )

                fig.tight_layout()
                figs.setdefault(split, {})
                figs[split].setdefault("best_method", {})
                figs[split]["best_method"][f"distribution_diff{ranker}"] = fig
            except KeyError:
                pass

            try:
                rd = out["splits"][split][f"rank_deviation{ranker}"]
                hist = rd.get("hist_int", {})
                if isinstance(hist, dict) and len(hist) > 0:
                    # ensure integer-sorted bins
                    rows = []
                    for k, v in hist.items():
                        try:
                            ki = int(k)
                            vi = int(v)
                        except Exception:
                            continue
                        rows.append((ki, vi))
                    if rows:
                        # limit rank deviation range based on number of predictors
                        max_dev = len(predictors) - 1  # e.g. 7 predictors -> -6..6
                        rows = [(k, v) for (k, v) in rows if -max_dev <= k <= max_dev]

                        rows.sort(key=lambda t: t[0])
                        devs = [t[0] for t in rows]
                        counts = [t[1] for t in rows]

                        scale = 0.85
                        fig, ax = plt.subplots(figsize=(scale*7, scale*4.5), facecolor="white")
                        xs = np.arange(len(devs))
                        ys = np.array(counts, dtype=float)
                        ys_perc = ys / ys.sum() * 100
                        ax.bar(xs, ys_perc, **_mpl_hist_style_kwargs())
                        ax.set_xticks(xs, [str(d) for d in devs], rotation=0, ha="center")
                        for x, count, perc in zip(xs, counts, ys_perc):
                            if count > 0:
                                ax.text(
                                    x,
                                    perc,                    # y-position in the same units as bar height
                                    str(int(count)),         # show raw count
                                    ha="center",
                                    va="bottom",
                                    fontsize=_MPL_SIZES["tick"],
                                )
                        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
                        _style_axes(
                            ax,
                            title=f"Rank deviation ({out['config']['model_name']} Forecast, {name_ranker} Ranker)",
                            xlabel="Rank deviation",
                            ylabel="Percentage [%]",
                        )
                        fig.tight_layout()
                        figs.setdefault(split, {})
                        figs[split].setdefault("rank_deviation", {})
                        figs[split]["best_method"][f"rank_deviation{ranker}"] = fig
            except KeyError:
                pass

            try:
                rd = out["splits"][split][f"rank_deviation{ranker}"]
                dev_map = ((rd or {}).get("per_ts") or {}).get("deviations", {})
                meta = (rd or {}).get("meta", {})
                bin_min = int(meta.get("bin_min", -10))
                bin_max = int(meta.get("bin_max", 10))

                # collect predictors present across all series
                predictors = set()
                for _ts, inner in (dev_map or {}).items():
                    if isinstance(inner, dict):
                        predictors |= set(inner.keys())

                # limit bin range based on number of predictors
                if predictors:
                    max_dev = len(predictors) - 1  # e.g. 7 predictors -> -6..6
                    bin_min = max(bin_min, -max_dev)
                    bin_max = min(bin_max, max_dev)

                #figs.setdefault(split, {})
                figs[split].setdefault("best_method_eval", {})
                figs[split]["best_method_eval"].setdefault("rank_deviation_all", {})

                bins_sorted = list(range(bin_min, bin_max + 1))

                for predictor in sorted(predictors, key=str):
                    # build integer-binned counts for this predictor
                    counts = {k: 0 for k in bins_sorted}
                    for _ts, inner in dev_map.items():
                        if not isinstance(inner, dict):
                            continue
                        v = inner.get(predictor, None)
                        if v is None:
                            continue
                        try:
                            dev_int = int(np.rint(float(v)))
                        except Exception:
                            continue
                        # clamp to bin range just in case
                        dev_int = max(bin_min, min(bin_max, dev_int))
                        counts[dev_int] = counts.get(dev_int, 0) + 1

                    ys = [int(counts.get(k, 0)) for k in bins_sorted]
                    if sum(ys) == 0:
                        continue

                    scale = 0.85

                    fig, ax = plt.subplots(figsize=(scale*7, scale*4.5), facecolor="white")
                    xs = np.arange(len(bins_sorted))
                    ys = np.array(ys, dtype=float)
                    total = ys.sum()
                    ys_perc = ys / total * 100

                    ax.bar(xs, ys_perc, **_mpl_hist_style_kwargs())
                    ax.set_xticks(xs, [str(k) for k in bins_sorted], rotation=0, ha="center")

                    for x, y_abs, y_p in zip(xs, ys, ys_perc):
                        if y_abs > 0:
                            ax.text(x, y_p, str(int(y_abs)),
                                    ha="center", va="bottom", fontsize=_MPL_SIZES["tick"])

                    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

                    _style_axes(
                        ax,
                        title=f"Rank deviation for {predictor} ({out['config']['model_name']} Forecast, {name_ranker} Ranker)",
                        xlabel="Rank deviation",
                        ylabel="Percentage [%]",
                    )

                    fig.tight_layout()
                    figs[split]["best_method_eval"][f"rank_deviation_all{ranker}"][predictor] = fig
            except KeyError:
                pass

            from afmo.core.registry import PREDICTORS
            predictors = list(PREDICTORS.keys())
            predictors.remove('best_method')

            try:
                rr = out["splits"][split][f"rank_deviation{ranker}"]["per_ts"]["real_ranks"]
                meta = (out["splits"][split][f"rank_deviation{ranker}"] or {}).get("meta", {})
                P = int(meta.get("P", 0)) if isinstance(meta.get("P", 0), (int, float)) else 0

                ys_by_pred = {p: [] for p in predictors}
                for _ts, ranks in rr.items():
                    if not isinstance(ranks, dict):
                        continue
                    for p in predictors:
                        v = ranks.get(p, None)
                        if v is None:
                            continue
                        try:
                            vf = float(v)
                            if np.isfinite(vf):
                                ys_by_pred[p].append(vf)
                        except Exception:
                            continue

                data = [ys_by_pred[p] for p in predictors]

                scale = 0.85
                w = min(10, 4 + 0.5 * len(predictors))
                h = 5
                fig, ax = plt.subplots(figsize=(scale * w, scale * h), facecolor="white")

                #fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="white")
                positions = np.arange(1, len(predictors) + 1)
                vp = ax.violinplot(
                    data,
                    positions=positions,
                    showmeans=False,
                    showmedians=True,
                    showextrema=False,
                )
                _apply_violin_style(vp)

                # x-axis with predictor labels
                ax.set_xticks(positions, [str(p) for p in predictors], rotation=30, ha="right")

                # y-limits to rank range if P known
                if P and P > 0:
                    ax.set_ylim(0.5, P + 0.5)

                _style_axes(
                    ax,
                    title=f"Actual ranks ({out['config']['model_name']} Forecast, {name_ranker} Ranker)",
                    xlabel="Predictor",
                    ylabel="Actual rank (1 = best)",
                )
                fig.tight_layout()

                figs[split]["best_method"][f"violin_actual{ranker}"] = fig
            except KeyError:
                pass

            try:
                rr = out["splits"][split][f"rank_deviation{ranker}"]["per_ts"]["pred_ranks"]
                meta = (out["splits"][split][f"rank_deviation{ranker}"] or {}).get("meta", {})
                P = int(meta.get("P", 0)) if isinstance(meta.get("P", 0), (int, float)) else 0

                ys_by_pred = {p: [] for p in predictors}
                for _ts, ranks in rr.items():
                    if not isinstance(ranks, dict):
                        continue
                    for p in predictors:
                        v = ranks.get(p, None)
                        if v is None:
                            continue
                        try:
                            vf = float(v)
                            if np.isfinite(vf):
                                ys_by_pred[p].append(vf)
                        except Exception:
                            continue

                data = [ys_by_pred[p] for p in predictors]

                scale = 0.85
                w = min(10, 4 + 0.5 * len(predictors))
                h = 5
                fig, ax = plt.subplots(figsize=(scale * w, scale * h), facecolor="white")

                #fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="white")
                positions = np.arange(1, len(predictors) + 1)
                vp = ax.violinplot(
                    data,
                    positions=positions,
                    showmeans=False,
                    showmedians=True,
                    showextrema=False,
                )
                _apply_violin_style(vp)

                # x-axis with predictor labels
                ax.set_xticks(positions, [str(p) for p in predictors], rotation=30, ha="right")

                # y-limits to rank range if P known
                if P and P > 0:
                    ax.set_ylim(0.5, P + 0.5)

                _style_axes(
                    ax,
                    title=f"Predicted Ranks ({out['config']['model_name']} Forecast, {name_ranker} Ranker)",
                    xlabel="Predictor",
                    ylabel="Predicted rank (1 = best)",
                )
                fig.tight_layout()

                figs[split]["best_method"][f"violin_predicted{ranker}"] = fig
            except KeyError:
                pass
            
        return figs

def _yield_from_nested(nested: dict, split: str, group: str, kind: str) -> Iterable[PlotArtifact]:
    block = (nested.get(split) or {}).get(group) or {}
    if not block:
        return []
    out = []
    if group in ("features", "fc_eval", "pred"):
        for key, fig in block.items():
            out.append(PlotArtifact(
                id=f"{group}_{key}",
                title=str(key),
                kind=kind,
                split=split, fig=fig, lib="mpl"
            ))
    elif group == "pred_eval":
        for pred_metric, sub in block.items():
            for metric, sub2 in (sub or {}).items():
                for predictor, fig in (sub2 or {}).items():
                    title = f"{pred_metric}__{metric}__{predictor}"
                    out.append(PlotArtifact(
                        id=f"pred_eval_{pred_metric}__{metric}__{predictor}",
                        title=title,
                        kind=kind,
                        split=split, fig=fig, lib="mpl"
                    ))
    elif group == "best_method":
        for k, fig in block.items():
            out.append(PlotArtifact(
                id=f"best_method_{k}",
                title=str(k),
                kind=kind,
                split=split, fig=fig, lib="mpl"
            ))
    elif group == "best_method_eval":
        for pred_metric, sub in block.items():
            for k, fig in sub.items():
                out.append(PlotArtifact(
                    id=f"best_method_eval_{k}",
                    title=str(k),
                    kind=kind,
                    split=split, fig=fig, lib="mpl"
                ))
    return out

def features_hist(out: dict, split: Split):
    nested = make_plotly_figures_nested(out, splits=(split,))
    arts = _yield_from_nested(nested, split, group="features", kind="features/hist")
    for a in arts:
        try:
            a.fig.update_layout(xaxis_title=a.title, yaxis_title="Count")
        except Exception:
            pass
    return arts

def fc_eval_hist(out: dict, split: Split):
    nested = make_plotly_figures_nested(out, splits=(split,))
    arts = _yield_from_nested(nested, split, group="fc_eval", kind="fc_eval/hist")
    for a in arts:
        try:
            a.fig.update_layout(xaxis_title=a.title, yaxis_title="Count")
        except Exception:
            pass
    return arts

def pred_hist(out: dict, split: Split):
    nested = make_plotly_figures_nested(out, splits=(split,))
    arts = _yield_from_nested(nested, split, group="pred", kind="pred/hist")
    for a in arts:
        try:
            a.fig.update_layout(xaxis_title=a.title, yaxis_title="Count")
        except Exception:
            pass
    return arts

def pred_eval_hist(out: dict, split: Split):
    nested = make_plotly_figures_nested(out, splits=(split,))
    arts = _yield_from_nested(nested, split, group="pred_eval", kind="pred_eval/hist")
    for a in arts:
        try:
            parts = str(a.title).split("__")
            xlab = parts[-1] if parts else a.title
            a.fig.update_layout(xaxis_title=xlab, yaxis_title="Count")
        except Exception:
            pass
    return arts

def best_method_dist(out: dict, split: Split):
    nested = make_plotly_figures_nested(out, splits=(split,))
    return _yield_from_nested(nested, split, group="best_method", kind="best_method/dist")

def best_method_quadrant(out: dict, split: Split):
    nested = make_plotly_figures_nested(out, splits=(split,))
    return _yield_from_nested(nested, split, group="best_method_eval", kind="best_method/quadrant")