
from __future__ import annotations

from typing import Iterable, Tuple, Any, Dict
from .base import PlotArtifact, Split

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import get_plot_style

# central place to keep consistent sizes and styling
_MPL_SIZES = dict(title=15, label=12, tick=11, minitext=9)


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


def _flatten_best_method(out: dict, split: str, suffix: str = "") -> pd.DataFrame:
    """Return DataFrame with columns [ts, best_method]."""
    bm = out["splits"][split][f"best_method{suffix}"]
    return pd.DataFrame([{"ts": ts, "best_method": method} for ts, method in bm.items()])


def _flatten_predicted_best_method(out: dict, split: str, suffix: str = "") -> pd.DataFrame:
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
    if "best_method" in predictors:
        predictors.remove("best_method")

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
                    fig, ax = plt.subplots(figsize=(scale * 7, scale * 4.5), facecolor="white")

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
                    fig, ax = plt.subplots(figsize=(scale * 7, scale * 4.5), facecolor="white")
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
            df_bm_actual = _flatten_best_method(out, split, "")
        except Exception:
            df_bm_actual = None

        list_ranking_approaches = {"": "Nearest Neighbour", "_lightgbm": "LightGBM"}
        for ranker, name_ranker in list_ranking_approaches.items():
            # --- distribution_actual (with tie marker legend) ---
            try:
                df_bm = _flatten_best_method(out, split, "")
                all_preds = predictors

                # start with zeros for all predictors, then fill actual counts
                base_counts = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                if not df_bm.empty:
                    vc = df_bm["best_method"].value_counts()
                    base_counts = base_counts.add(vc, fill_value=0).astype(int)
                    base_counts = base_counts.reindex(all_preds)

                # --- tie counts per chosen best_method (baseline selection remains unchanged) ---
                tie_counts = pd.Series(0, index=pd.Index(all_preds, dtype=object))

                # map ts -> chosen best method (after your existing tie-break)
                bm_by_ts = {}
                try:
                    for _ts, _m in zip(df_bm["ts"], df_bm["best_method"]):
                        bm_by_ts[str(_ts)] = _m
                except Exception:
                    bm_by_ts = {}

                # try to read real_ranks (ties visible as multiple predictors sharing the min rank)
                rr = {}
                try:
                    rd_block = (
                        out["splits"][split].get(f"rank_deviation{ranker}")
                        or out["splits"][split].get("rank_deviation")
                        or {}
                    )
                    rr = ((rd_block.get("per_ts") or {}).get("real_ranks") or {})
                except Exception:
                    rr = {}

                if bm_by_ts and isinstance(rr, dict) and rr:
                    for _ts, _ranks in rr.items():
                        chosen = bm_by_ts.get(str(_ts), None)
                        if chosen is None:
                            continue
                        if not isinstance(_ranks, dict) or not _ranks:
                            continue

                        vals = [(p, float(r)) for p, r in _ranks.items() if r is not None and np.isfinite(r)]
                        if not vals:
                            continue

                        min_rank = min(v for _, v in vals)
                        tied = [p for p, v in vals if abs(v - min_rank) < 1e-12]

                        # tie case: attribute to the chosen (tie-broken) best_method
                        if len(tied) > 1 and chosen in tied and chosen in tie_counts.index:
                            tie_counts[chosen] += 1
                # --- /tie counts ---

                scale = 0.85
                fig, ax = plt.subplots(figsize=(scale * 7, scale * 4.5), facecolor="white")
                xs = np.arange(len(base_counts))
                ys = base_counts.to_numpy(dtype=int)
                total = int(ys.sum())

                if total > 0:
                    ys_perc = ys.astype(float) / float(total) * 100.0
                else:
                    ys_perc = ys.astype(float)  # all zeros

                bars = ax.bar(xs, ys_perc, **_mpl_hist_style_kwargs())
                ax.set_xticks(xs, base_counts.index.astype(str).tolist(), rotation=30, ha="right")

                # Count labels (absolute counts)
                # for rect, y_abs in zip(bars, ys):
                #     if y_abs > 0:
                #         ax.text(
                #             rect.get_x() + rect.get_width() / 2.0,
                #             float(rect.get_height()),
                #             str(int(y_abs)),
                #             ha="center",
                #             va="bottom",
                #             fontsize=_MPL_SIZES["tick"],
                #         )

                # --- draw a short horizontal line for ties inside the bar (only if tie_count > 0) ---
                tie_abs = tie_counts.to_numpy(dtype=int)
                drew_any_tie_line = False
                if total > 0:
                    for rect, y_abs, t_abs in zip(bars, ys, tie_abs):
                        if y_abs <= 0 or t_abs <= 0:
                            continue

                        tie_perc = float(t_abs) / float(total) * 100.0
                        y_line = float(rect.get_height()) - tie_perc  # boundary between non-tie (below) and tie (above)
                        y_line = max(0.0, min(float(rect.get_height()), y_line))

                        x0 = rect.get_x() + rect.get_width() * 0.15
                        x1 = rect.get_x() + rect.get_width() * 0.85
                        ax.hlines(
                            y_line,
                            x0,
                            x1,
                            colors="black",
                            linewidth=2.0,
                            zorder=3,
                        )
                        drew_any_tie_line = True

                # Legend for tie marker
                if drew_any_tie_line:
                    try:
                        from matplotlib.lines import Line2D
                        tie_handle = Line2D([0], [0], color="black", linewidth=2.0)
                        ax.legend(
                            handles=[tie_handle],
                            labels=["Tie boundary (multiple best predictors)"],
                            frameon=False,
                            loc="upper right",
                        )
                    except Exception:
                        pass
                # --- /tie marker ---

                # Show y-axis in percent
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

                _style_axes(
                    ax,
                    title=f"Actual best predictor ({out['config']['model_name']} Forecast, Ranker)",
                    xlabel="Predictor",
                    ylabel="Percentage [%]",
                )

                fig.tight_layout()
                figs.setdefault(split, {})
                figs[split].setdefault("best_method", {})
                figs[split]["best_method"]["distribution_actual"] = fig

            except KeyError:
                pass

            # --- distribution_pred (unchanged) ---
            try:
                df_bm = _flatten_predicted_best_method(out, split, ranker)
                all_preds = predictors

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
                fig, ax = plt.subplots(figsize=(scale * 7, scale * 4.5), facecolor="white")
                xs = np.arange(len(base_counts))

                ax.bar(xs, ys_perc, **_mpl_hist_style_kwargs())
                ax.set_xticks(xs, base_counts.index.astype(str).tolist(), rotation=30, ha="right")

                # for x, y in zip(xs, ys):
                #     if y > 0:
                #         ax.text(
                #             x,
                #             ys_perc[np.where(xs == x)[0][0]],
                #             str(int(y)),
                #             ha="center",
                #             va="bottom",
                #             fontsize=_MPL_SIZES["tick"],
                #         )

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

            # --- distribution_diff (tie-aware FP/FN + top2/top3 + label de-overlap) ---
            try:
                from pathlib import Path
                from matplotlib.ticker import PercentFormatter

                # ---------------------------------------------------------------------
                # One-time initialization (place this before your split/ranker loops)
                # ---------------------------------------------------------------------
                selector_stats_rows = []

                def _desc_stats(values):
                    """
                    Compute descriptive statistics for a 1D numeric array-like.
                    Returns mean, median, std, q05, q95.
                    """
                    x = np.asarray(values, dtype=float)
                    x = x[np.isfinite(x)]
                    if x.size == 0:
                        return {
                            "mean": np.nan,
                            "median": np.nan,
                            "std": np.nan,
                            "q05": np.nan,
                            "q95": np.nan,
                        }
                    return {
                        "mean": float(np.mean(x)),
                        "median": float(np.median(x)),
                        "std": float(np.std(x, ddof=0)),  # population std
                        "q05": float(np.quantile(x, 0.05)),
                        "q95": float(np.quantile(x, 0.95)),
                    }

                def _prefixed_stats(prefix, values):
                    s = _desc_stats(values)
                    return {f"{prefix}_{k}": v for k, v in s.items()}

                # ---------------------------------------------------------------------
                # Your main block (inside your existing split/ranker loop)
                # ---------------------------------------------------------------------
                df_bm_pred = _flatten_predicted_best_method(out, split, ranker)
                all_preds = predictors

                # Default fallback behavior if per-case alignment is not possible
                base_actual = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                base_pred = pd.Series(0, index=pd.Index(all_preds, dtype=object))

                if df_bm_actual is not None and not df_bm_actual.empty:
                    vc_a = df_bm_actual["best_method"].value_counts()
                    base_actual = base_actual.add(vc_a, fill_value=0).astype(int).reindex(all_preds)

                if df_bm_pred is not None and not df_bm_pred.empty:
                    vc_p = df_bm_pred["best_method_pred"].value_counts()
                    base_pred = base_pred.add(vc_p, fill_value=0).astype(int).reindex(all_preds)

                # Preferred mode: per-case alignment on ts
                df_pairs = None
                if (df_bm_actual is not None and not df_bm_actual.empty) and (df_bm_pred is not None and not df_bm_pred.empty):
                    a_df = df_bm_actual.copy()
                    p_df = df_bm_pred.copy()
                    a_df["ts"] = a_df["ts"].astype(str)
                    p_df["ts"] = p_df["ts"].astype(str)

                    df_pairs = a_df[["ts", "best_method"]].merge(
                        p_df[["ts", "best_method_pred"]],
                        on="ts",
                        how="inner",
                        validate="one_to_one",
                    ).dropna(subset=["best_method", "best_method_pred"])

                # Compute match / no-match / FN / FP + top2/top3 (counts + percentages)
                if df_pairs is not None and not df_pairs.empty:
                    a = df_pairs["best_method"].astype(object)
                    p = df_pairs["best_method_pred"].astype(object)

                    # Build tie-aware top-k sets from real ranks
                    real_ranks_map = {}
                    try:
                        rd_local = (out.get("splits", {}).get(split, {}) or {}).get(f"rank_deviation{ranker}", None)
                        if rd_local is None:
                            rd_local = (out.get("splits", {}).get(split, {}) or {}).get("rank_deviation", None)
                        real_ranks_map = ((rd_local or {}).get("per_ts", {}) or {}).get("real_ranks", {}) or {}
                    except Exception:
                        real_ranks_map = {}

                    eps = 1e-12

                    tie_map = {}
                    top2_map = {}
                    top3_map = {}

                    def _topk_set(ranks, k):
                        if not isinstance(ranks, dict) or not ranks:
                            return set()
                        vals = [(pred, float(v)) for pred, v in ranks.items() if v is not None and np.isfinite(v)]
                        if not vals:
                            return set()
                        vals_sorted = sorted(vals, key=lambda t: (t[1], str(t[0])))
                        k = int(k)
                        k = max(1, k)
                        topk = vals_sorted[: min(k, len(vals_sorted))]
                        if not topk:
                            return set()
                        thr = max(v for _, v in topk)
                        return {pred for pred, v in vals if v <= thr + eps}

                    for ts_key, ranks in (real_ranks_map or {}).items():
                        if not isinstance(ranks, dict) or not ranks:
                            continue
                        ts_str = str(ts_key)

                        top1 = _topk_set(ranks, 1)
                        if top1:
                            tie_map[ts_str] = set(top1)

                        t2 = _topk_set(ranks, 2)
                        if t2:
                            top2_map[ts_str] = set(t2)

                        t3 = _topk_set(ranks, 3)
                        if t3:
                            top3_map[ts_str] = set(t3)

                    def _is_in_set(row, _map):
                        ts_key = str(row.get("ts"))
                        pred_m = row.get("best_method_pred")
                        s = _map.get(ts_key)
                        if s:
                            return pred_m in s
                        # Fallback if no real ranks exist for ts: exact match
                        return pred_m == row.get("best_method")

                    # Tie-aware top1 match
                    right = df_pairs.apply(lambda r: _is_in_set(r, tie_map), axis=1)
                    wrong = ~right

                    # Top2 / Top3 hit flags
                    hit_top2 = df_pairs.apply(lambda r: _is_in_set(r, top2_map), axis=1)
                    hit_top3 = df_pairs.apply(lambda r: _is_in_set(r, top3_map), axis=1)

                    match = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                    nomatch = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                    fn = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                    fp = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                    top2 = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                    top3 = pd.Series(0, index=pd.Index(all_preds, dtype=object))

                    # Match / no-match attributed to ACTUAL label
                    match = match.add(a[right].value_counts(), fill_value=0).astype(int).reindex(all_preds)
                    nomatch = nomatch.add(a[wrong].value_counts(), fill_value=0).astype(int).reindex(all_preds)

                    # FN / FP on wrong cases (tie-aware because right/wrong is tie-aware)
                    fn = fn.add(a[wrong].value_counts(), fill_value=0).astype(int).reindex(all_preds)
                    fp = fp.add(p[wrong].value_counts(), fill_value=0).astype(int).reindex(all_preds)

                    # Top2 / Top3 attributed to ACTUAL label
                    top2 = top2.add(a[hit_top2].value_counts(), fill_value=0).astype(int).reindex(all_preds)
                    top3 = top3.add(a[hit_top3].value_counts(), fill_value=0).astype(int).reindex(all_preds)

                    match_counts = match.to_numpy(dtype=int)
                    nomatch_counts = nomatch.to_numpy(dtype=int)
                    fp_counts = fp.to_numpy(dtype=int)
                    fn_counts = fn.to_numpy(dtype=int)
                    top2_counts = top2.to_numpy(dtype=int)
                    top3_counts = top3.to_numpy(dtype=int)

                else:
                    # Fallback (no per-case alignment):
                    # approximate FP/FN using net distribution differences
                    fp_counts = np.maximum((base_pred - base_actual).to_numpy(dtype=int), 0)
                    fn_counts = np.maximum((base_actual - base_pred).to_numpy(dtype=int), 0)
                    match_counts = np.zeros(len(all_preds), dtype=int)
                    nomatch_counts = np.zeros(len(all_preds), dtype=int)
                    top2_counts = np.zeros(len(all_preds), dtype=int)
                    top3_counts = np.zeros(len(all_preds), dtype=int)

                # Denominator per predictor: all cases where actual == predictor
                mn_denom = (match_counts.astype(float) + nomatch_counts.astype(float))

                match_perc = np.where(
                    mn_denom > 0.0, (match_counts.astype(float) / mn_denom) * 100.0, 0.0
                )
                top2_perc = np.where(
                    mn_denom > 0.0, (top2_counts.astype(float) / mn_denom) * 100.0, 0.0
                )
                top3_perc = np.where(
                    mn_denom > 0.0, (top3_counts.astype(float) / mn_denom) * 100.0, 0.0
                )

                # FP/FN ratio: FP / (FP + FN) * 100; if FP=FN=0 -> show 50%
                fpfn_sum = (fp_counts.astype(float) + fn_counts.astype(float))
                fp_share_perc = np.where(
                    fpfn_sum > 0.0, (fp_counts.astype(float) / fpfn_sum) * 100.0, 50.0
                )

                # ---------------------------------------------------------------------
                # NEW: collect descriptive statistics per selector
                # ---------------------------------------------------------------------
                valid_mask = mn_denom > 0.0  # only predictors with defined denominator
                selector_label = str(name_ranker)  # or str(ranker), depending on your naming preference

                row = {
                    "split": str(split),
                    "selector": selector_label,
                    "n_predictors_used": int(np.sum(valid_mask)),
                }
                row.update(_prefixed_stats("top1", match_perc[valid_mask]))
                row.update(_prefixed_stats("top2", top2_perc[valid_mask]))
                row.update(_prefixed_stats("top3", top3_perc[valid_mask]))

                selector_stats_rows.append(row)

                # ---------------------------------------------------------------------
                # Plotting block (unchanged except English comments)
                # ---------------------------------------------------------------------
                scale = 0.85
                fig, ax = plt.subplots(figsize=(scale * 7, scale * 4.5), facecolor="white")
                xs = np.arange(len(all_preds))

                # 4 grouped bars per predictor: top1, top2, top3, fp/fn ratio
                bar_w = 0.18
                x_match = xs - 1.5 * bar_w
                x_top2 = xs - 0.5 * bar_w
                x_top3 = xs + 0.5 * bar_w
                x_ratio = xs + 1.5 * bar_w

                style_base = _mpl_hist_style_kwargs()
                style_match = dict(style_base); style_match["color"] = "tab:green"
                style_top2 = dict(style_base); style_top2["color"] = "tab:blue"
                style_top3 = dict(style_base); style_top3["color"] = "tab:cyan"
                style_ratio = dict(style_base); style_ratio["color"] = "tab:purple"

                bars_match = ax.bar(x_match, match_perc, width=bar_w, label="Top-1", **style_match)
                bars_top2 = ax.bar(x_top2, top2_perc, width=bar_w, label="Top-2", **style_top2)
                bars_top3 = ax.bar(x_top3, top3_perc, width=bar_w, label="Top-3", **style_top3)
                # bars_ratio = ax.bar(x_ratio, fp_share_perc, width=bar_w, label="FP/FN rate (FP share)", **style_ratio)

                ax.set_xticks(xs, [str(p) for p in all_preds], rotation=30, ha="right")

                ax.set_ylim(0.0, 100.0)
                ax.set_yticks(np.arange(0, 101, 20))
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

                # Small labels with vertical offset if bars are close in height
                fs = max(6, int(_MPL_SIZES.get("minitext", 9)) - 3)
                min_sep = 2.0  # percentage points

                for i in range(len(all_preds)):
                    denom_i = int(mn_denom[i]) if i < len(mn_denom) else 0
                    m_c = int(match_counts[i]) if i < len(match_counts) else 0
                    t2_c = int(top2_counts[i]) if i < len(top2_counts) else 0
                    t3_c = int(top3_counts[i]) if i < len(top3_counts) else 0
                    fp_c = int(fp_counts[i]) if i < len(fp_counts) else 0
                    fn_c = int(fn_counts[i]) if i < len(fn_counts) else 0

                    rects = [bars_match[i], bars_top2[i], bars_top3[i]]  # ratio bar removed because bars_ratio is commented
                    texts = []

                    # For match/top-k, display "hit:rest" with denominator = cases where actual == predictor
                    if denom_i > 0:
                        texts.append(f"{m_c:d}:{(denom_i - m_c):d}")    # top1:rest
                        texts.append(f"{t2_c:d}:{(denom_i - t2_c):d}")  # top2:rest
                        texts.append(f"{t3_c:d}:{(denom_i - t3_c):d}")  # top3:rest
                    else:
                        texts.append("")
                        texts.append("")
                        texts.append("")

                    # Ratio label example (kept disabled)
                    # texts.append(f"{fp_c:d}:{fn_c:d}")

                    base_ys = []
                    for r, txt in zip(rects, texts):
                        if not txt:
                            base_ys.append(None)
                        else:
                            h = float(r.get_height())
                            base_ys.append(min(99.0, h + 1.0))

                    idxs = [j for j, y in enumerate(base_ys) if y is not None]
                    ys = list(base_ys)
                    if idxs:
                        order = sorted(idxs, key=lambda j: ys[j])
                        for j in range(1, len(order)):
                            prev = order[j - 1]
                            cur = order[j]
                            if ys[cur] - ys[prev] < min_sep:
                                ys[cur] = ys[prev] + min_sep
                        for j in order:
                            ys[j] = min(99.0, float(ys[j]))

                    # Draw labels if needed (currently disabled)
                    # for r, txt, y in zip(rects, texts, ys):
                    #     if not txt or y is None:
                    #         continue
                    #     ax.text(
                    #         r.get_x() + r.get_width() / 2.0,
                    #         float(y),
                    #         txt,
                    #         ha="center",
                    #         va="bottom",
                    #         fontsize=fs,
                    #     )

                ax.legend(frameon=False, ncol=2, fontsize=_MPL_SIZES.get("tick", 11))

                _style_axes(
                    ax,
                    title=f"Best predictor quality ({out['config']['model_name']} Forecast, {name_ranker} Ranker)",
                    xlabel="Predictor",
                    ylabel="Percentage [%]",
                )

                fig.tight_layout()
                figs.setdefault(split, {})
                figs[split].setdefault("best_method", {})
                figs[split]["best_method"][f"distribution_diff{ranker}"] = fig

                # ---------------------------------------------------------------------
                # One-time finalization (place AFTER all split/ranker loops have finished)
                # ---------------------------------------------------------------------
                if selector_stats_rows:
                    df_selector_stats = (
                        pd.DataFrame(selector_stats_rows)
                        .sort_values(["split", "selector"])
                        .reset_index(drop=True)
                    )

                    out_dir = Path(r"C:\Users\alina\reliableforecastingmodel\research\paper\thesis_alina\figures\sel")
                    out_dir.mkdir(parents=True, exist_ok=True)

                    out_csv = out_dir / "selector_match_rates_descriptive.csv"
                    df_selector_stats.to_csv(out_csv, index=False, float_format="%.6f")

                    print(f"[INFO] Saved selector descriptive statistics CSV to: {out_csv}")

                # df_bm_pred = _flatten_predicted_best_method(out, split, ranker)
                # all_preds = predictors

                # # Default: keep old behavior as fallback if we cannot align cases
                # base_actual = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                # base_pred = pd.Series(0, index=pd.Index(all_preds, dtype=object))

                # if df_bm_actual is not None and not df_bm_actual.empty:
                #     vc_a = df_bm_actual["best_method"].value_counts()
                #     base_actual = base_actual.add(vc_a, fill_value=0).astype(int).reindex(all_preds)

                # if df_bm_pred is not None and not df_bm_pred.empty:
                #     vc_p = df_bm_pred["best_method_pred"].value_counts()
                #     base_pred = base_pred.add(vc_p, fill_value=0).astype(int).reindex(all_preds)

                # # --- preferred: per-case alignment on ts ---
                # df_pairs = None
                # if (df_bm_actual is not None and not df_bm_actual.empty) and (df_bm_pred is not None and not df_bm_pred.empty):
                #     a_df = df_bm_actual.copy()
                #     p_df = df_bm_pred.copy()
                #     a_df["ts"] = a_df["ts"].astype(str)
                #     p_df["ts"] = p_df["ts"].astype(str)

                #     df_pairs = a_df[["ts", "best_method"]].merge(
                #         p_df[["ts", "best_method_pred"]],
                #         on="ts",
                #         how="inner",
                #         validate="one_to_one",
                #     ).dropna(subset=["best_method", "best_method_pred"])

                # # --- compute match / no-match / FN / FP + top2/top3 (counts + perc) ---
                # if df_pairs is not None and not df_pairs.empty:
                #     a = df_pairs["best_method"].astype(object)
                #     p = df_pairs["best_method_pred"].astype(object)

                #     # Build tie-aware top-k sets from real ranks
                #     real_ranks_map = {}
                #     try:
                #         rd_local = (out.get("splits", {}).get(split, {}) or {}).get(f"rank_deviation{ranker}", None)
                #         if rd_local is None:
                #             rd_local = (out.get("splits", {}).get(split, {}) or {}).get("rank_deviation", None)
                #         real_ranks_map = ((rd_local or {}).get("per_ts", {}) or {}).get("real_ranks", {}) or {}
                #     except Exception:
                #         real_ranks_map = {}

                #     eps = 1e-12

                #     tie_map: dict[str, set] = {}
                #     top2_map: dict[str, set] = {}
                #     top3_map: dict[str, set] = {}

                #     def _topk_set(ranks: dict, k: int) -> set:
                #         if not isinstance(ranks, dict) or not ranks:
                #             return set()
                #         vals = [(pred, float(v)) for pred, v in ranks.items() if v is not None and np.isfinite(v)]
                #         if not vals:
                #             return set()
                #         vals_sorted = sorted(vals, key=lambda t: (t[1], str(t[0])))
                #         k = int(k)
                #         k = max(1, k)
                #         topk = vals_sorted[: min(k, len(vals_sorted))]
                #         if not topk:
                #             return set()
                #         thr = max(v for _, v in topk)
                #         return {pred for pred, v in vals if v <= thr + eps}

                #     for ts_key, ranks in (real_ranks_map or {}).items():
                #         if not isinstance(ranks, dict) or not ranks:
                #             continue
                #         ts_str = str(ts_key)
                #         top1 = _topk_set(ranks, 1)
                #         if top1:
                #             tie_map[ts_str] = set(top1)
                #         t2 = _topk_set(ranks, 2)
                #         if t2:
                #             top2_map[ts_str] = set(t2)
                #         t3 = _topk_set(ranks, 3)
                #         if t3:
                #             top3_map[ts_str] = set(t3)

                #     def _is_in_set(row, _map: dict[str, set]) -> bool:
                #         ts_key = str(row.get("ts"))
                #         pred_m = row.get("best_method_pred")
                #         s = _map.get(ts_key)
                #         if s:
                #             return pred_m in s
                #         # fallback (no real ranks): only exact match
                #         return pred_m == row.get("best_method")

                #     # Tie-aware match
                #     right = df_pairs.apply(lambda r: _is_in_set(r, tie_map), axis=1)
                #     wrong = ~right

                #     # Top2/Top3 hits (counts by actual label)
                #     hit_top2 = df_pairs.apply(lambda r: _is_in_set(r, top2_map), axis=1)
                #     hit_top3 = df_pairs.apply(lambda r: _is_in_set(r, top3_map), axis=1)

                #     match = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                #     nomatch = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                #     fn = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                #     fp = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                #     top2 = pd.Series(0, index=pd.Index(all_preds, dtype=object))
                #     top3 = pd.Series(0, index=pd.Index(all_preds, dtype=object))

                #     # Match / nomatch attributed to ACTUAL label
                #     match = match.add(a[right].value_counts(), fill_value=0).astype(int).reindex(all_preds)
                #     nomatch = nomatch.add(a[wrong].value_counts(), fill_value=0).astype(int).reindex(all_preds)

                #     # Tie-aware FN/FP on wrong cases
                #     fn = fn.add(a[wrong].value_counts(), fill_value=0).astype(int).reindex(all_preds)
                #     fp = fp.add(p[wrong].value_counts(), fill_value=0).astype(int).reindex(all_preds)

                #     # Top2/Top3 attributed to ACTUAL label (same denominator as match rate)
                #     top2 = top2.add(a[hit_top2].value_counts(), fill_value=0).astype(int).reindex(all_preds)
                #     top3 = top3.add(a[hit_top3].value_counts(), fill_value=0).astype(int).reindex(all_preds)

                #     match_counts = match.to_numpy(dtype=int)
                #     nomatch_counts = nomatch.to_numpy(dtype=int)
                #     fp_counts = fp.to_numpy(dtype=int)
                #     fn_counts = fn.to_numpy(dtype=int)
                #     top2_counts = top2.to_numpy(dtype=int)
                #     top3_counts = top3.to_numpy(dtype=int)

                # else:
                #     # Fallback (no per-case alignment): approximate FP/FN from net distribution differences.
                #     fp_counts = np.maximum((base_pred - base_actual).to_numpy(dtype=int), 0)
                #     fn_counts = np.maximum((base_actual - base_pred).to_numpy(dtype=int), 0)
                #     match_counts = np.zeros(len(all_preds), dtype=int)
                #     nomatch_counts = np.zeros(len(all_preds), dtype=int)
                #     top2_counts = np.zeros(len(all_preds), dtype=int)
                #     top3_counts = np.zeros(len(all_preds), dtype=int)

                # # Denominator per predictor: all cases where actual == predictor
                # mn_denom = (match_counts.astype(float) + nomatch_counts.astype(float))
                # match_perc = np.where(mn_denom > 0.0, (match_counts.astype(float) / mn_denom) * 100.0, 0.0)
                # top2_perc = np.where(mn_denom > 0.0, (top2_counts.astype(float) / mn_denom) * 100.0, 0.0)
                # top3_perc = np.where(mn_denom > 0.0, (top3_counts.astype(float) / mn_denom) * 100.0, 0.0)

                # # FP/FN ratio: FP / (FP + FN) * 100; if FP=FN=0 -> show 50%
                # fpfn_sum = (fp_counts.astype(float) + fn_counts.astype(float))
                # fp_share_perc = np.where(fpfn_sum > 0.0, (fp_counts.astype(float) / fpfn_sum) * 100.0, 50.0)

                # scale = 0.85
                # fig, ax = plt.subplots(figsize=(scale * 7, scale * 4.5), facecolor="white")
                # xs = np.arange(len(all_preds))

                # # 4 grouped bars per predictor: match, top2, top3, fp/fn ratio
                # bar_w = 0.18
                # x_match = xs - 1.5 * bar_w
                # x_top2 = xs - 0.5 * bar_w
                # x_top3 = xs + 0.5 * bar_w
                # x_ratio = xs + 1.5 * bar_w

                # style_base = _mpl_hist_style_kwargs()
                # style_match = dict(style_base); style_match["color"] = "tab:green"
                # style_top2 = dict(style_base); style_top2["color"] = "tab:blue"
                # style_top3 = dict(style_base); style_top3["color"] = "tab:cyan"
                # style_ratio = dict(style_base); style_ratio["color"] = "tab:purple"

                # bars_match = ax.bar(x_match, match_perc, width=bar_w, label="Top-1", **style_match)
                # bars_top2 = ax.bar(x_top2, top2_perc, width=bar_w, label="Top-2", **style_top2)
                # bars_top3 = ax.bar(x_top3, top3_perc, width=bar_w, label="Top-3", **style_top3)
                # #bars_ratio = ax.bar(x_ratio, fp_share_perc, width=bar_w, label="FP/FN rate (FP share)", **style_ratio)

                # ax.set_xticks(xs, [str(p) for p in all_preds], rotation=30, ha="right")

                # ax.set_ylim(0.0, 100.0)
                # ax.set_yticks(np.arange(0, 101, 20))
                # ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

                # # Small labels + vertical shifting when bars are similar heights
                # fs = max(6, int(_MPL_SIZES.get("minitext", 9)) - 3)
                # min_sep = 2.0  # percent points

                # for i in range(len(all_preds)):
                #     denom_i = int(mn_denom[i]) if i < len(mn_denom) else 0
                #     m_c = int(match_counts[i]) if i < len(match_counts) else 0
                #     t2_c = int(top2_counts[i]) if i < len(top2_counts) else 0
                #     t3_c = int(top3_counts[i]) if i < len(top3_counts) else 0
                #     fp_c = int(fp_counts[i]) if i < len(fp_counts) else 0
                #     fn_c = int(fn_counts[i]) if i < len(fn_counts) else 0

                #     rects = [bars_match[i], bars_top2[i], bars_top3[i]]  # Removed bars_ratio[i] since bars_ratio is commented out
                #     texts = []

                #     # match/topk: show "hit:miss" with denom = cases where actual==predictor
                #     if denom_i > 0:
                #         texts.append(f"{m_c:d}:{(denom_i - m_c):d}")          # match:rest
                #         texts.append(f"{t2_c:d}:{(denom_i - t2_c):d}")        # top2:rest
                #         texts.append(f"{t3_c:d}:{(denom_i - t3_c):d}")        # top3:rest
                #     else:
                #         texts.append("")
                #         texts.append("")
                #         texts.append("")

                #     # ratio: always show FP:FN (even when 0:0 -> bar is 50%)
                #     # texts.append(f"{fp_c:d}:{fn_c:d}")

                #     base_ys = []
                #     for r, txt in zip(rects, texts):
                #         if not txt:
                #             base_ys.append(None)
                #         else:
                #             h = float(r.get_height())
                #             base_ys.append(min(99.0, h + 1.0))

                #     idxs = [j for j, y in enumerate(base_ys) if y is not None]
                #     ys = list(base_ys)
                #     if idxs:
                #         order = sorted(idxs, key=lambda j: ys[j])
                #         for j in range(1, len(order)):
                #             prev = order[j - 1]
                #             cur = order[j]
                #             if ys[cur] - ys[prev] < min_sep:
                #                 ys[cur] = ys[prev] + min_sep
                #         for j in order:
                #             ys[j] = min(99.0, float(ys[j]))

                #     # for r, txt, y in zip(rects, texts, ys):
                #     #     if not txt or y is None:
                #     #         continue
                #     #     ax.text(
                #     #         r.get_x() + r.get_width() / 2.0,
                #     #         float(y),
                #     #         txt,
                #     #         ha="center",
                #     #         va="bottom",
                #     #         fontsize=fs,
                #     #     )

                # ax.legend(frameon=False, ncol=2, fontsize=_MPL_SIZES.get("tick", 11))

                # _style_axes(
                #     ax,
                #     title=f"Best predictor quality ({out['config']['model_name']} Forecast, {name_ranker} Ranker)",
                #     xlabel="Predictor",
                #     ylabel="Percentage [%]",
                # )

                # fig.tight_layout()
                # figs.setdefault(split, {})
                # figs[split].setdefault("best_method", {})
                # figs[split]["best_method"][f"distribution_diff{ranker}"] = fig

            except KeyError:
                pass

            # --- the rest of your rank deviation / violin plots etc. is unchanged from your snippet ---
            # (kept as-is to remain minimal-invasive)
            try:
                rd = out["splits"][split][f"rank_deviation{ranker}"]
                hist = rd.get("hist_int", {})
                if isinstance(hist, dict) and len(hist) > 0:
                    rows = []
                    for k, v in hist.items():
                        try:
                            ki = int(k)
                            vi = int(v)
                        except Exception:
                            continue
                        rows.append((ki, vi))
                    if rows:
                        max_dev = len(predictors) - 1
                        rows = [(k, v) for (k, v) in rows if -max_dev <= k <= max_dev]

                        rows.sort(key=lambda t: t[0])
                        devs = [t[0] for t in rows]
                        counts = [t[1] for t in rows]

                        scale = 0.85
                        fig, ax = plt.subplots(figsize=(scale * 7, scale * 4.5), facecolor="white")
                        xs = np.arange(len(devs))
                        ys = np.array(counts, dtype=float)
                        ys_perc = ys / ys.sum() * 100
                        ax.bar(xs, ys_perc, **_mpl_hist_style_kwargs())
                        ax.set_xticks(xs, [str(d) for d in devs], rotation=0, ha="center")
                        for x, count, perc in zip(xs, counts, ys_perc):
                            if count > 0:
                                ax.text(
                                    x,
                                    perc,
                                    str(int(count)),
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

                    fig, ax = plt.subplots(figsize=(scale * 7, scale * 4.5), facecolor="white")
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
            if "best_method" in predictors:
                predictors.remove("best_method")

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
                    title=f"Actual ranks ({out['config']['model_name']} Forecast, Ranker)",
                    xlabel="Predictor",
                    ylabel="Actual rank (1 = best)",
                )
                fig.tight_layout()

                figs[split]["best_method"][f"violin_actual"] = fig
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
