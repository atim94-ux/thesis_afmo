from __future__ import annotations
import re
from typing import Iterable
from .base import PlotArtifact, Split

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import get_plot_style, gray_palette


def _apply_violin_style(
    parts,
    *,
    default_face: str | None = None,
    default_edge: str | None = None,
    default_median: str | None = None,
    alpha: float = 0.7,
    use_style_face: bool = True,
) -> None:
    """Apply a consistent violin styling with optional global overrides."""
    style = get_plot_style()
    face = style.face_color if (use_style_face and style.face_color is not None) else default_face
    edge = style.edge_color if style.edge_color is not None else default_edge
    median = style.median_color if style.median_color is not None else default_median

    try:
        for pc in parts.get("bodies", []) or []:
            if face is not None:
                pc.set_facecolor(face)
            if edge is not None:
                pc.set_edgecolor(edge)
            try:
                pc.set_alpha(alpha)
            except Exception:
                pass
    except Exception:
        pass

    try:
        med = parts.get("cmedians", None)
        if med is not None and median is not None:
            med.set_color(median)
            med.set_linewidth(2)
    except Exception:
        pass

    # Style extrema/mean lines to match the configured edge color
    try:
        if edge is not None:
            for key in ("cbars", "cmins", "cmaxes", "cmeans"):
                obj = parts.get(key, None)
                if obj is not None:
                    obj.set_color(edge)
                    try:
                        obj.set_linewidth(1.5)
                    except Exception:
                        pass
    except Exception:
        pass

def _mpl_bar_style_kwargs():
    """Return Matplotlib kwargs for bar styling from the global plot style."""
    style = get_plot_style()
    kw = {}
    if style.face_color is not None:
        kw["color"] = style.face_color
    if style.edge_color is not None:
        kw["edgecolor"] = style.edge_color
    return kw
def _mk_fig(M, rows, cols, title: str, xlabel: str, ylabel: str):
    M = np.asarray(M, dtype=float) if M is not None else np.empty((0, 0))
    if M.size == 0:
        return None
    h, w = M.shape
    scale = 0.85
    width = min(16, 1.25*(2.5 + 0.35*w))
    height = min(12, 2.5 + 0.35*h)
    fig = plt.figure(figsize=(scale * width, scale * height), facecolor="white")
    #fig = plt.figure(figsize=(min(16, 1.25*(2.5 + 0.35*w)), min(12, 2.5 + 0.35*h)), facecolor="white")
    ax = fig.gca(); ax.set_facecolor("white")
    im = ax.imshow(M, aspect="auto", interpolation="nearest", vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    ax.set_xticks(list(range(len(cols))))
    ax.set_xticklabels([str(c) for c in cols], rotation=45, ha="right")
    ax.set_yticks(list(range(len(rows))))
    ax.set_yticklabels([str(r) for r in rows])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Spearman correlation ρ")
    fig.tight_layout()
    return fig

def assoc(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Build association heatmaps (Spearman & Partial Spearman) directly from the
    association dict produced by study.run_experiment (key: "assoc" or "associations").
    Returns PlotArtifacts with Matplotlib figures.

    Original families (for "spearman"):
      - fc_eval vs. features              (from "features_vs_fc_eval")
      - pred_vs_features                  (from "pred_eval_vs_features") — one heatmap per (predictor × fc_metric)
      - pred_vs_fc                        (from "pred_eval_vs_fc_eval") — one heatmap per predictor
      - predictor_vs_features             (derived from "pred_eval_vs_features" by aggregating across fc_metrics)
      - predictor_vs_fc_eval              (pivoted from "pred_eval_vs_fc_eval")

    Additional aggregated families (raw values aggregated first, then Spearman):
      - pred_vs_features__agg_fc          from ...[predictor][feature][pred_metric]["__agg_fc__"]
      - features_vs_pred_eval__agg_pred   from ...[feature][pred_metric]["__agg_pred__"][fc_metric]
      - features_vs_pred_eval__agg_fc_pred from ...[feature][pred_metric]["__agg_fc_pred__"]
      - pred_eval_vs_fc_eval__agg_pred    from ...["pred_eval_vs_fc_eval"]["__agg_pred__"][pred_metric][fc_metric]
    """
    import numpy as np
    import matplotlib.patheffects as pe

    from afmo.core.registry import PREDICTORS, FC_METRICS_SCORES, FC_METRICS_PREDICTABILITY, FC_METRICS_EFFECTIVENESS
    predictors = list(PREDICTORS.keys())
    predictors.remove('best_method')
    fc_scores = list(FC_METRICS_SCORES.keys())
    fc_metric_pred = list(FC_METRICS_PREDICTABILITY.keys())
    fc_metric_eff = list(FC_METRICS_EFFECTIVENESS)
    fc_metrics = [fc_scores[0]] + fc_metric_pred + [fc_scores[1]] + fc_metric_eff
    fc_method = out['config']['model_name']

    from afmo.core.registry import PREDICTORS, FC_METRICS_SCORES, FC_METRICS_PREDICTABILITY, FC_METRICS_EFFECTIVENESS
    predictors = list(PREDICTORS.keys())
    predictors.remove('best_method')
    fc_scores = list(FC_METRICS_SCORES.keys())
    fc_metric_pred = list(FC_METRICS_PREDICTABILITY.keys())
    fc_metric_eff = list(FC_METRICS_EFFECTIVENESS)
    fc_metrics = [fc_scores[0]] + fc_metric_pred + [fc_scores[1]] + fc_metric_eff
    fc_method = out['config']['model_name']

    # Soft caps for heatmap raster size to avoid OOM during PNG render
    MAX_ROWS, MAX_COLS = 400, 300
    # Soft cap for text annotations to avoid thousands of Text artists on huge matrices
    MAX_ANNOTATION_CELLS = 25000

    def _mk_fig_slim(M, rows, cols, title, xlabel="", ylabel="", P=None):
        """Downsample big matrices + lower DPI via _mk_fig. Then annotate cells with rho (1 dec) and '*' if p<.05."""
        M = np.asarray(M, dtype=np.float32)
        P = None if P is None else np.asarray(P, dtype=np.float32)

        r_idx = np.arange(len(rows))
        c_idx = np.arange(len(cols))
        if M.shape[0] > MAX_ROWS:
            r_idx = np.linspace(0, M.shape[0] - 1, MAX_ROWS).astype(int)
            rows = [rows[i] for i in r_idx]
            M = M[r_idx, :]
            if P is not None:
                P = P[r_idx, :]
        if M.shape[1] > MAX_COLS:
            c_idx = np.linspace(0, M.shape[1] - 1, MAX_COLS).astype(int)
            cols = [cols[j] for j in c_idx]
            M = M[:, c_idx]
            if P is not None:
                P = P[:, c_idx]

        fig = _mk_fig(M, rows, cols, title, xlabel=xlabel, ylabel=ylabel)
        if fig is None:
            return None
        try:
            fig.set_dpi(min(fig.get_dpi(), 90))
        except Exception:
            pass

        # Annotate rho and significance star
        try:
            ax = fig.axes[0] if fig.axes else fig.gca()
            nrows, ncols = M.shape
            total = nrows * ncols
            stride = 1
            if total > MAX_ANNOTATION_CELLS:
                stride = int(np.ceil(np.sqrt(total / MAX_ANNOTATION_CELLS)))
                stride = max(1, stride)

            # Adaptive font size: smaller for larger grids
            base_fs = 10
            scale = max(nrows, ncols)
            fs = max(5, min(base_fs, int(base_fs - 0.012 * scale)))

            for i in range(0, nrows, stride):
                for j in range(0, ncols, stride):
                    rho = M[i, j]
                    if not np.isfinite(rho):
                        continue
                    pval = np.nan
                    if P is not None and i < P.shape[0] and j < P.shape[1]:
                        pval = P[i, j]
                    star = "*" if (np.isfinite(pval) and pval < 0.05) else ""
                    s = f"{rho:.1f}{star}"
                    ax.text(
                        j, i, s,
                        ha="center", va="center",
                        fontsize=fs, color="black",
                        path_effects=[pe.withStroke(linewidth=0.5, foreground="white")]
                    )
        except Exception:
            # Do not fail plotting if annotation crashes for any reason
            pass
        return fig

    arts: list[PlotArtifact] = []
    split_obj = (out or {}).get("splits", {}).get(split) or {}
    assoc = (split_obj.get("assoc") or split_obj.get("associations") or {})
    if not assoc:
        return arts

    def _known_features(block) -> set[str]:
        feats = set()
        fblock = (block or {}).get("features_vs_fc_eval") or {}
        for _fc, payload in (fblock or {}).items():
            feats.update((((payload or {}).get("features")) or {}).keys())
        return feats

    def fc_eval_vs_features(block, label: str):
        fc_block = (block or {}).get("features_vs_fc_eval") or {}
        if not fc_block:
            return
        # fc_metrics = sorted(fc_block.keys(), key=str)
        # fc_metrics = sorted(fc_block.keys(), key=str)
        feats = sorted(
            {feat for fc in fc_metrics for feat in (((fc_block.get(fc) or {}).get("features")) or {}).keys()},
            key=str,
        )
        if not feats or not fc_metrics:
            return
        M = np.full((len(feats), len(fc_metrics)), np.nan, dtype=np.float32)
        P = np.full_like(M, np.nan, dtype=np.float32)
        for j, fc in enumerate(fc_metrics):
            feats_map = ((fc_block.get(fc) or {}).get("features")) or {}
            for i, feat in enumerate(feats):
                res = (feats_map.get(feat) or {})
                rho = res.get("rho")
                p = res.get("pvalue")
                M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                P[i, j] = float(p) if isinstance(p, (int, float)) else np.nan
        title = f"Forecast accuracy vs. features ({fc_method})"
        fig = _mk_fig_slim(M, feats, fc_metrics, title, xlabel="Forecast accuracy metric", ylabel="Feature", P=P)
        if fig is not None:
            arts.append(PlotArtifact(
                id=f"hm_{label.lower().replace(' ', '_')}_fc_feat",
                title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
            ))

    def pred_vs_features(block, label: str):
        pvf = (block or {}).get("pred_eval_vs_features") or {}
        feats_known = _known_features(block)
        predictor_keys = [k for k in (pvf or {}).keys()
                          if not str(k).startswith("__") and k not in feats_known]
        for predictor in predictors: # sorted(predictor_keys, key=str)
            feat_map = pvf.get(predictor) or {}
            feats = sorted((feat_map or {}).keys(), key=str)
            pred_metrics = sorted({pm for feat in feats for pm in ((feat_map.get(feat) or {}).keys())}, key=str)
            fc_metrics = sorted({
                fc for feat in feats
                for pm in ((feat_map.get(feat) or {}).keys())
                for fc in (((feat_map.get(feat) or {}).get(pm) or {}).keys())
                if not str(fc).startswith("__")
            }, key=str)
            for fc in fc_metrics:
                if not feats or not pred_metrics:
                    continue
                M = np.full((len(feats), len(pred_metrics)), np.nan, dtype=np.float32)
                P = np.full_like(M, np.nan, dtype=np.float32)
                for i, feat in enumerate(feats):
                    for j, pm in enumerate(pred_metrics):
                        res = (((feat_map.get(feat) or {}).get(pm) or {}).get(fc) or {})
                        rho = res.get("rho")
                        p = res.get("pvalue")
                        M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                        P[i, j] = float(p) if isinstance(p, (int, float)) else np.nan
                title = f"Forecast accuracy vs. features: {predictor} — {fc} ({fc_method})"
                fig = _mk_fig_slim(M, feats, pred_metrics, title, xlabel="Prediction metric", ylabel="Feature", P=P)
                if fig is not None:
                    arts.append(PlotArtifact(
                        id=f"hm_{label.lower().replace(' ', '_')}_pvf_{predictor}_{fc}".replace(" ", "_"),
                        title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
                    ))

    def pred_vs_fc(block, label: str):
        pvfc = (block or {}).get("pred_eval_vs_fc_eval") or {}
        for predictor in predictors: # sorted([k for k in (pvfc or {}).keys() if not str(k).startswith("__")], key=str):
            pm_map = pvfc.get(predictor) or {}
            pred_metrics = sorted((pm_map or {}).keys(), key=str)
            #fc_metrics = sorted({fc for pm in pred_metrics for fc in ((pm_map.get(pm) or {}).keys())}, key=str)
            #fc_metrics = sorted({fc for pm in pred_metrics for fc in ((pm_map.get(pm) or {}).keys())}, key=str)
            if not pred_metrics or not fc_metrics:
                continue
            M = np.full((len(pred_metrics), len(fc_metrics)), np.nan, dtype=np.float32)
            P = np.full_like(M, np.nan, dtype=np.float32)
            for i, pm in enumerate(pred_metrics):
                for j, fc in enumerate(fc_metrics):
                    res = ((pm_map.get(pm) or {}).get(fc) or {})
                    rho = res.get("rho")
                    p = res.get("pvalue")
                    M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                    P[i, j] = float(p) if isinstance(p, (int, float)) else np.nan
            title = f"Prediction vs. forecast accuracy — {predictor} ({fc_method})"
            fig = _mk_fig_slim(M, pred_metrics, fc_metrics, title, xlabel="Forecast accuracy metric", ylabel="Prediction metric", P=P)
            if fig is not None:
                arts.append(PlotArtifact(
                    id=f"hm_{label.lower().replace(' ', '_')}_pvfc_{predictor}".replace(" ", "_"),
                    title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
                ))

    def predictor_vs_features_from_pred_eval(block, label: str):
        # Legacy derived variant uses mean of rhos across fc; p-values are not defined here
        pvf = (block or {}).get("pred_eval_vs_features") or {}
        if not pvf:
            return
        feats_known = _known_features(block)
        # predictors = sorted([k for k in (pvf or {}).keys()
        #                      if not str(k).startswith("__") and k not in feats_known], key=str)
        # predictors = sorted([k for k in (pvf or {}).keys()
        #                      if not str(k).startswith("__") and k not in feats_known], key=str)
        if not predictors:
            return
        feats = sorted({feat for pred in predictors for feat in ((pvf.get(pred) or {}).keys())}, key=str)
        pred_metrics_all = sorted({
            pm for pred in predictors
            for feat, pm_map in ((pvf.get(pred) or {}).items())
            for pm in (pm_map or {}).keys()
        }, key=str)
        for pm in pred_metrics_all:
            # fc_metrics = sorted({
            #     fc for pred in predictors
            #     for feat, pm_map in ((pvf.get(pred) or {}).items())
            #     for fc in (((pm_map.get(pm) or {}) or {}).keys())
            #     if not str(fc).startswith("__")
            # }, key=str)
            # fc_metrics = sorted({
            #     fc for pred in predictors
            #     for feat, pm_map in ((pvf.get(pred) or {}).items())
            #     for fc in (((pm_map.get(pm) or {}) or {}).keys())
            #     if not str(fc).startswith("__")
            # }, key=str)
            if not feats or not predictors or not fc_metrics:
                continue
            for fc in fc_metrics:
                M = np.full((len(feats), len(predictors)), np.nan, dtype=np.float32)
                P = np.full_like(M, np.nan, dtype=np.float32)
                for j, predictor in enumerate(predictors):
                    feat_map = (pvf.get(predictor) or {})
                    for i, feat in enumerate(feats):
                        res_map = ((feat_map.get(feat) or {}).get(pm) or {})
                        rho = (res_map.get(fc) or {}).get("rho")
                        p = (res_map.get(fc) or {}).get("pvalue")
                        M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                        P[i, j] = float(p) if isinstance(p, (int, float)) else np.nan
                title = f"{pm} - {fc} ({fc_method})" # {label}: Estimation accuracy vs. features — 
                fig = _mk_fig_slim(M, feats, predictors, title, xlabel="Predictor", ylabel="Feature", P=P)
                if fig is not None:
                    arts.append(PlotArtifact(
                        id=f"hm_{label.lower().replace(' ', '_')}_predictor_features_{pm}_{fc}".replace(" ", "_"),
                        title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
                    ))

    def predictor_vs_fc_eval_from_pred_eval(block, label: str):
        pvfc = (block or {}).get("pred_eval_vs_fc_eval") or {}
        if not pvfc:
            return
        #predictors = sorted([k for k in (pvfc or {}).keys() if not str(k).startswith("__")], key=str)
        #predictors = sorted([k for k in (pvfc or {}).keys() if not str(k).startswith("__")], key=str)
        pred_metrics_all = sorted({
            pm for pred in predictors
            for pm in ((pvfc.get(pred) or {}).keys())
        }, key=str)
        for pm in pred_metrics_all:
            # fc_metrics = sorted({
            #     fc for pred in predictors
            #     for fc in (((pvfc.get(pred) or {}).get(pm) or {}).keys())
            # }, key=str)
            # fc_metrics = sorted({
            #     fc for pred in predictors
            #     for fc in (((pvfc.get(pred) or {}).get(pm) or {}).keys())
            # }, key=str)
            if not predictors or not fc_metrics:
                continue
            M = np.full((len(fc_metrics), len(predictors)), np.nan, dtype=np.float32)
            P = np.full_like(M, np.nan, dtype=np.float32)
            for j, predictor in enumerate(predictors):
                pm_map = ((pvfc.get(predictor) or {}).get(pm) or {})
                for i, fc in enumerate(fc_metrics):
                    res = (pm_map.get(fc) or {})
                    rho = res.get("rho")
                    p = res.get("pvalue")
                    M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                    P[i, j] = float(p) if isinstance(p, (int, float)) else np.nan
            title = f"Estimation vs. forecast accuracy — {pm} ({fc_method})" # {label}: 
            fig = _mk_fig_slim(M, fc_metrics, predictors, title, xlabel="Predictor", ylabel="Forecast accuracy metric", P=P)
            if fig is not None:
                arts.append(PlotArtifact(
                    id=f"hm_{label.lower().replace(' ', '_')}_predictor_fc_{pm}".replace(" ", "_"),
                    title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
                ))

    # --- aggregated-variant heatmaps ---
    def pred_vs_features__agg_fc(block, label: str):
        pvf = (block or {}).get("pred_eval_vs_features") or {}
        if not pvf:
            return
        feats_known = _known_features(block)
        predictor_keys = [k for k in (pvf or {}).keys()
                          if not str(k).startswith("__") and k not in feats_known]
        for predictor in predictors: # sorted(predictor_keys, key=str):
            feat_map = pvf.get(predictor) or {}
            feats = sorted((feat_map or {}).keys(), key=str)
            pred_metrics = sorted({pm for feat in feats for pm in ((feat_map.get(feat) or {}).keys())}, key=str)
            if not feats or not pred_metrics:
                continue
            M = np.full((len(feats), len(pred_metrics)), np.nan, dtype=np.float32)
            P = np.full_like(M, np.nan, dtype=np.float32)
            for i, feat in enumerate(feats):
                for j, pm in enumerate(pred_metrics):
                    res = (((feat_map.get(feat) or {}).get(pm) or {}).get("__agg_fc__") or {})
                    rho = res.get("rho")
                    p = res.get("pvalue")
                    M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                    P[i, j] = float(p) if isinstance(p, (int, float)) else np.nan
            title = f"Estimation accuracy vs. features — {predictor} ({fc_method})" # {label}: 
            fig = _mk_fig_slim(M, feats, pred_metrics, title, xlabel="Prediction metric", ylabel="Feature", P=P)
            if fig is not None:
                arts.append(PlotArtifact(
                    id=f"hm_{label.lower().replace(' ', '_')}_pvf_aggfc_{predictor}".replace(" ", "_"),
                    title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
                ))

    def features_vs_pred_eval__agg_pred(block, label: str):
        pvf = (block or {}).get("pred_eval_vs_features") or {}
        if not pvf:
            return
        feats_known = _known_features(block)
        feats = sorted([k for k in (pvf or {}).keys() if k in feats_known], key=str)
        if not feats:
            return
        pred_metrics = sorted({
            pm for feat in feats
            for pm in ((pvf.get(feat) or {}).keys())
            if "__agg_pred__" in ((pvf.get(feat) or {}).get(pm) or {})
        }, key=str)
        # fc_metrics = sorted({
        #     fc for feat in feats
        #     for pm in pred_metrics
        #     for fc in ((((pvf.get(feat) or {}).get(pm) or {}).get("__agg_pred__") or {}).keys())
        # }, key=str)
        # fc_metrics = sorted({
        #     fc for feat in feats
        #     for pm in pred_metrics
        #     for fc in ((((pvf.get(feat) or {}).get(pm) or {}).get("__agg_pred__") or {}).keys())
        # }, key=str)
        for fc in fc_metrics:
            M = np.full((len(feats), len(pred_metrics)), np.nan, dtype=np.float32)
            P = np.full_like(M, np.nan, dtype=np.float32)
            for i, feat in enumerate(feats):
                pm_map = pvf.get(feat) or {}
                for j, pm in enumerate(pred_metrics):
                    res = (((pm_map.get(pm) or {}).get("__agg_pred__") or {}).get(fc) or {})
                    rho = res.get("rho")
                    p = res.get("pvalue")
                    M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                    P[i, j] = float(p) if isinstance(p, (int, float)) else np.nan
            title = f"Features vs estimation accuracy — {fc} ({fc_method})" # {label}: 
            fig = _mk_fig_slim(M, feats, pred_metrics, title, xlabel="Prediction metric", ylabel="Feature", P=P)
            if fig is not None:
                arts.append(PlotArtifact(
                    id=f"hm_{label.lower().replace(' ', '_')}_feat_pred_aggpred_{fc}".replace(" ", "_"),
                    title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
                ))

    def features_vs_pred_eval__agg_fc_pred(block, label: str):
        pvf = (block or {}).get("pred_eval_vs_features") or {}
        if not pvf:
            return
        feats_known = _known_features(block)
        feats = sorted([k for k in (pvf or {}).keys() if k in feats_known], key=str)
        if not feats:
            return
        pred_metrics = sorted({
            pm for feat in feats
            for pm in ((pvf.get(feat) or {}).keys())
            if "__agg_fc_pred__" in ((pvf.get(feat) or {}).get(pm) or {})
        }, key=str)
        if not pred_metrics:
            return
        M = np.full((len(feats), len(pred_metrics)), np.nan, dtype=np.float32)
        P = np.full_like(M, np.nan, dtype=np.float32)
        for i, feat in enumerate(feats):
            pm_map = pvf.get(feat) or {}
            for j, pm in enumerate(pred_metrics):
                res = ((pm_map.get(pm) or {}).get("__agg_fc_pred__") or {})
                rho = res.get("rho")
                p = res.get("pvalue")
                M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                P[i, j] = float(p) if isinstance(p, (int, float)) else np.nan
        title = f"Features vs. estimation accuracy ({fc_method})" # {label}: 
        fig = _mk_fig_slim(M, feats, pred_metrics, title, xlabel="Prediction metric", ylabel="Feature", P=P)
        if fig is not None:
            arts.append(PlotArtifact(
                id=f"hm_{label.lower().replace(' ', '_')}_feat_pred_aggfcpred",
                title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
            ))

    def pred_eval_vs_fc_eval__agg_pred(block, label: str):
        pvfc = (block or {}).get("pred_eval_vs_fc_eval") or {}
        agg = (pvfc or {}).get("__agg_pred__") or {}
        if not agg:
            return
        pred_metrics = sorted(agg.keys(), key=str)
        fc_metrics = sorted({fc for pm in pred_metrics for fc in ((agg.get(pm) or {}).keys())}, key=str)
        if not pred_metrics or not fc_metrics:
            return
        M = np.full((len(pred_metrics), len(fc_metrics)), np.nan, dtype=np.float32)
        P = np.full_like(M, np.nan, dtype=np.float32)
        for i, pm in enumerate(pred_metrics):
            for j, fc in enumerate(fc_metrics):
                res = ((agg.get(pm) or {}).get(fc) or {})
                rho = res.get("rho")
                p = res.get("pvalue")
                M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                P[i, j] = float(p) if isinstance(p, (int, float)) else np.nan
        title = f"Estimation accuracy vs. forecast accuracy ({fc_method})" # {label}: 
        fig = _mk_fig_slim(M, pred_metrics, fc_metrics, title, xlabel="Forecast accuracy metric", ylabel="Prediction metric", P=P)
        if fig is not None:
            arts.append(PlotArtifact(
                id=f"hm_{label.lower().replace(' ', '_')}_pvfc_aggpred",
                title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
            ))

    # predictor_vs_features__agg_fc (reads from ...["pred_eval_vs_features"]["agg__fc"])
    def predictor_vs_features__agg_fc(block, label: str):
        pvf = (block or {}).get("pred_eval_vs_features") or {}
        if not pvf:
            return

        feats_known = _known_features(block)
        # predictors = sorted([k for k in pvf.keys() if not str(k).startswith("__") and k not in feats_known], key=str)
        # predictors = sorted([k for k in pvf.keys() if not str(k).startswith("__") and k not in feats_known], key=str)
        if not predictors:
            return

        feats = sorted({feat
                        for pred in predictors
                        for feat, pm_map in (pvf.get(pred) or {}).items()
                        for pm, val in (pm_map or {}).items()
                        if isinstance(val, dict) and "__agg_fc__" in val}, key=str)

        pred_metrics_all = sorted({pm
                                for pred in predictors
                                for feat, pm_map in (pvf.get(pred) or {}).items()
                                for pm, val in (pm_map or {}).items()
                                if isinstance(val, dict) and "__agg_fc__" in val}, key=str)

        if not feats or not pred_metrics_all:
            return

        for pm in pred_metrics_all:
            M = np.full((len(feats), len(predictors)), np.nan, dtype=np.float32)
            P = np.full_like(M, np.nan, dtype=np.float32)
            for j, predictor in enumerate(predictors):
                feat_map = (pvf.get(predictor) or {})
                for i, feat in enumerate(feats):
                    res = (((feat_map.get(feat) or {}).get(pm) or {}).get("__agg_fc__") or {})
                    rho = res.get("rho")
                    p = res.get("pvalue")
                    M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                    P[i, j] = float(p) if isinstance(p, (int, float)) else np.nan

            title = f"Estimation accuracy vs. features — {pm} ({fc_method})" # {label}: 
            fig = _mk_fig_slim(M, feats, predictors, title, xlabel="Predictor", ylabel="Feature", P=P)
            if fig is not None:
                arts.append(PlotArtifact(
                    id=f"hm_{label.lower().replace(' ', '_')}_predictor_features_aggfc_{pm}".replace(" ", "_"),
                    title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
                ))


    # --- Spearman plots ---
    sp = assoc.get("spearman") or {}
    # Baselines
    fc_eval_vs_features(sp, "Spearman")
    pred_vs_features(sp, "Spearman")
    pred_vs_fc(sp, "Spearman")
    predictor_vs_features_from_pred_eval(sp, "Spearman")
    predictor_vs_fc_eval_from_pred_eval(sp, "Spearman")
    # aggregated variants
    pred_vs_features__agg_fc(sp, "Spearman")
    features_vs_pred_eval__agg_pred(sp, "Spearman")
    features_vs_pred_eval__agg_fc_pred(sp, "Spearman")
    pred_eval_vs_fc_eval__agg_pred(sp, "Spearman")
    predictor_vs_features__agg_fc(sp, "Spearman")

    return arts

def best_worst_feature_bars(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Wrap the existing 'best/worst features' bar figures produced by afmo.plot.
    """
    arts: list[PlotArtifact] = []
    try:
        from importlib import import_module
        _plot = import_module("afmo.plot")
        for title, fig in _plot.make_pred_feature_heatmaps_for_split(out, split):
            arts.append(PlotArtifact(
                id=f"predfeat_{title}".replace(" ", "_"),
                title=title, kind="bar/best_worst_features", split=split, fig=fig, lib="mpl"
            ))
    except Exception:
        pass
    return arts

def make_pred_eval_violins_for_split_agg(dict_res: dict, split_name: str):
    """
    Build Matplotlib violin figures (only body + median line) for one split.

    Aggregates across all forecast evaluation metrics by taking the mean per time
    series, so there is one figure per predictor-evaluation metric only.
    Returns a list of (title, matplotlib_figure) tuples.
    """
    try:
        import seaborn as sns  # type: ignore  # noqa: F401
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
    
    show_outliers = True

    # Collect predictors and predictor-evaluation metrics
    from afmo.core.registry import PREDICTORS
    predictors = list(PREDICTORS.keys())
    if "best_method" in predictors:
        predictors.remove("best_method")

    pred_metrics = list({pm for p in predictors for pm in (pred_eval.get(p) or {}).keys()})

    figures = []
    for pm in pred_metrics:
        
        rows = []
        order = []

        for pred in predictors:
            # fc_to_ts: mapping fc_metric -> {ts_id -> value}
            fc_to_ts = ((pred_eval.get(pred) or {}).get(pm)) or {}
            if not isinstance(fc_to_ts, dict) or not fc_to_ts:
                continue

            # Determine the union of all time series keys across forecast metrics
            ts_keys = set()
            for _, ts_map in (fc_to_ts or {}).items():
                if isinstance(ts_map, dict):
                    ts_keys.update(ts_map.keys())

            # For each time series, compute the mean across all forecast metrics (finite values only)
            vals = []
            for ts in ts_keys:
                collected = []
                for _, ts_map in (fc_to_ts or {}).items():
                    v = (ts_map or {}).get(ts, None) if isinstance(ts_map, dict) else None
                    try:
                        fv = float(v)
                    except Exception:
                        continue
                    if np.isfinite(fv):
                        collected.append(fv)
                if collected:
                    vals.append(float(np.mean(collected)))

            if vals:
                order.append(pred)
                for v in vals:
                    rows.append({"predictor": pred, "value": v})

        if not rows or not order:
            continue

        df_long = pd.DataFrame(rows)

        # Build the figure (one figure per predictor metric)
        scale = 0.85
        w = min(10, 4 + 0.5 * len(order))
        h = 5
        fig = plt.figure(figsize=(scale * w, scale * h), facecolor="white")
        ax = fig.gca()
        ax.set_facecolor("white")

        if False and HAS_SNS:
            # Seaborn option (kept for completeness, but disabled by default)
            sns.violinplot(  # type: ignore[call-arg]
                data=df_long,
                x="predictor",
                y="value",
                inner=None,
                cut=0,
                scale="width",
                width=0.8,
                linewidth=0.8,
                ax=ax,
            )
        else:
            # Use matplotlib violinplot with explicit positions and a single median line
            positions = np.arange(1, len(order) + 1)
            data = [
                df_long[df_long["predictor"] == p]["value"].values
                for p in order
            ]
            parts = ax.violinplot(
                data,
                positions=positions,
                showmedians=True,
                showextrema=show_outliers,
            )

            # Optional y-axis constraints for specific metrics
            if pm in ("AbsoluteError", "abs_diff"):
                ax.set_ylim(-0.02, 1.02)
                ax.set_yticks(np.linspace(0, 1, 6))

            # Style violins (bodies + medians)
            _apply_violin_style(parts, default_edge="#0d47a1", default_median="black")

            # Set x ticks and labels to predictor names
            ax.set_xticks(positions)
            ax.set_xticklabels(order, rotation=45, ha="right")

        ax.set_title(f"{pm} ({dict_res['config']['model_name']})")
        ax.set_title(f"{pm} ({dict_res['config']['model_name']})")
        ax.set_xlabel("Predictor")
        ax.set_ylabel("Value")
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_ha("right")
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_ha("right")
        ax.grid(False)

        try:
            import seaborn as sns  # type: ignore  # noqa: F401
            sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
        except Exception:
            pass

        figures.append((f"{pm}", fig))

    return figures


def make_pred_eval_violins_for_split(dict_res: dict, split_name: str):
    """
    Build Matplotlib violin figures (only body + median line) for one split.

    Does not aggregate across forecast metrics: builds one figure per combination
    of predictor-evaluation metric and forecast metric.
    Returns a list of (title, matplotlib_figure) tuples.
    """
    try:
        import seaborn as sns  # type: ignore  # noqa: F401
        import matplotlib.pyplot as plt  # type: ignore
        HAS_SNS = True
    except Exception:
        import matplotlib.pyplot as plt  # type: ignore
        HAS_SNS = False
    
    show_outliers = True

    splits = (dict_res or {}).get("splits", {}) or {}
    if split_name not in splits:
        return []
    pred_eval = (splits.get(split_name) or {}).get("pred_eval") or {}
    if not pred_eval:
        return []

    # Collect predictors, predictor metrics, and forecast metrics
    from afmo.core.registry import PREDICTORS
    predictors = list(PREDICTORS.keys())
    if "best_method" in predictors:
        predictors.remove("best_method")

    pred_metrics = sorted({pm for p in predictors for pm in (pred_eval.get(p) or {}).keys()})
    fc_metrics = sorted(
        {
            fc
            for p in predictors
            for pm, d1 in ((pred_eval.get(p) or {}).items())
            for fc in (d1 or {}).keys()
        }
    )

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
                    if np.isfinite(fv):
                        vals.append(fv)

                if vals:
                    order.append(pred)
                    for v in vals:
                        rows.append({"predictor": pred, "value": v})

            if not rows or not order:
                continue

            df_long = pd.DataFrame(rows)

            # Build the figure
            scale = 0.85
            w = min(10, 4 + 0.5 * len(order))
            h = 5
            fig = plt.figure(figsize=(scale * w, scale * h), facecolor="white")
            ax = fig.gca()
            ax.set_facecolor("white")

            if False and HAS_SNS:
                # Seaborn option (kept for completeness, but disabled by default)
                sns.violinplot(  # type: ignore[call-arg]
                    data=df_long,
                    x="predictor",
                    y="value",
                    inner=None,
                    cut=0,
                    scale="width",
                    width=0.8,
                    linewidth=0.8,
                    ax=ax,
                )
            else:
                # Use matplotlib violinplot with explicit positions and a single median line
                positions = np.arange(1, len(order) + 1)
                data = [
                    df_long[df_long["predictor"] == p]["value"].values
                    for p in order
                ]
                parts = ax.violinplot(
                    data,
                    positions=positions,
                    showmedians=True,
                    showextrema=show_outliers,
                )

                # Style violins (bodies + medians)
                _apply_violin_style(parts, default_edge="#0d47a1", default_median="black")

                # Set x ticks and labels to predictor names
                ax.set_xticks(positions)
                ax.set_xticklabels(order, rotation=45, ha="right")

            ax.set_title(f"{pm} of {fc} ({dict_res['config']['model_name']})", fontsize=14)
            ax.set_xlabel("Predictor")
            ax.set_ylabel("Value")

            # Optional y-axis constraints for specific metrics
            if pm in ("AbsoluteError", "abs_diff"):
                ax.set_ylim(-0.02, 1.02)
                ax.set_yticks(np.linspace(0, 1, 6))

            for label in ax.get_xticklabels():
                label.set_rotation(45)
                label.set_ha("right")
            ax.grid(False)

            try:
                import seaborn as sns  # type: ignore  # noqa: F401
                sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
            except Exception:
                pass

            figures.append((f"{pm} × {fc}", fig))

    return figures


def _collect_pred_long(out: dict, split: Split) -> pd.DataFrame:
    """
    Build a long-form DataFrame with columns:
      predictor, fc_metric, stat, value
    where stat ∈ {"mean","lower","upper"} and each row is one time series value.
    """
    rows = []
    block = ((out or {}).get("splits") or {}).get(split, {}) or {}
    pred = block.get("pred") or {}
    if not isinstance(pred, dict) or not pred:
        return pd.DataFrame(columns=["predictor","fc_metric","stat","value"])

    from afmo.core.registry import PREDICTORS
    predictors = list(PREDICTORS.keys())
    predictors.remove('best_method')

    for predictor in predictors:
        ts_map = pred[predictor]
    #for predictor, ts_map in pred.items():
    from afmo.core.registry import PREDICTORS
    predictors = list(PREDICTORS.keys())
    predictors.remove('best_method')

    for predictor in predictors:
        ts_map = pred[predictor]
    #for predictor, ts_map in pred.items():
        if not isinstance(ts_map, dict):
            continue
        for ts_key, obj in ts_map.items():
            if not isinstance(obj, dict):
                continue
            for fc_metric, df in obj.items():
                try:
                    if isinstance(df, pd.DataFrame):
                        for stat in ("mean","lower","upper"):
                            if stat in df.columns:
                                v = df[stat].iloc[0]
                                if isinstance(v, (int, float, np.floating)) and np.isfinite(v):
                                    rows.append({
                                        "predictor": str(predictor),
                                        "fc_metric": str(fc_metric),
                                        "stat": str(stat),
                                        "value": float(v),
                                    })
                    elif isinstance(df, dict):
                        # extremely defensive fallback if some predictors return dict-like
                        for stat in ("mean","lower","upper"):
                            v = df.get(stat, None)
                            if isinstance(v, (int, float, np.floating)) and np.isfinite(v):
                                rows.append({
                                    "predictor": str(predictor),
                                    "fc_metric": str(fc_metric),
                                    "stat": str(stat),
                                    "value": float(v),
                                })
                except Exception:
                    # robust to any weird payload for one series/metric
                    continue
    if not rows:
        return pd.DataFrame(columns=["predictor","fc_metric","stat","value"])
    df_long = pd.DataFrame(rows)
    # ensure categorical ordering: predictors alphabetically, stat in fixed order
    preds = sorted(df_long["predictor"].unique(), key=str)
    df_long["predictor"] = pd.Categorical(df_long["predictor"], categories=preds, ordered=False)
    df_long["stat"] = pd.Categorical(df_long["stat"], categories=["mean","lower","upper"], ordered=False)
    return df_long

def violin_pred(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Grouped violin plots of predicted FC scores by predictor.
    One figure per fc_metric; within each predictor draw 3 violins: mean, lower, upper.
    """
    arts: list[PlotArtifact] = []

    try:
        import matplotlib.pyplot as plt
        import numpy as np

        HAS_SNS = False

        df_long = _collect_pred_long(out, split)
        if df_long.empty:
            return []

        # Base font size for all text elements in these plots
        BASE_FONTSIZE = 12

        fc_metrics = [m for m in df_long["fc_metric"].unique().tolist() if isinstance(m, str)]
        for fc in fc_metrics:
            df_fc = df_long[df_long["fc_metric"] == fc]
            if df_fc.empty:
                continue

            # Reasonable width scaling based on number of predictors
            n_pred = int(df_fc["predictor"].nunique())
            width = min(12, 4 + 0.6 * n_pred)

            # Use a local rc_context so that all text in this figure is larger
            with plt.rc_context({
                "font.size": BASE_FONTSIZE,
                "axes.titlesize": BASE_FONTSIZE + 2,
                "axes.labelsize": BASE_FONTSIZE,
                "xtick.labelsize": BASE_FONTSIZE - 1,
                "ytick.labelsize": BASE_FONTSIZE - 1,
                "legend.fontsize": BASE_FONTSIZE - 1,
            }):
                scale = 0.85
                fig = plt.figure(figsize=(scale * width, scale * 5), facecolor="white")
                ax = fig.gca()
                ax.set_facecolor("white")

                if HAS_SNS:
                    import seaborn as sns

                    sns.violinplot(
                        data=df_fc,
                        x="predictor",
                        y="value",
                        hue="stat",
                        hue_order=["mean", "lower", "upper"],
                        dodge=True,
                        cut=0,
                        scale="width",
                        inner=None,
                        linewidth=0.8,
                        ax=ax,
                    )

                    # Place legend below the plot (avoid undefined "handles" -> use existing legend handles)
                    handles, labels = ax.get_legend_handles_labels()
                    leg = ax.get_legend()
                    if leg is not None:
                        leg.remove()

                    fig.legend(
                        handles,
                        labels,
                        loc="lower center",
                        bbox_to_anchor=(0.5, 0.02),
                        ncol=3,
                        frameon=False,
                    )
                    fig.subplots_adjust(bottom=0.28)

                    # sns.boxplot(
                    #     data=df_fc,
                    #     x="predictor",
                    #     y="value",
                    #     hue="stat",
                    #     hue_order=["mean", "lower", "upper"],
                    #     dodge=True,
                    #     showcaps=False,
                    #     boxprops={"facecolor": "none", "edgecolor": "none"},
                    #     whiskerprops={"linewidth": 0},
                    #     showfliers=True,
                    #     ax=ax,
                    #     legend=False,
                    # )

                else:
                    # Fallback: draw violins grouped by stat (mean/lower/upper)
                    # and use predictors as legend entries.

                    from afmo.core.registry import PREDICTORS

                    predictors = list(PREDICTORS.keys())
                    if "best_method" in predictors:
                        predictors.remove("best_method")

                    # Only keep predictors that actually appear in df_fc
                    preds = [p for p in predictors if (df_fc["predictor"] == p).any()]
                    if not preds:
                        # fallback to whatever is in df_fc if registry does not match
                        preds = sorted(df_fc["predictor"].unique(), key=str)

                    # Keep the original order of stats
                    stat_order = ["mean", "lower", "upper"]

                    # x-axis: one group per stat
                    centers = np.arange(len(stat_order), dtype=float)

                    # Total horizontal span per group (all predictors within one stat)
                    group_spread = 0.7
                    offsets = np.linspace(-group_spread / 2, group_spread / 2, len(preds))
                    violin_width = group_spread / (len(preds) + 0.5)

                    # Colors for predictors (use Matplotlib default color cycle)
                    try:
                        cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
                    except Exception:
                        cycle = []
                    if len(cycle) < len(preds):
                        # Simple extension if there are more predictors than colors
                        base_cycle = cycle or ["C0"]
                        reps = int(np.ceil(len(preds) / len(base_cycle)))
                        cycle = (base_cycle * reps)[:len(preds)]

                    pred_colors = {p: cycle[i] for i, p in enumerate(preds)}

                    def _safe_vals(vals: np.ndarray) -> np.ndarray:
                        """Ensure violinplot gets at least two finite numbers for KDE stability."""
                        vals = np.asarray(vals, dtype=float)
                        vals = vals[np.isfinite(vals)]
                        if vals.size == 0:
                            # Give two NaNs; violinplot will skip drawing for that position
                            return np.array([np.nan, np.nan])
                        if vals.size == 1:
                            # Duplicate singletons so KDE does not break or look degenerate
                            return np.repeat(vals, 2)
                        return vals

                    # For each predictor, draw one violin per stat at shifted positions
                    for j, p in enumerate(preds):
                        data_p = []
                        for s in stat_order:
                            arr = df_fc[
                                (df_fc["predictor"] == p) &
                                (df_fc["stat"] == s)
                            ]["value"].values
                            data_p.append(_safe_vals(arr))

                        parts = ax.violinplot(
                            data_p,
                            positions=centers + offsets[j],
                            widths=violin_width,
                            showmedians=True,
                            showextrema=True,
                        )

                        ax.set_ylim(-0.02, 1.02)
                        ax.set_yticks(np.linspace(0, 1, 6))

                        for body in parts.get("bodies", []):
                            body.set_facecolor(pred_colors[p])
                            body.set_edgecolor("black")
                            body.set_alpha(0.7)

                    # x-axis now shows the stats
                    ax.set_xticks(centers)
                    ax.set_xticklabels(stat_order)

                    # Legend now shows predictors, in the same order as used for colors
                    from matplotlib.patches import Patch
                    handles = [Patch(facecolor=pred_colors[p], alpha=0.7, label=p) for p in preds]
                    ax.legend(
                        handles=handles,
                        title="Predictor",
                        loc="upper left",
                        bbox_to_anchor=(1.02, 1.0),
                        borderaxespad=0.0,
                        frameon=False,
                    )

                    # Slightly tighten horizontal margins
                    ax.margins(x=0.05)

                    # Ensure y ticks use a standard locator
                    import matplotlib.ticker as mticker
                    ax.yaxis.set_major_locator(mticker.AutoLocator())
                    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())

                # Labels and title (font sizes are controlled via rc_context above)
                ax.set_title(f"{fc} ({out['config']['model_name']})")
                ax.set_xlabel("Predicted level")
                ax.set_ylabel(f"Predicted {fc}")

                arts.append(PlotArtifact(
                    id=f"violin_pred_{fc}".replace(" ", "_"),
                    title=f"{fc}",
                    kind="violin/pred",
                    split=split,
                    fig=fig,
                    lib="mpl",
                ))
    except Exception:
        pass

    return arts

def pred_eval_violins(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Wrap the existing violin figures and fix axis labels to show the prediction metric on Y.
    """
    arts: list[PlotArtifact] = []
    try:
        for title, fig in make_pred_eval_violins_for_split_agg(out, split):
            # Axis relabel: title pattern "<pred_metric> × <fc_metric>"
            try:
                pm = str(title).split(" for ")[0] if " for " in str(title) else str(title)
                ax = fig.axes[0] if getattr(fig, "axes", None) else None
                if ax is not None:
                    ax.set_xlabel("Predictor")
                    ax.set_ylabel(pm)
            except Exception:
                pass
            arts.append(PlotArtifact(
                id=f"viol_{title}".replace(" ", "_"),
                title=title, kind="violin/pred_eval", split=split, fig=fig, lib="mpl"
            ))
    except Exception:
        pass
    try:
        for title, fig in make_pred_eval_violins_for_split(out, split):
            # Axis relabel: title pattern "<pred_metric> × <fc_metric>"
            try:
                pm = str(title).split(" for ")[0] if " for " in str(title) else str(title)
                ax = fig.axes[0] if getattr(fig, "axes", None) else None

                pm = str(title)
                if "×" in pm:
                    pm = pm.split("×", 1)[0].strip()
                elif " for " in pm:
                    pm = pm.split(" for ", 1)[0].strip()

                if ax is not None:
                    ax.set_xlabel("Predictor")
                    ax.set_ylabel(pm)
            except Exception:
                pass
            arts.append(PlotArtifact(
                id=f"viol_{title}".replace(" ", "_"),
                title=title, kind="violin/pred_eval", split=split, fig=fig, lib="mpl"
            ))
    except Exception:
        pass
    return arts

def pred_interval_quality(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """Build additional plots relating predictions (pred) to realized evaluation (fc_eval).

    For each split, this function uses the per-series forecast evaluation values
    (``fc_eval``) together with the prediction summaries (``pred``) to derive,
    for every forecast-evaluation metric separately:

      1. Deviation of predicted mean vs. realized value
         (violin plot, X-axis = predictor), including Cliff's delta and
         Wilcoxon signed-rank tests against zero for each predictor.
      2. Width of the predicted interval (upper − lower)
         (violin plot, X-axis = predictor).
      3. Coverage of the predicted interval
         (bar chart, bars show positive coverage rate such as 0.75 = 75%).

    The input and output follow the same pattern as the other plot builders:
    ``out`` is the full study result dictionary, ``split`` selects the data
    block, and the function returns a list of ``PlotArtifact`` objects.
    """
    arts: list[PlotArtifact] = []

    try:
        # Safely grab the relevant pieces from the study output
        splits = (out or {}).get("splits", {}) or {}
        block = splits.get(split, {}) or {}
        pred = block.get("pred") or {}
        fc_eval = block.get("fc_eval") or {}

        if (
            not isinstance(pred, dict) or not pred
            or not isinstance(fc_eval, dict) or not fc_eval
        ):
            return []

        # Determine predictor order (registry order, without best_method)
        try:
            from afmo.core.registry import PREDICTORS
            predictors_all = list(PREDICTORS.keys())
            if "best_method" in predictors_all:
                predictors_all.remove("best_method")
            predictors = [p for p in predictors_all if p in pred]
        except Exception:
            predictors = sorted(pred.keys(), key=str)

        if not predictors:
            return []

        fc_metrics = [str(m) for m in fc_eval.keys()]

        def _triplet(band) -> tuple[float, float, float]:
            """Extract (mean, lower, upper) from an arbitrary prediction band object."""
            if band is None:
                return (np.nan, np.nan, np.nan)
            try:
                if isinstance(band, pd.DataFrame) and not band.empty:
                    r = band.iloc[0]
                    return (
                        float(r.get("mean", np.nan)),
                        float(r.get("lower", np.nan)),
                        float(r.get("upper", np.nan)),
                    )
                if isinstance(band, pd.Series):
                    return (
                        float(band.get("mean", np.nan)),
                        float(band.get("lower", np.nan)),
                        float(band.get("upper", np.nan)),
                    )
                if isinstance(band, dict):
                    return (
                        float(band.get("mean", np.nan)),
                        float(band.get("lower", np.nan)),
                        float(band.get("upper", np.nan)),
                    )
            except Exception:
                return (np.nan, np.nan, np.nan)
            return (np.nan, np.nan, np.nan)

        rows: list[dict] = []

        # Collect one row per (time series, predictor, fc_metric)
        for predictor in predictors:
            ts_map = pred.get(predictor) or {}
            if not isinstance(ts_map, dict):
                continue
            for ts_key, obj in ts_map.items():
                if not isinstance(obj, dict):
                    continue
                ts_str = str(ts_key)

                for fc_metric in fc_metrics:
                    band = (obj or {}).get(fc_metric)
                    if band is None:
                        continue

                    actual = (fc_eval.get(fc_metric) or {}).get(ts_key)
                    if actual is None:
                        actual = (fc_eval.get(fc_metric) or {}).get(ts_str)
                    try:
                        actual_f = float(actual)
                    except Exception:
                        continue
                    if not np.isfinite(actual_f):
                        continue

                    mean, lower, upper = _triplet(band)
                    if not (np.isfinite(mean) and np.isfinite(lower) and np.isfinite(upper)):
                        continue

                    lo = min(lower, upper)
                    hi = max(lower, upper)
                    if not (np.isfinite(lo) and np.isfinite(hi)):
                        continue

                    dev = float(mean - actual_f)
                    width = float(abs(hi - lo))
                    covered = float(lo <= actual_f <= hi)

                    rows.append(
                        {
                            "ts": ts_str,
                            "predictor": str(predictor),
                            "fc_metric": str(fc_metric),
                            "dev": dev,
                            "width": width,
                            "covered": covered,
                        }
                    )

        if not rows:
            return []

        df = pd.DataFrame(rows)

        # Preserve predictor order for plotting
        preds_order = [str(p) for p in predictors]
        df["predictor"] = pd.Categorical(df["predictor"], categories=preds_order, ordered=False)

        # Optional seaborn import (for styling if needed)
        try:
            import seaborn as sns  # type: ignore
            HAS_SNS = True
        except Exception:
            HAS_SNS = False

        # Optional Wilcoxon test import (for deviation plots only)
        try:
            from scipy.stats import wilcoxon as _wilcoxon  # type: ignore
        except Exception:
            _wilcoxon = None  # type: ignore[assignment]

        def _fig_width(n_pred: int) -> float:
            """Compute a reasonable figure width from the number of predictors."""
            return float(min(12.0, 4.0 + 0.4 * max(1, n_pred)))

        def _sanitize_id_part(s: str) -> str:
            """Sanitize a string so that it can be safely used in plot IDs."""
            return re.sub(r"[^0-9A-Za-z]+", "_", str(s)).strip("_") or "metric"

        def _cliffs_delta_against_zero(values: np.ndarray) -> float:
            """Compute Cliff's delta treating the reference distribution as constant zero."""
            vals = np.asarray(values, dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return np.nan
            n_pos = np.sum(vals > 0.0)
            n_neg = np.sum(vals < 0.0)
            n = vals.size
            if n == 0:
                return np.nan
            return float((n_pos - n_neg) / n)

        def _pvalue_wilcoxon_against_zero(values: np.ndarray) -> float:
            """Compute two-sided Wilcoxon signed-rank test p-value against zero, if available."""
            if _wilcoxon is None:
                return np.nan
            vals = np.asarray(values, dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return np.nan
            try:
                stat, pval = _wilcoxon(vals, alternative="two-sided")  # type: ignore[misc]
                return float(pval)
            except Exception:
                return np.nan

        def _format_stars(p: float) -> str:
            """Map p-value to significance stars."""
            if not np.isfinite(p):
                return ""
            if p < 0.001:
                return "***"
            if p < 0.01:
                return "**"
            if p < 0.05:
                return "*"
            return ""

        # Now create plots per forecast evaluation metric
        for fc_metric in fc_metrics:
            df_m = df.loc[df["fc_metric"] == fc_metric].copy()
            if df_m.empty:
                continue

            # Only keep predictors that actually appear for this metric
            preds_used = [p for p in preds_order if p in df_m["predictor"].astype(str).unique()]
            if not preds_used:
                continue

            df_m["predictor"] = pd.Categorical(df_m["predictor"], categories=preds_used, ordered=False)

            metric_label = str(fc_metric)
            metric_id = _sanitize_id_part(metric_label)

            # Deviation of predicted mean vs. realized value (violin)
            try:
                dev_vals = df_m["dev"].to_numpy()
                if np.isfinite(dev_vals).any():
                    scale = 0.85
                    w = min(10, 4 + 0.5 * len(preds_used))
                    h = 5
                    fig1, ax1 = plt.subplots(figsize=(scale * w, scale * h), facecolor="white")
                    # fig1, ax1 = plt.subplots(
                    #     figsize=(_fig_width(len(preds_used)), 5.0),
                    #     facecolor="white",
                    # )
                    ax1.set_facecolor("white")

                    if False:  # HAS_SNS
                        sns.violinplot(  # type: ignore[call-arg]
                            data=df_m,
                            x="predictor",
                            y="dev",
                            cut=0,
                            inner="box",
                            ax=ax1,
                        )
                    else:
                        # Use explicit x positions starting at 1 for each predictor
                        positions = np.arange(1, len(preds_used) + 1)
                        data_dev = [
                            df_m.loc[df_m["predictor"] == p, "dev"].dropna().to_numpy()
                            for p in preds_used
                        ]
                        parts = ax1.violinplot(
                            data_dev,
                            positions=positions,
                            showmedians=True,
                            showextrema=True,
                        )
                        _apply_violin_style(parts, default_edge="#0d47a1", default_median="black")

                        ax1.set_xticks(positions)
                        ax1.set_xticklabels(preds_used, rotation=45, ha="right")

                    # Reference line at 0 (perfect calibration)
                    ax1.axhline(0.0, color="black", linewidth=1.0, linestyle="--")

                    ax1.set_xlabel("Predictor")
                    ax1.set_ylabel(f"Predicted mean - actual {metric_label}")
                    ax1.set_title(f"Deviation of predicted mean vs. actual {metric_label}")

                    for label in ax1.get_xticklabels():
                        label.set_rotation(45)
                        label.set_ha("right")
                    ax1.grid(False)

                    # Compute Cliff's delta and Wilcoxon p-values per predictor (Deviation plot only)
                    deltas: list[float] = []
                    pvals: list[float] = []
                    for p in preds_used:
                        vals_p = df_m.loc[df_m["predictor"] == p, "dev"].dropna().to_numpy()
                        deltas.append(_cliffs_delta_against_zero(vals_p))
                        pvals.append(_pvalue_wilcoxon_against_zero(vals_p))

                    # Expand y-limits to create space for annotation near the top
                    ymin, ymax = ax1.get_ylim()
                    pad = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
                    ax1.set_ylim(ymin, ymax + pad)
                    ymin, ymax = ax1.get_ylim()
                    y_text = ymax - 0.5 * pad

                    # Place effect size + significance text at the horizontal position of each predictor
                    positions = np.arange(1, len(preds_used) + 1)
                    for j, p in enumerate(preds_used):
                        delta = deltas[j]
                        pval = pvals[j]
                        if not np.isfinite(delta):
                            continue
                        label = f"{delta:.2f}{_format_stars(pval)}"
                        x = float(positions[j])
                        ax1.text(
                            x,
                            y_text,
                            label,
                            ha="center",
                            va="top",
                            fontsize=12,
                            fontweight="bold",
                        )

                    fig1.tight_layout()

                    arts.append(
                        PlotArtifact(
                            id=f"viol_pred_interval_mean_deviation_{metric_id}_{split}",
                            title=f"Prediction intervals: deviation of predicted mean vs. realized value ({metric_label})",
                            kind="violin/pred_eval_detail",
                            split=split,
                            fig=fig1,
                            lib="mpl",
                        )
                    )
            except Exception:
                pass

            # Interval width (upper − lower) (violin)
            try:
                width_vals = df_m["width"].to_numpy()
                if np.isfinite(width_vals).any():
                    scale = 0.85
                    w = min(10, 4 + 0.5 * len(preds_used))
                    h = 5
                    fig2, ax2 = plt.subplots(figsize=(scale * w, scale * h), facecolor="white")
                    # fig2, ax2 = plt.subplots(
                    #     figsize=(_fig_width(len(preds_used)), 5.0),
                    #     facecolor="white",
                    # )
                    ax2.set_facecolor("white")

                    if False:  # HAS_SNS
                        sns.violinplot(  # type: ignore[call-arg]
                            data=df_m,
                            x="predictor",
                            y="width",
                            cut=0,
                            inner="box",
                            ax=ax2,
                        )
                    else:
                        positions = np.arange(1, len(preds_used) + 1)
                        data_width = [
                            df_m.loc[df_m["predictor"] == p, "width"].dropna().to_numpy()
                            for p in preds_used
                        ]
                        parts = ax2.violinplot(
                            data_width,
                            positions=positions,
                            showmedians=True,
                            showextrema=True,
                        )
                        _apply_violin_style(parts, default_edge="#0d47a1", default_median="black")

                        ax2.set_xticks(positions)
                        ax2.set_xticklabels(preds_used, rotation=45, ha="right")

                    ax2.set_xlabel("Predictor")
                    ax2.set_ylabel("Interval width")
                    ax2.set_title(f"Width of predicted 95% interval of {metric_label}")

                    for label in ax2.get_xticklabels():
                        label.set_rotation(45)
                        label.set_ha("right")
                    ax2.grid(False)
                    fig2.tight_layout()

                    arts.append(
                        PlotArtifact(
                            id=f"viol_pred_interval_width_{metric_id}_{split}",
                            title=f"Prediction intervals: width of predicted intervals ({metric_label})",
                            kind="violin/pred_eval_detail",
                            split=split,
                            fig=fig2,
                            lib="mpl",
                        )
                    )
            except Exception:
                pass

            # Coverage of predicted intervals (bar chart)
            try:
                if df_m["covered"].notna().any():
                    coverage = (
                        df_m.groupby("predictor", observed=True)["covered"]
                        .mean()
                        .reindex(preds_used)
                    )
                    cov_vals = coverage.to_numpy()
                    miscov_vals = 1.0 - cov_vals
                    if np.isfinite(miscov_vals).any():
                        scale = 0.85
                        w = min(10, 4 + 0.5 * len(preds_used))
                        h = 5
                        fig3, ax3 = plt.subplots(figsize=(scale * w, scale * h), facecolor="white")
                        # fig3, ax3 = plt.subplots(
                        #     figsize=(_fig_width(len(preds_used)), 5.0),
                        #     facecolor="white",
                        # )
                        ax3.set_facecolor("white")

                        if False:  # HAS_SNS
                            sns.barplot(  # type: ignore[call-arg]
                                x=coverage.index.to_list(),
                                y=miscov_vals,
                                ax=ax3,
                            )
                        else:
                            positions = np.arange(1, len(preds_used) + 1)
                            ax3.bar(positions, miscov_vals, **_mpl_bar_style_kwargs())
                            ax3.set_xticks(positions)
                            ax3.set_xticklabels(preds_used, rotation=45, ha="right")

                        ax3.set_ylim(0.0, 1.0)
                        ax3.set_yticks(np.linspace(0.0, 1.0, 6))
                        ax3.set_ylabel("Non-coverage Rate")
                        ax3.set_xlabel("Predictor")
                        ax3.set_title(f"Non-coverage of predicted 95% interval of {metric_label}")
                        ax3.grid(False)
                        fig3.tight_layout()

                        arts.append(
                            PlotArtifact(
                                id=f"bar_pred_interval_coverage_{metric_id}_{split}",
                                title=f"Prediction intervals: coverage of realized values ({metric_label})",
                                kind="violin/pred_eval_detail",
                                split=split,
                                fig=fig3,
                                lib="mpl",
                            )
                        )
            except Exception:
                pass

        return arts
    except Exception:
        # Be maximally robust: on any failure, simply return an empty list
        return []
    
def _set_symmetric_ylim_from_series(
    ax,
    series: pd.Series,
    pad_fraction: float = 0.05,
    min_half_range: float = 0.1,
) -> None:
    """
    Set a symmetric y-axis around 0 based on the values in `series`.

    - pad_fraction: extra margin (e.g. 0.05 = 5%) so that values at the
      extremes do not look clipped at the border.
    - min_half_range: fallback half-range if all deltas are 0 or NaN.
    """
    data = series.to_numpy()
    if data.size == 0:
        return

    max_abs = np.nanmax(np.abs(data))
    if not np.isfinite(max_abs) or max_abs <= 0:
        max_abs = min_half_range

    half_range = max_abs * (1.0 + pad_fraction)
    ax.set_ylim(-half_range, half_range)


def best_method_pred_eval_delta_violins_by_fc(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    For the test split, build violin plots of the distribution of
        Δ = pred_eval(best_method) - pred_eval(predictor)
    WITHOUT aggregating across forecast metrics.

    This variant produces one figure per (pred_metric, fc_metric) pair:
      - X-axis: predictors
      - Y-axis: Δ for this specific pred_metric and fc_metric

    For error-type metrics, values < 0 mean that the best_method
    strategy achieves lower (better) error than always using the
    fixed predictor.
    """
    # Only meaningful on the test split
    if split != "test":
        return []

    arts: list[PlotArtifact] = []

    # Safely grab the relevant pieces from the study output
    splits = (out or {}).get("splits", {}) or {}
    block = splits.get("test") or {}
    pred_eval = block.get("pred_eval") or {}
    fc_method = out['config']['model_name']
    list_ranking_approaches = {'': 'Nearest Neighbour', '_lightgbm': 'LightGBM'}
    for ranker, name_ranker in list_ranking_approaches.items():
        best_method = block.get(f"best_method{ranker}") or {}

        # If we do not have predictions or a best_method mapping, nothing to plot
        if (
            not isinstance(pred_eval, dict)
            or not pred_eval
            or not isinstance(best_method, dict)
            or not best_method
        ):
            return []

        try:
            import seaborn as sns  # type: ignore
            HAS_SNS = True
        except Exception:
            HAS_SNS = False

        try:
            from scipy.stats import mannwhitneyu  # type: ignore
            HAS_SCIPY = True
        except Exception:
            HAS_SCIPY = False

        # Use the registered predictors to get a stable and consistent ordering,
        # and drop the synthetic "best_method" predictor if it exists there.
        from afmo.core.registry import PREDICTORS
        predictors_all = list(PREDICTORS.keys())
        if "best_method" in predictors_all:
            predictors_all.remove("best_method")

        # Only keep predictors that actually appear in pred_eval
        predictors = [p for p in predictors_all if p in pred_eval]
        if not predictors:
            return []

        # Collect all pred_metric names across the available predictors
        pred_metrics_all = sorted(
            {
                pm
                for p in predictors
                for pm in (pred_eval.get(p) or {}).keys()
            },
            key=str,
        )

        def _norm_name(name: str) -> str:
            """Normalize metric names to be robust against case and separators."""
            return "".join(ch for ch in str(name).lower() if ch.isalnum())

        # Use all available prediction metrics (skip internal/helper keys)
        pred_metrics = [
            pm for pm in pred_metrics_all
            if not str(pm).startswith("__")
        ]

        if not pred_metrics:
            # Nothing to plot if no usable pred_eval metrics are available
            return []

        rows = []

        # Build a long-form DataFrame with one row per
        # (ts, predictor, pred_metric, fc_metric) containing
        # the delta between "best_method" and the fixed predictor
        # PLUS best_val / pred_val for Mann-Whitney & effect size.
        for pm in pred_metrics:
            # For this pred_metric, collect all fc_metrics and values:
            #   fc_map_all[fc_metric][predictor][ts] = value
            fc_map_all: dict[str, dict[str, dict[str, float]]] = {}

            for predictor in predictors:
                pm_block = ((pred_eval.get(predictor) or {}).get(pm)) or {}
                if not isinstance(pm_block, dict) or not pm_block:
                    continue

                for fc_metric, ts_map in pm_block.items():
                    # Skip special/internal keys
                    if str(fc_metric).startswith("__"):
                        continue
                    if not isinstance(ts_map, dict):
                        continue

                    fc_str = str(fc_metric)
                    pred_map = fc_map_all.setdefault(fc_str, {}).setdefault(predictor, {})

                    for ts_key, val in ts_map.items():
                        ts_str = str(ts_key)
                        try:
                            fv = float(val)
                        except Exception:
                            continue
                        if not np.isfinite(fv):
                            continue
                        pred_map[ts_str] = fv

            # Now compute deltas per (fc_metric, ts): best_method(ts) vs. each predictor
            for fc_metric, pred_map in fc_map_all.items():
                for ts_key, best_pred in (best_method or {}).items():
                    ts_str = str(ts_key)
                    best_val = (pred_map.get(best_pred) or {}).get(ts_str)
                    if best_val is None or not np.isfinite(best_val):
                        # If the best predictor does not have a value for this series / metric, skip it
                        continue

                    for predictor in predictors:
                        pred_val = (pred_map.get(predictor) or {}).get(ts_str)
                        if pred_val is None or not np.isfinite(pred_val):
                            continue

                        # Δ < 0 means "best_method" has lower error (better) than this predictor.
                        delta = float(best_val - pred_val)

                        rows.append(
                            {
                                "ts": ts_str,
                                "predictor": predictor,
                                "pred_metric": pm,
                                "fc_metric": fc_metric,
                                "delta": delta,
                                "best_val": float(best_val),
                                "pred_val": float(pred_val),
                            }
                        )

        if not rows:
            return []

        df = pd.DataFrame(rows)

        # Create violin plots per (pred_metric, fc_metric)
        for pm in sorted(df["pred_metric"].unique(), key=str):
            df_pm = df[df["pred_metric"] == pm]
            if df_pm.empty:
                continue

            fc_metrics = sorted(df_pm["fc_metric"].unique(), key=str)
            for fc in fc_metrics:
                df_pm_fc = df_pm[df_pm["fc_metric"] == fc].copy()
                if df_pm_fc.empty:
                    continue

                # Predictor order: respect registry order and drop predictors that did not
                # contribute any rows for this metric.
                preds_order = [p for p in predictors if (df_pm_fc["predictor"] == p).any()]
                if not preds_order:
                    continue

                # Mann-Whitney-U-Tests: pred_eval(best) vs. pred_eval(predictor)
                pvals_by_pred: dict[str, float] = {}
                effects_by_pred: dict[str, float] = {}

                if HAS_SCIPY:
                    for pred in preds_order:
                        sub = df_pm_fc[df_pm_fc["predictor"] == pred]
                        best_vals = sub["best_val"].to_numpy()
                        pred_vals = sub["pred_val"].to_numpy()

                        if len(best_vals) > 0 and len(pred_vals) > 0:
                            try:
                                stat, p_val = mannwhitneyu(
                                    best_vals,
                                    pred_vals,
                                    alternative="two-sided",
                                )
                                n1 = float(len(best_vals))
                                n2 = float(len(pred_vals))
                                # Cliff's Delta / rank-biserial:
                                effect = (2.0 * float(stat) / (n1 * n2)) - 1.0
                            except Exception:
                                p_val = np.nan
                                effect = np.nan
                        else:
                            p_val = np.nan
                            effect = np.nan

                        pvals_by_pred[pred] = p_val
                        effects_by_pred[pred] = effect
                else:
                    # SciPy not available -> no p-values / effect sizes computed
                    pvals_by_pred = {pred: np.nan for pred in preds_order}
                    effects_by_pred = {pred: np.nan for pred in preds_order}

                scale = 0.85
                w = min(10, 4 + 0.5 * len(predictors))
                h = 5
                fig, ax = plt.subplots(figsize=(scale * w, scale * h), facecolor="white")

                # Choose a reasonable figure width based on the number of predictors.
                # fig, ax = plt.subplots(
                #     figsize=(min(10, 4 + 0.5 * len(preds_order)), 5),
                #     facecolor="white",
                # )
                ax.set_facecolor("white")

                if False:  # HAS_SNS
                    # Seaborn-based violin plot: one violin per predictor
                    sns.violinplot(  # type: ignore
                        data=df_pm_fc,
                        x="predictor",
                        y="delta",
                        order=preds_order,
                        inner=None,
                        cut=0,
                        scale="width",
                        width=0.8,
                        linewidth=0.8,
                        ax=ax,
                    )
                    # Enforce symmetric y-axis around 0 with a small margin
                    _set_symmetric_ylim_from_series(ax, df_pm_fc["delta"])
                else:
                    # Fallback: vanilla Matplotlib violin plot.
                    data = [
                        df_pm_fc[df_pm_fc["predictor"] == p]["delta"].to_numpy()
                        for p in preds_order
                    ]
                    parts = ax.violinplot(
                        data,
                        showmedians=True,
                        showextrema=True,
                    )
                    _apply_violin_style(parts, default_edge="#0d47a1", default_median="black")

                    ax.set_xticks(range(1, len(preds_order) + 1))
                    ax.set_xticklabels(preds_order, rotation=45, ha="right")

                    # Enforce symmetric y-axis around 0 with a small margin
                    _set_symmetric_ylim_from_series(ax, df_pm_fc["delta"])

                # Add a horizontal reference line at 0 ("no difference").
                ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")

                # Titles and axis labels
                ax.set_title(f"Δ {pm} for {fc} for {fc_method} Forecast for {name_ranker} Ranking")
                ax.set_xlabel("Predictor")
                ax.set_ylabel(f"Δ {pm} ({fc})")

                # Make x tick labels readable
                for label in ax.get_xticklabels():
                    label.set_rotation(45)
                    label.set_ha("right")

                # Effect size + significance stars directly below the top frame line
                if HAS_SCIPY:
                    transform = ax.get_xaxis_transform()  # x in data coords, y in [0,1]
                    for xi, pred in enumerate(preds_order, start=1):
                        p_val = pvals_by_pred.get(pred, np.nan)
                        eff = effects_by_pred.get(pred, np.nan)

                        # Stars based on p-value
                        if not np.isfinite(p_val):
                            star = ""
                        elif p_val < 0.001:
                            star = "***"
                        elif p_val < 0.01:
                            star = "**"
                        elif p_val < 0.05:
                            star = "*"
                        else:
                            star = ""

                        if np.isfinite(eff):
                            text = f"{eff:.2f}{star}"
                        elif star:
                            text = star
                        else:
                            continue  # nothing to annotate

                        ax.text(
                            xi,
                            0.98,
                            text,
                            transform=transform,
                            ha="center",
                            va="top",
                            fontsize=12,
                            fontweight="bold",
                        )

                # Light cleanup of axes (if seaborn is available)
                try:
                    import seaborn as sns  # type: ignore
                    sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
                except Exception:
                    pass

                fig.tight_layout()

                arts.append(
                    PlotArtifact(
                        id=f"viol_best_method_delta_fc_{_norm_name(pm)}_{_norm_name(fc)}_{ranker}",
                        title=f"{pm} @ {fc} (Δ best_method − predictor)_{ranker}",
                        kind="violin/best_method_delta_by_fc",
                        split=split,
                        fig=fig,
                        lib="mpl",
                    )
                )

    return arts


def best_method_pred_eval_delta_violins(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    For the test split, build violin plots of the distribution of
        Δ = pred_eval(best_method) - pred_eval(predictor),
    aggregated across all forecast metrics for each prediction metric.

      - X-axis: predictors
      - Y-axis: Δ for this specific pred_metric (all fc_metrics pooled)
    """
    if split != "test":
        return []

    arts: list[PlotArtifact] = []

    splits = (out or {}).get("splits", {}) or {}
    block = splits.get("test") or {}
    pred_eval = block.get("pred_eval") or {}
    fc_method = out['config']['model_name']
    list_ranking_approaches = {'': 'Nearest Neighbour', '_lightgbm': 'LightGBM'}
    for ranker, name_ranker in list_ranking_approaches.items():
        best_method = block.get(f"best_method{ranker}") or {}

        if (
            not isinstance(pred_eval, dict)
            or not pred_eval
            or not isinstance(best_method, dict)
            or not best_method
        ):
            return []

        try:
            import seaborn as sns  # type: ignore
            HAS_SNS = True
        except Exception:
            HAS_SNS = False

        try:
            from scipy.stats import mannwhitneyu  # type: ignore
            HAS_SCIPY = True
        except Exception:
            HAS_SCIPY = False

        from afmo.core.registry import PREDICTORS
        predictors_all = list(PREDICTORS.keys())
        if "best_method" in predictors_all:
            predictors_all.remove("best_method")

        predictors = [p for p in predictors_all if p in pred_eval]
        if not predictors:
            return []

        pred_metrics_all = sorted(
            {
                pm
                for p in predictors
                for pm in (pred_eval.get(p) or {}).keys()
            },
            key=str,
        )

        def _norm_name(name: str) -> str:
            return "".join(ch for ch in str(name).lower() if ch.isalnum())

        pred_metrics = [pm for pm in pred_metrics_all if not str(pm).startswith("__")]
        if not pred_metrics:
            return []

        rows = []

        # Same structure as in best_method_pred_eval_delta_violins_by_fc,
        # except we do not facet by fc_metric later.
        for pm in pred_metrics:
            fc_map_all: dict[str, dict[str, dict[str, float]]] = {}

            for predictor in predictors:
                pm_block = ((pred_eval.get(predictor) or {}).get(pm)) or {}
                if not isinstance(pm_block, dict) or not pm_block:
                    continue

                for fc_metric, ts_map in pm_block.items():
                    if str(fc_metric).startswith("__"):
                        continue
                    if not isinstance(ts_map, dict):
                        continue

                    fc_str = str(fc_metric)
                    pred_map = fc_map_all.setdefault(fc_str, {}).setdefault(predictor, {})

                    for ts_key, val in ts_map.items():
                        ts_str = str(ts_key)
                        try:
                            fv = float(val)
                        except Exception:
                            continue
                        if not np.isfinite(fv):
                            continue
                        pred_map[ts_str] = fv

            for fc_metric, pred_map in fc_map_all.items():
                for ts_key, best_pred in (best_method or {}).items():
                    ts_str = str(ts_key)
                    best_val = (pred_map.get(best_pred) or {}).get(ts_str)
                    if best_val is None or not np.isfinite(best_val):
                        continue

                    for predictor in predictors:
                        pred_val = (pred_map.get(predictor) or {}).get(ts_str)
                        if pred_val is None or not np.isfinite(pred_val):
                            continue

                        delta = float(best_val - pred_val)

                        rows.append(
                            {
                                "ts": ts_str,
                                "predictor": predictor,
                                "pred_metric": pm,
                                "fc_metric": fc_metric,
                                "delta": delta,
                                "best_val": float(best_val),
                                "pred_val": float(pred_val),
                            }
                        )

        if not rows:
            return []

        df = pd.DataFrame(rows)

        for pm in sorted(df["pred_metric"].unique(), key=str):
            df_pm = df[df["pred_metric"] == pm].copy()
            if df_pm.empty:
                continue

            preds_order = [p for p in predictors if (df_pm["predictor"] == p).any()]
            if not preds_order:
                continue

            # Mann-Whitney per predictor (over all fc_metrics & time series)
            pvals_by_pred: dict[str, float] = {}
            effects_by_pred: dict[str, float] = {}

            if HAS_SCIPY:
                for pred in preds_order:
                    sub = df_pm[df_pm["predictor"] == pred]
                    best_vals = sub["best_val"].to_numpy()
                    pred_vals = sub["pred_val"].to_numpy()
                    if len(best_vals) > 0 and len(pred_vals) > 0:
                        try:
                            stat, p_val = mannwhitneyu(
                                best_vals,
                                pred_vals,
                                alternative="two-sided",
                            )
                            n1 = float(len(best_vals))
                            n2 = float(len(pred_vals))
                            effect = (2.0 * float(stat) / (n1 * n2)) - 1.0
                        except Exception:
                            p_val = np.nan
                            effect = np.nan
                    else:
                        p_val = np.nan
                        effect = np.nan

                    pvals_by_pred[pred] = p_val
                    effects_by_pred[pred] = effect
            else:
                # SciPy not available -> no p-values / effect sizes computed
                pvals_by_pred = {pred: np.nan for pred in preds_order}
                effects_by_pred = {pred: np.nan for pred in preds_order}

            scale = 0.85
            w = min(10, 4 + 0.5 * len(predictors))
            h = 5
            fig, ax = plt.subplots(figsize=(scale * w, scale * h), facecolor="white")

            # fig, ax = plt.subplots(
            #     figsize=(min(10, 4 + 0.5 * len(preds_order)), 5),
            #     facecolor="white",
            # )
            ax.set_facecolor("white")

            if False:  # HAS_SNS
                sns.violinplot(  # type: ignore
                    data=df_pm,
                    x="predictor",
                    y="delta",
                    order=preds_order,
                    inner=None,
                    cut=0,
                    scale="width",
                    width=0.8,
                    linewidth=0.8,
                    ax=ax,
                )
                # Enforce symmetric y-axis around 0 with a small margin
                _set_symmetric_ylim_from_series(ax, df_pm["delta"])
            else:
                data = [
                    df_pm[df_pm["predictor"] == p]["delta"].to_numpy()
                    for p in preds_order
                ]
                parts = ax.violinplot(
                    data,
                    showmedians=True,
                    showextrema=True,
                )
                _apply_violin_style(parts, default_edge="#0d47a1", default_median="black")

                ax.set_xticks(range(1, len(preds_order) + 1))
                ax.set_xticklabels(preds_order, rotation=45, ha="right")

                # Enforce symmetric y-axis around 0 with a small margin
                _set_symmetric_ylim_from_series(ax, df_pm["delta"])

            ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")

            ax.set_title(f"Δ {pm} for {fc_method} Forecast and {name_ranker} Ranking")
            ax.set_xlabel("Predictor")
            ax.set_ylabel(f"Δ {pm}")

            for label in ax.get_xticklabels():
                label.set_rotation(45)
                label.set_ha("right")

            if HAS_SCIPY:
                transform = ax.get_xaxis_transform()
                for xi, pred in enumerate(preds_order, start=1):
                    p_val = pvals_by_pred.get(pred, np.nan)
                    eff = effects_by_pred.get(pred, np.nan)

                    if not np.isfinite(p_val):
                        star = ""
                    elif p_val < 0.001:
                        star = "***"
                    elif p_val < 0.01:
                        star = "**"
                    elif p_val < 0.05:
                        star = "*"
                    else:
                        star = ""

                    if np.isfinite(eff):
                        text = f"{eff:.2f}{star}"
                    elif star:
                        text = star
                    else:
                        continue

                    ax.text(
                        xi,
                        0.98,
                        text,
                        transform=transform,
                        ha="center",
                        va="top",
                        fontsize=12,
                        fontweight="bold",
                    )

            try:
                import seaborn as sns  # type: ignore
                sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
            except Exception:
                pass

            fig.tight_layout()

            arts.append(
                PlotArtifact(
                    id=f"viol_best_method_delta_{_norm_name(pm)}_{ranker}",
                    title=f"{pm} (Δ best_method − predictor)_{ranker}",
                    kind="violin/best_method_delta",
                    split=split,
                    fig=fig,
                    lib="mpl",
                )
            )

    return arts
