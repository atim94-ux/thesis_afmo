from __future__ import annotations
from typing import Iterable
from .base import PlotArtifact, Split

import numpy as np
import matplotlib.pyplot as plt

# ---------- Helpers ----------

def _annotate_cells(ax, M, *, fmt: str = "{:.2f}", nan_str: str = "", max_cells: int = 1600, strong: float = 0.5) -> None:
    """
    Draw numeric annotations into heatmap cells.
    - fmt: number format
    - nan_str: label for NaN cells (use "" for blank)
    - max_cells: skip annotations when matrix is too large
    - strong: abs(value) >= strong → use white text for contrast
    """
    M = np.asarray(M)
    if M.ndim != 2:
        return
    h, w = M.shape
    if h == 0 or w == 0 or (h * w) > int(max_cells):
        return
    for i in range(h):
        for j in range(w):
            v = M[i, j]
            if not np.isfinite(v):
                s = nan_str
            else:
                s = fmt.format(v)
            if s == "":
                continue
            color = "white" if (np.isfinite(v) and abs(float(v)) >= strong) else "black"
            ax.text(j, i, s, ha="center", va="center", color=color, fontsize=8)


def _mk_fig(M, rows, cols, title: str, xlabel: str, ylabel: str):
    M = np.asarray(M, dtype=float) if M is not None else np.empty((0, 0))
    if M.size == 0:
        return None
    h, w = M.shape
    fig = plt.figure(figsize=(min(12, 2.5 + 0.35*w), min(12, 2.5 + 0.35*h)), facecolor="white")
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
    cb.set_label("ρ")
    _annotate_cells(ax, M, fmt="{:.2f}", nan_str="", max_cells=1600, strong=0.5)
    fig.tight_layout()
    return fig


# ---------- Builders ----------

def assoc(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Build association heatmaps (Spearman & Partial Spearman) directly from the
    association dict produced by study.run_experiment (key: "assoc" or "associations").
    Returns PlotArtifacts with Matplotlib figures.
    """
    arts: list[PlotArtifact] = []
    split_obj = (out or {}).get("splits", {}).get(split) or {}
    assoc = (split_obj.get("assoc") or split_obj.get("associations") or {})
    if not assoc:
        return arts

    def fc_eval_vs_features(block, label: str):
        fc_block = (block or {}).get("features_vs_fc_eval") or {}
        if not fc_block:
            return
        fc_metrics = sorted(fc_block.keys(), key=str)
        feats = sorted({feat for fc in fc_metrics for feat in (((fc_block.get(fc) or {}).get("features")) or {}).keys()}, key=str)
        if not feats:
            return
        M = np.full((len(feats), len(fc_metrics)), np.nan, dtype=float)
        for j, fc in enumerate(fc_metrics):
            feats_map = ((fc_block.get(fc) or {}).get("features")) or {}
            for i, feat in enumerate(feats):
                res = feats_map.get(feat) or {}
                rho = res.get("rho")
                M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
        title = f"{label} — fc_eval vs. features — {split} (ρ)"
        fig = _mk_fig(M, feats, fc_metrics, title, xlabel="FC metric", ylabel="Feature")
        if fig is not None:
            arts.append(PlotArtifact(
                id=f"hm_{label.lower().replace(' ', '_')}_fc_feat",
                title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
            ))

    def pred_vs_features(block, label: str):
        pvf = (block or {}).get("pred_eval_vs_features") or {}
        for predictor, feat_map in (pvf or {}).items():
            feats = sorted(feat_map.keys(), key=str)
            pred_metrics = sorted({pm for feat in feats for pm in ((feat_map.get(feat) or {}).keys())}, key=str)
            fc_metrics = sorted({fc for feat in feats for pm in ((feat_map.get(feat) or {}).keys()) for fc in (((feat_map.get(feat) or {}).get(pm) or {}).keys())}, key=str)
            for fc in fc_metrics:
                if not feats or not pred_metrics:
                    continue
                M = np.full((len(feats), len(pred_metrics)), np.nan, dtype=float)
                for i, feat in enumerate(feats):
                    for j, pm in enumerate(pred_metrics):
                        res = (((feat_map.get(feat) or {}).get(pm) or {}).get(fc) or {})
                        rho = res.get("rho")
                        M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
                title = f"{label} — pred_vs_features — {predictor} — {fc} (ρ)"
                fig = _mk_fig(M, feats, pred_metrics, title, xlabel="Prediction metric", ylabel="Feature")
                if fig is not None:
                    arts.append(PlotArtifact(
                        id=f"hm_{label.lower().replace(' ', '_')}_pvf_{predictor}_{fc}".replace(" ", "_"),
                        title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
                    ))

    def pred_vs_fc(block, label: str):
        pvfc = (block or {}).get("pred_eval_vs_fc_eval") or {}
        for predictor, pm_map in (pvfc or {}).items():
            pred_metrics = sorted(pm_map.keys(), key=str)
            fc_metrics = sorted({fc for pm in pred_metrics for fc in ((pm_map.get(pm) or {}).keys())}, key=str)
            if not pred_metrics or not fc_metrics:
                continue
            M = np.full((len(pred_metrics), len(fc_metrics)), np.nan, dtype=float)
            for i, pm in enumerate(pred_metrics):
                for j, fc in enumerate(fc_metrics):
                    res = ((pm_map.get(pm) or {}).get(fc) or {})
                    rho = res.get("rho")
                    M[i, j] = float(rho) if isinstance(rho, (int, float)) else np.nan
            title = f"{label} — pred_vs_fc — {predictor} (ρ)"
            fig = _mk_fig(M, pred_metrics, fc_metrics, title, xlabel="FC metric", ylabel="Prediction metric")
            if fig is not None:
                arts.append(PlotArtifact(
                    id=f"hm_{label.lower().replace(' ', '_')}_pvfc_{predictor}".replace(" ", "_"),
                    title=title, kind="heatmap/assoc", split=split, fig=fig, lib="mpl"
                ))

    # Spearman and Partial Spearman
    sp = assoc.get("spearman") or {}
    fc_eval_vs_features(sp, "Spearman")
    pred_vs_features(sp, "Spearman")
    pred_vs_fc(sp, "Spearman")

    ps = assoc.get("partial_spearman") or {}
    fc_eval_vs_features(ps, "Partial Spearman")
    pred_vs_features(ps, "Partial Spearman")
    pred_vs_fc(ps, "Partial Spearman")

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


def pred_eval_violins(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Wrap the existing violin figures and fix axis labels to show the prediction metric on Y.
    """
    arts: list[PlotArtifact] = []
    try:
        from importlib import import_module
        _plot = import_module("afmo.plot")
        for title, fig in _plot.make_pred_eval_violins_for_split(out, split):
            # Axis relabel: title pattern "<pred_metric> × <fc_metric>"
            try:
                pm = str(title).split(" × ")[0] if " × " in str(title) else str(title)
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
    return arts

def predictors_vs_features(out: dict, split: Split):
    """
    For each (pred_metric, fc_metric), build rows=Features, cols=Predictors heatmaps,
    using assoc["*"]["pred_eval_vs_features"] (fallback to "pred_vs_features").
    """
    arts: list[PlotArtifact] = []
    split_obj = (out or {}).get("splits", {}).get(split) or {}
    assoc = (split_obj.get("assoc") or split_obj.get("associations") or {})
    if not assoc:
        return arts

    def build_for(block, label: str):
        pvf = (block or {}).get("pred_eval_vs_features") or (block or {}).get("pred_vs_features") or {}
        if not pvf:
            return

        import numpy as np
        predictors = sorted(pvf.keys(), key=str)

        # Collect the universal sets of pred_metrics and fc_metrics present anywhere
        all_pred_metrics = set()
        all_fc_metrics = set()
        for pred in predictors:
            feat_map = pvf.get(pred) or {}
            for feat, pm_map in feat_map.items():
                for pm, fc_map in (pm_map or {}).items():
                    all_pred_metrics.add(pm)
                    for fc in (fc_map or {}).keys():
                        all_fc_metrics.add(fc)
        pred_metrics = sorted(all_pred_metrics, key=str)
        fc_metrics = sorted(all_fc_metrics, key=str)

        for pm in pred_metrics:
            for fc in fc_metrics:
                # Determine the feature set that actually has at least one rho for this (pm, fc)
                features_set = set()
                for pred in predictors:
                    feat_map = pvf.get(pred) or {}
                    for feat, pm_map in feat_map.items():
                        v = (((pm_map or {}).get(pm) or {}).get(fc) or {})
                        if isinstance(v, dict) and ("rho" in v):
                            features_set.add(feat)
                features = sorted(features_set, key=str)
                if not predictors or not features:
                    continue

                M = np.full((len(features), len(predictors)), np.nan, dtype=float)
                for j, pred in enumerate(predictors):
                    feat_map = pvf.get(pred) or {}
                    for i, feat in enumerate(features):
                        res = ((((feat_map.get(feat) or {}).get(pm) or {}).get(fc) or {}) or {})
                        v = res.get("rho")
                        if isinstance(v, (int, float)) and np.isfinite(v):
                            M[i, j] = float(v)

                # Skip completely empty matrices
                if not np.isfinite(M).any():
                    continue

                title = f"{label} — predictors_vs_features {pm} × {fc} (ρ)"
                fig = _mk_fig(M, features, predictors, title, xlabel="Predictor", ylabel="Feature")
                if fig is not None:
                    arts.append(PlotArtifact(
                        id=f"hm_{label.lower().replace(' ', '_')}_preds_vs_feats_{pm}_{fc}".replace(" ", "_"),
                        title=title, kind="heatmap/predictors_vs_features", split=split, fig=fig, lib="mpl"
                    ))

    build_for(assoc.get("spearman") or {}, "Spearman")
    build_for(assoc.get("partial_spearman") or {}, "Partial Spearman")
    return arts

    # def build_for(block, label: str):
    #     pvf = (block or {}).get("pred_eval_vs_features") or (block or {}).get("pred_vs_features") or {}
    #     if not pvf:
    #         return
    #     # Global sets
    #     predictors = sorted(pvf.keys(), key=str)
    #     features = sorted({feat for pred in predictors for feat in ((pvf.get(pred) or {}).keys())}, key=str)
    #     pred_metrics = sorted({pm for pred in predictors for feat in (pvf.get(pred) or {}) for pm in (((pvf.get(pred) or {}).get(feat) or {}).keys())}, key=str)
    #     fc_metrics = sorted({fc for pred in predictors for feat in (pvf.get(pred) or {}) for pm in (((pvf.get(pred) or {}).get(feat) or {}).keys()) for fc in ((((pvf.get(pred) or {}).get(feat) or {}).get(pm) or {}) or {}).keys()}, key=str)
    #     if not predictors or not features or not pred_metrics or not fc_metrics:
    #         return

    #     import numpy as np
    #     for pm in pred_metrics:
    #         for fc in fc_metrics:
    #             M = np.full((len(features), len(predictors)), np.nan, dtype=float)
    #             for j, pred in enumerate(predictors):
    #                 feat_map = pvf.get(pred) or {}
    #                 for i, feat in enumerate(features):
    #                     res = ((((feat_map.get(feat) or {}).get(pm) or {}).get(fc) or {}) or {})
    #                     v = res.get("rho")
    #                     if isinstance(v, (int, float)) and np.isfinite(v):
    #                         M[i, j] = float(v)
    #             title = f"{label} — predictors_vs_features — rows=Feature, cols=Predictor — {pm} × {fc} (ρ)"
    #             fig = _mk_fig(M, features, predictors, title, xlabel="Predictor", ylabel="Feature")
    #             if fig is not None:
    #                 arts.append(PlotArtifact(
    #                     id=f"hm_{label.lower().replace(' ', '_')}_preds_vs_feats_{pm}_{fc}".replace(" ", "_"),
    #                     title=title, kind="heatmap/predictors_vs_features", split=split, fig=fig, lib="mpl"
    #                 ))

    # build_for(assoc.get("spearman") or {}, "Spearman")
    # build_for(assoc.get("partial_spearman") or {}, "Partial Spearman")
    # return arts

    # def build_for(block, label: str):
    #     pvf = (block or {}).get("pred_eval_vs_features") or {}
    #     if not pvf:
    #         return
    #     # Global sets
    #     predictors = sorted(pvf.keys(), key=str)
    #     features = sorted({feat for pred in predictors for feat in ((pvf.get(pred) or {}).keys())}, key=str)
    #     pred_metrics = sorted({pm for pred in predictors for feat in (pvf.get(pred) or {}) for pm in (((pvf.get(pred) or {}).get(feat) or {}).keys())}, key=str)
    #     fc_metrics = sorted({fc for pred in predictors for feat in (pvf.get(pred) or {}) for pm in (((pvf.get(pred) or {}).get(feat) or {}).keys()) for fc in ((((pvf.get(pred) or {}).get(feat) or {}).get(pm) or {}) or {}).keys()}, key=str)
    #     if not predictors or not features or not pred_metrics or not fc_metrics:
    #         return

    #     import numpy as np
    #     for pm in pred_metrics:
    #         for fc in fc_metrics:
    #             M = np.full((len(features), len(predictors)), np.nan, dtype=float)
    #             for j, pred in enumerate(predictors):
    #                 feat_map = pvf.get(pred) or {}
    #                 for i, feat in enumerate(features):
    #                     res = ((((feat_map.get(feat) or {}).get(pm) or {}).get(fc) or {}) or {})
    #                     v = res.get("rho")
    #                     if isinstance(v, (int, float)) and np.isfinite(v):
    #                         M[i, j] = float(v)
    #             title = f"{label} — predictors_vs_features — {pm} × {fc} (ρ)"
    #             fig = _mk_fig(M, features, predictors, title, xlabel="Predictor", ylabel="Feature")
    #             if fig is not None:
    #                 arts.append(PlotArtifact(
    #                     id=f"hm_{label.lower().replace(' ', '_')}_preds_vs_feats_{pm}_{fc}".replace(" ", "_"),
    #                     title=title, kind="heatmap/predictors_vs_features", split=split, fig=fig, lib="mpl"
    #                 ))

    # build_for(assoc.get("spearman") or {}, "Spearman")
    # build_for(assoc.get("partial_spearman") or {}, "Partial Spearman")
    # return arts

    # def build_for(block, label: str):
    #     pvf = (block or {}).get("pred_eval_vs_features") or {}
    #     if not pvf:
    #         return
    #     # Collect global sets
    #     predictors = sorted(pvf.keys(), key=str)
    #     features = sorted({feat for pred in predictors for feat in ((pvf.get(pred) or {}).keys())}, key=str)
    #     pred_metrics = sorted({pm for pred in predictors for feat in (pvf.get(pred) or {}) for pm in (((pvf.get(pred) or {}).get(feat) or {}).keys())}, key=str)
    #     # For each prediction metric, aggregate over FC metrics
    #     import numpy as np
    #     for pm in pred_metrics:
    #         if not predictors or not features:
    #             continue
    #         M = np.full((len(features), len(predictors)), np.nan, dtype=float)
    #         for j, pred in enumerate(predictors):
    #             feat_map = pvf.get(pred) or {}
    #             for i, feat in enumerate(features):
    #                 # gather all fc metrics' rho values for this (pred, feat, pm)
    #                 d1 = (feat_map.get(feat) or {}).get(pm) or {}
    #                 vals = []
    #                 for fc, res in (d1 or {}).items():
    #                     v = (res or {}).get("rho")
    #                     if isinstance(v, (int, float)) and np.isfinite(v):
    #                         vals.append(float(v))
    #                 if vals:
    #                     M[i, j] = float(np.mean(vals))
    #         title = f"{label} — predictors_vs_features — {pm} (mean ρ over FC metrics)"
    #         fig = _mk_fig(M, features, predictors, title, xlabel="Predictor", ylabel="Feature")
    #         if fig is not None:
    #             arts.append(PlotArtifact(
    #                 id=f"hm_{label.lower().replace(' ', '_')}_preds_vs_feats_{pm}".replace(" ", "_"),
    #                 title=title, kind="heatmap/predictors_vs_features", split=split, fig=fig, lib="mpl"
    #             ))

    # # Build for both methods
    # build_for(assoc.get("spearman") or {}, "Spearman")
    # build_for(assoc.get("partial_spearman") or {}, "Partial Spearman")
    # return arts
