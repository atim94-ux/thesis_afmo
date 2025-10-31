
from __future__ import annotations
from typing import Iterable
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
from .base import PlotArtifact, Split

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

    for predictor, ts_map in pred.items():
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
    df_long["predictor"] = pd.Categorical(df_long["predictor"], categories=preds, ordered=True)
    df_long["stat"] = pd.Categorical(df_long["stat"], categories=["mean","lower","upper"], ordered=True)
    return df_long

def violin_pred(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Grouped violin plots of predicted FC scores by predictor.
    One figure per fc_metric; within each predictor draw 3 violins: mean, lower, upper.
    """
    arts: list[PlotArtifact] = []
    try:
        import matplotlib.pyplot as plt  # type: ignore
        HAS_SNS = False

        df_long = _collect_pred_long(out, split)
        if df_long.empty:
            return []

        fc_metrics = [m for m in df_long["fc_metric"].unique().tolist() if isinstance(m, str)]
        for fc in fc_metrics:
            df_fc = df_long[df_long["fc_metric"] == fc]
            if df_fc.empty:
                continue

            # reasonable width scaling based on number of predictors
            n_pred = int(df_fc["predictor"].nunique())
            width = min(12, 4 + 0.6 * n_pred)

            fig = plt.figure(figsize=(width, 5), facecolor="white")
            ax = fig.gca()
            ax.set_facecolor("white")

            if HAS_SNS:
                import seaborn as sns  # type: ignore
                sns.violinplot(
                    data=df_fc,
                    x="predictor",
                    y="value",
                    hue="stat",
                    hue_order=["mean","lower","upper"],
                    dodge=True,
                    cut=0,
                    scale="width",
                    inner=None,
                    linewidth=0.8,
                    ax=ax,
                )
                # Place legend outside to save space
                ax.legend(title="", loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=False)
            else:
                # Fallback: draw three adjacent violins per predictor with matplotlib
                # Compute data arrays per predictor per stat
                preds = list(df_fc["predictor"].cat.categories if hasattr(df_fc["predictor"], "cat") else sorted(df_fc["predictor"].unique(), key=str))
                stat_order = ["mean","lower","upper"]
                groups = []
                xticks = []
                for i, p in enumerate(preds):
                    for s in stat_order:
                        vals = df_fc[(df_fc["predictor"] == p) & (df_fc["stat"] == s)]["value"].values
                        if len(vals) == 0:
                            vals = np.array([np.nan])
                        groups.append(vals)
                        xticks.append(f"{p}\n{s}")
                parts = ax.violinplot(groups, showmedians=False, showextrema=False)
                for pc in parts["bodies"]:
                    pc.set_alpha(0.6)
                # xticks combined; better to rotate
                ax.set_xticks(np.arange(1, len(xticks)+1))
                ax.set_xticklabels(xticks, rotation=45, ha="right")
                ax.set_ylabel(f"{fc}")

            ax.set_title(f"{fc}")
            ax.set_xlabel("Predictor")
            ax.set_ylabel("Predicted score")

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
