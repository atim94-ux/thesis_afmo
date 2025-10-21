from __future__ import annotations
from typing import Iterable
from .base import PlotArtifact, Split
from .utils import nested_plotly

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
            for metric, fig in (sub or {}).items():
                title = f"{pred_metric}__{metric}"
                out.append(PlotArtifact(
                    id=f"pred_eval_{pred_metric}__{metric}",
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
        for k, fig in block.items():
            out.append(PlotArtifact(
                id=f"best_method_eval_{k}",
                title=str(k),
                kind=kind,
                split=split, fig=fig, lib="mpl"
            ))
    return out

def features_hist(out: dict, split: Split):
    nested = nested_plotly(out, splits=(split,))
    arts = _yield_from_nested(nested, split, group="features", kind="features/hist")
    for a in arts:
        try:
            a.fig.update_layout(xaxis_title=a.title, yaxis_title="Count")
        except Exception:
            pass
    return arts

def fc_eval_hist(out: dict, split: Split):
    nested = nested_plotly(out, splits=(split,))
    arts = _yield_from_nested(nested, split, group="fc_eval", kind="fc_eval/hist")
    for a in arts:
        try:
            a.fig.update_layout(xaxis_title=a.title, yaxis_title="Count")
        except Exception:
            pass
    return arts

def pred_hist(out: dict, split: Split):
    nested = nested_plotly(out, splits=(split,))
    arts = _yield_from_nested(nested, split, group="pred", kind="pred/hist")
    for a in arts:
        try:
            a.fig.update_layout(xaxis_title=a.title, yaxis_title="Count")
        except Exception:
            pass
    return arts

def pred_eval_hist(out: dict, split: Split):
    nested = nested_plotly(out, splits=(split,))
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
    nested = nested_plotly(out, splits=(split,))
    return _yield_from_nested(nested, split, group="best_method", kind="best_method/dist")

def best_method_quadrant(out: dict, split: Split):
    nested = nested_plotly(out, splits=(split,))
    return _yield_from_nested(nested, split, group="best_method_eval", kind="best_method/quadrant")