from __future__ import annotations
import importlib

plot_mod = importlib.import_module("afmo.plot")

def nested_plotly(out: dict, splits=("train","val","test")) -> dict:
    return plot_mod.make_plotly_figures_nested(out, splits=splits)

def assoc_heatmaps(out: dict, split: str):
    return plot_mod.make_assoc_heatmaps_for_split(out, split)

def pred_feature_heatmaps(out: dict, split: str):
    return plot_mod.make_pred_feature_heatmaps_for_split(out, split)