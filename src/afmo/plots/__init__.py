from .base import PlotArtifact, PlotCollector
from .registry import PlotKind, register, kinds, get
from .hist import features_hist, fc_eval_hist, pred_hist, pred_eval_hist, best_method_dist, best_method_quadrant
from .heatmap import assoc as assoc_heatmaps_builder, best_worst_feature_bars, pred_eval_violins, predictors_vs_features

register(PlotKind.FEATURES_HIST, features_hist)
register(PlotKind.FC_EVAL_HIST, fc_eval_hist)
register(PlotKind.PRED_HIST, pred_hist)
register(PlotKind.PRED_EVAL_HIST, pred_eval_hist)
register(PlotKind.BEST_METHOD_DIST, best_method_dist)
register(PlotKind.BEST_METHOD_QUADRANT, best_method_quadrant)
register(PlotKind.ASSOC_HEATMAPS, assoc_heatmaps_builder)
register(PlotKind.PREDICTORS_VS_FEATURES, predictors_vs_features)
#register(PlotKind.PRED_FEATURE_SUMMARY, best_worst_feature_bars)
register(PlotKind.VIOLIN_PRED_EVAL, pred_eval_violins)
