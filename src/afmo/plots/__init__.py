from .base import PlotArtifact, PlotCollector
from .registry import PlotKind, register, kinds, get
from .hist import features_hist, fc_eval_hist, pred_hist, pred_eval_hist, best_method_dist, best_method_quadrant
from .heatmap import assoc as assoc_heatmaps_builder, pred_eval_violins, violin_pred, best_method_pred_eval_delta_violins, best_method_pred_eval_delta_violins_by_fc, pred_interval_quality
from .scatter import scatter_features, scatter_clustering, scatter_best_method_actual, scatter_clustering_pred, scatter_clustering_pred_eval, hist_clustering, lineplot_clustering

register(PlotKind.FEATURES_HIST, features_hist)
register(PlotKind.FC_EVAL_HIST, fc_eval_hist)
register(PlotKind.PRED_HIST, pred_hist)
register(PlotKind.SCATTER_FEATURES, scatter_features)
register(PlotKind.SCATTER_CLUSTER, scatter_clustering)
register(PlotKind.SCATTER_BEST, scatter_best_method_actual)
register(PlotKind.SCATTER_PRED, scatter_clustering_pred)
register(PlotKind.SCATTER_PRED_EVAL, scatter_clustering_pred_eval)
register(PlotKind.HIST_CLUSTER, hist_clustering)
register(PlotKind.LINE_FEATURES, lineplot_clustering)
register(PlotKind.VIOLIN_PRED, violin_pred)
register(PlotKind.VIOLIN_PRED_EVAL, pred_eval_violins)
register(PlotKind.VIOLIN_PRED_EVAL_DETAIL, pred_interval_quality)
register(PlotKind.PRED_EVAL_HIST, pred_eval_hist)
register(PlotKind.BEST_METHOD_DIST, best_method_dist)
register(PlotKind.BEST_METHOD_QUADRANT, best_method_quadrant)
register(PlotKind.BEST_METHOD_DELTA_VIOLIN, best_method_pred_eval_delta_violins)
register(PlotKind.BEST_METHOD_DELTA_VIOLIN_BY_FC, best_method_pred_eval_delta_violins_by_fc)
register(PlotKind.ASSOC_HEATMAPS, assoc_heatmaps_builder)

