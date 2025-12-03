"""Utilities for AFMo (src/afmo/__init__.py)."""
# AFMO public API
__version__ = "1.1.0"

# IO & session round‑trip
from .io import (
    load_dataframe_multi,
    to_csv_bytes,
    export_session,
    import_session,
)
# Backward-compatible aliases
session_to_json_bytes = export_session
session_from_json_bytes = import_session

# Classic stats (kept for full backwards compatibility)
from .features import *

# New extensibility points (opt‑in in the GUI/analysis)
from .core.registry import FC_MODELS, PREDICTORS, FEATURES, FC_METRICS_SCORES, FC_METRICS_PREDICTABILITY, FC_METRICS_EFFECTIVENESS, register_feature, register_fc_metric_score, register_fc_metric_predictability, register_fc_metric_effectiveness
from .features import compute_features, coefficient_of_variation, get_feature_names_by_tag
from .fc_metrics_predictability import compute_metrics, smape