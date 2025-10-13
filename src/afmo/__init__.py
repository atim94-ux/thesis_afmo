"""Utilities for AFMo (src/afmo/__init__.py)."""
# AFMO public API
__version__ = "1.0.0"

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

# # Models
# from .fc_models import fit_arima, forecast_arima
# try:
#     from .fc_models import fit_sarima, forecast_sarima, fit_ets, forecast_ets
# except Exception:
#     # Optional deps might be missing on very small installations
#     pass

# Classic stats (kept for full backwards compatibility)
from .features import *

# New extensibility points (opt‑in in the GUI/analysis)
from .core.registry import FC_MODELS, PREDICTORS, FEATURES, FC_METRICS_SCORES, FC_METRICS_PREDICTABILITY, FC_METRICS_EFFECTIVENESS, register_feature, register_fc_metric_score, register_fc_metric_predictability, register_fc_metric_effectiveness
from .features import compute_features, coefficient_of_variation
from .fc_metrics_predictability import compute_metrics, smape
# Ensure evaluators are registered on import
#from . import eval_models as _afmo_evaluators  # noqa: F401
