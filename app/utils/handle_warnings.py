import warnings
import logging

logging.disable(logging.WARNING)

for logger_name in [
    "streamlit.runtime.scriptrunner_utils.script_run_context",
    "streamlit.runtime.scriptrunner.script_run_context",
    "streamlit.runtime.state.session_state_proxy",
    "streamlit",
]:
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.ERROR)
    logger.propagate = False

warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=RuntimeWarning)

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

try:
    from statsmodels.tools.sm_exceptions import (
        ConvergenceWarning,
        ValueWarning,
        HessianInversionWarning,
        EstimationWarning,
    )

    warnings.simplefilter("ignore", category=ConvergenceWarning)
    warnings.simplefilter("ignore", category=ValueWarning)
    warnings.simplefilter("ignore", category=HessianInversionWarning)
    warnings.simplefilter("ignore", category=EstimationWarning)
except ImportError:
    pass