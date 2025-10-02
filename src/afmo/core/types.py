
"""Lightweight core interfaces for AFMo.

These Protocols are intentionally minimal to keep GUI and CLI decoupled
from the actual model/evaluator implementations.  They make it trivial to
add a new forecasting model or a new evaluation routine without touching
the Streamlit pages.

This module is *pure typing* and has no heavy imports.
"""

from __future__ import annotations
from typing import Protocol, Mapping, Any, Dict
import pandas as pd


class ForecastModel(Protocol):
    """Minimal model interface used by the core.

    Implementors should be small adapters around statsmodels/pmdarima/etc.
    """
    name: str
    params: Mapping[str, Any]

    def fit(self, y: pd.Series) -> "ForecastModel": ...
    def forecast(self, steps: int) -> pd.DataFrame: ...


class Evaluator(Protocol):
    """Evaluator for a particular cross‑validation routine.

    The return value must be JSON‑serializable (numbers/strings/lists/dicts)
    so that sessions can be exported/restored 1:1.
    """
    name: str

    def run(self, y: pd.Series, model: ForecastModel, **cfg: Any) -> Dict[str, Any]: ...