
# AFMO
Accuracy of Forecast Models (AFMo)

## Installation
In Powershell ausführen:

- py -m venv venv
- .\run_win.ps1

ODER:
- **Windows:** Rechtsklick → *Mit PowerShell ausführen* auf `run_win.ps1` (legt venv an, installiert *locked* Wheels, startet App).
- **macOS/Linux:** `./run_unix.sh` (legt venv an, installiert *locked* Wheels, startet App).

## Start
```bash
streamlit run app/AFMo.py
```

## Extensibility (features & metrics)

AFMO is now extensible. You can add new time‑series features
or forecast accuracy metrics without touching the GUI:

```python
# features.py
from afmo.core.registry import register_feature

@register_feature
def my_feature(y: pd.Series) -> float:
    ...
```

```python
# metrics.py
from afmo.core.registry import register_metric

@register_metric
def my_metric(y_true, y_pred) -> float:
    ...
```

Registered functions automatically appear in the public registries
`afmo.FEATURES` / `afmo.METRICS` and can be computed programmatically via
`afmo.compute_features(...)` and `afmo.compute_metrics(...)`.  This does
not change the GUI behaviour; it is an opt‑in extension for analysis and
CLI workflows.
