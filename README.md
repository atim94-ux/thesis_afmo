
# AFMO

Paketorientiertes Toolkit für Zeitreihen (ARIMA/SARIMA/ETS) mit optionaler Streamlit-GUI.

## Installation
```bash
pip install -e .[ui]      # inkl. Streamlit
pip install -e .[auto]    # optional: pmdarima für Auto-ARIMA
```

## Start
```bash
streamlit run app/AFMo.py
```

## CLI
```bash
afmo forecast --input examples/sample.csv --column y --h 12 --p 1 --d 1 --q 1 --out forecast.csv
```


## One-command setup (zero friction)

- **Windows:** Rechtsklick → *Mit PowerShell ausführen* auf `run_win.ps1` (legt venv an, installiert *locked* Wheels, startet App).
- **macOS/Linux:** `./run_unix.sh` (legt venv an, installiert *locked* Wheels, startet App).
- **Conda:** `mamba env create -f environment.yml && mamba activate afmo && streamlit run app/AFMo.py`
- **Docker:** `docker compose up --build` und im Browser `http://localhost:8501` öffnen.

Die *locked* Dateien pinnen kompatible Binärpakete (NumPy 1.26.x + pmdarima 2.0.4), damit es ohne Compiler & ohne ABI-Fehler läuft.


### Test Mode: Rolling Windows
When Test Mode is enabled on the Import & Explore page, you can now set:
- **Windows n** (default 5)
- **Length W** (default = `2 * horizon`)
The held-out block of length W is split into `n` rolling forecast windows of length `h`.
Metrics in Evaluation average across these windows. Core logic lives in `app/state_utils.py` and the GUI remains thin for JSS compliance.


## Architecture notes (refactor)

- **Core interfaces** in `src/afmo/core/{types,registry}.py` establish small, typed contracts
  for models and evaluators. They keep the GUI separate from the computational core.
- **Adapters** `ARIMAModel`, `SARIMAModel`, `ETSModel` were added to `afmo.models` so that future
  methods can plug in with ~20 lines and be discovered via the registry.
- **Analysis page behavior**: it now always processes **all** numeric series regardless of the selection
  made on the Data page. The Forecast & Accuracy page still respects the selection.
- **Sessions** continue to export/import *all* results and metadata; round‑trip is covered by tests.


## Extensibility (features & metrics)

AFMO is now extensible by *design*. You can add new time‑series features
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
