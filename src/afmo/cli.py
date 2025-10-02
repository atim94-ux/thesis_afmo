"""Utilities for AFMo (src/afmo/cli.py)."""

import typer
import pandas as pd
from typing import Optional
from .io import load_dataframe_multi
# from .fc_models import fit_arima, forecast_arima

app = typer.Typer(help="AFMO CLI")

# @app.command()
# def forecast(
#     input: str = typer.Option(..., help="Path to CSV (first col datetime)"),
#     column: str = typer.Option(..., help="Series column name"),
#     h: int = typer.Option(12, help="Forecast horizon"),
#     p: int = typer.Option(1), d: int = typer.Option(1), q: int = typer.Option(1),
#     out: Optional[str] = typer.Option(None, help="Output CSV for forecast")
# ):
#     with open(input, "rb") as f:
#         df = load_dataframe_multi(f)
#     s = df[column].dropna()
#     res = fit_arima(s, order=(p,d,q))
#     fc = forecast_arima(res, steps=h)
#     if out:
#         fc.to_csv(out, index_label="date")  # write DataFrame to CSV
#         typer.echo(f"Wrote {out}")
#     else:
#         typer.echo(fc.to_csv())  # write DataFrame to CSV

def main():
    app()

if __name__ == "__main__":
    main()