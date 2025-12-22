from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List


@dataclass
class PlotStyle:
    """Global plot style overrides used by the plot builders.

    The default values are intentionally conservative (None) so existing plots
    keep their original styling unless a page explicitly sets a style.
    """

    face_color: Optional[str] = None
    edge_color: Optional[str] = None
    median_color: Optional[str] = None

    # If a plot needs multiple distinct colors (e.g., one per predictor), use
    # different gray shades instead of a categorical color cycle.
    use_grayscale_multi: bool = False
    grayscale_min: float = 0.20
    grayscale_max: float = 0.85


_PLOT_STYLE: PlotStyle = PlotStyle()


def set_plot_style(
    *,
    face_color: Optional[str] = None,
    edge_color: Optional[str] = None,
    median_color: Optional[str] = None,
    use_grayscale_multi: Optional[bool] = None,
    grayscale_min: Optional[float] = None,
    grayscale_max: Optional[float] = None,
) -> None:
    """Set global plot style overrides.

    This is meant to be called from the Streamlit page right before plots are
    created (e.g., in the evaluation study page).
    """
    global _PLOT_STYLE
    _PLOT_STYLE = PlotStyle(
        face_color=face_color if face_color is not None else _PLOT_STYLE.face_color,
        edge_color=edge_color if edge_color is not None else _PLOT_STYLE.edge_color,
        median_color=median_color if median_color is not None else _PLOT_STYLE.median_color,
        use_grayscale_multi=(
            use_grayscale_multi if use_grayscale_multi is not None else _PLOT_STYLE.use_grayscale_multi
        ),
        grayscale_min=grayscale_min if grayscale_min is not None else _PLOT_STYLE.grayscale_min,
        grayscale_max=grayscale_max if grayscale_max is not None else _PLOT_STYLE.grayscale_max,
    )


def get_plot_style() -> PlotStyle:
    """Return the current global plot style."""
    return _PLOT_STYLE


def gray_palette(n: int, *, gray_min: float = 0.20, gray_max: float = 0.85) -> List[str]:
    """Return n distinct gray hex colors between gray_min and gray_max."""
    n = int(n)
    if n <= 0:
        return []
    if n == 1:
        g = (gray_min + gray_max) / 2.0
        v = int(round(255 * max(0.0, min(1.0, g))))
        return [f"#{v:02x}{v:02x}{v:02x}"]

    gray_min = max(0.0, min(1.0, float(gray_min)))
    gray_max = max(0.0, min(1.0, float(gray_max)))
    if gray_max < gray_min:
        gray_min, gray_max = gray_max, gray_min

    out: List[str] = []
    for i in range(n):
        t = i / (n - 1)
        g = gray_min + t * (gray_max - gray_min)
        v = int(round(255 * g))
        out.append(f"#{v:02x}{v:02x}{v:02x}")
    return out
