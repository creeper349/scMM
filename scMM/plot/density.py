"""Density layers for Plotly and Matplotlib figures."""

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize, to_hex
from matplotlib.ticker import MaxNLocator


CONTOUR_MAP = "Lavender to gold"
CONTOUR_PALETTES = [CONTOUR_MAP, "viridis", "plasma", "magma", "cividis", "coolwarm"]


def _palette(name):
    if name == CONTOUR_MAP:
        return LinearSegmentedColormap.from_list(
            CONTOUR_MAP, ["#ddddec", "#a5a1c6", "#6b538e", "#88516f", "#c17b65", "#edc76b"]
        )
    return colormaps[name]


def plotly_scale(cmap):
    return [to_hex(_palette(cmap)(step)) for step in np.linspace(0, 1, 24)]


def _contours(x, y, gridsize, cmap, filled):
    from ..analysis.trends import contour_density

    xx, yy, density = contour_density(x, y, gridsize)
    peak = density.max()
    levels = np.linspace(.07 * peak, peak, 9)
    levels[-1] = np.nextafter(peak, np.inf)
    palette = _palette(cmap)
    start, stop = (0., 1.) if filled else (.33, .85)
    colors = [to_hex(palette(step)) for step in np.linspace(start, stop, len(levels) - 1)]
    return xx, yy, density, levels, colors


def _density_ticks(levels):
    low, high = levels[0], levels[-1]
    ticks = MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True, min_n_ticks=2).tick_values(low, high)
    return ticks[(ticks >= low) & (ticks <= high)]


def _hexbin_traces(x, y, gridsize, cmap, colorbar):
    from matplotlib.figure import Figure
    import plotly.graph_objects as go

    collection = Figure().subplots().hexbin(x, y, mincnt=1, gridsize=gridsize)
    centers, counts = collection.get_offsets(), np.asarray(collection.get_array())
    polygon = collection.get_paths()[0].vertices
    vmax = max(1, counts.max())
    palette = _palette(cmap)
    lookup = Normalize(0, vmax)
    for value in np.unique(counts):
        vertices = centers[counts == value, None] + polygon
        xy = np.concatenate((vertices, np.full((len(vertices), 1, 2), np.nan)), axis=1).reshape(-1, 2)
        color = to_hex(palette(lookup(value)))
        yield go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", fill="toself",
                         line=dict(color=color, width=.4), fillcolor=color, hoverinfo="skip", showlegend=False)
    yield go.Scatter(x=centers[:, 0], y=centers[:, 1], mode="markers", showlegend=False,
                     marker=dict(size=6, opacity=.01, color=counts, cmin=0, cmax=vmax, colorscale=plotly_scale(cmap),
                                 showscale=True, colorbar=dict(colorbar, title="Cells")),
                     customdata=counts,
                     hovertemplate="%{x:.4g}, %{y:.4g}<br>Cells: %{customdata:g}<extra></extra>")


def plotly_density(figure, x, y, *, style, gridsize, cmap, filled=True, row=1, colorbar=None):
    """Draw bands only inside the chosen contour levels, leaving the plot background visible."""
    from contourpy import contour_generator

    colorbar = colorbar or {}
    if style == "Hexbin":
        for trace in _hexbin_traces(x, y, gridsize, cmap, colorbar):
            figure.add_trace(trace, row=row, col=1)
        return

    xx, yy, density, levels, colors = _contours(x, y, gridsize, cmap, filled)
    generator = contour_generator(x=xx, y=yy, z=density, fill_type="OuterOffset", line_type="Separate")

    def path(coords, closed=False):
        return "M " + " L ".join(f"{a:.12g},{b:.12g}" for a, b in coords) + (" Z" if closed else "")

    for low, high, color in zip(levels[:-1], levels[1:], colors):
        if filled:
            polygons, offsets = generator.filled(low, high)
            paths = [path(ring, closed=True) for polygon, bounds in zip(polygons, offsets)
                     for ring in np.split(polygon, bounds[1:-1])]
        else:
            paths = [path(line) for line in generator.lines(low)]
        if paths:
            figure.add_shape(row=row, col=1, type="path", path=" ".join(paths), layer="between", fillrule="evenodd",
                             fillcolor=color if filled else "rgba(0,0,0,0)",
                             line=dict(color=color, width=.35 if filled else 1.3))
    fractions = (levels - levels[0]) / (levels[-1] - levels[0])
    scale = [[float(bound), color] for low, high, color in zip(fractions[:-1], fractions[1:], colors)
             for bound in (low, high)]
    figure.add_scatter(x=xx[[0, -1]], y=yy[[0, -1]], mode="markers", hoverinfo="skip", showlegend=False,
                       marker=dict(color=levels[[0, -1]], opacity=0, colorscale=scale, showscale=True,
                                   colorbar=dict(colorbar, title="Smoothed cell count",
                                                 tickvals=_density_ticks(levels))), row=row, col=1)


def matplotlib_density(ax, x, y, *, style, gridsize, cmap, filled=True):
    from matplotlib.cm import ScalarMappable

    ax.set_facecolor("white")
    ax.figure.patch.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e8ebf0", linewidth=.7)
    if style == "Hexbin":
        image = ax.hexbin(x, y, gridsize=gridsize, mincnt=1, cmap=_palette(cmap), vmin=0, zorder=1)
        image.set_clim(0, max(1, image.get_array().max()))
        ax.figure.colorbar(image, ax=ax, label="Cells")
        return

    xx, yy, density, levels, colors = _contours(x, y, gridsize, cmap, filled)
    if filled:
        ax.contourf(xx, yy, density, levels=levels, colors=colors, zorder=1)
    else:
        ax.contour(xx, yy, density, levels=levels[:-1], colors=colors, linewidths=1.1, zorder=1)
    palette = ListedColormap(colors)
    ax.figure.colorbar(ScalarMappable(norm=BoundaryNorm(levels, len(colors)), cmap=palette), ax=ax,
                       ticks=_density_ticks(levels), label="Smoothed cell count")
