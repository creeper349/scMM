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


def _contours(x, y, gridsize, cmap, filled, bandwidth, bands, cutoff):
    from ..analysis.trends import contour_density

    xx, yy, density = contour_density(x, y, gridsize, bandwidth)
    peak = density.max()
    levels = np.linspace(cutoff * peak, peak, bands + 1)
    levels[-1] = np.nextafter(peak, np.inf)
    palette = _palette(cmap)
    start, stop = (0., 1.) if filled else (.33, .85)
    colors = [to_hex(palette(step)) for step in np.linspace(start, stop, len(levels) - 1)]
    return xx, yy, density, levels, colors


def _density_ticks(levels):
    low, high = levels[0], levels[-1]
    ticks = MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True, min_n_ticks=2).tick_values(low, high)
    return ticks[(ticks >= low) & (ticks <= high)]


def axis_values(values, log):
    """Convert log10 analysis coordinates back to their original axis units."""
    return np.power(10., values) if log else np.asarray(values)


def _hexbin_traces(x, y, gridsize, cmap, colorbar, log_x, log_y):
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
        yield go.Scatter(x=axis_values(xy[:, 0], log_x), y=axis_values(xy[:, 1], log_y), mode="lines", fill="toself",
                         line=dict(color=color, width=.4), fillcolor=color, hoverinfo="skip", showlegend=False)
    yield go.Scatter(x=axis_values(centers[:, 0], log_x), y=axis_values(centers[:, 1], log_y),
                     mode="markers", showlegend=False,
                     marker=dict(size=6, opacity=.01, color=counts, cmin=0, cmax=vmax, colorscale=plotly_scale(cmap),
                                 showscale=True, colorbar=dict(colorbar, title="Cell count")),
                     customdata=counts,
                     hovertemplate="%{x:.4g}, %{y:.4g}<br>Cells: %{customdata:g}<extra></extra>")


def plotly_density(figure, x, y, *, style, gridsize, cmap, filled=True, row=1, colorbar=None,
                   log_x=False, log_y=False, contour_bandwidth=1.2, contour_bands=8, contour_cutoff=.07):
    """Draw bands only inside the chosen contour levels, leaving the plot background visible."""
    from contourpy import contour_generator

    colorbar = colorbar or {}
    if style == "Hexbin":
        for trace in _hexbin_traces(x, y, gridsize, cmap, colorbar, log_x, log_y):
            figure.add_trace(trace, row=row, col=1)
        return

    xx, yy, density, levels, colors = _contours(x, y, gridsize, cmap, filled, contour_bandwidth,
                                                contour_bands, contour_cutoff)
    generator = contour_generator(x=xx, y=yy, z=density, fill_type="OuterOffset", line_type="Separate")

    def path(coords, closed=False):
        x, y = axis_values(coords[:, 0], log_x), axis_values(coords[:, 1], log_y)
        return "M " + " L ".join(f"{a:.12g},{b:.12g}" for a, b in zip(x, y)) + (" Z" if closed else "")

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
    figure.add_scatter(x=axis_values(xx[[0, -1]], log_x), y=axis_values(yy[[0, -1]], log_y),
                       mode="markers", hoverinfo="skip", showlegend=False,
                       marker=dict(color=levels[[0, -1]], opacity=0, colorscale=scale, showscale=True,
                                   colorbar=dict(colorbar, title="Smoothed cell count",
                                                 tickvals=_density_ticks(levels))), row=row, col=1)


def matplotlib_density(ax, x, y, *, style, gridsize, cmap, filled=True, log_x=False, log_y=False, colorbar_axis=None,
                       contour_bandwidth=1.2, contour_bands=8, contour_cutoff=.07):
    from matplotlib.cm import ScalarMappable

    ax.set_facecolor("white")
    ax.figure.patch.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e8ebf0", linewidth=.7)
    if style == "Hexbin":
        image = ax.hexbin(axis_values(x, log_x), axis_values(y, log_y), gridsize=gridsize, mincnt=1,
                          xscale="log" if log_x else "linear", yscale="log" if log_y else "linear",
                          cmap=_palette(cmap), vmin=0, zorder=1)
        image.set_clim(0, max(1, image.get_array().max()))
        ax.figure.colorbar(image, ax=ax, cax=colorbar_axis, label="Cell count")
        return

    xx, yy, density, levels, colors = _contours(x, y, gridsize, cmap, filled, contour_bandwidth,
                                                contour_bands, contour_cutoff)
    xx, yy = axis_values(xx, log_x), axis_values(yy, log_y)
    if filled:
        ax.contourf(xx, yy, density, levels=levels, colors=colors, zorder=1)
    else:
        ax.contour(xx, yy, density, levels=levels[:-1], colors=colors, linewidths=1.1, zorder=1)
    palette = ListedColormap(colors)
    ax.figure.colorbar(ScalarMappable(norm=BoundaryNorm(levels, len(colors)), cmap=palette), ax=ax, cax=colorbar_axis,
                       ticks=_density_ticks(levels), label="Smoothed cell count")
