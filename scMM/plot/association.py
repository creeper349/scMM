"""Two-variable relationships with optional fits and marginal distributions."""

import numpy as np
from matplotlib.colors import to_rgb
from plotly.subplots import make_subplots

from .density import axis_values, matplotlib_density, plotly_density
from .interaction import constrain_zoom
from .trends import _save


_FIT_COLOR = "#ac3f2f"
_POINT_COLOR = "#263344"
_CI_COLOR = "#596778"
_PALETTE = ("#008d96", "#dc8b16", "#7154a5", "#3b7cca", "#c74871", "#607d27",
            "#976544", "#324a79", "#b34032", "#687987")


def _series_style(results):
    overlay = len(results) > 1
    for i, (name, result) in enumerate(results.items()):
        color = _PALETTE[i % len(_PALETTE)]
        yield name, result, color if overlay else _POINT_COLOR, color if overlay else _FIT_COLOR


def _report(result):
    r = result.get("pearson_r")
    if r is None:
        fit = result["line"]["fit"]
        r = np.copysign(np.sqrt(result["r2"]), fit.iloc[-1] - fit.iloc[0])
    return f"Pearson r = {r:.4f} · Permutation p = {result['permutation_p']:.4g} · n = {result['n']}"


def _fill_color(color, opacity):
    red, green, blue = (round(value * 255) for value in to_rgb(color))
    return f"rgba({red},{green},{blue},{opacity})"


def _marginals(results, axis, style, bins, log, bandwidth=1.):
    """Use one grid across groups and normalize each group to probability density."""
    if style == "None":
        return
    low = min(result["points"][axis].min() for result in results.values())
    high = max(result["points"][axis].max() for result in results.values())
    if style == "Histogram":
        edges = np.linspace(low, high, bins + 1)
        coord = axis_values(edges.repeat(2), log)
        for name, result, color, _ in _series_style(results):
            density, _ = np.histogram(result["points"][axis], bins=edges, density=True)
            yield name, coord, np.r_[0., density.repeat(2), 0.], color
    else:
        from scipy.stats import gaussian_kde

        kernels = {name: gaussian_kde(result["points"][axis]) for name, result in results.items()}
        for kernel in kernels.values():
            kernel.set_bandwidth(kernel.factor * bandwidth)
        padding = 3 * max(np.sqrt(kernel.covariance[0, 0]) for kernel in kernels.values())
        grid = np.linspace(low - padding, high + padding, 180)
        coord = axis_values(grid, log)
        for name, _, color, _ in _series_style(results):
            yield name, coord, kernels[name](grid), color


def association_figure(results, xlabel, ylabel, *, style, cmap, gridsize, filled, contour_points,
                       show_fit, log_x, log_y, x_distribution, y_distribution, bins,
                       contour_bandwidth=1.2, contour_bands=8, contour_cutoff=.07, x_bandwidth=1., y_bandwidth=1.):
    top, right = x_distribution != "None", y_distribution != "None"
    main = 2 if top else 1
    overlay = len(results) > 1
    show_points = style == "Scatter" or (style == "Contour" and contour_points)
    figure = make_subplots(
        rows=main, cols=1 + right, shared_xaxes=top, shared_yaxes=right,
        specs=[[{}, None], [{}, {}]] if top and right else None,
        row_heights=[.21, .79] if top else None, column_widths=[.81, .19] if right else None,
        horizontal_spacing=.025, vertical_spacing=.025,
    )
    if style != "Scatter":
        points = next(iter(results.values()))["points"]
        colorbar = dict(x=1.02, len=.75 if top else .9, y=.39 if top else .5)
        plotly_density(figure, points.x, points.y, style=style, gridsize=gridsize, cmap=cmap, filled=filled,
                       row=main, colorbar=colorbar, log_x=log_x, log_y=log_y, contour_bandwidth=contour_bandwidth,
                       contour_bands=contour_bands, contour_cutoff=contour_cutoff)

    for name, result, point_color, fit_color in _series_style(results):
        fit, points = result["line"], result["points"]
        ci_label = f"{result['confidence']:.0%} CI"
        if show_fit:
            x_fit = axis_values(fit.x, log_x)
            figure.add_scatter(x=x_fit, y=axis_values(fit.lower, log_y), mode="lines", line=dict(width=0),
                               legendgroup=name, showlegend=False, hoverinfo="skip", row=main, col=1)
            figure.add_scatter(x=x_fit, y=axis_values(fit.upper, log_y), mode="lines", fill="tonexty", line=dict(width=0),
                               name=ci_label, legendgroup=name, showlegend=not overlay,
                               fillcolor=_fill_color(fit_color if overlay else _CI_COLOR, .18 if overlay else .25),
                               hoverinfo="skip", row=main, col=1)
        if show_points:
            figure.add_scattergl(
                x=axis_values(points.x, log_x), y=axis_values(points.y, log_y), mode="markers",
                name=f"{name} · {_report(result)}" if overlay else name, legendgroup=name, showlegend=overlay or show_fit,
                marker=dict(size=6 if overlay else 5, opacity=.6, color=point_color),
                hovertemplate="%{x:.5g}, %{y:.5g}<extra>%{meta}</extra>", meta=name, row=main, col=1,
            )
        if show_fit:
            figure.add_scatter(x=x_fit, y=axis_values(fit.fit, log_y), mode="lines", name="OLS fit",
                               legendgroup=name, showlegend=not overlay, hoverinfo="skip",
                               line=dict(color=fit_color, width=2.2, dash="solid" if overlay else "dash"), row=main, col=1)

    for name, coord, density, color in _marginals(results, "x", x_distribution, bins, log_x, x_bandwidth):
        figure.add_scatter(x=coord, y=density, mode="lines", name=name, legendgroup=name, showlegend=False,
                           fill="tozeroy", fillcolor=_fill_color(color, .23), line=dict(color=color, width=1.5),
                           hovertemplate="%{x:.5g}<br>Density: %{y:.4g}<extra>%{fullData.name}</extra>", row=1, col=1)
    for name, coord, density, color in _marginals(results, "y", y_distribution, bins, log_y, y_bandwidth):
        figure.add_scatter(x=density, y=coord, mode="lines", name=name, legendgroup=name, showlegend=False,
                           fill="tozerox", fillcolor=_fill_color(color, .23), line=dict(color=color, width=1.5),
                           hovertemplate="%{y:.5g}<br>Density: %{x:.4g}<extra>%{fullData.name}</extra>", row=main, col=2)

    name, first = next(iter(results.items()))
    single_title = _report(first) if name == "Cells" else f"{name} · {_report(first)}"
    figure.update_layout(
        template="plotly_white", plot_bgcolor="white", paper_bgcolor="white", font_color=_POINT_COLOR,
        title="Two-variable correlations" if overlay else single_title,
        height=650 if top or right else 580,
        margin=dict(l=78, t=74, r=126 if style != "Scatter" else 38, b=92),
        legend=dict(orientation="h", x=0, y=-.13, yanchor="top", groupclick="togglegroup"),
        meta=dict(scmm_cmap=cmap, scmm_density_style=style if style != "Scatter" else "",
                  scmm_overlay_points=show_points, scmm_export_xlabel=xlabel, scmm_export_ylabel=ylabel),
    )
    axes = dict(gridcolor="#ebeff3", zeroline=False, minorloglabels="complete",
                showline=True, linecolor="#aeb8c2", mirror=True)
    figure.update_xaxes(title_text=xlabel, type="log" if log_x else "linear", row=main, col=1, **axes)
    figure.update_yaxes(title_text=ylabel, type="log" if log_y else "linear", row=main, col=1, **axes)
    if top:
        figure.update_xaxes(type="log" if log_x else "linear", showgrid=False, row=1, col=1)
        figure.update_yaxes(type="linear", visible=False, fixedrange=True, rangemode="tozero", row=1, col=1)
    if right:
        figure.update_yaxes(type="log" if log_y else "linear", showgrid=False, row=main, col=2)
        figure.update_xaxes(type="linear", visible=False, fixedrange=True, rangemode="tozero", row=main, col=2)
    constrain_zoom(figure)
    if top:
        axis = figure.get_subplot(1, 1).yaxis
        axis.update(range=[0., axis.range[1]], minallowed=0.)
    if right:
        axis = figure.get_subplot(main, 2).xaxis
        axis.update(range=[0., axis.range[1]], minallowed=0.)
    return figure


def redraw_association(figure, results, *, style, gridsize, filled, contour_points, show_fit, log_x, log_y,
                       x_distribution, y_distribution, bins, file_format="svg", width=8, height=6, dpi=300,
                       font_family="Arial", font_size=10, title="", xlabel="", ylabel="", cmap="viridis",
                       marker_size=20, line_width=1.5, alpha=.6, marker="o", legend=True, grid=True,
                       contour_bandwidth=1.2, contour_bands=8, contour_cutoff=.07, x_bandwidth=1., y_bandwidth=1., **_):
    from matplotlib.figure import Figure

    top, right = x_distribution != "None", y_distribution != "None"
    show_points = style == "Scatter" or (style == "Contour" and contour_points)
    overlay = len(results) > 1

    def draw():
        canvas = Figure(figsize=(width, height), layout="constrained")
        separate_colorbar = right and style != "Scatter"
        widths = [4, 1, .14] if separate_colorbar else ([4, 1] if right else [1])
        slots = canvas.add_gridspec(1 + top, len(widths), height_ratios=[1, 4] if top else None,
                                    width_ratios=widths, hspace=0, wspace=0)
        ax = canvas.add_subplot(slots[int(top), 0])
        ax.set(xscale="log" if log_x else "linear", yscale="log" if log_y else "linear",
               xlabel=xlabel or figure.layout.meta["scmm_export_xlabel"],
               ylabel=ylabel or figure.layout.meta["scmm_export_ylabel"])
        top_ax = canvas.add_subplot(slots[0, 0], sharex=ax) if top else None
        right_ax = canvas.add_subplot(slots[int(top), 1], sharey=ax) if right else None
        if style != "Scatter":
            points = next(iter(results.values()))["points"]
            colorbar_axis = canvas.add_subplot(slots[int(top), 2]) if separate_colorbar else None
            matplotlib_density(ax, points.x, points.y, style=style, gridsize=gridsize, cmap=cmap, filled=filled,
                               log_x=log_x, log_y=log_y, colorbar_axis=colorbar_axis, contour_bandwidth=contour_bandwidth,
                               contour_bands=contour_bands, contour_cutoff=contour_cutoff)
        else:
            ax.set_axisbelow(True)
            ax.grid(color="#ebeff3", linewidth=.7)
        if not grid:
            ax.grid(False)

        for name, result, point_color, fit_color in _series_style(results):
            fit, points = result["line"], result["points"]
            if show_fit:
                x_fit = axis_values(fit.x, log_x)
                ax.fill_between(x_fit, axis_values(fit.lower, log_y), axis_values(fit.upper, log_y),
                                color=fit_color if overlay else _CI_COLOR, alpha=.18 if overlay else .25,
                                linewidth=0, label=None if overlay else f"{result['confidence']:.0%} CI", zorder=2)
            if show_points:
                ax.scatter(axis_values(points.x, log_x), axis_values(points.y, log_y), color=point_color,
                           s=marker_size, alpha=alpha, marker=marker, linewidths=.8 if marker in {"x", "+"} else 0,
                           label=f"{name} · {_report(result)}" if overlay else name, zorder=3)
            if show_fit:
                ax.plot(x_fit, axis_values(fit.fit, log_y), color=fit_color, linewidth=line_width,
                        linestyle="-" if overlay else "--", label=None if overlay else "OLS fit", zorder=4)
        if top:
            for _, coord, density, color in _marginals(results, "x", x_distribution, bins, log_x, x_bandwidth):
                top_ax.fill_between(coord, density, color=color, alpha=.23, linewidth=0)
                top_ax.plot(coord, density, color=color, lw=line_width)
            top_ax.set_ylim(bottom=0)
            top_ax.set_axis_off()
        if right:
            for _, coord, density, color in _marginals(results, "y", y_distribution, bins, log_y, y_bandwidth):
                right_ax.fill_betweenx(coord, density, color=color, alpha=.23, linewidth=0)
                right_ax.plot(density, coord, color=color, lw=line_width)
            right_ax.set_xlim(left=0)
            right_ax.set_axis_off()
        canvas.suptitle(title or figure.layout.title.text)
        if legend and overlay:
            ax.legend(loc="upper left", bbox_to_anchor=(0, -.19), frameon=False, fontsize="small")
        elif legend and show_fit:
            ax.legend(frameon=False)
        return canvas

    return _save(draw, file_format, dpi, font_family, font_size)
