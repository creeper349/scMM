"""Two-variable plots with an OLS fit and a choice of observation layers."""

from plotly.subplots import make_subplots

from .density import matplotlib_density, plotly_density
from .trends import _save


_FIT_COLOR = "#ac3f2f"
_POINT_COLOR = "#263344"
_CI_COLOR = "#596778"


def association_figure(result, xlabel, ylabel, *, style, cmap, gridsize, filled, contour_points):
    fit, points = result["line"], result["points"]
    ci_label = f"{result['confidence']:.0%} CI"
    show_points = style == "Scatter" or (style == "Contour" and contour_points)
    figure = make_subplots()
    if style != "Scatter":
        plotly_density(figure, points.x, points.y, style=style, gridsize=gridsize, cmap=cmap, filled=filled)
        figure.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_color="#263344",
                             legend=dict(orientation="h", y=1.015, yanchor="bottom"), margin=dict(t=105))
        figure.update_xaxes(gridcolor="#e8ebf0", zerolinecolor="#e8ebf0")
        figure.update_yaxes(gridcolor="#e8ebf0", zerolinecolor="#e8ebf0")
    figure.add_scatter(x=fit.x, y=fit.lower, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    figure.add_scatter(x=fit.x, y=fit.upper, mode="lines", fill="tonexty", line=dict(width=0),
                       name=ci_label, fillcolor="rgba(89,103,120,.25)", hoverinfo="skip")
    if show_points:
        figure.add_scattergl(x=points.x, y=points.y, mode="markers", name="Cells",
                             marker=dict(size=5, opacity=.58, color=_POINT_COLOR))
    figure.add_scatter(x=fit.x, y=fit.fit, mode="lines", name="OLS fit",
                       line=dict(color=_FIT_COLOR, width=2.5, dash="dash"))
    figure.update_layout(
        title=f"R² = {result['r2']:.4f} · Permutation p = {result['permutation_p']:.4g} · n = {result['n']}",
        xaxis_title=xlabel, yaxis_title=ylabel, height=580,
        meta=dict(scmm_cmap=cmap, scmm_density_style=style if style != "Scatter" else "",
                  scmm_overlay_points=show_points),
    )
    return figure


def redraw_association(figure, result, *, style, gridsize, filled, contour_points,
                       file_format="svg", width=8, height=6, dpi=300, font_family="Arial", font_size=10,
                       title="", xlabel="", ylabel="", cmap="viridis", marker_size=12, line_width=1.5, **_):
    from matplotlib.figure import Figure

    fit, points = result["line"], result["points"]

    def draw():
        canvas = Figure(figsize=(width, height), layout="constrained")
        ax = canvas.subplots()
        matplotlib_density(ax, points.x, points.y, style=style, gridsize=gridsize, cmap=cmap, filled=filled)
        ax.fill_between(fit.x.to_numpy(), fit.lower.to_numpy(), fit.upper.to_numpy(),
                        color=_CI_COLOR, alpha=.25, linewidth=0,
                        label=f"{result['confidence']:.0%} CI", zorder=2)
        if style == "Contour" and contour_points:
            ax.scatter(points.x, points.y, color=_POINT_COLOR, s=marker_size, alpha=.58, linewidths=0,
                       label="Cells", zorder=3)
        ax.plot(fit.x, fit.fit, color=_FIT_COLOR, linestyle="--", linewidth=line_width, label="OLS fit", zorder=4)
        ax.set(xlabel=xlabel or figure.layout.xaxis.title.text, ylabel=ylabel or figure.layout.yaxis.title.text,
               title=title or figure.layout.title.text)
        ax.legend(frameon=False)
        return canvas

    return _save(draw, file_format, dpi, font_family, font_size)
