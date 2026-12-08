import numpy as np
import pandas as pd
import pytest

from scMM.analysis.trends import feature_figure, profiles
from scMM.plot.heatmap import with_heatmap_limits
from scMM.plot.trends import cluster_panels, enlarged_cluster_panel, feature_plot, redraw_clusters, redraw_features


EXPORT = dict(
    width=8,
    height=6,
    dpi=90,
    font_family="DejaVu Sans",
    font_size=9,
    file_format="svg",
    title="",
    xlabel="Time",
    ylabel="",
    cmap="viridis",
    line_width=2,
    line_color="#e94121",
    point_color="#334477",
    xlim=None,
    ylim=None,
)


@pytest.mark.parametrize("style", ["Scatter", "Hexbin", "Contour"])
def test_single_trend_interaction_and_export_colors(style):
    x = np.linspace(0, 10, 100)
    values = pd.DataFrame({"one": x + np.sin(x), "two": np.cos(x)})
    profile = profiles(x, values)
    args = dict(style=style, colors=None, color_label="", gridsize=15)
    figure = feature_plot(
        x, values, profile, axis="Time", cmap="viridis", line="#006600", point="#0044ff", size=10, **args
    )
    assert len(figure.data) >= 4
    assert figure.data[-1].line.color == "#006600"
    layout = figure.layout
    plot_height = layout.height - layout.margin.t - layout.margin.b
    assert (layout.yaxis.domain[1] - layout.yaxis.domain[0]) * plot_height >= 400
    assert (layout.yaxis2.domain[1] - layout.yaxis2.domain[0]) * plot_height >= 400
    if style != "Scatter":
        for trace in figure.data:
            if trace.marker.showscale:
                domain = layout["yaxis" + trace.yaxis[1:]].domain
                assert trace.marker.colorbar.y == pytest.approx(sum(domain) / 2)
    svg = redraw_features(figure, x, values, profile, marker_size=12, **args, **EXPORT)
    assert b"<text" in svg and b"#e94121" in svg
    if style == "Scatter":
        assert b"#334477" in svg


def test_contour_bands_leave_the_background_clear_and_can_be_lines_only():
    from scMM.plot.density import CONTOUR_MAP

    rng = np.random.default_rng(43)
    x = rng.normal(size=300)
    values = pd.DataFrame({"Metabolite": .4 * x + rng.normal(size=len(x))})
    profile = profiles(x, values)
    args = dict(style="Contour", colors=None, color_label="", gridsize=25, contour_points=False)
    graph_args = dict(axis="Time", cmap=CONTOUR_MAP, line="#006600", point="#0044ff", size=10)
    fill = feature_plot(x, values, profile, **graph_args, **args)
    lines = feature_plot(x, values, profile, contour_filled=False, **graph_args, **args)
    assert fill.layout.plot_bgcolor == lines.layout.plot_bgcolor == "white"
    assert all(shape.fillcolor != "rgba(0,0,0,0)" and shape.fillrule == "evenodd" for shape in fill.layout.shapes)
    assert all(shape.fillcolor == "rgba(0,0,0,0)" and shape.line.width > 0 for shape in lines.layout.shapes)
    assert len(fill.layout.shapes) == len(lines.layout.shapes) == 8
    assert not any(trace.type == "scattergl" for trace in lines.data)
    assert lines.data[-1].line.color == "#006600"
    export = dict(EXPORT, cmap=CONTOUR_MAP)
    svg = redraw_features(lines, x, values, profile, marker_size=12, contour_filled=False, **args, **export)
    assert b"<text" in svg and b"Smoothed cell count" in svg and b"#334477" not in svg


def test_trend_lines_reach_only_the_observed_endpoints_in_both_renderers():
    time = np.linspace(0, 10, 101)
    values = pd.DataFrame({"one": time**2, "two": np.where((time >= 1) & (time <= 9), time, np.nan)})
    profile = profiles(time, values, bins=5)
    fig = feature_plot(time, values, profile, axis="Time", style="Scatter", colors=None, color_label="",
                       cmap="viridis", gridsize=15, line="#006600", point="#0044ff", size=10)
    mpl = feature_figure(time, values, profile, axis="Time", style="Scatter")
    for series, ax, name, endpoints in zip(fig.data[1::2], mpl.axes, values, [(0., 10.), (1., 9.)]):
        assert (series.x[0], series.x[-1]) == endpoints
        np.testing.assert_array_equal(series.x, ax.lines[0].get_xdata())
        np.testing.assert_allclose(series.y, ax.lines[0].get_ydata())
        np.testing.assert_array_equal([series.y[0], series.y[-1]], profile.loc[name].iloc[[0, -1]])

    labels = pd.Series(1, index=profile.index)
    cluster, panels = cluster_panels(profile, labels, list(profile.index), dict.fromkeys(profile.index, "Feature"),
                                     [1], "Time", "Intensity", "viridis", "#ac3f2f")
    assert (cluster.data[1].x[0], cluster.data[1].x[-1]) == (0., 10.)
    assert (cluster.data[2].x[0], cluster.data[2].x[-1]) == (0., 10.)
    assert panels[0][2].shape[1] == 5


def test_cluster_panels_keep_all_trends_and_only_selected_heatmap_rows():
    curves = pd.DataFrame(
        [[0, 2, 5], [1, 4, 8], [3, 2, 1], [4, 3, 1]], index=["x", "y", "z", "w"], columns=[0.0, 2.0, 8.0]
    )
    labels = pd.Series([1, 1, 2, 2], index=curves.index)
    names = {"x": "PC 1", "y": "PC 2", "z": "PE 1", "w": "PE 2"}
    figure, panels = cluster_panels(
        curves, labels, ["y", "z"], names, [1, 2], "Time", "Z-score", "Spectral_r", "#aa3300"
    )
    assert [trace.type for trace in figure.data] == ["scattergl", "scatter", "heatmap"] * 2
    np.testing.assert_allclose(figure.data[1].y, curves.loc[["x", "y"]].median(axis=0))
    assert panels[0][2].index.tolist() == ["y"]
    svg = redraw_clusters(figure, panels, names, **EXPORT)
    assert b"<text" in svg and b"PC 2" in svg and b"PE 1" in svg and b"PC 1" not in svg
    assert b"Trend cluster 1 (n=2)" in svg and b"Trend cluster 2 (n=2)" in svg

    displayed = with_heatmap_limits(figure, -1, 10)
    trend = enlarged_cluster_panel(displayed, 2, 1)
    heatmap = enlarged_cluster_panel(displayed, 2, 2)
    assert [trace.type for trace in trend.data] == ["scattergl", "scatter"]
    np.testing.assert_allclose(trend.data[1].y, curves.loc[["z", "w"]].median(axis=0))
    assert len(heatmap.data) == 1 and heatmap.data[0].type == "heatmap"
    np.testing.assert_array_equal(heatmap.data[0].z, curves.loc[["z"]])
    assert list(heatmap.layout.yaxis.ticktext) == ["PE 1"]
    assert heatmap.layout.xaxis.matches is None
    assert heatmap.layout.coloraxis.cmin == -1 and heatmap.layout.coloraxis.cmax == 10
    assert displayed.data[-1].xaxis == "x4"


def test_uneven_cluster_sizes_keep_each_trend_panel_readable():
    curves = pd.DataFrame(np.arange(114).reshape(38, 3), columns=[0., 2., 8.])
    labels = pd.Series([1] * 36 + [2] * 2, index=curves.index)
    figure, _ = cluster_panels(curves, labels, list(curves.index), {i: str(i) for i in curves.index},
                              [1, 2], "Time", "Z-score", "Spectral_r", "#aa3300")
    layout = figure.layout
    plot_height = layout.height - layout.margin.t - layout.margin.b
    small = layout.yaxis3.domain
    large = layout.yaxis.domain
    assert (small[1] - small[0]) * plot_height >= 395
    assert (large[1] - large[0]) * plot_height >= 36 * 21
    assert (large[0] - small[1]) * plot_height >= 90
