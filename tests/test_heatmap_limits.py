import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pytest
from matplotlib.figure import Figure

from scMM.analysis.heatmaps import heatmap_figure
from scMM.plot.export import render_figure
from scMM.plot.heatmap import heatmap_limits, with_heatmap_limits


@pytest.mark.parametrize("kind", ["expression", "correlation", "file_qc", "confusion"])
def test_heatmap_color_limits_preserve_values_and_export_norm(kind, monkeypatch):
    values = np.array([[.1, .4], [.7, 1.]])
    if kind == "confusion":
        figure = px.imshow(values, range_color=(0, 1), text_auto=True)
    else:
        value_range = {"expression": None, "correlation": (-1, 1), "file_qc": (0, 1)}[kind]
        figure = heatmap_figure(pd.DataFrame(values), title=kind, value_range=value_range)
    original_limits = heatmap_limits(figure)
    limited = with_heatmap_limits(figure, .2, .8)
    assert heatmap_limits(limited) == (.2, .8)
    assert heatmap_limits(figure) == original_limits
    original_trace = next(t for t in figure.data if t.type == "heatmap")
    limited_trace = next(t for t in limited.data if t.type == "heatmap")
    np.testing.assert_array_equal(original_trace.z, limited_trace.z)

    canvases = []
    savefig = Figure.savefig

    def capture(canvas, *args, **kwargs):
        canvases.append(canvas)
        return savefig(canvas, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    for file_format in ("svg", "png"):
        payload = render_figure(limited, file_format=file_format, dpi=72)
        image = next(image for ax in canvases[-1].axes for image in ax.images)
        assert image.get_clim() == (.2, .8)
        np.testing.assert_array_equal(image.get_array(), limited_trace.z)
        assert b"<text" in payload if file_format == "svg" else payload.startswith(b"\x89PNG")


@pytest.mark.parametrize("shared_axis", [False, True])
def test_heatmap_limits_support_one_sided_and_automatic_ranges(shared_axis):
    figure = px.imshow([[0., 1.]]) if shared_axis else go.Figure(go.Heatmap(z=[[0., 1.]]))
    for limits in ((None, .8), (.2, None), (None, None)):
        limited = with_heatmap_limits(figure, *limits)
        assert heatmap_limits(limited) == limits
        assert limited.data[0].zauto == (limits == (None, None))
        if shared_axis:
            assert limited.layout.coloraxis.cauto == (limits == (None, None))
    with pytest.raises(ValueError):
        with_heatmap_limits(figure, 1, 0)


@pytest.mark.parametrize("cluster_samples", [False, True])
def test_annotation_bars_follow_sample_order_and_export_alignment(cluster_samples, monkeypatch):
    from scMM.analysis.heatmaps import cluster_order

    values = pd.DataFrame(np.random.default_rng(4).normal(size=(4, 6)),
                          index=["PC 34:1", "PE 36:2", "SM 32:1", "Cer 40:1"],
                          columns=[f"c{i}" for i in range(6)])
    annotations = pd.DataFrame({"class": ["B", "A", "B", "A", "B", "A"],
                                 "batch": ["x", "y", "z", "y", "x", "z"]}, index=values.columns)
    figure = heatmap_figure(values, title="Feature heatmap", column_annotations=annotations,
                            cluster_columns=cluster_samples, cluster_rows=True, value_range=(-2, 2))
    trace = next(item for item in figure.data if item.type == "heatmap")
    order = cluster_order(values.to_numpy().T)[0] if cluster_samples else np.array([0, 4, 2, 1, 3, 5])
    assert list(np.asarray(trace.customdata)[0, :, 1]) == values.columns[order].tolist()
    for track in figure.layout.meta["scmm_heatmap_tracks"]:
        actual = [track["categories"][code] for code in track["values"]]
        assert actual == annotations[track["name"]].iloc[order].tolist()

    canvases = []
    original_savefig = Figure.savefig

    def capture(canvas, *args, **kwargs):
        canvases.append(canvas)
        return original_savefig(canvas, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    limited = with_heatmap_limits(figure, -1.5, 1.5)
    svg = render_figure(limited, dpi=72)
    assert b"<text" in svg and b"class" in svg and b"batch" in svg
    images = [image for ax in canvases[-1].axes for image in ax.images]
    assert len(images) == 3
    assert images[0].get_clim() == (-1.5, 1.5)
    np.testing.assert_allclose(images[0].get_array(), trace.z)
    for image, track in zip(images[1:], figure.layout.meta["scmm_heatmap_tracks"]):
        np.testing.assert_array_equal(image.get_array(), [track["values"]])
        assert image.get_clim() == (-.5, len(track["categories"]) - .5)
        np.testing.assert_allclose(image.axes.get_position().intervalx, images[0].axes.get_position().intervalx)


def test_expression_matrix_multiple_obs_fields_for_cells_and_pseudobulk():
    from scMM.analysis.heatmaps import expression_matrix
    from scMM.file.data import CyESIData

    data = CyESIData(X=np.arange(12, dtype=np.float32).reshape(4, 3),
                    obs=pd.DataFrame({"source_file": ["f2", "f1", "f2", "f1"],
                                      "class": ["B", "A", "B", "A"],
                                      "batch": ["x", "x", "y", "x"]}, index=list("abcd")),
                    var=pd.DataFrame(index=["p1", "p2", "p3"]))
    matrix, metadata = expression_matrix(data, ["p1", "p2"], obs_key=["class", "batch"])
    assert metadata.index.equals(matrix.index)
    assert metadata.equals(data.obs[["class", "batch"]])
    bulk, metadata = expression_matrix(data, ["p1"], pseudobulk=True, obs_key=["class", "batch"])
    assert bulk.index.tolist() == ["f2", "f1"]
    assert metadata.to_dict("list") == {"class": ["B", "A"], "batch": ["mixed", "x"]}
