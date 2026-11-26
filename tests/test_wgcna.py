import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from scMM.analysis.wgcna import module_trait_associations, run_wgcna, save_wgcna, topological_overlap
from scMM.file.data import CyESIData


def example_data(*, sparse=False):
    rng = np.random.default_rng(17)
    patterns = rng.normal(size=(16, 3))
    profiles = np.repeat(np.repeat(patterns, 4, axis=0), 10, axis=1)
    matrix = profiles + rng.normal(scale=.12, size=profiles.shape)
    matrix = np.column_stack((matrix, np.zeros(len(matrix))))
    obs = pd.DataFrame({"source_file": np.repeat([f"file{i:02}" for i in range(16)], 4),
                        "time": np.repeat(np.arange(16), 4),
                        "group": np.repeat(["A", "B"], 32)}, index=[f"cell{i}" for i in range(len(matrix))])
    return CyESIData(X=csr_matrix(matrix) if sparse else matrix, obs=obs)


def test_topological_overlap_counts_shared_weight():
    adjacency = np.asarray([[0., .7, .5], [.7, 0., .2], [.5, .2, 0.]])
    result = topological_overlap(adjacency)
    np.testing.assert_allclose(result, result.T)
    np.testing.assert_array_equal(np.diag(result), [1., 1., 1.])
    assert np.isclose(result[0, 1], (.5 * .2 + .7) / (min(1.2, .9) + 1 - .7))


def test_modules_current_layer_and_trait_units_survive_h5ad(tmp_path):
    data = example_data(sparse=True)
    data.obs["extra"] = "stable"
    data.obs.loc["cell4", "extra"] = "mixed"
    data.set_cell_filter("wgcna_cells", pd.Index(data.obs_names) != "cell0")
    data.set_feature_filter("wgcna_features", np.r_[np.ones(30), 0])
    data.layers["adjusted"] = data.X * 2
    data.set_active_layer("adjusted")
    result = run_wgcna(data, power=6, min_module_size=6, sample_key="source_file")
    assert result["parameters"]["layer"] == "adjusted"
    assert result["modules"].features.tolist() == [10, 10, 10]
    assert len(result["eigengenes"]) == 16
    assert len(result["cell_ids"]) == 63
    assert all(result["features"].module.iloc[i:i + 10].nunique() == 1 for i in (0, 10, 20))
    assert result["features"].kME.min() > .9
    stats = module_trait_associations(data, result, ["group", "extra", "time"])
    assert set(stats.trait) == {"group = A", "group = B", "time"}
    assert stats.n.eq(16).all() and stats.FDR.notna().all()
    save_wgcna(data, result)
    restored = CyESIData.read(data.save(tmp_path / "wgcna.h5ad"))
    assert restored.var.wgcna_module.isna().sum() == 1
    np.testing.assert_allclose(restored.uns["wgcna"]["tom"], result["tom"])
    cells = run_wgcna(restored, power=6, min_module_size=6)
    save_wgcna(restored, cells)
    assert restored.obsm["X_wgcna"].shape == (64, 3)
    assert np.isnan(restored.obsm["X_wgcna"][0]).all()
    assert module_trait_associations(restored, cells, ["time"]).FDR.isna().all()


def test_var_filter_signed_correlation_and_tree_focus_roundtrip(tmp_path):
    from scipy.stats import spearmanr
    from scMM.plot.wgcna import dendrogram_figure

    data = example_data()
    data.var["lipid_class"] = ["PC"] * 10 + ["PE"] * 10 + [None] * 11
    data.set_feature_filter("wgcna_features", np.r_[0, np.ones(30)])
    feature_filter = dict(key="lipid_class", values=["PE"], include_missing=True)
    result = run_wgcna(data, power=6, min_module_size=6, method="spearman", feature_filter=feature_filter)
    assert result["feature_scope"].tolist() == data.var_names[10:].tolist()
    assert result["features"].index.tolist() == data.var_names[10:30].tolist()
    expected = spearmanr(data.X[:, 10:30], axis=0).statistic
    np.testing.assert_allclose(result["correlation"], expected, atol=1e-7)
    save_wgcna(data, result)
    stored = CyESIData.read(data.save(tmp_path / "filtered.h5ad")).uns["wgcna"]
    np.testing.assert_array_equal(stored["correlation"], result["correlation"])
    assert stored["parameters"]["feature_filter"]["values"].tolist() == ["PE"]
    module = stored["modules"].index[0]
    order = stored["features"].iloc[stored["order"]]
    focused = dendrogram_figure(stored, data.var[["lipid_class"]], module=module)
    opened = dendrogram_figure(stored, module=module, full_tips=True)
    assert list(focused.data[1].text) == order[order.module == module].index.tolist()
    np.testing.assert_allclose(focused.data[0].y[1::5], opened.data[0].y[1::5])
    assert set(focused.data[0].y[1::5]) <= set(stored["tree"][:, 2])
    assert focused.data[0].y != opened.data[0].y


def test_full_network_retains_isolates_and_exports_signed_edge_styles():
    from plotly.colors import unlabel_rgb
    from scMM.plot.wgcna import network_figure
    from scMM.webapp import _matplotlib_plotly_bytes

    features = pd.DataFrame({"module": ["M1", "M1", "M2", "M2", "grey"]}, index=list("abcde"))
    tom, r = np.eye(5), np.eye(5)
    tom[0, 1] = tom[1, 0] = .85
    tom[2, 3] = tom[3, 2] = .7
    r[0, 1] = r[1, 0] = -.9
    r[2, 3] = r[3, 2] = .45
    classes = pd.Series(["PC", "PC", "PE", "PE", None], index=features.index)
    figure = network_figure(tom, features, features.index, "All", 1, cutoff=.6, all_features=True,
                            correlation=r, edge_width="|r|", edge_color="r", colors=classes, color_label="Class")
    assert figure.layout.meta["wgcna_displayed_edges"] == 2
    assert figure.layout.meta["wgcna_isolates"] == 1
    nodes = [trace for trace in figure.data if "scmm_marker_area" in (trace.meta or {})]
    assert {row[0] for trace in nodes for row in trace.customdata} == set("abcde")
    assert {trace.name for trace in nodes} == {"PC", "PE", "Missing"}
    positive, negative = [trace for trace in figure.data if trace.mode == "lines"]
    assert negative.line.width > positive.line.width
    red = unlabel_rgb(positive.line.color)
    blue = unlabel_rgb(negative.line.color)
    assert red[0] > red[2] and blue[2] > blue[0]
    svg = _matplotlib_plotly_bytes(figure, file_format="svg").decode()
    assert "<text" in svg and "Pearson r" in svg and "Class" in svg


def test_wgcna_web_entry_and_matplotlib_export():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_analysis
from test_wgcna import example_data
_state(st)
if st.session_state.data is None:
    st.session_state.data = example_data()
page_analysis()
""", default_timeout=45).run()
    assert not app.exception
    assert any(tab.label == "WGCNA" for tab in app.tabs)
    assert any(item.value == "特征相关性热图" for item in app.subheader)
    assert not any(item.label == "特征相关性热图" for item in app.expander)
    assert not any(widget.label == "构建相关网络" for widget in app.button)
    assert any(widget.key == "corr_compute" for widget in app.button)
    assert any(widget.label == "计算相关性与置换检验" for widget in app.button)
    app.button(key="wgcna_scan").click().run()
    app.selectbox(key="wgcna_preview_beta").set_value(6)
    app.button(key="wgcna_apply_beta").click().run()
    assert app.number_input(key="wgcna_power").value == 6
    app.number_input(key="wgcna_minimum").set_value(6)
    app.number_input(key="wgcna_power").set_value(6)
    app.button(key="wgcna_run").click().run()
    assert not app.exception and not app.error
    assert app.session_state.data.uns["wgcna"]["modules"].features.tolist() == [10, 10, 10]
    for view, key in (("模块树状图", "dendrogram"), ("TOM 热图", "tom"), ("枢纽特征网络", "hubs")):
        app.radio(key="wgcna_view").set_value(view).run()
        assert not app.exception
        assert app.button(key=f"wgcna_{key}_export_open")
    app.radio(key="wgcna_view").set_value("模块树状图").run()
    app.multiselect(key="wgcna_tracks").set_value(["wgcna_kME"]).run()
    app.button(key="wgcna_dendrogram_export_open").click().run()
    app.button(key="wgcna_dendrogram_export_open").click()
    app.button(key="wgcna_dendrogram_preview").click().run()
    assert not app.error and not app.exception
    assert b"var" in app.session_state["wgcna_dendrogram_matplotlib_preview"]["payload"]
    app.radio(key="wgcna_view").set_value("模块关联").run()
    assert app.button(key="wgcna_eigengene_export_open")
    app.multiselect(key="wgcna_traits").set_value(["group", "time"]).run()
    assert not app.exception
    app.button(key="wgcna_traits_export_open").click().run()
    assert app.text_input(key="wgcna_traits_title").value == "WGCNA module–trait correlations"
    app.button(key="wgcna_traits_export_open").click()
    app.button(key="wgcna_traits_preview").click().run()
    assert not app.exception and not app.error
    assert b"<text" in app.session_state["wgcna_traits_matplotlib_preview"]["payload"]
    app.radio(key="wgcna_view").set_value("全特征网络").run()
    app.selectbox(key="wgcna_all_network_node_colors").set_value("wgcna_module")
    app.selectbox(key="wgcna_all_network_edge_color").set_value("r")
    app.selectbox(key="wgcna_all_network_edge_width").set_value("|r|").run()
    assert not app.error and not app.exception
    assert app.button(key="wgcna_all_network_export_open")
    app.selectbox(key="wgcna_filter_key").set_value("wgcna_module").run()
    assert app.button(key="wgcna_run").disabled
    app.multiselect(key="wgcna_filter_values_wgcna_module").set_value(["M1"]).run()
    assert not app.button(key="wgcna_run").disabled
    app.button(key="wgcna_run").click().run()
    assert not app.error and not app.exception
    assert len(app.session_state.data.uns["wgcna"]["feature_scope"]) == 10
