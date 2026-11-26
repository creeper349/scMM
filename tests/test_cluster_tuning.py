import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from scMM.analysis.clustering import (
    _cluster_recovery, evaluate_clustering, parse_values, preferred_value, scan_parameters, suggested_values,
)
from scMM.file.data import CyESIData
from scMM.plot.cluster_quality import cluster_profile, reference_figure, scan_figure
from scMM.plot.engine import PlotEngine
from scMM.plot.export import render_figure
from scMM.plot.interaction import constrain_zoom


def _blobs():
    rng = np.random.default_rng(317)
    return np.vstack([rng.normal([x, y], .1, (20, 2)) for x, y in [(0, 0), (5, 0), (0, 5)]])


def test_noise_and_subsample_recovery():
    a = np.array(["a", "a", "b", "b", "-1"])
    b = np.array(["x", "-1", "y", "y", "y"])
    assert _cluster_recovery(a, b).to_dict() == {"a": .5, "b": 2/3}
    assert _cluster_recovery(a, np.repeat("-1", 5)).eq(0).all()
    matrix = _blobs()
    labels = np.repeat(["a", "b", "-1"], 20)
    metrics, counts, _, comparison, stability = evaluate_clustering(
        matrix, labels, reference=labels, fit=lambda x, _: np.repeat("-1", len(x)), repeats=3)
    assert metrics["coverage"] == pytest.approx(2/3)
    assert metrics["reference_cells"] == comparison.to_numpy().sum() == 40
    assert metrics["stability_valid"] == 0 and "stability_mean" not in metrics
    assert stability.ari.isna().all() and stability.overlap.eq(0).all()
    assert counts.set_index("cluster").loc[["a", "b"], "recovery"].eq(0).all()


@pytest.mark.parametrize(("method", "parameter", "settings", "values"), [
    ("kmeans", "n_clusters", {"n_clusters": 4}, [2, 3, 4, 99]),
    ("hierarchical", "n_clusters", {"n_clusters": 4}, [2, 3, 4]),
    ("dbscan", "eps", {"eps": .35, "min_samples": 4}, [.0001, .35, 20]),
    ("dbscan", "min_samples", {"eps": .35, "min_samples": 4}, [2, 4, 100]),
    ("leiden", "resolution", {"n_neighbors": 8, "resolution": 1.}, [.5, 1., 2.]),
    ("louvain", "n_neighbors", {"n_neighbors": 8, "resolution": 1.}, [4, 8, 12]),
])
def test_common_sample_and_real_algorithm_scan(method, parameter, settings, values):
    x = _blobs()
    labels = np.repeat(["a", "b", "c"], 20).astype(object)
    labels[0] = None
    x[-1] = np.nan
    positions = np.arange(100, 160)
    engine = PlotEngine.from_adata(CyESIData(X=x), copy=False)
    obs_before = engine.adata.obs.copy()
    calls = {}
    def fit(matrix, seed, params):
        calls.setdefault(params[parameter], []).append((matrix, seed))
        return engine.fit_clusters(matrix, method, random_state=seed, **params)

    scan = scan_parameters(x, labels, positions=positions, parameter=parameter, values=values,
                           parameters=settings, fit=fit, fit_seed=91, reference=labels, repeats=3)
    np.testing.assert_array_equal(scan.positions, positions[1:-1])
    assert scan.table.n_cells.dropna().eq(58).all()
    assert not engine.adata.uns and engine.adata.obs.equals(obs_before)
    if method == "kmeans":
        assert scan.table.loc[99, "error"] and 99 not in scan.labels
        for key in ("silhouette", "adjusted_rand_index", "davies_bouldin"):
            assert preferred_value(scan.table, key, .8, 4, 3) == 3
        assert len(calls[2]) == len(calls[3]) == 4
        for (m1, s1), (m2, s2) in zip(calls[2], calls[3]):
            np.testing.assert_array_equal(m1, m2)
            assert s1 == s2
    if method == "dbscan" and parameter == "eps":
        assert scan.table.loc[.0001, "n_noise"] == 58 and scan.table.loc[20, "n_clusters"] == 1
        assert preferred_value(scan.table, "silhouette", 1, .35, 3) == .35
    assert settings[parameter] in scan.labels


def test_recommendation_constraints_ties_and_bounds():
    assert parse_values("2，3, 4,4", "n_clusters", 5) == [2, 3, 4, 5]
    assert suggested_values("n_clusters", 2, 5) == [2, 3, 4]
    with pytest.raises(ValueError):
        parse_values("0.2, 3", "n_clusters", 3)
    table = pd.DataFrame(dict(error=[""]*4, n_cells=[100]*4, n_clusters=[3, 4, 1, 3],
                              n_noise=[0, 0, 0, 90], coverage=[1, 1, 1, .1],
                              silhouette=[.6,.6,.99,.95], davies_bouldin=[.4,.5,0,.1],
                              stability_valid=[2,3,3,3], stability_mean=[.99,.8,1,1],
                              stability_overlap=[1,.8,1,.1]), index=[2,3,4,5])
    assert preferred_value(table, "silhouette", .8, 3, 3) == 3
    assert preferred_value(table, "davies_bouldin", .8, 3, 3) == 2
    assert preferred_value(table, "stability_mean", .8, 3, 3) == 3
    assert preferred_value(table, "stability_mean", .9, 3, 3) is None
    assert preferred_value(table, "adjusted_rand_index", .8, 3, 3) is None


def test_report_plots_export_with_text_and_consistent_percentages():
    x = _blobs()
    labels = np.repeat(["0", "1", "2"], 20)
    truth = np.where(np.arange(60)%4==0, "A", "B")
    metrics, counts, sil, comparison, _ = evaluate_clustering(x, labels, reference=truth)
    settings = pd.DataFrame([metrics, metrics], index=[2, 3])
    heatmap = reference_figure(comparison)
    np.testing.assert_allclose(np.asarray(heatmap.data[0].z).sum(axis=1), 100.)
    figures = [cluster_profile(counts, sil), heatmap, scan_figure(settings, "n_clusters", 2, 3, "silhouette")]
    for figure in figures:
        svg = render_figure(constrain_zoom(figure), font_family="Microsoft YaHei", title=figure.layout.title.text)
        assert b"<text" in svg and figure.layout.title.text.encode() in svg
    _, _, _, limited, _ = evaluate_clustering(x, labels, reference=truth, reference_limit=1)
    assert limited.shape == (1, 1)
    assert reference_figure(limited).data[0].z[0, 0] == 75


def test_scan_through_gui_and_save_exact_labels(tmp_path):
    script = """
import streamlit as st
import numpy as np, pandas as pd
from scMM.file.data import CyESIData
from scMM.plot.engine import PlotEngine
from scMM.webapp import _state, page_discovery
_state(st)
if st.session_state.data is None:
    rng = np.random.default_rng(317)
    x = np.vstack([rng.normal([x,y],.1,(20,2)) for x,y in [(0,0),(5,0),(0,5)]])
    data = CyESIData(X=x, obs=pd.DataFrame({'cell_keep_scope':[0]+[1]*59,
                     'truth': np.repeat(['a','b','c'], 20)}, index=[str(i) for i in range(60)]))
    PlotEngine.from_adata(data, copy=False).cluster_cells('kmeans', use_rep=None, key_added='initial', n_clusters=4)
    st.session_state.data = data
page_discovery()
"""
    app = AppTest.from_string(script, default_timeout=50).run()
    baseline = app.session_state.data.obs.initial.copy()
    app.selectbox(key="cluster_qc_reference").set_value("truth")
    app.radio(key="cluster_qc_mode").set_value("参数比较与建议").run()
    app.button(key="cluster_scan_run").click().run()
    assert not app.exception and not app.error
    scan = app.session_state.cluster_scan[1]
    assert "从 4 调为 3" in app.success[0].value
    app.selectbox(key="cluster_scan_goal").set_value("adjusted_rand_index").run()
    assert not app.exception and app.session_state.cluster_scan[1] is scan
    app.session_state.ui_language = "en"
    app.run()
    assert app.button(key="cluster_scan_apply").label == "Save the selected labels to a new obs column"
    app.button(key="cluster_scan_apply").click().run()
    assert not app.exception and not app.error
    data = app.session_state.data
    key = "initial_n_clusters_3"
    assert data.obs.initial.equals(baseline) and pd.isna(data.obs[key].iloc[0])
    np.testing.assert_array_equal(data.obs[key].iloc[scan.positions], scan.labels[3])
    saved = CyESIData.read(data.save(Path(tmp_path) / "tuned.h5ad"))
    assert json.loads(saved.uns["cluster_runs"][key])["parameters"]["n_clusters"] == 3
    assert saved.uns[key + "_qc"]["reference_key"] == "truth"
    assert saved.obs[key].equals(data.obs[key])
    app.session_state.data.obs.loc["2","cell_keep_scope"] = 0
    app.run()
    assert not any(w.key == "cluster_scan_apply" for w in app.button)
