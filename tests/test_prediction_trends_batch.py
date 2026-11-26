import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from scMM.analysis.batch_effects import correct_batches
from scMM.analysis.prediction import dump_model, fitted_bundle, load_model, predict_cells
from scMM.analysis.supervised import SupervisedAnalyzer
from scMM.analysis.trends import cluster_trends, feature_figure, profiles, trend_data
from scMM.file.data import CyESIData
from scMM.plugins import PluginRegistry


def dataset():
    rng = np.random.default_rng(9)
    dose = np.tile(np.repeat([0.0, 1.0, 4.0, 8.0], 4), 8)
    donor = np.repeat(np.arange(8), 16)
    feature = np.array([1.0, 2.0, -1.0, -0.5, 0.25, 1.5])
    x = 20 + rng.normal(0, 0.25, (len(dose), 6)) + dose[:, None] * feature + (donor % 2)[:, None] * 2
    obs = pd.DataFrame(
        dict(
            dose=dose,
            donor=donor.astype(str),
            batch=np.where(donor % 2, "B", "A"),
            target=np.where(dose < 3, "low", "high"),
        ),
        index=["c" + str(i) for i in range(len(x))],
    )
    var = pd.DataFrame({"mz": np.arange(100.0, 106)}, index=[f"f{i}" for i in range(6)])
    return CyESIData(X=x, obs=obs, var=var)


@pytest.mark.parametrize("method", ["location_scale", "linear", "combat", "custom"])
def test_batch_layers_preserve_filtered_values_and_design(method, tmp_path):
    d = dataset()
    d.obs["cell_keep_test"] = np.ones(d.n_obs, dtype=np.uint8)
    d.obs.loc["c0", "cell_keep_test"] = 0
    d.var["feature_keep_test"] = np.array([1] * 5 + [0], dtype=np.uint8)
    raw = d.X.copy()
    options = dict(algorithm=lambda x, obs, batch_key, covariates: x + 1) if method == "custom" else {}
    key = correct_batches(
        d, "batch", method, covariates=["dose"] if method in {"linear", "combat"} else [], **options
    )
    assert d.uns["active_layer"] == key and np.isfinite(d.X).all()
    np.testing.assert_array_equal(d.layers["raw"], raw)
    np.testing.assert_array_equal(d.X[0], raw[0])
    np.testing.assert_array_equal(d.X[:, -1], raw[:, -1])
    assert not np.allclose(d.X[1:, :-1], raw[1:, :-1])
    if method == "linear":
        with pytest.raises(ValueError, match="confounded"):
            correct_batches(d, "batch", method, covariates=["donor"])
    reopened = CyESIData.read(d.save(tmp_path / "corrected.h5ad"))
    np.testing.assert_allclose(reopened.layers[key], d.X)


def test_profiles_plots_and_cluster_membership():
    d = dataset()
    x, values = trend_data(d, "dose", d.var_names.tolist())
    prof = profiles(x, values, bins=20)
    np.testing.assert_array_equal(prof.columns, [0.0, 1.0, 4.0, 8.0])
    curves, groups = cluster_trends(prof, "average", "correlation", n_clusters=2)
    assert groups.f0 == groups.f1 != groups.f2
    assert curves.shape == (6, 4)
    for method in ["leiden", "louvain", "kmeans"]:
        assert len(cluster_trends(prof, method, "euclidean", n_clusters=2)[1]) == 6
    for style in ["Scatter", "Hexbin", "Contour"]:
        fig = feature_figure(
            x, values[["f0"]], prof.loc[["f0"]], axis="dose", style=style, colors=d.obs.batch
        )
        assert len(fig.axes[0].lines) == 1 and len(fig.axes[0].collections) > 0


@pytest.mark.parametrize("metric", ["euclidean", "cityblock", "correlation", "cosine"])
def test_trend_graph_uses_selected_distance_with_tied_profiles(metric):
    from scipy.spatial.distance import cdist
    from scMM.plot.engine import PlotEngine

    x = np.array([[1.0, 2, 3], [1.0, 2, 3], [2.0, -1, 1], [3.0, 4, -2], [1.0, 0, -3]])
    distances, neighbors = PlotEngine._knn(x, 3, metric=metric)
    expected = cdist(x, x, metric=metric)
    np.fill_diagonal(expected, np.inf)
    np.testing.assert_allclose(distances, np.sort(expected, axis=1)[:, :3], atol=1e-12)
    assert not np.any(neighbors == np.arange(len(x))[:, None])
    profile = pd.DataFrame(x)
    assert len(cluster_trends(profile, "leiden", metric, standardize=False)[1]) == len(x)


@pytest.mark.parametrize(
    "model",
    ["logistic", "gaussian_nb", "extra_trees", "gradient_boosting", "knn", "random_forest", "lda", "plsda"],
)
def test_group_split_save_load_predict_on_unlabelled_reordered_features(model):
    d = dataset()
    a = SupervisedAnalyzer(d, "target")
    grid = {"C": [0.1, 1.0]} if model == "logistic" else None
    params = {"n_estimators": 8} if model in {"extra_trees", "random_forest", "gradient_boosting"} else {}
    a.evaluate(model, group_key="donor", heldout_groups=["7"], cv=3, model_params=params, param_grid=grid)
    assert set(a.partition_.loc[a.partition_.partition == "test", "group"]) == {"7"}
    assert a.partition_.groupby("group").fold.nunique().max() == 1
    bundle = load_model(dump_model(fitted_bundle(a)))
    target = CyESIData(X=d.X[:, ::-1], obs=pd.DataFrame(index=d.obs_names), var=d.var.iloc[::-1].copy())
    predicted = predict_cells(bundle, target)
    np.testing.assert_array_equal(predicted.prediction, a.model_.predict(a.X))
    np.testing.assert_allclose(predicted.iloc[:, 1:], a.model_.predict_proba(a.X))
    assert len(a.fold_scores_) == 3
    target.var_names = ["new" + i for i in target.var_names]
    with pytest.raises(ValueError, match="Missing"):
        predict_cells(bundle, target)
    np.testing.assert_array_equal(predict_cells(bundle, target, ppm=5).prediction, predicted.prediction)
    target.var["mz"] = 100.0
    with pytest.raises(ValueError, match="matching m/z"):
        predict_cells(bundle, target, ppm=5)


def test_pertpy_archive_registers_without_importing_dependency():
    path = Path(__file__).resolve().parents[1] / "plugins" / "SCMM-Pertpy.zip"
    registry = PluginRegistry()
    plugin = registry.load(path.read_bytes())
    assert ("analysis", None, "Pertpy") in plugin.sections
    assert (Path(plugin.directory.name) / "scmm_pertpy" / "worker.py").is_file()
    registry.remove(plugin.id)


def test_batch_plugin_is_selectable_and_uses_the_current_layer():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(
            "shift/__init__.py",
            """
PLUGIN_ID = 'test_shift'
def run(x, *, obs, batch_key, covariates, offset): return x + offset
def parameters(st, data, key): return {'offset': st.number_input('Offset', value=3, key=key)}
def register(plugin): plugin.algorithm('batch', 'shift_batches', run, parameters=parameters)
""",
        )
    registry = PluginRegistry()
    plugin = registry.load(buffer.getvalue())
    algorithm = registry.algorithms("batch")["shift_batches"]
    data = dataset()
    original = data.X.copy()
    data.ensure_matrix_layers()
    data._store_processed_layer(original + 10, "test_input", "offset", {})
    key = correct_batches(data, "batch", "shift_batches", algorithm=algorithm.run, offset=3)
    np.testing.assert_allclose(data.layers[key], original + 13)
    registry.remove(plugin.id)


def test_workbench_trend_and_prediction_actions(tmp_path):
    import json

    source = dataset().save(tmp_path / "data.h5ad")
    app = AppTest.from_string(
        f"""
import streamlit as st
from scMM.file.data import CyESIData
from scMM.webapp import _state, page_analysis
_state(st)
if st.session_state.data is None:
    st.session_state.data=CyESIData.read({str(source)!r})
page_analysis()
""",
        default_timeout=60,
    ).run()
    app.selectbox(key="trend_axis").set_value("dose")
    app.radio(key="trend_mode").set_value("趋势聚类").run()
    app.number_input(key="trend_k").set_value(2)
    app.button(key="trend_fit").click().run()
    assert not app.error and not app.exception
    _, labels = app.session_state.trend_clusters[1]
    assert len(labels) == 6
    groups = sorted(labels.unique().tolist())
    first, second = groups
    first_selector, second_selector = [widget for widget in app.multiselect if widget.key.startswith("trend_heat_features_")]
    assert first_selector.options == labels[labels.eq(first)].index.tolist()
    assert second_selector.options == labels[labels.eq(second)].index.tolist()
    selected = first_selector.options[-1:]
    first_selector.set_value(selected).run()
    assert app.multiselect(key=second_selector.key).value == second_selector.options
    app.multiselect(key="trend_groups").set_value([second]).run()
    app.multiselect(key="trend_groups").set_value(groups).run()
    assert app.multiselect(key=first_selector.key).value == selected

    app.button(key=f"trend_zoom_heat_{first}").click().run()
    assert not app.error and not app.exception
    detail = json.loads(app.get("plotly_chart")[-1].proto.spec)
    assert [trace["type"] for trace in detail["data"]] == ["heatmap"]
    assert detail["layout"]["yaxis"]["ticktext"] == selected
    app.button(key=f"trend_zoom_curve_{second}").click().run()
    assert not app.error and not app.exception
    detail = json.loads(app.get("plotly_chart")[-1].proto.spec)
    assert [trace["type"] for trace in detail["data"]] == ["scattergl", "scatter"]

    app.button(key="trend_cluster_panels_export_open").click().run()
    app.button(key="trend_cluster_panels_export_open").click()
    app.button(key="trend_cluster_panels_preview").click().run()
    assert not app.error and not app.exception
    assert b"<text" in app.session_state["trend_cluster_panels_matplotlib_preview"]["payload"]
    app.run()
    app.button(key="trend_write").click().run()
    data = app.session_state.data
    assert data.var["trend_cluster"].notna().sum() == 6
    data = CyESIData.read(data.save(tmp_path / "trends.h5ad"))
    assert data.var["trend_cluster"].notna().sum() == 6
    next(w for w in app.selectbox if w.label == "标签列").set_value("target")
    app.radio(key="ml_split").set_value("obs 分组").run()
    app.selectbox(key="ml_group").set_value("donor").run()
    app.multiselect(key="ml_holdout_donor").set_value(["7"])
    next(b for b in app.button if b.label == "训练、交叉验证并生成质控").click().run()
    assert not app.exception and not app.error
    app.radio(key="ml_source").set_value("已训练模型").run()
    app.button(key="ml_predict").click().run()
    assert not app.error and not app.exception
    assert len(app.session_state.ml_predictions[1]) == 128
    app.button(key="ml_store").click().run()
    assert "predicted_target" in app.session_state.data.obs
    saved_model = dump_model(fitted_bundle(app.session_state.supervised))
    app.radio(key="ml_source").set_value("导入模型").run()
    app.file_uploader(key="ml_file").set_value(("cells.skops", saved_model, "application/octet-stream")).run()
    app.button(key="ml_load").click().run()
    app.radio(key="ml_target").set_value("外部 H5AD").run()
    fresh = dataset()
    del fresh.obs["target"]
    incoming = fresh.save(tmp_path / "unlabelled.h5ad").read_bytes()
    app.file_uploader(key="ml_external").set_value(
        ("unlabelled.h5ad", incoming, "application/octet-stream")
    ).run()
    app.button(key="ml_predict").click().run()
    assert not app.error and not app.exception
    assert "target" not in app.session_state.ml_external_data[1].obs
    np.testing.assert_array_equal(
        app.session_state.ml_predictions[1].prediction, app.session_state.data.obs.predicted_target
    )
