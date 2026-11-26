import importlib.util
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from scMM.analysis.clustering import evaluate_clustering
from scMM.file.data import CyESIData
from scMM.plot.engine import PlotEngine
from scMM.plugins import PluginRegistry


APP_DATA = """
import streamlit as st
import numpy as np
import pandas as pd
from scMM.file.data import CyESIData
from scMM.webapp import _state
_state(st)
if st.session_state.data is None:
    rng = np.random.default_rng(17)
    x = np.vstack([rng.normal(0,.1,(15,3)), rng.normal(3,.1,(15,3))])
    st.session_state.data = CyESIData(X=x, obs=pd.DataFrame({
        "source_file": ["one.mzML"]*15+["two.mzML"]*15,
        "truth": ["left"]*15+["right"]*15,
    }, index=[f"c{i}" for i in range(30)]))
"""


def test_file_selection_is_reversible_and_controls_analysis(tmp_path):
    app = AppTest.from_string(APP_DATA + """
from scMM.webapp import _file_label_tool
_file_label_tool(st, st.session_state.data)
""").run()
    selection = next(widget for widget in app.multiselect if widget.label == "纳入后续分析的文件")
    selection.set_value(["two.mzML"])
    app.button(key="apply_analysis_files").click().run()
    assert not app.exception
    data = app.session_state.data
    mask = data.cell_keep_mask()
    assert data.n_obs == 30 and mask.sum() == 15
    assert data.obs.source_file[mask].eq("two.mzML").all()
    result = PlotEngine.from_adata(data, copy=False).cluster_cells("kmeans", use_rep=None, n_clusters=2)
    assert result.notna().equals(pd.Series(mask, index=data.obs_names))
    loaded = CyESIData.read(data.save(tmp_path / "scoped.h5ad"))
    np.testing.assert_array_equal(loaded.cell_keep_mask(), mask)
    app.multiselect(key=selection.key).set_value(["one.mzML", "two.mzML"])
    app.button(key="apply_analysis_files").click().run()
    assert not app.exception
    assert app.session_state.data.cell_keep_mask().all()


def test_clustering_evaluation_with_reference_and_stability():
    rng = np.random.default_rng(5)
    matrix = np.vstack([rng.normal(-5, .1, (20, 2)), rng.normal(5, .1, (20, 2)), [[0, 0]]])
    truth = np.repeat(["A", "B"], 20)
    labels = np.append(np.repeat(["0", "1"], 20), "-1")
    metrics, counts, silhouettes, comparison, stability = evaluate_clustering(
        matrix, labels, reference=np.append(truth, "background"),
        fit=lambda x, _: np.where(x[:, 0] < -1, "0", np.where(x[:, 0] > 1, "1", "-1")),
        repeats=4, seed=4)
    assert metrics["adjusted_rand_index"] == metrics["stability_mean"] == 1
    assert metrics["silhouette"] > .95
    assert metrics["n_noise"] == 1 and counts.cells.sum() == len(matrix)
    assert len(silhouettes) == comparison.to_numpy().sum() == 40
    assert len(stability) == 4


def plugin_zip(files):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


PLUGIN = plugin_zip({"demo/__init__.py": """
from .models import project, split, classifier, panel
PLUGIN_ID = "demo"

def register(plugin):
    plugin.page("Demo plugin page", panel)
    plugin.section("discovery", "Demo plugin tab", panel)
    plugin.section("discovery", "Demo nested panel", panel, under="clustering")
    plugin.algorithm("reduction", "demo_projection", project)
    plugin.algorithm("clustering", "demo_split", split)
    plugin.algorithm("supervised", "demo_classifier", classifier)
""", "demo/models.py": """
from pathlib import Path
import numpy as np
from sklearn.dummy import DummyClassifier

def panel(ctx):
    ctx.st.write(Path(__file__).with_name("title.txt").read_text(encoding="utf8"))

def project(x, n_components, random_state):
    return x[:, :n_components]

def split(x, random_state):
    return x[:, 0] > np.median(x[:, 0])

def classifier(random_state):
    return DummyClassifier()
""", "demo/title.txt": "Demo plugin panel"})


PALANTIR_ZIP = Path(__file__).resolve().parents[1] / "plugins" / "SCMM-Palantir.zip"


def test_plugin_algorithms_reach_discovery_and_supervised_analysis():
    script = APP_DATA + """
from scMM.plugin_ui import controls
from scMM.webapp import page_discovery
controls(st)
page_discovery()
"""
    app = AppTest.from_string(script, default_timeout=40).run()
    app.file_uploader(key="scmm_plugin_upload").set_value(("demo.zip", PLUGIN, "application/zip")).run()
    next(widget for widget in app.button if widget.label == "信任并导入插件").click().run()
    assert not app.exception
    assert any(tab.label == "Demo plugin tab" for tab in app.tabs)
    assert any(expander.label == "Demo nested panel" for expander in app.expander)
    next(widget for widget in app.selectbox if widget.label == "降维方法").set_value("demo_projection").run()
    next(widget for widget in app.button if widget.label == "运行降维").click().run()
    assert "X_demo_projection" in app.session_state.data.obsm
    next(widget for widget in app.selectbox if widget.label == "聚类算法").set_value("demo_split").run()
    next(widget for widget in app.button if widget.label == "运行聚类并写入 obs").click().run()
    assert not app.exception and not app.error
    assert app.session_state.data.obs.demo_split_cluster.nunique() == 2
    app.selectbox(key="cluster_qc_reference").set_value("truth").run()
    next(widget for widget in app.button if widget.label == "评估聚类").click().run()
    assert not app.exception and not app.error
    metrics = app.session_state.cluster_evaluation[1][0]
    assert metrics["adjusted_rand_index"] == 1 and "stability_mean" in metrics

    from scMM.analysis.supervised import SupervisedAnalyzer
    estimators = app.session_state.plugin_registry.algorithms("supervised")
    result = SupervisedAnalyzer(app.session_state.data, "truth", estimators=estimators).evaluate("demo_classifier", cv=2)
    assert "accuracy" in result["test_metrics"]


def test_external_palantir_package_is_only_visible_after_import():
    script = APP_DATA + """
from scMM.plugin_ui import controls
from scMM.webapp import page_discovery
controls(st)
page_discovery()
"""
    app = AppTest.from_string(script, default_timeout=40).run()
    assert not any(tab.label == "Palantir" for tab in app.tabs)
    app.file_uploader(key="scmm_plugin_upload").set_value(
        (PALANTIR_ZIP.name, PALANTIR_ZIP.read_bytes(), "application/zip")
    ).run()
    next(widget for widget in app.button if widget.label == "信任并导入插件").click().run()
    assert not app.exception
    assert any(tab.label == "Palantir" for tab in app.tabs)


def test_plugin_page_runs_through_sidebar_navigation():
    script = APP_DATA + f"""
from scMM.plugin_ui import registry, pages
registry(st).load({PLUGIN!r})
st.navigation(pages(st)).run()
"""
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert any(item.value == "Demo plugin panel" for item in app.markdown)


def test_plugin_archive_blocks_paths_outside_package_and_unloads_relative_modules():
    registry = PluginRegistry()
    bad = plugin_zip({"demo/__init__.py": b"", "demo/../outside.py": b""})
    with pytest.raises(ValueError, match="Invalid path"):
        registry.load(bad)
    plugin = registry.load(PLUGIN)
    module = plugin.module_name
    directory = Path(plugin.directory.name)
    assert f"{module}.models" in sys.modules and directory.exists()
    registry.remove(plugin.id)
    assert f"{module}.models" not in sys.modules and not directory.exists()


def test_mass_axis_downloads_export_full_data_in_upload_format():
    from scMM.file.mass_axis import read_mass_axis
    from scMM.webapp import _mass_axis_downloads

    class DownloadPanel:
        def __init__(self):
            self.choice = "提峰候选 m/z"
            self.files = {}

        def columns(self, count):
            return self, self

        def selectbox(self, label, options, **kwargs):
            assert self.choice in options
            return self.choice

        def download_button(self, label, data, file_name, **kwargs):
            self.files[file_name] = data()

    mz = np.linspace(100, 400, 41000)
    intensity = np.sin(mz) + 1
    payload = dict(mz=mz, intensity=intensity, candidate_mz=[150., 220., 250.],
                   retained_feature_mz=[150., 250.])
    panel = DownloadPanel()
    _mass_axis_downloads(panel, "shared_all_files", payload, key="preview")
    exported_mz, exported_intensity = read_mass_axis(
        panel.files["shared_all_files_summed_spectrum.csv"], spectrum=True
    )
    np.testing.assert_array_equal(exported_mz, mz)
    np.testing.assert_array_equal(exported_intensity, intensity)
    candidates, _ = read_mass_axis(panel.files["shared_all_files_candidate_mz.csv"])
    np.testing.assert_array_equal(candidates, [150., 220., 250.])
    panel.choice = "最终保留 m/z"
    _mass_axis_downloads(panel, "shared_all_files", payload, key="preview")
    retained, _ = read_mass_axis(panel.files["shared_all_files_retained_mz.csv"])
    np.testing.assert_array_equal(retained, [150., 250.])


def test_mass_axis_download_buttons_appear_with_processed_data():
    script = APP_DATA + """
from scMM.webapp import page_data, page_preview
st.session_state.data.uns["summed_spectra"] = {"one.mzML": {
    "mz": [149.9, 150., 150.1], "intensity": [0., 2., 0.],
    "candidate_mz": [150.], "retained_feature_mz": [150.],
}}
page_data()
page_preview()
"""
    app = AppTest.from_string(script, default_timeout=40).run()
    assert not app.exception
    labels = [widget.proto.label for widget in app.get("download_button")]
    assert labels.count("下载叠加谱（CSV）") == 2
    assert labels.count("下载 m/z 清单（CSV）") == 2


@pytest.mark.skipif(importlib.util.find_spec("palantir") is None, reason="Optional Palantir dependency")
def test_palantir_stores_fates_and_diffusion_for_selected_cells(tmp_path):
    registry = PluginRegistry()
    plugin = registry.load(PALANTIR_ZIP.read_bytes())
    trajectory = sys.modules[f"{plugin.module_name}.trajectory"]

    rng = np.random.default_rng(42)
    t = np.linspace(0, 6, 60)
    matrix = np.vstack([np.c_[t, np.zeros_like(t), np.sin(t)], np.c_[t, t, np.sin(t)], [[0, 0, 0]]])
    matrix += rng.normal(0, .07, matrix.shape)
    data = CyESIData(X=matrix, obs=pd.DataFrame({"source_file": ["selected"] * 120 + ["excluded"]},
                                                index=[f"c{i}" for i in range(len(matrix))]))
    data.uns["analysis_source_files"] = ["selected"]
    result = trajectory.calculate(data, None, "c0", 12, 5, 60, 42, lambda *args: None, terminals=["c59", "c119"])
    trajectory.store_result(data, result)
    loaded = CyESIData.read(data.save(tmp_path / "palantir.h5ad"))
    assert loaded.obs.palantir_pseudotime.iloc[:-1].notna().all()
    assert np.isnan(loaded.obs.palantir_pseudotime.iloc[-1])
    assert loaded.obsm["X_palantir_diffusion"].shape == (121, 5)
    assert loaded.obsm["palantir_fate_probabilities"].shape == (121, 2)
    branches = loaded.uns["palantir_fate_labels"].tolist()
    masks, trends = trajectory.branch_analysis(loaded, [loaded.var_names[0]], branches, .1, .1, 1., lambda *_: None)
    assert masks.shape == (120, 2)
    assert trends and all(np.isfinite(frame.to_numpy()).all() for frame in trends.values())
    registry.remove(plugin.id)
