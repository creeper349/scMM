import json

import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from scMM.file.data import CyESIData
from scMM.file.io import sum_spec
from scMM.processing_graph import config_json, execution_order, parameters_file, workflow_template
from scMM.workflows import ProcessingConfig, run_processing
from test_lockmass_eic import acquisition, spectrum


def node_widget(app, node, field):
    revision = f"{app.session_state.workflow_acquisition_revision}_" if field in {"mz_min", "mz_max", "resolution"} else ""
    return f"workflow_node_{app.session_state.workflow_generation}_{node}_{revision}{field}"


def mz_workflow():
    graph = workflow_template()
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] != "spectrum"]
    next(node for node in graph["nodes"] if node["id"] == "candidates")["kind"] = "import_mz"
    graph["connections"] = [wire for wire in graph["connections"] if "spectrum" not in (wire["source"], wire["target"])]
    return graph


def load_mz_workflow(app, contents):
    app.file_uploader(key="workflow_upload_config").set_value(("workflow.json", config_json(mz_workflow()).encode(), "application/json")).run()
    app.button(key="workflow_load_config").click().run()
    app.selectbox(key="workflow_selected").set_value("candidates").run()
    generation = app.session_state.workflow_generation
    app.file_uploader(key=f"workflow_asset_{generation}_candidates").set_value(("axis.csv", contents, "text/csv")).run()


@pytest.mark.parametrize("mode", ["single", "shared", "independent", "import_mz", "import_spectrum"])
def test_processing_graph_preserves_default_quantification(tmp_path, monkeypatch, mode):
    from scMM.file import graph_processing
    path, second = tmp_path / "z.mzML", tmp_path / "a.mzML"
    acquisition(path, drift=8)
    acquisition(second, drift=8, local_mz=210.0006, extra=True, apex=7)
    assets = {}
    kwargs = {}
    graph = workflow_template("independent" if mode == "independent" else "all")
    resolution = 56000.
    if mode == "import_mz":
        graph = mz_workflow()
        assets = {"candidates": b"mz\n200\n205\n210\n"}
        kwargs["mass_axis"] = (np.array([200., 205., 210.]), None)
    if mode == "import_spectrum":
        from scMM.file.mass_axis import mass_axis_csv

        experiment = acquisition(path, drift=0)
        mz, height = sum_spec(experiment, mz_range=(198., 212.), resolution_200=resolution).get_peaks()
        graph["nodes"] = [node for node in graph["nodes"] if node["id"] != "spectrum"]
        graph["nodes"].append({"id": "uploaded", "kind": "import_spectrum", "x": 210, "y": 35})
        graph["connections"] = [wire for wire in graph["connections"] if "spectrum" not in (wire["source"], wire["target"])]
        graph["connections"].append({"source": "uploaded", "target": "candidates", "port": "spectrum"})
        assets = {"uploaded": mass_axis_csv(mz, height)}
        kwargs["mass_axis"] = (mz, height)
    inputs = str(path) if mode == "single" else [str(path), str(second)]
    metadata_path = tmp_path / "samples.csv"
    metadata_path.write_text("source_file,group\nz.mzML,Control\na.mzML,Treatment\n")
    options = dict(input_path=inputs, reference_mz=[200.], mz_min=198., mz_max=212., ppm_tol=5,
                   feature_strategy="independent" if mode == "independent" else "shared", ms_peak_snr_threshold=0.,
                   feature_snr=0., cell_threshold=3, baseline_window=9, noise_window=11, create_qc=False,
                   file_ranges={str(path): {"frame_range": [2, 61]}}, lockmass={"mz": [150.]},
                   metadata_path=str(metadata_path))
    frame_metadata = ["rt", "ms_level", "native_id"]
    baseline, _, _ = run_processing(ProcessingConfig(output_path=tmp_path / "baseline.h5ad", **options, **kwargs,
                                                     resolution=resolution, frame_metadata=frame_metadata))
    next(node for node in graph["nodes"] if node["kind"] == "frames")["parameters"] = {"resolution": resolution}
    next(node for node in graph["nodes"] if node["kind"] == "quantify")["parameters"] = {
        "frame_metadata": frame_metadata, "create_qc": mode == "shared",
    }
    resolutions = []
    extract_peaks = graph_processing.extract_peaks

    def record_resolution(*args, **kwargs):
        resolutions.append(kwargs["resolution_200"])
        return extract_peaks(*args, **kwargs)

    monkeypatch.setattr(graph_processing, "extract_peaks", record_resolution)
    _, output, qc = run_processing(ProcessingConfig(output_path=tmp_path / "graph.h5ad", **options),
                                   workflow=graph, workflow_assets=assets)
    assert (qc is not None and qc.is_file()) == (mode == "shared")
    assert resolutions == [resolution] * {"import_mz": 0, "independent": 2}.get(mode, 1)
    result = CyESIData.read(output)
    np.testing.assert_array_equal(result.var["mz"], baseline.var["mz"])
    np.testing.assert_array_equal(result.X, baseline.X)
    np.testing.assert_array_equal(result.layers["feature_snr"], baseline.layers["feature_snr"])
    pd.testing.assert_frame_equal(result.obs, baseline.obs, check_dtype=False, check_categorical=False)
    assert result.uns["eic_preview"]["source_file"] == path.name
    assert "features" in result.uns["workflow_preview"]
    assert json.loads(result.uns["processing_workflow"])["version"] == 1


def test_cell_first_sums_only_confirmed_frames_and_quantifies_against_full_background(tmp_path):
    path = tmp_path / "events.mzML"
    exp = oms.MSExperiment()
    for i in range(31):
        ref = {13: 24, 14: 80, 15: 28}.get(i, 2)
        target = {13: 34, 14: 105, 15: 41}.get(i, 10 + i % 2)
        exp.addSpectrum(spectrum([200., 210., 220.], [ref, target, 300 if i < 8 else 0], i))
    oms.MzMLFile().store(str(path), exp)
    cfg = ProcessingConfig(str(path), tmp_path / "cells.h5ad", [200.], mz_min=198., mz_max=224.,
                           cell_threshold=3, ms_peak_snr_threshold=0, baseline_window=7, noise_window=11, create_qc=False)
    result, _, _ = run_processing(cfg, workflow=workflow_template("cells"))
    assert result.obs.frame_id.to_list() == [14]
    assert result.obs.cell_keep_reference_snr.to_list() == [1]
    saved = result.uns["summed_spectra"][path.name]
    _, expected = sum_spec(exp, mz_range=(198., 224.), frame_ids={13, 14, 15}).get_peaks()
    np.testing.assert_array_equal(saved["intensity"], expected)
    assert not np.any(np.abs(result.var["mz"] - 220.) < .01)
    index = np.abs(result.var["mz"].to_numpy() - 210.).argmin()
    assert 80. < result.X[0, index] < 105.
    assert result.uns["processing"]["n_frames"] == exp.size()
    assert result.uns["eic_preview"]["reference_columns"].size == 1


def test_native_centroid_eic_uses_stored_peaks_and_falls_back(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from scMM.file import graph_processing
    from scMM.processing_graph import EIC_DEFAULTS

    path = tmp_path / "source.RAW"
    experiment = oms.MSExperiment()
    for scan_number, level in [(101, 1), (102, 2), (104, 1), (105, 1)]:
        spec = spectrum([200.], [50.], scan_number, level=level)
        spec.setMetaValue("thermo_scan_number", scan_number)
        experiment.addSpectrum(spec)
    calls = []

    @contextmanager
    def open_centroids(source):
        assert source == path

        def peaks(scan_number):
            calls.append(scan_number)
            if scan_number == 101:
                # The nearest peak is weaker.
                return np.array([200.0002, 200.0003]), np.array([17., 99.])
            return None

        yield peaks

    monkeypatch.setattr(graph_processing, "open_thermo_centroids", open_centroids)
    config = ProcessingConfig(str(path), tmp_path / "unused.h5ad", [200.], frame_range=(0, 2))
    run = graph_processing.ProcessingRun(config, {}, tmp_path, save_preview=True, metadata=None)
    frames = graph_processing.FrameSource([path], (198., 212.), 35000., True, None)
    axis = graph_processing.MassAxis(np.array([200.]), "reference")
    settings = {**EIC_DEFAULTS, "centroid_match": "nearest", "prominence_ratio": None, "peak_distance": 3}
    run.current_path, run.experiment = path, experiment
    settings["ppm_tol"] = 10.
    baseline = run.eic(frames, axis, "reference", settings, lambda *_: None)
    assert calls == []
    settings["reuse_file_centroids"] = True
    traces = run.eic(frames, axis, "reference", settings, lambda *_: None)
    result = traces.read(path)
    assert calls == [101, 104]
    assert result.index.tolist() == [0, 2]
    assert result.iloc[0, 0] == 17.
    assert result.iloc[1, 0] == baseline.read(path).iloc[1, 0] > 0
    pd.testing.assert_frame_equal(traces.metadata[path], baseline.metadata[path])


def test_eic_editor_saves_native_centroid_option():
    from streamlit.testing.v1 import AppTest

    from scMM.processing_graph import read_workflow

    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()
    app.selectbox(key="workflow_selected").set_value("features").run()
    key = node_widget(app, "features", "reuse_file_centroids")
    assert app.checkbox(key=key).proto.disabled
    app.selectbox(key=node_widget(app, "features", "centroid_match")).set_value("nearest").run()
    assert not app.checkbox(key=key).proto.disabled
    assert not app.checkbox(key=key).value
    app.checkbox(key=key).check().run()
    graph = read_workflow(json.loads(config_json(app.session_state.workflow_graph)))
    assert parameters_file(graph, {})["nodes"]["features"]["parameters"]["reuse_file_centroids"] is True
    method_key = node_widget(app, "features", "extraction_method")
    app.selectbox(key=method_key).set_value("linear").run()
    assert app.checkbox(key=key).proto.disabled
    app.selectbox(key=method_key).set_value("centroid").run()
    assert not app.checkbox(key=key).proto.disabled
    assert app.checkbox(key=key).value
    assert not app.exception


def test_candidate_union_is_used_by_every_file(tmp_path):
    files = [tmp_path / "a.mzML", tmp_path / "b.mzML"]
    acquisition(files[0], drift=0)
    acquisition(files[1], drift=0, extra=True, apex=7)
    config = ProcessingConfig([str(path) for path in files], tmp_path / "union.h5ad", [200.],
                              mz_min=198., mz_max=212., ms_peak_snr_threshold=10, baseline_window=9,
                              noise_window=11, create_qc=False)
    result, _, _ = run_processing(config, workflow=workflow_template("union"))
    assert result.uns["processing"]["mass_axis_source"] == "candidate_union"
    assert set(result.uns["summed_spectra"]) == {"a.mzML", "b.mzML"}
    candidates = result.uns["candidate_mz_union"]
    assert all(np.any(np.abs(candidates - target) < .001) for target in (200., 205., 210.))
    local = result.uns["summed_spectra"]
    assert not np.any(np.abs(local["a.mzML"]["candidate_mz"] - 205.) < .001)
    b_peak = np.argmin(np.abs(result.var["mz"].to_numpy() - 205.))
    assert result.X[0, b_peak] == 0. and result.X[1, b_peak] > 0.


@pytest.mark.parametrize("through_merge", [False, True])
def test_workflow_migrates_legacy_snr_and_uses_multiple_references(tmp_path, through_merge):
    path = tmp_path / "references.mzML"
    acquisition(path, drift=0.)
    config = ProcessingConfig(str(path), tmp_path / "references.h5ad", [], mz_min=198., mz_max=212.,
                              ms_peak_snr_threshold=10., baseline_window=9, noise_window=11, create_qc=False)
    graph = workflow_template("cells")
    graph["parameters"] = {"reference_mz": "210，\n200"}
    if through_merge:
        mass_wire = next(wire for wire in graph["connections"] if wire["source"] == "reference")
        mass_wire["source"] = "copy_masses"
        graph["nodes"].append({"id": "copy_masses", "kind": "merge_mz", "x": 135, "y": 125})
        graph["connections"].append({"source": "reference", "target": "copy_masses", "port": "mz"})
    else:
        next(node for node in graph["nodes"] if node["id"] == "cells")["parameters"] = {"reference_mz": [300.]}
    next(node for node in graph["nodes"] if node["id"] == "output")["parameters"] = {"feature_snr": 5.}
    result, _, _ = run_processing(config, workflow=graph)
    effective = json.loads(result.uns["processing_workflow"])["effective_node_parameters"]
    assert effective["denoise"]["feature_snr"] == 5.
    assert effective["cells"]["reference_snr_threshold"] == 5.
    assert "feature_snr" not in effective["output"]
    assert effective["cells"]["reference_mz"] == [210., 200.]
    assert result.uns["processing"]["reference_mz_requested"] == [210., 200.]
    assert result.uns["eic_preview"]["reference_columns"].size == 2
    assert result.n_obs == 1
    assert np.all(result.layers["feature_snr"][result.X > 0] >= 5.)


def test_canvas_loads_parameter_profile_without_changing_wires():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()
    app.selectbox(key="workflow_template_choice").set_value("cells").run()
    app.button(key="workflow_apply_template").click().run()
    graph = workflow_template("cells")
    assert app.session_state.workflow_graph["connections"] == graph["connections"]
    assert app.session_state.workflow_graph["name"] == graph["name"]
    next(node for node in graph["nodes"] if node["id"] == "reference_eic")["parameters"] = {
        "ppm_tol": 2., "extraction_method": "window", "window_reduction": "gaussian", "gaussian_sigma_fraction": .3,
    }
    next(node for node in graph["nodes"] if node["id"] == "cells")["parameters"] = {"reference_mz": [300.]}
    profile = parameters_file(graph, {"resolution": 48000., "reference_mz": [200., 210.]})
    app.file_uploader(key="workflow_upload_config").set_value(("settings.json", config_json(profile).encode(), "application/json")).run()
    app.button(key="workflow_load_config").click().run()
    assert not app.exception and not app.error
    assert app.number_input(key=node_widget(app, "frames", "resolution")).value == 48000.
    app.selectbox(key="workflow_selected").set_value("reference").run()
    assert app.text_area(key=node_widget(app, "reference", "reference_mz")).value == "200.0, 210.0"
    app.selectbox(key="workflow_selected").set_value("cells").run()
    assert not any(field.key == node_widget(app, "cells", "reference_mz") for field in app.text_area)
    app.button(key=node_widget(app, "cells", "edit_reference")).click().run()
    assert app.selectbox(key="workflow_selected").value == "reference"
    app.text_area(key=node_widget(app, "reference", "reference_mz")).set_value("893.5417，\n874.7863").run()
    assert any(item.value == "已识别 2 个参考离子" for item in app.caption)
    app.selectbox(key="workflow_selected").set_value("cells").run()
    mode = app.selectbox(key=node_widget(app, "cells", "reference_mode"))
    assert mode.options == ["只要检出一个就判定为细胞", "多个均检出"]
    assert mode.value == "union"
    mode.set_value("intersection").run()
    app.selectbox(key="workflow_selected").set_value("denoise").run()
    app.number_input(key=node_widget(app, "denoise", "feature_snr")).set_value(5.25).run()
    app.selectbox(key="workflow_selected").set_value("output").run()
    assert not any(widget.key == node_widget(app, "output", "feature_snr") for widget in app.number_input)
    assert app.session_state.workflow_graph["connections"] == graph["connections"]
    assert app.session_state.workflow_graph["nodes"][2]["parameters"]["ppm_tol"] == 2.
    assert all(panel.label != "公共处理参数" for panel in app.expander)
    app.selectbox(key="workflow_selected").set_value("reference_eic").run()
    assert app.selectbox(key=node_widget(app, "reference_eic", "extraction_method")).value == "window"
    assert app.number_input(key=node_widget(app, "reference_eic", "gaussian_sigma_fraction")).value == .3
    app.selectbox(key="workflow_selected").set_value("features").run()
    assert app.selectbox(key=node_widget(app, "features", "extraction_method")).value == "centroid"
    app.selectbox(key=node_widget(app, "features", "extraction_method")).set_value("linear").run()
    app.selectbox(key="workflow_selected").set_value("reference_eic").run()
    nodes = {node["id"]: node["parameters"] for node in app.session_state.workflow_graph["nodes"]}
    assert nodes["reference_eic"]["extraction_method"] == "window"
    assert nodes["features"]["extraction_method"] == "linear"
    assert nodes["denoise"]["feature_snr"] == 5.25
    assert nodes["cells"]["reference_mode"] == "intersection"
    assert nodes["reference"]["reference_mz"] == "893.5417，\n874.7863"


def test_saved_workflow_reload_uses_new_file_acquisition_and_retains_manual_fields(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from scMM import workflow_ui

    def make_source(name, low, high, resolution):
        path = tmp_path / name
        path.write_text(f"""<mzML><spectrum><cvParam accession="MS:1000511" value="1"/>
        <scanList><scan><cvParam accession="MS:1000800" value="{resolution}"/>
        <scanWindow><cvParam accession="MS:1000501" value="{low}"/>
        <cvParam accession="MS:1000500" value="{high}"/></scanWindow></scan></scanList></spectrum></mzML>""")
        return path

    documents = {}

    def record_config(document):
        serialized = config_json(document)
        documents[document["format"]] = serialized
        return serialized

    monkeypatch.setattr(workflow_ui, "config_json", record_config)
    first = make_source("first.mzML", 80, 1500, 50000)
    second = make_source("second.mzML", 120, 1300, 60000)
    third = make_source("third.mzML", 100, 1600, 75000)
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()
    app.text_input(key="input_path").set_value(str(first)).run()
    app.number_input(key=node_widget(app, "frames", "mz_min")).set_value(90.).run()
    saved = documents["scmm-workflow"]
    assert json.loads(documents["scmm-parameters"])["nodes"]["frames"]["parameters"]["resolution"] == 50000.

    app.text_input(key="input_path").set_value(str(second)).run()
    app.file_uploader(key="workflow_upload_config").set_value(
        ("workflow.json", saved.encode(), "application/json")
    ).run()
    app.button(key="workflow_load_config").click().run()
    assert not app.exception and not app.error
    assert app.number_input(key=node_widget(app, "frames", "resolution")).value == 60000.
    assert app.number_input(key=node_widget(app, "frames", "mz_min")).value == 90.
    assert app.number_input(key=node_widget(app, "frames", "mz_max")).value == 1300.
    app.text_input(key="input_path").set_value(str(third)).run()
    assert app.number_input(key=node_widget(app, "frames", "resolution")).value == 75000.
    assert app.number_input(key=node_widget(app, "frames", "mz_min")).value == 90.
    assert app.number_input(key=node_widget(app, "frames", "mz_max")).value == 1600.


def test_cycle_and_wrong_port_are_rejected():
    graph = workflow_template()
    graph["connections"].append({"source": "cells", "target": "spectrum", "port": "cells"})
    with pytest.raises(ValueError, match="cycle"):
        execution_order(graph)
    graph["connections"][-1]["source"] = "candidates"
    with pytest.raises(ValueError, match="Invalid connection"):
        execution_order(graph)


@pytest.mark.parametrize(("configured", "template"), [
    ("批量文件 / 文件夹：统一质量轴（先累加所有文件，再用共同 m/z 特征提取）", "all"),
    ("批量文件 / 文件夹：独立质量轴（每个文件单独寻峰，再按 ppm 合并并保留特有峰）", "independent"),
    ("批量目录：独立质量轴（每个文件单独寻峰，再按 ppm 合并并保留特有峰）", "independent"),
])
def test_legacy_batch_default_selects_equivalent_workflow(monkeypatch, configured, template):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("scMM.webapp._ui_config",
                        lambda: {"parameters": {"data.input_mode": {"default": configured}}})
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=30).run()
    assert not app.exception
    assert app.radio(key="data_input_mode_widget").value == "批量文件 / 文件夹"
    assert app.selectbox(key="workflow_template_choice").value == template
    assert app.session_state.workflow_graph["name"] == workflow_template(template)["name"]


def test_running_workflow_preserves_data_import_settings(tmp_path, monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    def process(config, **kwargs):
        data = CyESIData(X=np.ones((1, 1)))
        return data, Path(config.output_path), None

    monkeypatch.setattr("scMM.workflows.run_processing", process)
    app = AppTest.from_file(Path(__file__).parents[1] / "scMM" / "webapp.py", default_timeout=30).run()
    mode = app.radio(key="data_input_mode_widget")
    mode.set_value(mode.options[1]).run()
    input_path = str(tmp_path / "input.mzML")
    output_path = str(tmp_path / "processed.h5ad")
    app.text_input(key="input_path").set_value(input_path).run()
    app.text_input(key="processing_output_path").set_value(output_path).run()
    app.selectbox(key="workflow_template_choice").set_value("cells").run()
    app.button(key="workflow_apply_template").click().run()
    app.selectbox(key="workflow_selected").set_value("output").run()
    app.checkbox(key=node_widget(app, "output", "create_qc")).uncheck().run()
    next(button for button in app.button if button.label == "开始峰提取").click().run()
    assert not app.exception
    assert app.text_input(key="input_path").value == input_path
    assert app.text_input(key="processing_output_path").value == output_path
    assert app.checkbox(key=node_widget(app, "output", "create_qc")).value is False
    assert app.session_state.workflow_graph["name"] == workflow_template("cells")["name"]
