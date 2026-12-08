import json

import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from scMM.file.data import CyESIData
from scMM.file.io import sum_spec
from scMM.processing_graph import WORKFLOW_TEMPLATES, config_json, execution_order, parameters_file, workflow_template
from scMM.workflows import ProcessingConfig, run_processing
from test_lockmass_eic import acquisition, spectrum


def node_widget(app, node, field):
    revision = f"{app.session_state.workflow_acquisition_revision}_" if field in {"mz_min", "mz_max", "resolution"} else ""
    return f"workflow_node_{app.session_state.workflow_generation}_{node}_{revision}{field}"


def mz_workflow():
    graph = workflow_template("all")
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
    for node in graph["nodes"]:
        if node["kind"] == "eic":
            node["parameters"].update(centroid_match="legacy_max", reuse_file_centroids=False)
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



@pytest.mark.parametrize(("eic_settings", "workers"), [
    ({}, 3),
    ({"centroid_match": "nearest", "centroid_intensity_mode": "sum"}, 3),
    ({"extraction_method": "window", "window_reduction": "gaussian"}, 0),
    ({"extraction_method": "linear"}, 3),
])
def test_parallel_nodes_keep_serial_spectra_and_quantification(tmp_path, eic_settings, workers):
    from scMM.util.parallel import worker_count

    path = tmp_path / "source.mzML"
    acquisition(path, drift=8, extra=True)
    graph = workflow_template("cells")
    for node in graph["nodes"]:
        if node["id"] == "features":
            node["parameters"] = eic_settings
    options = dict(reference_mz=[200.], mz_min=198., mz_max=212., ppm_tol=5, ms_peak_snr_threshold=0.,
                   feature_snr=0., cell_threshold=3., baseline_window=9, noise_window=11, create_qc=False,
                   lockmass={"mz": [150.]}, feature_block_size=1, frame_metadata=["rt", "native_id"])
    serial, _, _ = run_processing(ProcessingConfig(str(path), tmp_path / "serial.h5ad", **options), workflow=graph)
    parallel, _, _ = run_processing(ProcessingConfig(str(path), tmp_path / "parallel.h5ad", parallel_workers=workers,
                                                     **options), workflow=graph)
    assert parallel.uns["processing"]["parallel_workers"] == worker_count(workers)
    np.testing.assert_array_equal(serial.var["mz"], parallel.var["mz"])
    pd.testing.assert_frame_equal(serial.obs, parallel.obs)
    np.testing.assert_array_equal(serial.X, parallel.X)
    np.testing.assert_array_equal(serial.layers["feature_snr"], parallel.layers["feature_snr"])
    np.testing.assert_allclose(serial.uns["summed_spectra"][path.name]["intensity"],
                               parallel.uns["summed_spectra"][path.name]["intensity"], rtol=2e-7)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(("rule", "expected"), [("nearest", 17.), ("legacy_max", 99.)])
def test_native_centroid_eic_uses_stored_peaks_and_falls_back(tmp_path, monkeypatch, workers, rule, expected):
    from contextlib import contextmanager

    from scMM.file import graph_processing
    from scMM.file import eic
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
                # The nearest peak is weaker. Lockmass shifts it to the target.
                return np.array([200.002, 200.003]), np.array([17., 99.])
            return None

        yield peaks

    monkeypatch.setattr(eic, "open_thermo_centroids", open_centroids)
    config = ProcessingConfig(str(path), tmp_path / "unused.h5ad", [200.], parallel_workers=workers)
    run = graph_processing.ProcessingRun(config, {}, tmp_path, save_preview=False, metadata=None)
    frames = graph_processing.FrameSource([path], (198., 212.), 35000., True, None)
    axis = graph_processing.MassAxis(np.array([200.]), "reference")
    settings = {**EIC_DEFAULTS, "centroid_match": rule, "prominence_ratio": None, "peak_distance": 3}
    traces = graph_processing.Traces(axis, {}, {}, 10., frames, settings)
    selection = {"frame_range": (0, 2), "lockmass_factors": {0: 1.00001}, "collect_tic": True}
    baseline, baseline_meta = run._align_eic(path, experiment, axis, traces, **selection)
    assert calls == []
    settings["reuse_file_centroids"] = True
    result, metadata = run._align_eic(path, experiment, axis, traces, **selection)
    assert calls == [101, 104]
    assert result.index.tolist() == [0, 2]
    assert result.iloc[0, 0] == expected
    assert result.iloc[1, 0] == baseline.iloc[1, 0] > 0
    pd.testing.assert_frame_equal(metadata, baseline_meta)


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
    assert app.selectbox(key="workflow_template_choice").value == "cells"
    assert app.session_state.workflow_graph["name"] == "先找细胞，再提特征"
    app.selectbox(key="workflow_selected").set_value("features").run()
    key = node_widget(app, "features", "reuse_file_centroids")
    rule_key = node_widget(app, "features", "centroid_match")
    assert app.selectbox(key=rule_key).value == "nearest"
    assert not app.checkbox(key=key).proto.disabled
    assert app.checkbox(key=key).value
    app.selectbox(key=rule_key).set_value("legacy_max").run()
    assert not app.checkbox(key=key).proto.disabled
    app.checkbox(key=key).uncheck().run()
    assert not app.checkbox(key=key).value
    app.checkbox(key=key).check().run()
    graph = read_workflow(json.loads(config_json(app.session_state.workflow_graph)))
    settings = parameters_file(graph, {})["nodes"]["features"]["parameters"]
    assert settings["reuse_file_centroids"] is True
    assert settings["centroid_match"] == "legacy_max"
    method_key = node_widget(app, "features", "extraction_method")
    app.selectbox(key=method_key).set_value("linear").run()
    assert app.checkbox(key=key).proto.disabled
    app.selectbox(key=method_key).set_value("centroid").run()
    assert not app.checkbox(key=key).proto.disabled
    assert app.checkbox(key=key).value
    assert not app.exception


@pytest.mark.parametrize("template", WORKFLOW_TEMPLATES)
def test_workflow_presets_reuse_stored_centroids(template):
    graph = workflow_template(template)
    nodes = [node for node in graph["nodes"] if node["kind"] == "eic"]
    assert nodes
    for node in nodes:
        assert node["parameters"]["extraction_method"] == "centroid"
        assert node["parameters"]["centroid_match"] == "nearest"
        assert node["parameters"]["reuse_file_centroids"] is True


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


def test_candidate_union_accepts_three_peak_pick_outputs(tmp_path):
    files = [tmp_path / f"{name}.mzML" for name in "abc"]
    acquisition(files[0], drift=0)
    acquisition(files[1], drift=0, extra=True, apex=7)
    acquisition(files[2], drift=0, local_mz=211., apex=14)
    graph = workflow_template("union")
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] not in {"spectrum", "candidates"}]
    graph["connections"] = [wire for wire in graph["connections"] if wire["source"] not in {"spectrum", "candidates"}
                            and wire["target"] not in {"spectrum", "candidates"}]
    for i, path in enumerate(files, 1):
        frames, spectra, picks = f"frames{i}", f"spectra{i}", f"picks{i}"
        for key, kind, params in [
            (frames, "frames", {"files": [str(path)]}),
            (spectra, "sum_spectra" if i == 2 else "sum_file_spectra", {}),
            (picks, "pick_mz", {}),
        ]:
            graph["nodes"].append({"id": key, "kind": kind, "parameters": params, "x": i * 100, "y": 10})
        for src, dst, port in [
            (frames, spectra, "frames"), (spectra, picks, "spectrum"),
            (picks, "mass_union", "mz" if i == 1 else f"mz_{i}"),
        ]:
            graph["connections"].append({"source": src, "target": dst, "port": port})
    config = ProcessingConfig([str(path) for path in files], tmp_path / "candidates.h5ad", [200.],
                              mz_min=198., mz_max=212., ms_peak_snr_threshold=10, baseline_window=9,
                              noise_window=11, create_qc=False)
    _, output, _ = run_processing(config, workflow=graph)
    result = CyESIData.read(output)
    candidates = result.uns["candidate_mz_union"]
    for mass in (200., 205., 210., 211.):
        assert np.any(np.abs(candidates - mass) < .001)
        assert np.any(np.abs(result.var["mz"] - mass) < .001)
    spectra = result.uns["summed_spectra"]
    assert set(spectra) == {"a.mzML", "Workflow · spectra2", "c.mzML"}
    branch = spectra["Workflow · spectra2"]
    assert len(branch["mz"]) > len(result.uns["workflow_preview"]["spectra2"]["mz"])
    assert np.any(np.abs(branch["candidate_mz"] - 205.) < .001)
    assert result.obs.source_file.astype(str).to_list() == [path.name for path in files]
    graph["connections"] = [wire for wire in graph["connections"]
                            if (wire["target"], wire["port"]) != ("mass_union", "mz")]
    assert next(inputs for node, inputs in execution_order(graph) if node["id"] == "mass_union") == {
        "mz_2": "picks2", "mz_3": "picks3",
    }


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


def test_canvas_migrates_reference_profile_and_keeps_other_wires():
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
    assert app.number_input(key=node_widget(app, "reference", "reference_mz")).value == 200.
    app.selectbox(key="workflow_selected").set_value("reference_ref2").run()
    assert app.number_input(key=node_widget(app, "reference_ref2", "reference_mz")).value == 210.
    app.selectbox(key="workflow_selected").set_value("cells").run()
    assert not any(field.key == node_widget(app, "cells", "reference_mz") for field in app.text_area)
    app.button(key=node_widget(app, "cells", "edit_reference")).click().run()
    assert app.selectbox(key="workflow_selected").value == "reference"
    app.number_input(key=node_widget(app, "reference", "reference_mz")).set_value(893.5417).run()
    app.selectbox(key="workflow_selected").set_value("reference_ref2").run()
    app.number_input(key=node_widget(app, "reference_ref2", "reference_mz")).set_value(874.7863).run()
    app.selectbox(key="workflow_selected").set_value("cells").run()
    mode = app.selectbox(key=node_widget(app, "cells", "reference_mode"))
    assert mode.options == ["只要检出一个就判定为细胞", "多个均检出"]
    assert mode.value == "union"
    mode.set_value("intersection").run()
    app.selectbox(key="workflow_selected").set_value("denoise").run()
    app.number_input(key=node_widget(app, "denoise", "feature_snr")).set_value(5.25).run()
    app.selectbox(key="workflow_selected").set_value("output").run()
    assert not any(widget.key == node_widget(app, "output", "feature_snr") for widget in app.number_input)
    actual = app.session_state.workflow_graph["connections"]
    assert [wire for wire in actual if wire["source"] not in {"reference", "reference_targets", "reference_ref2"}] == [
        wire for wire in graph["connections"] if wire["source"] != "reference"]
    assert {"source": "reference_targets", "target": "reference_eic", "port": "mz"} in actual
    assert app.session_state.workflow_graph["nodes"][2]["parameters"]["ppm_tol"] == 2.
    assert all(panel.label not in {"公共处理参数", "编辑处理流程"} for panel in app.expander)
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
    assert nodes["reference"]["reference_mz"] == 893.5417
    assert nodes["reference_ref2"]["reference_mz"] == 874.7863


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
    graph = workflow_template("all")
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
        assert config.parallel_workers == 0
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
    assert not app.checkbox(key="data_parallel_enabled").value
    app.checkbox(key="data_parallel_enabled").check().run()
    assert app.number_input(key="data_parallel_workers").value >= 1
    app.checkbox(key="data_parallel_auto").check().run()
    next(button for button in app.button if button.label == "开始峰提取").click().run()
    assert not app.exception
    assert app.text_input(key="input_path").value == input_path
    assert app.text_input(key="processing_output_path").value == output_path
    assert app.checkbox(key=node_widget(app, "output", "create_qc")).value is False
    assert app.session_state.workflow_graph["name"] == workflow_template("cells")["name"]


@pytest.mark.parametrize(("operator", "expected"), [("AND", ["a.mzML"]), ("OR", ["a.mzML", "b.mzML", "c.mzML"])])
def test_cell_logic_combines_windows_by_source_and_original_frame(tmp_path, operator, expected):
    a, b, c = paths = [tmp_path / f"{name}.mzML" for name in "abc"]
    for path in paths:
        exp = oms.MSExperiment()
        for i in range(31):
            left = {13: 24, 14: 80, 15: 28}.get(i, 2)
            right = {14: 24, 15: 70, 16: 25}.get(i, 2)
            exp.addSpectrum(spectrum([200., 210., 220.], [left, right, max(left, right) * 2], i))
            exp.addSpectrum(spectrum([200.], [1000], i + .5, level=2))
        oms.MzMLFile().store(str(path), exp)

    graph = workflow_template("cells")
    for key, kind, params in [
        ("left_frames", "frames", {"files": [str(a), str(b)]}),
        ("right_frames", "frames", {"files": [str(a), str(c)]}),
        ("right_ref", "reference_mz", {"reference_mz": 210.}),
        ("right_eic", "eic", {}),
        ("right_cells", "cells", {"reference_snr_threshold": 1.}),
        ("logic", "cell_logic", {"logic_operation": operator}),
    ]:
        graph["nodes"].append({"id": key, "kind": kind, "parameters": params, "x": 10, "y": 10})
    for wire in graph["connections"]:
        if wire["source"] == "cells":
            wire["source"] = "logic"
        if wire["source"] == "frames" and wire["target"] == "reference_eic":
            wire["source"] = "left_frames"
    for src, dst, port in [
        ("right_frames", "right_eic", "frames"), ("right_ref", "right_eic", "mz"),
        ("right_eic", "right_cells", "eic"), ("cells", "logic", "a"), ("right_cells", "logic", "b"),
    ]:
        graph["connections"].append({"source": src, "target": dst, "port": port})
    config = ProcessingConfig([str(path) for path in paths], tmp_path / "logic.h5ad", [200.],
                              mz_min=198., mz_max=224., cell_threshold=3, ms_peak_snr_threshold=0.,
                              baseline_window=7, noise_window=11, feature_snr=0., create_qc=False)
    _, output, _ = run_processing(config, workflow=graph)
    result = CyESIData.read(output)
    assert result.obs.source_file.astype(str).to_list() == expected
    assert result.obs.frame_id.iloc[0] in [28, 30]
    assert result.obs.frame_id.mod(2).eq(0).all()
    assert result.obs.cell_keep_reference_snr.eq(1).all()
    preview = result.uns["eic_preview"]
    assert preview["frame_id"][preview["cell_window"]].tolist() == (
        [28, 30] if operator == "AND" else [26, 28, 30, 32])
    assert result.uns["cell_window_logic"]["operator"] == operator
    assert result.obs["reference_peak_frame_id_200_a"].iloc[0] == 28
    assert result.obs["reference_peak_frame_id_210_b"].iloc[0] == 30
    frames = [2] if operator == "AND" else [4, 3, 3]
    assert result.obs["cell_window_frames"].tolist() == frames
    np.testing.assert_allclose(result.obs["cell_window_duration_s"], frames)
    widths = result.obs[["reference_peak_fwhm_s_200_a", "reference_peak_fwhm_s_210_b"]]
    assert widths.notna().sum(axis=1).tolist() == ([2] if operator == "AND" else [2, 1, 1])
    np.testing.assert_allclose(result.obs["cell_peak_fwhm_s"], widths.median(axis=1))


def test_target_mass_operations_keep_scope_and_limit_group_span():
    from pathlib import Path
    from scMM.file.graph_processing import MassAxis, _merge_mass_axes

    def axis(*mz):
        return MassAxis(np.asarray(mz), "uploaded_mz_list")

    a, b = Path("a.mzML"), Path("b.mzML")
    result = _merge_mass_axes([{a: axis(200., 205.), b: axis(210.)}, axis(200.001, 210.001),
                               {a: axis(200.0015), b: axis(215.)}], "OR", 10.)
    np.testing.assert_allclose(result[a].mz, [200.001, 205., 210.001])
    np.testing.assert_allclose(result[b].mz, [200.001, 210.0005, 215.])
    intersection = _merge_mass_axes([{a: axis(200., 205.), b: axis(210.)}, axis(200.001), {a: axis(200.0015)}],
                                    "AND", 10.)
    assert list(intersection) == [a]
    np.testing.assert_allclose(intersection[a].mz, [200.001])
    with pytest.raises(ValueError, match="returned no masses"):
        _merge_mass_axes([axis(200.), axis(200.0015), axis(200.003)], "AND", 10.)
    split = _merge_mass_axes([axis(200., 200.0005), axis(200.0001)], "OR", 10.)
    np.testing.assert_allclose(split.mz, [200.00005, 200.0005])
    closest = _merge_mass_axes([axis(200., 200.001), axis(200.0002), axis(200.0015)], "AND", 10.)
    np.testing.assert_allclose(closest.mz, [200.0002])


def test_target_mass_expression_preserves_members_and_file_scope():
    from pathlib import Path
    from scMM.file.graph_processing import MassAxis, _merge_mass_expression
    from scMM.processing_graph import parse_mass_expression

    def axis(*mz):
        return MassAxis(np.asarray(mz), "uploaded_mz_list")

    first, second = Path("a.mzML"), Path("b.mzML")
    inputs = {
        "mz_1": axis(100., 200., 300.), "mz_2": axis(100.0008, 205., 300.001),
        "mz_3": {first: axis(100.0017, 205.), second: axis(200.)}, "mz_4": axis(100., 300., 400.),
    }
    result, excluded = _merge_mass_expression(inputs, "(A OR B) EXCEPT C", 10., [first, second])
    np.testing.assert_allclose(result[first].mz, [200., 300.0005])
    np.testing.assert_allclose(result[second].mz, [100.0004, 205., 300.0005])
    assert excluded == 3

    result, excluded = _merge_mass_expression(inputs, "(A AND D) EXCEPT (B AND C)", 10., [first, second])
    np.testing.assert_allclose(result[first].mz, [300.])
    np.testing.assert_allclose(result[second].mz, [100., 300.])
    assert excluded == 1
    with pytest.raises(ValueError, match="disconnected.*E"):
        parse_mass_expression("A AND E", inputs)
    with pytest.raises(ValueError, match="Close every group"):
        parse_mass_expression("(A OR B", inputs)


def test_target_mass_expression_reaches_h5ad_and_workflow_settings(tmp_path):
    from scMM.processing_graph import feature_eic_settings, read_workflow

    path = tmp_path / "sample.mzML"
    acquisition(path, drift=0., extra=True)
    graph = mz_workflow()
    graph["connections"] = [wire for wire in graph["connections"]
                            if (wire["source"], wire["target"]) != ("candidates", "features")]
    for key, kind, settings in [
        ("extra", "import_mz", {}), ("excluded", "import_mz", {}),
        ("target_logic", "target_merge", {"mass_expression": "(A OR B) EXCEPT C"}),
    ]:
        graph["nodes"].append({"id": key, "kind": kind, "x": 100, "y": 100, "parameters": settings})
    for source, target, port in [("candidates", "target_logic", "mz_1"), ("extra", "target_logic", "mz_2"),
                                 ("excluded", "target_logic", "mz_3"), ("target_logic", "features", "mz")]:
        graph["connections"].append({"source": source, "target": target, "port": port})
    next(node for node in graph["nodes"] if node["id"] == "features")["parameters"].update(
        extraction_method="window", window_reduction="max", ppm_tol=6.)
    graph = read_workflow(json.loads(config_json(graph)))
    config = ProcessingConfig(str(path), tmp_path / "result.h5ad", [200.], mz_min=198., mz_max=212.,
                              cell_threshold=3., feature_snr=0., baseline_window=9, noise_window=11, create_qc=False)
    _, output, _ = run_processing(config, workflow=graph, workflow_assets={
        "candidates": b"mz\n200\n210\n", "extra": b"mz\n205\n", "excluded": b"mz\n205\n",
    })
    result = CyESIData.read(output)
    np.testing.assert_array_equal(result.var["mz"], [200., 210.])
    stored = json.loads(result.uns["processing_workflow"])
    assert next(node for node in stored["nodes"] if node["id"] == "target_logic")["parameters"]["mass_expression"] == "(A OR B) EXCEPT C"
    eic, _ = feature_eic_settings(stored)
    assert (eic["extraction_method"], eic["window_reduction"], eic["ppm_tol"]) == ("window", "max", 6.)


def test_frame_node_selects_files_from_an_imported_folder(tmp_path):
    from streamlit.testing.v1 import AppTest

    folder = tmp_path / "input"
    folder.mkdir()
    paths = [folder / f"{name}.mzML" for name in ("a", "b")]
    for path in paths:
        path.write_text("<mzML/>")
    files = [str(path) for path in paths]
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=30).run()
    app.radio(key="data_input_mode_widget").set_value("批量文件 / 文件夹").run()
    app.text_area(key="input_path").set_value(str(folder)).run()
    key = f"workflow_node_{app.session_state.workflow_generation}_frames"
    assert app.checkbox(key=f"{key}_all_files").value
    app.checkbox(key=f"{key}_all_files").uncheck().run()
    assert app.multiselect(key=f"{key}_files").value == files
    app.multiselect(key=f"{key}_files").set_value(files[1:]).run()
    graph = app.session_state.workflow_graph
    assert next(node["parameters"]["files"] for node in graph["nodes"] if node["id"] == "frames") == files[1:]
    assert not app.exception


def test_reference_height_editor_persists_adaptive_settings():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=30).run()
    app.radio[0].set_value(app.radio[0].options[1]).run()
    app.selectbox(key="workflow_selected").set_value("cells").run()
    key = f"workflow_node_{app.session_state.workflow_generation}_cells"
    assert app.selectbox(key=f"{key}_height_mode").value == "off"
    app.selectbox(key=f"{key}_height_mode").set_value("auto").run()
    app.number_input(key=f"{key}_height").set_value(150000.).run()
    app.text_area(key=f"{key}_height_intervals").set_value("0-0.8").run()
    app.text_area(key=f"{key}_height_overrides").set_value("734.5929 = 100000").run()
    graph = app.session_state.workflow_graph
    settings = parameters_file(graph, {})["nodes"]["cells"]["parameters"]["reference_height"]
    assert settings == {"mode": "auto", "height": 150000., "overrides": "734.5929 = 100000",
                        "blank_files": "", "background_minutes": "0-0.8"}
    assert not app.exception and not app.error


@pytest.mark.parametrize(("mode", "confirmed"), [("union", [True, True, False]), ("intersection", [False, True, False])])
def test_reference_height_uses_baseline_corrected_apex_per_ion(mode, confirmed):
    from scMM.util.peak import detect_cell_windows

    eic = pd.DataFrame(np.full((61, 2), 5., dtype=np.float32), columns=[200., 210.])
    eic.iloc[10] = [30., 25.]
    eic.iloc[25] = [85., 55.]
    eic.iloc[40] = [43., 18.]
    result = detect_cell_windows(eic, [200., 210.], reference_mode=mode, baseline_window=11,
                                 cell_signal_threshold=3, reference_snr_threshold=0, reference_min_height=[40., 15.])
    assert result["reference_confirmed_before_height"].tolist() == [True, True, True]
    assert result["reference_confirmed"].tolist() == confirmed


@pytest.mark.parametrize("source", ["manual", "blank", "interval", "fallback"])
def test_workflow_calibrates_and_records_reference_height(tmp_path, source):
    def write(path, intensities):
        exp = oms.MSExperiment()
        for i, height in enumerate(intensities):
            exp.addSpectrum(spectrum([200., 210.], [height, height * 2], i))
        oms.MzMLFile().store(str(path), exp)

    raw, blank = tmp_path / "sample.mzML", tmp_path / "blank.mzML"
    heights = np.full(950, 2.)
    heights[900], heights[920] = 45., 120.
    if source == "interval":
        heights[:880] = 20.
        heights[2:880:4] += 60.
    write(raw, heights)
    if source == "blank":
        background = np.full(850, 2.)
        background[2::4] += 60.
        write(blank, background)
    graph = workflow_template("cells")
    cell = next(node for node in graph["nodes"] if node["id"] == "cells")
    cell["parameters"]["reference_height"] = {
        "mode": "manual" if source == "manual" else "auto",
        "height": 80. if source in {"manual", "fallback"} else None,
        "blank_files": str(blank) if source == "blank" else "",
        "background_minutes": "0-14" if source == "interval" else "",
    }
    config = ProcessingConfig(str(raw), str(tmp_path / "process.h5ad"), [200.],
                              mz_min=198., mz_max=212., cell_threshold=6, reference_snr_threshold=0.,
                              feature_snr=0., ms_peak_snr_threshold=0., baseline_window=9, noise_window=11,
                              create_qc=False)
    _, output, _ = run_processing(config, workflow=graph)
    result = CyESIData.read(output)
    qc = result.uns["workflow_preview"]["cells"]["reference_height_qc"]["0"]
    assert (qc["before"], qc["after"]) == (2, 1)
    assert qc["references"]["0"]["source"] == source
    expected = 60. if source in {"blank", "interval"} else 80.
    assert qc["references"]["0"]["minimum"] == pytest.approx(expected, rel=0.01)
    assert result.obs.frame_id.to_list() == [920]
    if source in {"blank", "interval"}:
        assert qc["references"]["0"][f"{source}_pulses"] >= 200
