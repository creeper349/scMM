import csv
from dataclasses import replace
from io import BytesIO, StringIO
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd
import pytest

from scMM.file import prm


def _settings(**changes):
    settings = prm.PRMSettings("q_exactive_hf", "Positive", 30000, 200000, 100, 1., 0.,
                               "Normalized", (30.,), 1, "Centroid", 10., False)
    return replace(settings, **changes)


def _targets():
    return pd.DataFrame([{"feature_id": "f1", "name": "A, B", "mz": 760.5847219,
                          "charge": 1, "start": 1.25, "stop": 2.5}])


def test_prm_targets_use_current_isotope_flags_and_acquired_msms():
    table = pd.DataFrame([
        ("a", 760.5847, "candidate 1", False, False, False, "MS1"),
        ("a", 760.5847, "selected candidate", False, False, True, "MS1"),
        ("b", 874.123, "unmatched", True, False, False, "unmatched"),
        ("c", 880., "isotope", False, False, False, "MS1"),
        ("d", 900., "filtered", False, False, False, "filtered"),
    ], columns=["feature_id", "observed_mz", "name", "has_msms", "is_isotope", "accepted", "match_level"])
    flags = pd.Series([False, False, True], index=["a", "b", "c"])
    selected = prm.annotation_targets(table, flags)
    assert selected.feature_id.tolist() == ["a"]
    assert selected.name.tolist() == ["selected candidate"]
    assert selected.mz.tolist() == [760.5847]
    all_targets = prm.annotation_targets(table, flags, missing_msms=False, exclude_isotopes=False)
    assert all_targets.feature_id.tolist() == ["a", "b", "c"]


def test_prm_download_matches_instrument_fields_and_timing():
    with ZipFile(BytesIO(prm.export_prm(_settings(), _targets()))) as bundle:
        ion = next(csv.DictReader(StringIO(bundle.read("targets.csv").decode())))
        assert ion["Mass [m/z]"] == "760.58472"
        assert ion["Compound"] == "f1 - A, B"
        assert ion["NCE"] == "30"
        assert ion["Start [min]"] == ion["End [min]"] == ""
        assert ion["Formula [M]"] == ion["Species"] == ""
        assert b"AGC" not in bundle.read("targets.csv")
    settings = _settings(model="exploris_120", agc=100, scheduled=True, hcd=(10., 20., 30., 40., 50.))
    with ZipFile(BytesIO(prm.export_prm(settings, _targets()))) as bundle:
        ion = next(csv.DictReader(StringIO(bundle.read("targets.csv").decode())))
        assert ion["m/z"] == "760.584722"
        assert ion["t start (min)"] == "1.2500" and ion["t stop (min)"] == "2.5000"
        assert b'"hcd_unit": "NCE"' in bundle.read("acquisition_parameters.json")
    with pytest.raises(ValueError, match="HCD"):
        prm.validate_method(replace(_settings(), hcd=settings.hcd), _targets())
    with pytest.raises(ValueError, match="隔离窗口"):
        prm.validate_method(replace(settings, isolation=25.), _targets())
    with pytest.raises(ValueError, match="采集时间"):
        prm.validate_method(replace(settings, runtime=2.), _targets())
    with pytest.raises(ValueError, match="前体"):
        prm.validate_method(settings, _targets().assign(mz=2200.))


@pytest.mark.parametrize("model", ["q_exactive", "q_exactive_hf", "q_exactive_hfx"])
def test_q_exactive_prm_uses_discrete_absolute_agc(model):
    settings = _settings(model=model, resolution=prm.INSTRUMENTS[model].resolutions[0])
    with ZipFile(BytesIO(prm.export_prm(settings, _targets()))) as bundle:
        parameters = json.loads(bundle.read("acquisition_parameters.json"))
        assert (parameters["agc_mode"], parameters["agc"], parameters["agc_unit"]) == ("Absolute", 200000, "ions")
    for unsupported in (None, 110000, 3000):
        with pytest.raises(ValueError, match="AGC"):
            prm.validate_method(replace(settings, agc=unsupported), _targets())


@pytest.mark.parametrize("model", ["exploris_120", "exploris_240", "exploris_480"])
def test_exploris_tms2_exports_standard_or_normalized_agc(model):
    settings = _settings(model=model, agc=None)
    for agc, mode, unit in [(None, "Standard", None), (.001, "Custom", "%"), (3000., "Custom", "%")]:
        with ZipFile(BytesIO(prm.export_prm(replace(settings, agc=agc), _targets()))) as bundle:
            parameters = json.loads(bundle.read("acquisition_parameters.json"))
            assert (parameters["agc_mode"], parameters["agc"], parameters["agc_unit"]) == (mode, agc, unit)
    for unsupported in (0., 3000.001, 100000.):
        with pytest.raises(ValueError, match="AGC"):
            prm.validate_method(replace(settings, agc=unsupported), _targets())


def test_exploris_native_package_edits_template_and_requires_vendor_validation(monkeypatch):
    settings = _settings(model="exploris_480", agc=100, hcd=(20., 30., 40.), scheduled=True)
    monkeypatch.setattr(prm.shutil, "which", lambda _: "XmlMethodChanger.exe")
    calls = []

    def vendor(args, **opts):
        calls.append(args)
        if args[1] == "--validate":
            assert Path(args[2]).read_bytes() == b"vendor method"
            return SimpleNamespace(returncode=0, stdout=b"No Validation Errors Detected", stderr=b"")
        assert Path(args[2]).read_bytes() == b"template"
        xml = ET.parse(args[4]).getroot()
        scan = xml.find("./Modification/Experiment[@ExperimentIndex='2']/TMSnScan")
        assert scan.findtext("OrbitrapResolution") == "R30K"
        assert scan.find("AgcTarget") is None
        assert scan.findtext("CollisionEnergies") == "20,30,40"
        assert scan.findtext("MassList/MassListRecord/EndTime") == "2.5000"
        assert scan.find("MassList").attrib == {"Append": "false", "TimeMode": "StartEndTime"}
        Path(args[6]).write_bytes(b"vendor method")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(prm.subprocess, "run", vendor)
    assert prm.build_exploris_method(b"template", settings, _targets(), 2, "4.4") == b"vendor method"
    assert len(calls) == 2 and calls[0][-2:] == ["--model=OrbitrapExploris480", "--version=4.4"]


def test_prm_dialog_updates_model_limits_and_offers_export():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string('''
import pandas as pd
from scMM.prm_ui import prm_dialog
import streamlit as st
rows = pd.DataFrame([dict(feature_id="a", observed_mz=760.5847, name="A", accepted=True,
                          match_level="MS1", is_isotope=False, has_msms=False)])
prm_dialog(st, {"table": rows}, None)
''').run()
    assert not app.exception
    assert app.number_input(key="ann_prm_it_q_exactive").proto.max == 3000
    assert "17500" in app.selectbox(key="ann_prm_resolution_q_exactive").options
    agc_choices = app.selectbox(key="ann_prm_agc_q_exactive").options
    assert agc_choices == ["20000", "50000", "100000", "200000", "500000", "1000000", "3000000", "5000000"]
    assert app.get("download_button")
    app.selectbox(key="ann_prm_model").set_value("exploris_120").run()
    assert not app.exception
    assert app.number_input(key="ann_prm_it_exploris_120").proto.max == 1000
    assert app.number_input(key="ann_prm_isolation_exploris_120").proto.max == 20
    assert "17500" not in app.selectbox(key="ann_prm_resolution_exploris_120").options
    assert app.selectbox(key="ann_prm_agc_mode_exploris_120").value == "Standard"
    assert all(field.key != "ann_prm_agc_exploris_120" for field in app.number_input)
    app.selectbox(key="ann_prm_agc_mode_exploris_120").set_value("Custom").run()
    custom = app.number_input(key="ann_prm_agc_exploris_120")
    assert (custom.proto.min, custom.proto.max, custom.value) == (.001, 3000., 100.)
    assert not app.exception and app.get("download_button")
    app.selectbox(key="ann_prm_model").set_value("exploris_480").run()
    assert not app.exception
    assert app.number_input(key="ann_prm_isolation_exploris_480").proto.max == 2000
    assert "480000" in app.selectbox(key="ann_prm_resolution_exploris_480").options
    assert app.get("download_button")
    app.checkbox(key="ann_prm_preselect").uncheck().run()
    assert not app.get("download_button")
    assert any("请选择至少一个采集离子" in message.value for message in app.info)
    editor = app.dataframe[0]
    states = app._tree.get_widget_states()
    edit = next((state for state in states.widgets if state.id == editor.proto.id), None)
    if edit is None:
        edit = states.widgets.add()
        edit.id = editor.proto.id
    edit.string_value = json.dumps({"edited_rows": {"0": {"collect": True}}, "added_rows": [], "deleted_rows": []})
    app._run(widget_state=states)
    assert not app.exception and app.get("download_button")
