import numpy as np
import pyopenms as oms
import pytest
from scipy import sparse

from scMM.eic_ui import eic_figure
from scMM.file.data import CyESIData
from scMM.file.eic import eic_trace
from scMM.file.io import align_frame, sum_spec
from scMM.file.lockmass import LockMassConfig, correction_factors, fit_lockmass


def spectrum(masses, heights, rt, *, ppm=0, centroid=False, level=1, polarity=1):
    mass = np.asarray(masses, dtype=float) * (1 + np.asarray(ppm) * 1e-6)
    order = np.argsort(mass)
    mass, height = mass[order], np.asarray(heights, dtype=float)[order]
    spec = oms.MSSpectrum()
    spec.setRT(rt)
    spec.setMSLevel(level)
    spec.setType(oms.SpectrumSettings.SpectrumType.CENTROID if centroid else oms.SpectrumSettings.SpectrumType.PROFILE)
    settings = spec.getInstrumentSettings()
    settings.setPolarity(polarity)
    spec.setInstrumentSettings(settings)
    if not centroid:
        offsets = np.linspace(-.012, .012, 81)
        mass = (mass[:, None] + offsets).ravel()
        height = (height[:, None] * np.exp(-.5 * (offsets / .0017) ** 2)).ravel()
    spec.set_peaks((mass, height))
    return spec


def acquisition(path, *, drift=8., local_mz=210., extra=False, apex=24):
    exp = oms.MSExperiment()
    for i in range(32):
        signal = {apex - 1: 30, apex: 75, apex + 1: 35}.get(i, 2)
        masses, heights = [150., 200., local_mz], [240., signal, signal * 3]
        if extra:
            masses.append(205.)
            heights.append(signal * 2)
        exp.addSpectrum(spectrum(masses, heights, i * 60., ppm=drift))
        exp.addSpectrum(spectrum([200.], [9000], i * 60. + 1, level=2))
    oms.MzMLFile().store(str(path), exp)
    return exp


def test_profile_calibration_matches_drift_free_spectrum_and_independent_eic(tmp_path):
    observed = acquisition(tmp_path / "drift.mzML", drift=9)
    truth = acquisition(tmp_path / "truth.mzML", drift=0)
    selection = {"frame_range": (4, 59)}
    record = fit_lockmass(observed, LockMassConfig(mz=(150.,)), "drift.mzML", selection, 35000.)
    assert record["frame_id"].tolist() == list(range(4, 60, 2))
    np.testing.assert_allclose(record["shift_ppm"], 9., atol=.03)
    factors = correction_factors(record)
    options = dict(mz_range=(199.97, 210.03), resolution_200=35000, **selection)
    grid, corrected = sum_spec(observed, lockmass_factors=factors, **options).get_peaks()
    _, expected = sum_spec(truth, **options).get_peaks()
    np.testing.assert_allclose(corrected, expected, rtol=.014, atol=.02)
    assert abs(grid[np.argmax(corrected)] - 210) < .001
    options = dict(ppm=2, resolution_200=35000., **selection)
    aligned, _ = align_frame(observed, [200., 210.], lockmass_factors=factors, **options)
    expected, _ = align_frame(truth, [200., 210.], **options)
    np.testing.assert_array_equal(aligned, expected)
    assert not align_frame(observed, [200., 210.], **options)[0].to_numpy().any()


def test_lock_consensus_conflicts_missing_ambiguous_and_polarity():
    exp = oms.MSExperiment()
    for masses, errors, polarity in [
        ([100, 120, 160], [8, 8.5, -9], 1), ([100, 120], [8, -8], 1),
        ([100], [8], 1), ([180, 190], [-6, -6], 2),
        ([100, 100.001, 120], [0, 0, 8], 1), ([100, 120], [6, 6], 0),
    ]:
        exp.addSpectrum(spectrum(masses, [100] * len(masses), exp.size(), ppm=errors, polarity=polarity, centroid=True))
    config = LockMassConfig(positive_mz="100, 120，160", negative_mz=(180, 190), min_hits=2)
    record = fit_lockmass(exp, config, "x.raw", {}, 35000)
    assert record["status"].tolist() == ["calibrated", "conflict", "insufficient", "calibrated", "insufficient", "insufficient"]
    np.testing.assert_allclose(record["shift_ppm"][[0, 3]], [8.25, -6])
    assert np.isnan(record["error_ppm"][4, 0])
    assert record["used"][0].tolist() == [True, True, False, False, False]
    # Native centroids can lie at either end of a sparse spectrum.
    aligned, _ = align_frame(exp, [100., 180.], ppm=1., lockmass_factors=correction_factors(record))
    assert aligned.iloc[0, 0] == 100 and aligned.iloc[3, 1] == 100
    for i in (1, 2, 4, 5):
        assert i not in correction_factors(record)


OPTIONS = dict(reference_mz=200., frame_metadata=[], mz_range=(198., 212.), ppm_tol=5,
               cell_signal_threshold=3, baseline_window=9, noise_window=11, feature_snr_threshold=0,
               ms_peak_snr_threshold=0, log_memory=False, show_progress=False)


@pytest.mark.parametrize("strategy", ["single", "shared", "independent", "uploaded"])
def test_offline_first_file_eic_roundtrip_and_mapping(tmp_path, strategy):
    first, second = tmp_path / "z.mzML", tmp_path / "a.mzML"
    experiment = acquisition(first)
    acquisition(second, local_mz=210.0007, extra=True, apex=6)
    options = dict(OPTIONS, lockmass={"mz": [150.]}, file_ranges={str(first): {"frame_range": [2, 61]}})
    if strategy == "single":
        data = CyESIData.load_from_file(first, **options)
    elif strategy == "uploaded":
        axis = (np.asarray([200., 205., 210.]), None)
        data = CyESIData.load_from_directory([first, second], mass_axis=axis, **options)
    else:
        data = CyESIData.load_from_directory([first, second], feature_strategy=strategy, **options)
    path = data.save(tmp_path / "result.h5ad")
    first.unlink()
    second.unlink()
    restored = CyESIData.read(path)
    p = restored.uns["eic_preview"]
    assert p["source_file"] == "z.mzML"
    assert np.ptp(p["rt_seconds"]) <= 1200 and np.min(p["rt_seconds"]) > 60
    assert np.asarray(p["frame_id"])[p["cell_apex"]].tolist() == [48]
    expected_tic = [experiment.getSpectrum(int(frame)).get_peaks()[1].sum(dtype=float)
                    for frame in p["frame_id"]]
    np.testing.assert_allclose(p["tic"], expected_tic, rtol=1e-6)
    expected = restored.obs.loc[restored.obs["source_file"] == "z.mzML", "frame_id"].tolist()
    assert expected == [48] and "rt" not in restored.obs
    refs = p["reference_columns"]
    assert eic_trace(p, refs)[p["cell_apex"]].tolist() == [75.]
    features = restored.var_names
    target = features[np.argmin(abs(restored.var["mz"] - 210.))]
    cols = np.flatnonzero(p["feature_ids"] == target)
    assert eic_trace(p, cols)[p["cell_apex"]].tolist() == [225.]
    assert len(restored.uns["lockmass"]["files"]) == (1 if strategy == "single" else 2)
    locks = restored.uns["lockmass"]["files"]["0"]
    np.testing.assert_allclose(locks["shift_ppm"], 8., atol=.01)
    assert locks["frame_id"].tolist() == list(range(2, 62, 2))
    if strategy in {"independent", "shared", "uploaded"}:
        extra = features[np.argmin(abs(restored.var["mz"] - 205.))]
        hits = np.flatnonzero(p["feature_ids"] == extra)
        if strategy == "independent":
            assert hits.size == 0
            assert float(target) != pytest.approx(float(p["local_mz"][cols[0]]), abs=1e-7)
        else:
            assert hits.size == 1 and not eic_trace(p, hits).any()
    fig = eic_figure(p, [("Ion", cols)])
    np.testing.assert_array_equal(fig.data[1].customdata, [48])
    np.testing.assert_array_equal(fig.data[1].y, [225])
    assert fig.layout.shapes and fig.layout.meta["scmm_cell_windows"]


def test_empty_first_file_and_filtered_reference_survive_sparse_h5ad(tmp_path):
    path = tmp_path / "flat.mzML"
    acquisition(path, drift=0, apex=90)
    masses = np.arange(191., 241.)
    data = CyESIData.load_from_file(path, mass_axis=(masses, None), **OPTIONS)
    assert data.n_obs == 0 and data.n_vars == 0
    p = data.uns["eic_preview"]
    assert not np.any(p["cell_apex"]) and np.ptp(p["rt_seconds"]) == 1200
    assert eic_trace(p, p["reference_columns"]).tolist() == [2.] * 21
    assert "lockmass" not in data.uns
    # Check the sparse storage path with all (predominantly zero) columns retained.
    data = CyESIData.load_from_file(path, mass_axis=(masses, None), max_zero_fraction=1., **OPTIONS)
    p = CyESIData.read(data.save(tmp_path / "flat.h5ad")).uns["eic_preview"]
    assert sparse.isspmatrix_csc(p["intensity"])
    np.testing.assert_array_equal(eic_trace(p, p["reference_columns"]), np.full(21, 2))


def test_one_native_peak_cannot_supply_two_locks_or_cross_files():
    exp = oms.MSExperiment()
    exp.addSpectrum(spectrum([150.0001, 200.], [500., 20.], 0, centroid=True))
    config = LockMassConfig(mz=[150., 150.0002], min_hits=2)
    record = fit_lockmass(exp, config, "overlap.mzML", {}, 35000)
    assert record["status"].tolist() == ["insufficient"]
    assert not record["used"].any() and correction_factors(record) is None


def test_negative_mzxml_with_untagged_isolated_centroids(tmp_path):
    path = tmp_path / "negative.mzXML"
    exp = oms.MSExperiment()
    for i in range(17):
        exp.addSpectrum(spectrum([101., 150., 180.], [50., 25., 80. if i == 10 else 2.],
                                 i * 2., ppm=-7., centroid=True, polarity=2))
    oms.MzXMLFile().store(str(path), exp)
    data = CyESIData.load_from_file(path, reference_mz=180., lockmass={"negative_mz": [101., 150.], "min_hits": 2},
                                    mass_axis=(np.array([180.]), None), ppm_tol=2., baseline_window=7,
                                    noise_window=9, show_progress=False, log_memory=False)
    record = data.uns["lockmass"]["files"]["0"]
    np.testing.assert_allclose(record["shift_ppm"], -7., atol=.1)
    assert data.obs.frame_id.tolist() == [10]
    p = data.uns["eic_preview"]
    assert eic_trace(p, p["reference_columns"])[p["cell_apex"]].tolist() == [80.]


def test_multiple_references_and_disabled_lockmass_leave_extraction_identical(tmp_path):
    first = tmp_path / "two.mzML"
    acquisition(first, drift=0, apex=6)
    options = dict(OPTIONS, reference_mz=[200., 210.], reference_mode="intersection",
                   mass_axis=(np.asarray([200., 210.]), None))
    reference = CyESIData.load_from_file(first, save_eic_preview=False, **options)
    actual = CyESIData.load_from_file(first, lockmass=None, **options)
    assert reference.var_names.tolist() == actual.var_names.tolist()
    np.testing.assert_array_equal(reference.X, actual.X)
    np.testing.assert_array_equal(reference.obs.frame_id, actual.obs.frame_id)
    assert set(actual.uns) - set(reference.uns) == {"eic_preview"}
    preview = actual.uns["eic_preview"]
    assert preview["reference_columns"].tolist() == [0, 1]
    assert preview["rt_seconds"][0] == 0 and np.ptp(preview["rt_seconds"]) == 1200
    np.testing.assert_array_equal(preview["frame_id"][preview["cell_apex"]], [12])


def test_gui_config_and_offline_eic_switch_and_export(tmp_path):
    from streamlit.testing.v1 import AppTest
    from scMM.webapp import _matplotlib_plotly_bytes

    import_path = tmp_path / "acquired.mzML"
    output = tmp_path / "processed.h5ad"
    acquisition(import_path)
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_data
_state(st)
page_data()
""", default_timeout=45).run()
    mode = next(w for w in app.radio if w.label == "输入模式")
    mode.set_value(mode.options[1]).run()
    app.text_input(key="input_path").set_value(str(import_path)).run()
    app.text_input(key="processing_output_path").set_value(str(output))
    from test_processing_graph import load_mz_workflow, node_widget

    load_mz_workflow(app, b"mz\n200\n210\n")
    app.selectbox(key="workflow_selected").set_value("frames").run()
    app.checkbox(key=node_widget(app, "frames", "lockmass_enabled")).check().run()
    app.text_input(key=node_widget(app, "frames", "lockmass_positive_mz")).set_value("150").run()
    app.selectbox(key="workflow_selected").set_value("cells").run()
    app.text_area(key=node_widget(app, "cells", "reference_mz")).set_value("200").run()
    app.selectbox(key="workflow_selected").set_value("output").run()
    app.checkbox(key=node_widget(app, "output", "create_qc")).uncheck().run()
    next(w for w in app.button if w.label == "开始峰提取").click().run()
    assert not app.exception and not app.error and output.is_file()
    stored = CyESIData.read(output)
    stored.var["compound"] = ["Alpha", "Beta"]
    stored.save(output)
    import_path.unlink()
    viewer = AppTest.from_string(f"""
import streamlit as st
from scMM.file.data import CyESIData
from scMM.webapp import _state, page_preview
_state(st)
if st.session_state.data is None:
    st.session_state.data = CyESIData.read({str(output)!r})
page_preview()
""", default_timeout=40).run()
    assert not viewer.exception and not viewer.error
    assert any("acquired.mzML" in text.value and "1 个细胞帧" in text.value for text in viewer.caption)
    chromatograms = next(tab for tab in viewer.tabs if tab.label == "TIC / EIC")
    cells = next(tab for tab in viewer.tabs if tab.label == "细胞提取预览")
    assert chromatograms.button(key="processed_tic_export_open")
    assert cells.button(key="processed_eic_ref:0_export_open")
    viewer.radio(key="processed_chrom_type").set_value("EIC").run()
    assert viewer.button(key="processed_chrom_ref:0_export_open")
    viewer.radio(key="processed_chrom_type").set_value("TIC").run()
    viewer.selectbox(key="eic_var_key").set_value("compound").run()
    choices = next(w for w in viewer.multiselect if w.label == "示例 EIC 特征")
    assert any("Beta" in option for option in choices.options)
    choices.set_value(["ref:0", "var:210.0"]).run()
    assert not viewer.exception and not viewer.error
    cells = next(tab for tab in viewer.tabs if tab.label == "细胞提取预览")
    assert cells.button(key="processed_eic_ref:0_export_open")
    assert cells.button(key="processed_eic_var:210.0_export_open")
    assert any(tab.label == "Lockmass 质控" for tab in viewer.tabs)
    assert not any(button.key == "lockmass_coverage_export_open" for button in viewer.button)
    viewer.session_state["preview_view"] = "Lockmass 质控"
    viewer.run()
    assert not viewer.exception and not viewer.error
    for key in ("processed_eic_var:210.0", "lockmass_coverage", "lockmass_drift", "lockmass_error_distribution"):
        assert viewer.button(key=f"{key}_export_open")
    assert viewer.selectbox(key="lockmass_report_file").options == [str(import_path)]
    viewer.session_state["ui_language"] = "en"
    viewer.run()
    assert any(tab.label == "Lock Mass QC" for tab in viewer.tabs)
    viewer.session_state["preview_view"] = "Lock Mass QC"
    viewer.run()
    assert viewer.button(key="lockmass_coverage_export_open")
    viewer.session_state.data.uns.pop("lockmass")
    viewer.session_state["preview_view"] = "Lock Mass QC"
    viewer.run()
    assert not viewer.exception and not viewer.error
    assert any("after extraction with lock mass enabled" in info.value for info in viewer.info)
    assert not any(button.key == "lockmass_coverage_export_open" for button in viewer.button)
    figure = eic_figure(stored.uns["eic_preview"], [("Beta", [1])])
    svg = _matplotlib_plotly_bytes(figure, file_format="svg", marker="x").decode()
    assert "<text" in svg and "Beta" in svg and "Cell frame" in svg and "#8ab7cd" in svg


def test_lockmass_qc_coverage_and_paired_errors_match_export(monkeypatch):
    from matplotlib.figure import Figure
    from scMM.plot.lockmass import lockmass_coverage, lockmass_drift, lockmass_error_distribution
    from scMM.webapp import _matplotlib_plotly_bytes

    records = [
        dict(source_file="control.mzML", path="a/control.mzML", status=["calibrated", "conflict", "insufficient"],
             frame_id=[2, 4, 6], rt_seconds=[0., -1., 2.], target_mz=[150., 200.],
             error_ppm=[[8., 10.], [12., -7.], [np.nan, np.nan]], shift_ppm=[9., np.nan, np.nan]),
        dict(source_file="case.raw", path="b/case.raw", status=["insufficient", "insufficient"],
             error_ppm=[[np.nan], [np.nan]], shift_ppm=[np.nan, np.nan]),
    ]
    coverage, summary = lockmass_coverage(records)
    assert summary["校正比例（%）"].tolist() == [33.33, 0]
    np.testing.assert_allclose(coverage.data[2].base, [200 / 3, 100])
    assert tuple(coverage.layout.yaxis.ticktext) == ("control.mzML", "case.raw")
    drift = lockmass_drift(records[0])
    assert drift.layout.xaxis.title.text == "原始帧号"
    np.testing.assert_array_equal(drift.data[0].x, [2, 4])
    np.testing.assert_array_equal(drift.data[-1].y, [9., np.nan, np.nan])
    distribution = lockmass_error_distribution(records[0])
    assert sum(distribution.data[0].y) == sum(distribution.data[1].y) == 2
    np.testing.assert_array_equal(distribution.data[0].x, distribution.data[1].x)
    observed_centers = distribution.data[1].x[distribution.data[1].y > 0]
    np.testing.assert_allclose(observed_centers, np.array([-1, 1]) / (1 + 9e-6),
                               atol=max(distribution.data[1].width) / 2 + 1e-12)
    assert lockmass_drift(records[1]) is None and lockmass_error_distribution(records[1]) is None

    exported = []
    savefig = Figure.savefig

    def save(self, *args, **kwargs):
        exported.append(self)
        return savefig(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    svg = _matplotlib_plotly_bytes(coverage).decode()
    assert "<text" in svg and "Calibration coverage by file" in svg and "Insufficient hits" in svg
    np.testing.assert_allclose([bar.get_x() for bar in exported[0].axes[0].patches][::2], [0, 100 / 3, 200 / 3])
    drift_svg = _matplotlib_plotly_bytes(drift).decode()
    assert "Lock mass errors · control.mzML" in drift_svg and drift_svg.count("Applied mass shift") == 1
    assert "Before correction" in _matplotlib_plotly_bytes(distribution).decode()
