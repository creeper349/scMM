import json

import numpy as np
import pyopenms as oms
import pytest

from scMM.analysis.raw_preview import chromatogram_preview, spectrum_preview
from scMM.file.io import align_frame, sum_spec


def _write_mzml(path):
    experiment = oms.MSExperiment()
    for index in range(3):
        spectrum = oms.MSSpectrum()
        spectrum.setMSLevel(1)
        spectrum.setType(oms.SpectrumSettings.SpectrumType.CENTROID)
        spectrum.setRT(float(index) * 0.5)
        spectrum.set_peaks(
            (
                np.asarray([100.0, 200.0], dtype=float),
                np.asarray([index + 1.0, (index + 1.0) * 10.0], dtype=float),
            )
        )
        experiment.addSpectrum(spectrum)
    oms.MzMLFile().store(str(path), experiment)


def test_interactive_raw_preview_data(tmp_path):
    path = tmp_path / "preview.mzML"
    _write_mzml(path)
    updates = []
    frame, metadata = chromatogram_preview(
        path,
        [100.0, 100.0001, 200.0],
        ppm=10,
        progress_callback=lambda value, message: updates.append((value, message)),
    )
    assert frame["tic"].tolist() == [11.0, 22.0, 33.0]
    assert frame["eic_100"].tolist() == [1.0, 2.0, 3.0]
    assert frame["eic_100.0001"].tolist() == [1.0, 2.0, 3.0]
    assert frame["eic_200"].tolist() == [10.0, 20.0, 30.0]
    assert frame["frame_id"].tolist() == [0, 1, 2]
    assert metadata["source_file"] == path.name
    assert updates

    spectrum, rt, count, _ = spectrum_preview(path, 1)
    assert count == 3
    assert rt == 0.5
    np.testing.assert_allclose(spectrum["intensity"], [2.0, 20.0])


def test_openms_chromatogram_keeps_frames_with_equal_retention_times(tmp_path):
    path = tmp_path / "duplicate_times.mzML"
    experiment = oms.MSExperiment()
    for level, value in [(1, 2.), (2, 5.), (1, 7.), (3, 11.)]:
        spectrum = oms.MSSpectrum()
        spectrum.setRT(10.)
        spectrum.setMSLevel(level)
        spectrum.set_peaks((np.array([100., 200.]), np.array([value, 10. * value])))
        experiment.addSpectrum(spectrum)
    oms.MzMLFile().store(str(path), experiment)
    frame, _ = chromatogram_preview(path, [100.], exclude_ms2=False)
    assert frame["frame_id"].tolist() == [0, 1, 2]
    assert frame["rt"].tolist() == [10., 10., 10.]
    assert frame["eic_100"].tolist() == [2., 5., 7.]
    assert frame["tic"].tolist() == [22., 55., 77.]


def test_raw_chromatograms_have_separate_intensity_ranges(tmp_path):
    from streamlit.testing.v1 import AppTest

    path = tmp_path / "preview.mzML"
    _write_mzml(path)
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_preview
_state(st)
page_preview()
""", default_timeout=30).run()
    app.text_input(key="preview_path").set_value(str(path)).run()
    app.text_input(key="preview_references").set_value("100,200")
    next(button for button in app.button if button.label == "读取 TIC / EIC").click().run()
    assert not app.exception and not app.error
    for trace in ("tic", "eic_100", "eic_200"):
        assert app.button(key=f"preview_chromatogram_{trace}_export_open")
    layouts = [json.loads(chart.proto.spec)["layout"] for chart in app.get("plotly_chart")]
    ranges = {layout["title"]["text"]: layout["yaxis"]["range"] for layout in layouts}
    assert ranges["EIC · m/z 100"][1] < 4
    assert ranges["EIC · m/z 200"][1] > 30

    app.checkbox(key="preview_custom_eic").check().run()
    assert app.selectbox(key="preview_eic_extraction_method").value == "centroid"
    assert app.checkbox(key="preview_eic_reuse_file_centroids").value
    app.selectbox(key="preview_eic_extraction_method").set_value("window").run()
    app.selectbox(key="preview_eic_window_reduction").set_value("max").run()
    next(button for button in app.button if button.label == "读取 TIC / EIC").click().run()
    assert not app.exception and not app.error
    settings = dict(app.session_state.preview_chrom[0][-1])
    assert settings["extraction_method"] == "window"
    assert settings["window_reduction"] == "max"


def test_ms1_preview_resolves_cell_id_to_its_source_and_original_frame(tmp_path):
    from streamlit.testing.v1 import AppTest

    first, second = tmp_path / "first.mzML", tmp_path / "second.mzML"
    _write_mzml(first)
    experiment = oms.MSExperiment()
    for frame_id, level in enumerate([1, 2, 1]):
        spectrum = oms.MSSpectrum()
        spectrum.setMSLevel(level)
        spectrum.setRT(30. + frame_id)
        spectrum.set_peaks((np.array([150., 250.]), np.array([100. + frame_id, 500.])))
        experiment.addSpectrum(spectrum)
    oms.MzMLFile().store(str(second), experiment)
    with pytest.raises(ValueError, match="is MS2"):
        spectrum_preview(second, frame_id=1)
    with pytest.raises(ValueError, match="outside"):
        spectrum_preview(second, frame_id=3)

    app = AppTest.from_string(f"""
import numpy as np
import pandas as pd
import streamlit as st
from scMM.file.data import CyESIData
from scMM.webapp import _state, page_preview
_state(st)
if st.session_state.data is None:
    st.session_state.data = CyESIData(
        X=np.ones((2, 1)),
        obs=pd.DataFrame({{"source_file": ["first.mzML", "second.mzML"], "frame_id": [0, 2]}},
                         index=["cell_a", "cell_b"]),
        uns={{"files": {{"first.mzML": {{"path": {str(first)!r}}},
                         "second.mzML": {{"path": {str(second)!r}}}}}}},
    )
page_preview()
""", default_timeout=30).run()
    app.text_input(key="preview_path").set_value(str(first)).run()
    app.radio(key="preview_spectrum_mode").set_value("按细胞 ID").run()
    app.selectbox(key="preview_spectrum_cell").set_value("cell_b").run()
    next(button for button in app.button if button.label == "读取质谱").click().run()
    assert not app.exception and not app.error
    request, (frame, rt, _, metadata) = app.session_state.preview_spectrum
    assert request[0] == str(second)
    assert metadata["source_file"] == second.name
    assert rt == 32.
    assert frame["intensity"].tolist() == [102., 500.]
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert spec["layout"]["title"]["text"] == "Cell cell_b · second.mzML · Frame 2 · RT=32 s"
    app.selectbox(key="preview_spectrum_cell").set_value("cell_a").run()
    assert not app.get("plotly_chart")


def test_ms2_frames_are_excluded_and_original_frame_ids_are_preserved(tmp_path):
    path = tmp_path / "mixed.mzML"
    experiment = oms.MSExperiment()
    for frame_id, ms_level in enumerate([1, 2, 1]):
        spectrum = oms.MSSpectrum()
        spectrum.setMSLevel(ms_level)
        spectrum.setRT(float(frame_id))
        spectrum.setNativeID(f"scan={frame_id + 1}")
        spectrum.set_peaks(
            (
                np.asarray([100.0], dtype=float),
                np.asarray([frame_id + 1.0], dtype=float),
            )
        )
        experiment.addSpectrum(spectrum)
    oms.MzMLFile().store(str(path), experiment)

    preview, _ = chromatogram_preview(path, [100.0])
    assert preview["frame_id"].tolist() == [0, 2]
    assert preview["tic"].tolist() == [1.0, 3.0]
    included, _ = chromatogram_preview(path, [100.0], exclude_ms2=False)
    assert included["frame_id"].tolist() == [0, 1, 2]
    assert included["tic"].tolist() == [1.0, 2.0, 3.0]

    aligned, metadata = align_frame(experiment, [100.0], ppm=10, ms_level=1)
    assert aligned.index.tolist() == [0, 2]
    assert metadata.index.tolist() == [0, 2]
    assert metadata["ms_level"].tolist() == [1, 1]
    assert metadata["native_id"].tolist() == ["scan=1", "scan=3"]
    included, details = align_frame(experiment, [100.0], ppm=10, include_ms2=True)
    assert included.index.tolist() == [0, 1, 2]
    assert details.ms_level.tolist() == [1, 2, 1]

    summed = sum_spec(
        experiment,
        mz_range=(100.0, 100.1),
        resolution_200=1000,
        points_per_fwhm=2,
        ms_level=1,
    )
    _, summed_intensity = summed.get_peaks()
    # The two MS1 frames sum to 4.  The interleaved MS2 intensity must not
    # contribute to the processing spectrum.
    assert float(np.max(summed_intensity)) == 4.0
    mixed_sum = sum_spec(experiment, mz_range=(100.0, 100.1), resolution_200=1000,
                         points_per_fwhm=2, include_ms2=True)
    assert float(np.max(mixed_sum.get_peaks()[1])) == 6.0


def test_ms2_processing_opt_in_preserves_frame_level(tmp_path):
    from streamlit.testing.v1 import AppTest

    from scMM.file.data import CyESIData
    from scMM.workflows import ProcessingConfig, run_processing
    from test_processing_graph import mz_workflow

    path = tmp_path / "frames.mzML"
    experiment = oms.MSExperiment()
    for i in range(21):
        spectrum = oms.MSSpectrum()
        spectrum.setMSLevel(2 if i == 12 else 1)
        spectrum.setRT(float(i))
        height = 30.0 if i in (4, 12) else 0.0
        spectrum.set_peaks((np.array([99.99, 100., 100.01]), np.array([0., height, 0.])))
        experiment.addSpectrum(spectrum)
    oms.MzMLFile().store(str(path), experiment)
    options = dict(reference_mz=[100.], mass_axis=(np.array([100.]), None), show_progress=False,
                   cell_signal_threshold=5., feature_snr_threshold=3.)
    default = CyESIData.load_from_file(path, **options)
    assert default.obs.frame_id.tolist() == [4]
    for strategy in ("shared", "independent"):
        mixed = CyESIData.load_from_directory([path], exclude_ms2=False, feature_strategy=strategy, **options)
        assert mixed.obs.frame_id.tolist() == [4, 12]
        assert mixed.obs.ms_level.tolist() == [1, 2]
        assert mixed.uns["processing"]["ms_levels"] == [1, 2]
    graph = mz_workflow()
    config = ProcessingConfig(str(path), tmp_path / "graph.h5ad", [100.], mz_min=99., mz_max=101., create_qc=False)
    for exclude_ms2, expected in ((True, [4]), (False, [4, 12])):
        graph["nodes"][0]["parameters"]["exclude_ms2"] = exclude_ms2
        actual, _, _ = run_processing(config, workflow=graph, workflow_assets={"candidates": b"mz\n100\n"})
        assert actual.obs.frame_id.tolist() == expected
        assert ("ms_level" in actual.obs) == (not exclude_ms2)
        if not exclude_ms2:
            assert actual.obs.ms_level.tolist() == [1, 2]
    output = mixed.save(tmp_path / "mixed.h5ad")
    app = AppTest.from_string(f"""
import streamlit as st
from scMM.file.data import CyESIData
from scMM.webapp import _state, page_preview
_state(st)
if st.session_state.data is None:
    st.session_state.data = CyESIData.read({str(output)!r})
page_preview()
""", default_timeout=30).run()
    assert not app.exception
    assert not app.checkbox(key="preview_exclude_ms2").value
