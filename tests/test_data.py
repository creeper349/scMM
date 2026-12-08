import numpy as np
import pandas as pd
import pytest

from anndata import AnnData

from scMM.file.data import CyESIData


@pytest.mark.parametrize("max_zero_fraction, count", [(0.9, 908), (1.0, 909)])
def test_duplicate_mz_metadata_follows_retained_column_positions(max_zero_fraction, count):
    values = np.full((100, 909), 10.0, dtype=np.float32)
    for start in (20, 60):
        values[start:start + 3, :907] += np.asarray([30, 60, 30])[:, None]
    values[20:23, 907] += [30, 60, 30]
    values[:, 908] = 0
    masses = np.r_[np.arange(100.0, 1008.0), 1007.0]
    frame = pd.DataFrame(values, columns=masses)
    data = CyESIData._from_aligned_frames(
        frame, pd.DataFrame({"frame_id": np.arange(100)}),
        reference_mz=100.0, reference_mode="union", source_file="test.mzML",
        file_meta={}, dtype=np.float32, baseline_window=11, noise_window=15,
        cell_signal_threshold=2, feature_snr_threshold=5,
        max_zero_fraction=max_zero_fraction, show_progress=False,
    )
    assert data.shape == (2, count)
    np.testing.assert_allclose(data.var["mz"], masses[:count])
    np.testing.assert_allclose(data.var["zero_fraction"],
                               np.r_[np.zeros(907), 0.5, 1.0][:count])
    np.testing.assert_allclose(data.X[:, 907], [60, 0])
    assert data.layers["feature_snr"].shape == data.shape
    assert data.obs["cell_window_frames"].tolist() == [3, 3]
    assert data.obs[["cell_peak_fwhm_s", "cell_window_duration_s"]].isna().all().all()


def test_reference_qc_preserves_low_confidence_candidates_for_review(tmp_path):
    from scMM.eic_ui import eic_figure

    values = np.zeros((41, 2), dtype=np.float32)
    values[10, 0] = 12
    values[20] = [24, 12]
    values[30, 1] = 24
    frame_ids = np.arange(50, 91)
    signal = pd.DataFrame(values, columns=[100., 200.], index=frame_ids)
    metadata = pd.DataFrame({"frame_id": frame_ids}, index=frame_ids)
    settings = dict(reference_mz=[100., 200.], source_file="test.mzML", file_meta={}, dtype=np.float32,
                    preview_rt=np.arange(len(values)), cell_signal_threshold=2, feature_snr_threshold=5,
                    reference_noise_floor=4, show_progress=False)
    data = CyESIData._from_aligned_frames(signal, metadata, reference_mode="union", **settings)
    assert data.obs.frame_id.tolist() == [60, 70, 80]
    assert data.obs.cell_keep_reference_snr.tolist() == [0, 1, 1]
    assert data.obs.reference_status.tolist() == ["reference_peak_failed_qc", "confirmed", "confirmed"]
    np.testing.assert_allclose(data.obs["reference_intensity_100"], [12, 24, 0])
    np.testing.assert_allclose(data.obs["reference_peak_intensity_200"], [0, 12, 24])
    np.testing.assert_allclose(data.obs["reference_peak_snr_100"], [3, 6, 0])
    np.testing.assert_array_equal(data.X, [[0, 0], [24, 0], [0, 24]])
    restored = CyESIData.read(data.save(tmp_path / "reference_qc.h5ad"))
    assert restored.cell_keep_mask().tolist() == [False, True, True]
    preview = restored.uns["eic_preview"]
    figure = eic_figure(preview, [("Reference", [0])])
    assert set(figure.data[1].customdata) == {70, 80}
    assert list(figure.data[2].customdata) == [60]
    restored.set_active_cell_filters([])
    assert restored.cell_keep_mask().all()

    intersection = CyESIData._from_aligned_frames(signal, metadata, reference_mode="intersection", **settings)
    assert intersection.obs.frame_id.tolist() == [70]
    assert not intersection.cell_keep_mask().any()


def test_pulse_widths_are_measured_on_irregular_scan_times_and_saved(tmp_path):
    from scMM.analysis import quality_metrics

    values = np.full(37, 10., dtype=np.float32)
    values[:2] += [60., 30.]
    values[12:15] += [40., 100., 20.]
    rt = np.r_[np.arange(12.), 20., 20.5, 22., np.arange(23., 45.)]
    ids = np.arange(len(values)) * 2
    spectra = pd.DataFrame({200.: values}, index=ids)
    frame_obs = pd.DataFrame({"frame_id": ids}, index=ids)
    data = CyESIData._from_aligned_frames(
        spectra, frame_obs, frame_rt=rt, reference_mz=200., reference_mode="union",
        source_file="width.mzML", file_meta={}, dtype=np.float32, baseline_window=11,
        cell_signal_threshold=5., reference_snr_threshold=0., feature_snr_threshold=0., show_progress=False,
    )
    restored = CyESIData.read(data.save(tmp_path / "widths.h5ad"))
    assert restored.obs["frame_id"].tolist() == [0, 26]
    assert restored.obs["cell_window_frames"].tolist() == [1, 1]
    np.testing.assert_allclose(restored.obs["cell_window_duration_s"], [.5, 1.])
    expected = [np.nan, 21.4375 - (20. + .5 / 6)]
    for column in ("cell_peak_fwhm_s", "reference_peak_fwhm_s_200"):
        np.testing.assert_allclose(restored.obs[column], expected)
    assert quality_metrics(restored)["file"]["cell_peak_fwhm_s", "count"].iloc[0] == 1
    assert "eic_preview" not in restored.uns


def test_cyesidata_is_anndata_and_roundtrips_h5ad(tmp_path):
    data = CyESIData(
        X=np.asarray([[1.0, 0.0], [2.0, 3.0]], dtype=np.float32),
        obs=pd.DataFrame(
            {"source_file": ["a.mzML", "b.mzML"]},
            index=["cell_0", "cell_1"],
        ),
        var=pd.DataFrame(
            {"mz": [100.0, 200.0]},
            index=["100.0", "200.0"],
        ),
        uns={
            "files": {
                "a.mzML": {"instrument": "test"},
                "b.mzML": {"instrument": "test"},
            }
        },
    )

    assert isinstance(data, AnnData)
    output = data.save(tmp_path / "result")
    restored = CyESIData.read(output)

    assert output.suffix == ".h5ad"
    assert restored.shape == data.shape
    assert restored.obs["source_file"].tolist() == ["a.mzML", "b.mzML"]
    np.testing.assert_allclose(restored.X, data.X)


def test_assign_source_metadata():
    data = CyESIData(
        X=np.ones((3, 1), dtype=np.float32),
        obs=pd.DataFrame(
            {"source_file": ["a.mzML", "a.mzML", "b.mzML"]},
            index=["a0", "a1", "b0"],
        ),
        var=pd.DataFrame({"mz": [100.0]}, index=["100.0"]),
    )

    data.assign_source_metadata(
        {
            "a.mzML": {"group": "control", "batch": 1},
            "b.mzML": {"group": "treated", "batch": 2},
        }
    )

    assert data.obs["group"].tolist() == ["control", "control", "treated"]
    assert data.obs["batch"].tolist() == [1, 1, 2]


def test_reversible_cell_and_feature_filters_use_uint8():
    data = CyESIData(
        X=np.asarray([[1, 0, 2], [0, 3, 0], [4, 5, 0]], dtype=np.float32),
        obs=pd.DataFrame(
            {"source_file": ["a.raw", "a.raw", "b.raw"]},
            index=["c0", "c1", "c2"],
        ),
        var=pd.DataFrame(
            {"mz": [100.0, 200.0, 300.0]},
            index=["f0", "f1", "f2"],
        ),
    )

    assert data.obs["detected_features"].tolist() == [2, 1, 2]
    assert data.obs["raw_total_intensity"].tolist() == [3.0, 3.0, 9.0]
    cell_column = data.set_cell_filter("gate", [1, 0, 1])
    feature_column, rates = data.label_features_by_detection(
        0.75, source_file="a.raw", key="detected_in_a"
    )

    assert data.obs[cell_column].dtype == np.dtype("uint8")
    assert data.var[feature_column].dtype == np.dtype("uint8")
    assert data.cell_keep_mask().tolist() == [True, False, True]
    np.testing.assert_allclose(rates, [1.0, 0.0, 1.0])
    assert data.feature_keep_mask().tolist() == [True, False, True]
    assert data.active_view().shape == (2, 2)

    data.restore_cell_filter(cell_column)
    data.restore_feature_filter(feature_column)
    assert data.cell_keep_mask().all()
    assert data.feature_keep_mask().all()


def test_isolation_forest_labels_without_removing_cells():
    rng = np.random.default_rng(4)
    data = CyESIData(
        X=rng.normal(size=(30, 4)).astype(np.float32),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(30)]),
        var=pd.DataFrame(index=[f"f{i}" for i in range(4)]),
    )
    data.remove_outlier(key="iforest", contamination=0.1, random_state=1)

    assert data.n_obs == 30
    assert "cell_keep_iforest" in data.obs
    assert set(data.obs["cell_keep_iforest"].unique()) <= {0, 1}


def test_cell_label_can_be_saved_without_enabling_filter(tmp_path):
    data = CyESIData(X=np.ones((3, 2)),
                    obs=pd.DataFrame({"cell_keep_qc": np.array([1, 1, 0], dtype=np.uint8)},
                                     index=["a", "b", "c"]))
    column = data.set_cell_filter("gate", [0, 1, 1], enabled=False)
    assert data.uns["active_cell_filters"] == ["cell_keep_qc"]
    assert data.cell_keep_mask().tolist() == [True, True, False]
    assert data.obs[column].dtype == np.dtype("uint8")
    data.set_active_cell_filters(["cell_keep_qc", column])
    assert data.cell_keep_mask().tolist() == [False, True, False]
    data.set_active_cell_filters([])
    restored = CyESIData.read(data.save(tmp_path / "labels.h5ad"))
    assert restored.cell_keep_mask().all()
    assert restored.obs[column].tolist() == [0, 1, 1]
    restored.set_active_cell_filters([column])
    assert restored.active_view().n_obs == 2
    restored.set_cell_filter(column, [1, 0, 0], enabled=False)
    assert restored.cell_keep_mask().all()


def test_processing_layers_preserve_inputs_and_roundtrip(tmp_path):
    original = np.asarray([[1., 0.], [3., 2.]], dtype=np.float32)
    data = CyESIData(X=original.copy(), obs=pd.DataFrame(index=["a", "b"]),
                    var=pd.DataFrame({"mz": [100., 200.]}, index=["f1", "f2"]))
    data.normalize("total", scale=1.)
    assert data.uns["active_layer"] == "normalized_total"
    np.testing.assert_allclose(data.layers["raw"], original)
    normalized = data.X.copy()
    np.testing.assert_allclose(normalized.sum(axis=1), 1)
    data.set_active_layer("raw")
    data.normalize("total", scale=2.)
    assert data.uns["active_layer"] == "normalized_total_2"
    np.testing.assert_allclose(data.layers["normalized_total"], normalized)
    data.set_active_layer("raw")
    data.impute("constant", fill_value=9.)
    np.testing.assert_allclose(data.layers["raw"], original)
    np.testing.assert_allclose(data.X, [[1, 9], [3, 2]])
    assert data.uns["matrix_layers"]["imputed_constant"]["source"] == "raw"
    restored = CyESIData.read(data.save(tmp_path / "layers.h5ad"))
    assert restored.uns["active_layer"] == "imputed_constant"
    np.testing.assert_allclose(restored.layers["raw"], original)
    restored.set_active_layer("normalized_total")
    np.testing.assert_allclose(restored.X, normalized)
    assert restored.obs.raw_total_intensity.tolist() == [1., 5.]


def test_frame_id_is_mandatory_and_summed_spectrum_roundtrips(tmp_path):
    frame_meta = pd.DataFrame(
        {"rt": [0.1, 0.2], "ms_level": [1, 1], "native_id": ["a", "b"]},
        index=pd.Index([3, 7], name="frame"),
    )
    obs = CyESIData._frame_obs(
        frame_meta,
        tmp_path / "sample.mzML",
        {},
        frame_metadata=["rt"],
        metadata_by_file=None,
    )
    assert obs["frame_id"].tolist() == [3, 7]

    data = CyESIData(
        X=np.ones((2, 1), dtype=np.float32),
        obs=obs,
        var=pd.DataFrame({"mz": [100.0]}, index=["100.0"]),
        uns={
            "summed_spectra": {
                "sample.mzML": {
                    "mz": np.asarray([99.9, 100.0, 100.1]),
                    "intensity": np.asarray([0.0, 5.0, 0.0], dtype=np.float32),
                    "candidate_mz": np.asarray([100.0]),
                    "retained_feature_mz": np.asarray([100.0]),
                    "ms_level": 1,
                }
            }
        },
    )
    restored = CyESIData.read(data.save(tmp_path / "summed.h5ad"))
    payload = restored.uns["summed_spectra"]["sample.mzML"]
    np.testing.assert_allclose(payload["intensity"], [0.0, 5.0, 0.0])
    assert int(payload["ms_level"]) == 1
