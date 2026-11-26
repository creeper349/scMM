import numpy as np
import pandas as pd
import pytest

from scMM.util.peak import find_cell_peaks


def _synthetic_frames():
    rng = np.random.default_rng(7)
    X = 10.0 + rng.normal(0.0, 0.25, size=(100, 4))
    X[20:23, 0] += [15.0, 30.0, 15.0]
    X[60:63, 0] += [15.0, 30.0, 15.0]
    X[60:63, 1] += [12.0, 25.0, 12.0]
    X[20:23, 2] += [8.0, 18.0, 8.0]
    X[60:63, 2] += [8.0, 18.0, 8.0]
    return pd.DataFrame(X, columns=[100.0, 200.0, 300.0, 400.0])


def test_multiple_references_union_and_intersection():
    frames = _synthetic_frames()
    common = dict(
        baseline_window=11,
        noise_window=15,
        cell_signal_threshold=2.0,
        feature_snr_threshold=5.0,
        max_zero_fraction=1.0,
        show_progress=False,
    )

    union = find_cell_peaks(
        frames, [100.0, 200.0], reference_mode="union", **common
    )
    intersection = find_cell_peaks(
        frames, [100.0, 200.0], reference_mode="intersection", **common
    )

    assert union["peak_frames"].tolist() == [21, 61]
    assert intersection["peak_frames"].tolist() == [61]


def test_feature_intensity_is_baseline_corrected_and_snr_filtered():
    frames = _synthetic_frames()
    progress = []
    result = find_cell_peaks(
        frames,
        100.0,
        baseline_window=11,
        noise_window=15,
        cell_signal_threshold=2.0,
        feature_snr_threshold=5.0,
        max_zero_fraction=1.0,
        show_progress=False,
        feature_block_size=2,
        progress_callback=lambda value, message: progress.append((value, message)),
    )

    corrected = result["cell_df"][300.0].to_numpy()
    raw_apex = frames.loc[result["peak_frames"], 300.0].to_numpy()
    assert np.all(corrected > 10.0)
    assert np.all(corrected < raw_apex)
    assert result["feature_snr"].shape == result["cell_df"].shape
    assert len(progress) == 2
    assert progress[-1][0] == 1.0


def test_reference_mz_requires_a_feature_inside_ppm_tolerance():
    frames = _synthetic_frames()
    with pytest.raises(ValueError, match="not detected within 10 ppm"):
        find_cell_peaks(
            frames,
            100.01,
            ppm_tolerance=10,
            show_progress=False,
        )


def test_feature_diagnostics_use_the_same_apex_and_snr_as_extraction():
    frames = _synthetic_frames()
    frames.iat[22, 2] = 42.0
    options = dict(baseline_window=11, noise_window=15, cell_signal_threshold=2,
                   feature_snr_threshold=5, feature_block_size=2, show_progress=False)
    standard = find_cell_peaks(frames, 100.0, **options)
    diagnostics = find_cell_peaks(frames, 100.0, return_full_baseline=True,
                                  return_feature_diagnostics=True, **options)

    pd.testing.assert_frame_equal(standard["cell_df"], diagnostics["cell_df"])
    assert diagnostics["feature_apex_frames"][:, 2].tolist() == [22, 61]
    assert diagnostics["feature_apex_frames"].shape == (2, frames.shape[1])
    assert diagnostics["feature_noise"].shape == frames.shape
    retained = np.flatnonzero(diagnostics["kept_columns"])
    apices = diagnostics["feature_apex_frames"][:, retained]
    signal = frames.to_numpy(dtype=np.float32) - diagnostics["baseline"]
    snr = np.maximum(signal[apices, retained], 0) / diagnostics["feature_noise"][apices, retained]
    np.testing.assert_allclose(snr, standard["feature_snr"], rtol=1e-6)
