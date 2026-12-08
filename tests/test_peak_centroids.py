import numpy as np
import pyopenms as oms
import pytest

import scMM.file.io as spectrum_io
from scMM.file.io import align_frame, extract_peaks


def spectrum(intensity):
    spec = oms.MSSpectrum()
    spec.setMSLevel(1)
    spec.set_peaks((760.0 + np.arange(len(intensity)) * 0.005,
                    np.asarray(intensity, dtype=float)))
    return spec


@pytest.mark.parametrize("mode", ["apex", "sum"])
def test_overlapping_centroid_windows_split_at_valley(mode):
    spec = spectrum([0, 0, 4, 10, 4, 1, 5, 12, 5, 0, 0])
    mz, intensity = spec.get_peaks()
    centers, heights = extract_peaks(spec, centroid_intensity_mode=mode)
    expected = [np.average(mz[:6], weights=intensity[:6]),
                np.average(mz[6:], weights=intensity[6:])]
    np.testing.assert_allclose(centers, expected, rtol=0, atol=1e-12)
    assert centers[0] < mz[5] < centers[1]
    np.testing.assert_allclose(heights, [10, 12] if mode == "apex" else [19, 22])

    exp = oms.MSExperiment()
    exp.addSpectrum(spec)
    aligned, _ = align_frame(exp, centers, ppm=1, resolution_200=35000)
    np.testing.assert_allclose(aligned.iloc[0], [10, 12])


def test_flat_valley_is_split_deterministically_without_double_counting():
    spec = spectrum([0, 10, 2, 2, 2, 12, 0])
    mz, intensity = spec.get_peaks()
    centers, heights = extract_peaks(spec, centroid_intensity_mode="sum")
    np.testing.assert_allclose(centers, [np.average(mz[:4], weights=intensity[:4]),
                                       np.average(mz[4:], weights=intensity[4:])])
    np.testing.assert_allclose(heights, [14, 14])
    assert heights.sum() == intensity.sum()


def test_off_center_plateau_uses_its_own_midpoint():
    spec = spectrum([0, 10, 1, 1, 1, 2, 3, 4, 12, 0])
    _, heights = extract_peaks(spec, centroid_intensity_mode="sum")
    np.testing.assert_allclose(heights, [12, 22])


def test_isolated_peak_preserves_centroid_and_fwhm_limit():
    # At m/z 760, the default half-window is nine points on this grid.
    spec = spectrum(np.r_[np.ones(15), [3, 10, 5], np.ones(15)])
    mz, intensity = spec.get_peaks()
    centers, heights = extract_peaks(spec, centroid_intensity_mode="sum")
    np.testing.assert_allclose(centers, [np.average(mz[7:26], weights=intensity[7:26])])
    np.testing.assert_allclose(heights, [intensity[7:26].sum()])


@pytest.mark.parametrize(("aggregate", "expected"), [
    ("max", [[12., 0., 10.]] * 4),
    ("sum", [[22., 0., 14.], [22., 0., 14.], [17., 0., 14.], [22., 0., 14.]]),
])
def test_targeted_alignment_preserves_global_peak_selection_and_metadata(aggregate, expected):
    exp = oms.MSExperiment()
    heights = [0, 0, 4, 10, 4, 1, 5, 12, 5, 0, 0]
    for i in range(9):
        spec = spectrum(heights)
        if i == 4:
            mz, intensity = spec.get_peaks()
            intensity[4] = -8.
            spec.set_peaks((mz, intensity))
        spec.setMSLevel(2 if i % 3 == 0 else 1)
        spec.setRT(i * 2.)
        spec.setNativeID(f"scan={i + 1}")
        exp.addSpectrum(spec)
    first = exp.getSpectrum(1)
    mass, _ = extract_peaks(first, prominence_ratio=.15, distance=2, resolution_200=35000.)
    targets = [mass[1], 500., mass[0] * (1. - 7e-6)]
    params = dict(ppm=7.01, prominence_ratio=.15, distance=2, resolution_200=35000.,
                  frame_range=(1, 7), rt_range=(4., 14.), lockmass_factors={5: 1.000001},
                  collect_tic=True, aggregate=aggregate)
    aligned, metadata = align_frame(exp, targets, **params)
    np.testing.assert_array_equal(aligned.to_numpy(), expected)
    assert aligned.index.to_list() == metadata.index.to_list() == [2, 4, 5, 7]
    assert metadata.to_dict("list") == {
        "rt": [4., 8., 10., 14.], "ms_level": [1, 1, 1, 1],
        "native_id": ["scan=3", "scan=5", "scan=6", "scan=8"],
        "tic": [41., 29., 41., 41.],
    }


@pytest.mark.parametrize("signed_sample", [0., -9.875])
def test_centroid_eic_selects_only_possible_peaks_by_default(monkeypatch, signed_sample):
    intensity = np.zeros(210)
    intensity[[30, 100, 170]] = [10., 12., 14.]
    intensity[31] = signed_sample
    spec = spectrum(intensity)
    masses, _ = extract_peaks(spec)
    assert len(masses) == 3
    exp = oms.MSExperiment()
    exp.addSpectrum(spec)
    select_peaks = spectrum_io._targeted_peak_positions

    def select(*args, **kwargs):
        selected = select_peaks(*args, **kwargs)
        assert selected.tolist() == [0]
        return selected

    monkeypatch.setattr(spectrum_io, "_targeted_peak_positions", select)
    aligned, _ = align_frame(exp, [masses[0]], ppm=1)
    assert aligned.iat[0, 0] == 10.


def test_distant_peaks_keep_fwhm_limits_and_parabola_is_unchanged():
    intensity = np.ones(61)
    intensity[9:12] = [4, 10, 4]
    intensity[49:52] = [5, 12, 5]
    spec = spectrum(intensity)
    mz, _ = spec.get_peaks()
    centers, heights = extract_peaks(spec, centroid_intensity_mode="sum")
    np.testing.assert_allclose(centers, mz[[10, 50]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(heights, [34, 38])
    parabola, apex = extract_peaks(spec, method="parabola")
    np.testing.assert_allclose(parabola, mz[[10, 50]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(apex, [10, 12])
@pytest.mark.parametrize(("reduction", "expected"), [
    ("sum", 16.), ("max", 8.), ("bartlett", 12.), ("gaussian", 8. + 8. * np.exp(-.5)),
])
def test_window_eic_reduces_raw_points_within_each_ppm_window(reduction, expected):
    exp = oms.MSExperiment()
    scan = oms.MSSpectrum()
    scan.setMSLevel(1)
    scan.setType(oms.SpectrumSettings.SpectrumType.PROFILE)
    scan.set_peaks(([98., 99.5, 100., 100.5, 102.], [80., 2., 8., 6., 90.]))
    exp.addSpectrum(scan)

    matrix, _ = align_frame(exp, [100., 150.], ppm=10000., extraction_method="window",
                            window_reduction=reduction, gaussian_sigma_fraction=.5)
    np.testing.assert_allclose(matrix.iloc[0], [expected, 0.])


def test_profile_eic_interpolates_bracketing_points_on_corrected_mass_axis():
    exp = oms.MSExperiment()
    scan = oms.MSSpectrum()
    scan.setMSLevel(1)
    scan.setType(oms.SpectrumSettings.SpectrumType.PROFILE)
    scan.set_peaks(([100., 102., 104.], [10., 30., 0.]))
    exp.addSpectrum(scan)

    matrix, _ = align_frame(exp, [49., 50.5, 51., 53.], extraction_method="linear", lockmass_factors={0: 2.})
    np.testing.assert_allclose(matrix.iloc[0], [0., 20., 30., 0.])
    scan.setType(oms.SpectrumSettings.SpectrumType.CENTROID)
    centroided = oms.MSExperiment()
    centroided.addSpectrum(scan)
    with pytest.raises(ValueError, match="requires profile spectra"):
        align_frame(centroided, [101.], extraction_method="linear")


def test_centroid_eic_supports_nearest_peak_and_both_intensity_conventions():
    scan = spectrum([0, 2, 5, 2, 0, 6, 20, 6, 0])
    exp = oms.MSExperiment()
    exp.addSpectrum(scan)
    centers, apex = extract_peaks(scan, distance=1, resolution_200=35000.)
    _, integrated = extract_peaks(scan, distance=1, resolution_200=35000., centroid_intensity_mode="sum")
    target = centers[0] + .001
    kwargs = dict(ppm=100., distance=1, resolution_200=35000.)
    strongest, _ = align_frame(exp, [target], **kwargs)
    nearest, _ = align_frame(exp, [target], centroid_match="nearest", **kwargs)
    area, _ = align_frame(exp, [target], centroid_match="nearest", centroid_intensity_mode="sum", **kwargs)
    assert strongest.iat[0, 0] == max(apex)
    assert nearest.iat[0, 0] == apex[0]
    assert area.iat[0, 0] == integrated[0]
