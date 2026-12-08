import numpy as np
import pandas as pd
import pyopenms as oms
from scipy.ndimage import median_filter, label, uniform_filter1d
from tqdm.auto import tqdm

from .parallel import ordered_map, worker_count

def filter_spectrum(
    spec: oms.MSSpectrum,
    baseline_window: int = 101,
    noise_window: int = 101,
    baseline_quantile: float = 0.1,
    snr_threshold: float = 3.0,
    keep_negative: bool = False,
    return_snr: bool = False,
    baseline_stride: int = 10,  
    dtype=np.float32,
):
    output_dtype = np.dtype(dtype)
    if output_dtype.kind != "f":
        raise TypeError("dtype must be a floating-point dtype.")

    mz, intensity = spec.get_peaks()

    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)

    if intensity.size == 0:
        out_spec = oms.MSSpectrum()
        out_spec.set_peaks((mz, intensity.astype(output_dtype, copy=False)))
        out_spec.setRT(spec.getRT())
        out_spec.setMSLevel(spec.getMSLevel())
        if return_snr:
            return out_spec, np.array([], dtype=np.float64)
        return out_spec

    def _make_odd(k: int) -> int:
        k = max(1, int(k))
        return k if k % 2 == 1 else k + 1

    baseline_window = _make_odd(baseline_window)
    noise_window = _make_odd(noise_window)
    baseline_stride = max(1, int(baseline_stride))

    n = intensity.size
    eps = 1e-12

    if baseline_stride == 1:
        baseline = np.empty(n, dtype=np.float64)
        hw_b = baseline_window // 2
        for i in range(n):
            left = max(0, i - hw_b)
            right = min(n, i + hw_b + 1)
            baseline[i] = np.quantile(intensity[left:right], baseline_quantile)
    else:
        anchor_idx = np.arange(0, n, baseline_stride, dtype=np.int64)
        if anchor_idx[-1] != n - 1:
            anchor_idx = np.append(anchor_idx, n - 1)

        anchor_baseline = np.empty(anchor_idx.size, dtype=np.float64)
        hw_b = baseline_window // 2

        for j, i in enumerate(anchor_idx):
            left = max(0, i - hw_b)
            right = min(n, i + hw_b + 1)
            anchor_baseline[j] = np.quantile(intensity[left:right], baseline_quantile)

        baseline = np.interp(
            np.arange(n, dtype=np.float64),
            anchor_idx.astype(np.float64),
            anchor_baseline
        )

    residual = intensity - baseline
    noise = np.empty(n, dtype=np.float64)
    hw_n = noise_window // 2

    for i in range(n):
        left = max(0, i - hw_n)
        right = min(n, i + hw_n + 1)
        local_res = residual[left:right]

        med = np.median(local_res)
        mad = np.median(np.abs(local_res - med))
        sigma = 1.4826 * mad
        noise[i] = max(sigma, eps)

    signal = residual.copy()
    if not keep_negative:
        signal[signal < 0] = 0.0

    snr = signal / noise

    filtered = signal.copy()
    filtered[snr < snr_threshold] = 0.0

    out_spec = oms.MSSpectrum()
    # Baseline/noise estimation is intentionally kept in float64 for numerical
    # stability.  Only the stored intensity vector is cast to the configurable
    # output dtype; float32 is the memory-efficient default.
    out_spec.set_peaks((mz, filtered.astype(output_dtype, copy=False)))
    out_spec.setRT(spec.getRT())
    out_spec.setMSLevel(spec.getMSLevel())

    try:
        out_spec.setName(spec.getName())
    except Exception:
        pass

    try:
        out_spec.setDriftTime(spec.getDriftTime())
    except Exception:
        pass

    if return_snr:
        return out_spec, snr
    return out_spec

def _filter(data:np.ndarray, size:int = 10, filter = median_filter, **filter_kwargs):
    return filter(data, size = (size, 1), **filter_kwargs)


DEFAULT_REFERENCE_NOISE_FLOOR = 1.0


def find_cell_peaks(
    data: pd.DataFrame,
    reference_mz,
    *,
    reference_mode: str = "union",
    ppm_tolerance: float = 10.0,
    baseline_filter=median_filter,
    baseline_window: int = 51,
    cell_signal_threshold: float = 5.0,
    feature_snr_threshold: float = 3.0,
    reference_snr_threshold: float | None = None,
    reference_noise_floor: float = DEFAULT_REFERENCE_NOISE_FLOOR,
    noise_window: int = 51,
    max_zero_fraction: float = 0.9,
    dtype=np.float32,
    n_jobs: int = 1,
    feature_block_size: int = 256,
    parallel_workers: int = 1,
    return_full_baseline: bool = False,
    return_feature_diagnostics: bool = False,
    show_progress: bool = True,
    progress_callback=None,
    rt_seconds=None,
    **filter_kwargs,
):
    """Extract cells using reference EICs and quantify features with true SNR.

    Candidate windows are detected by reference-to-baseline ratios. A window
    is confirmed when its reference peak or peaks meet both the ratio and
    SNR criteria, combined by reference_mode. All candidates remain in cell_df.
    The reference SNR threshold defaults to the feature SNR threshold.
    Noise is estimated outside the candidate windows. The reference noise
    floor is used for zero baselines and when reference noise is unavailable.

    With return_feature_diagnostics, feature_noise and feature_apex_frames
    cover all input feature columns, including those removed by zero filtering.
    Feature apex frames are zero-based row positions in data.
    """
    windows = detect_cell_windows(
        data, reference_mz, reference_mode=reference_mode, ppm_tolerance=ppm_tolerance,
        baseline_filter=baseline_filter, baseline_window=baseline_window,
        cell_signal_threshold=cell_signal_threshold,
        reference_snr_threshold=feature_snr_threshold if reference_snr_threshold is None else reference_snr_threshold,
        reference_noise_floor=reference_noise_floor, noise_window=noise_window, dtype=dtype,
        rt_seconds=rt_seconds,
        **filter_kwargs,
    )
    peaks = denoise_cell_features(
        data, windows, reference_indices=windows["reference_indices"], baseline_filter=baseline_filter,
        baseline_window=baseline_window, noise_window=noise_window, dtype=dtype,
        feature_block_size=feature_block_size, return_full_baseline=return_full_baseline,
        return_feature_diagnostics=return_feature_diagnostics, show_progress=show_progress,
        progress_callback=progress_callback, parallel_workers=parallel_workers, **filter_kwargs,
    )
    return quantify_cell_features(data, windows, peaks, feature_snr_threshold, max_zero_fraction)


def reference_matches(columns, references, ppm_tolerance):
    masses = np.asarray(columns, dtype=np.float64)
    indices = np.asarray([np.abs(masses - value).argmin() for value in references], dtype=np.int64)
    errors = np.abs(masses[indices] - references) / references * 1e6
    return indices, errors, errors <= ppm_tolerance


def _reference_fwhm_seconds(signal, baseline, windows, apex, above_ratio, rt_seconds):
    """Interpolate crossings of half the baseline-corrected reference apex height."""
    widths = np.full(apex.shape, np.nan)
    if rt_seconds is None or not len(windows):
        return widths
    rt = np.asarray(rt_seconds, dtype=float)
    if not np.isfinite(rt).all() or np.any(np.diff(rt) < 0):
        return widths
    residual = signal - baseline
    for cell in range(len(windows)):
        # Include the peak shoulders up to the neighbouring candidate windows.
        lo = windows[cell - 1][1] + 1 if cell else 0
        hi = windows[cell + 1][0] if cell + 1 < len(windows) else len(rt)
        for ref in np.flatnonzero(above_ratio[cell]):
            peak = apex[cell, ref]
            trace = residual[:, ref]
            half = trace[peak] / 2
            if not np.isfinite(half) or half <= 0:
                continue
            left = np.flatnonzero(trace[lo:peak] <= half)
            right = np.flatnonzero(trace[peak + 1:hi] <= half)
            if not len(left) or not len(right):
                continue
            a, b = lo + left[-1], peak + 1 + right[0]
            if not np.isfinite(trace[a:b + 1]).all():
                continue
            start = np.interp(half, trace[a:a + 2], rt[a:a + 2])
            stop = np.interp(half, trace[b - 1:b + 1][::-1], rt[b - 1:b + 1][::-1])
            if stop > start:
                widths[cell, ref] = stop - start
    return widths


def detect_cell_windows(
    data, reference_mz, *, reference_mode="union", ppm_tolerance=10.0,
    baseline_filter=median_filter, baseline_window=51, cell_signal_threshold=5.0,
    reference_snr_threshold=3.0, reference_noise_floor=DEFAULT_REFERENCE_NOISE_FLOOR,
    noise_window=51, dtype=np.float32, reference_min_height=None, rt_seconds=None, **filter_kwargs,
):
    """Find ratio-defined windows and confirm their reference peaks using local SNR."""
    output_dtype = np.dtype(dtype)
    if output_dtype.kind != "f":
        raise TypeError("dtype must be a floating-point dtype")
    if reference_mode not in {"union", "intersection"}:
        raise ValueError("reference_mode must be 'union' or 'intersection'")
    if not np.isfinite(ppm_tolerance) or ppm_tolerance <= 0:
        raise ValueError("ppm_tolerance must be a positive finite number")
    if baseline_window < 1 or noise_window < 2:
        raise ValueError("baseline_window must be positive and noise_window at least 2")
    if not np.isfinite(reference_noise_floor) or reference_noise_floor <= 0:
        raise ValueError("reference_noise_floor must be a positive finite number")
    if not np.isfinite(reference_snr_threshold) or reference_snr_threshold < 0:
        raise ValueError("reference_snr_threshold must be finite and nonnegative")

    references = np.atleast_1d(reference_mz).astype(np.float64)
    if (
        references.size == 0
        or not np.all(np.isfinite(references))
        or np.any(references <= 0)
    ):
        raise ValueError("reference_mz must contain at least one positive finite value")

    mz_values = np.asarray(data.columns, dtype=np.float64)
    reference_indices, ppm_errors, matched = reference_matches(mz_values, references, ppm_tolerance)
    matched_reference_mz = mz_values[reference_indices]
    missing = ~matched
    if np.any(missing):
        details = ", ".join(
            f"{requested:g} (nearest {matched:g}, {error:.3f} ppm)"
            for requested, matched, error in zip(
                references[missing],
                matched_reference_mz[missing],
                ppm_errors[missing],
            )
        )
        raise ValueError(
            "Reference m/z feature was not detected within "
            f"{float(ppm_tolerance):g} ppm: {details}"
        )

    reference_data = data.iloc[:, reference_indices]
    reference_signal = reference_data.to_numpy(dtype=output_dtype, copy=False)
    reference_baseline = _filter(
        reference_signal,
        size=baseline_window,
        filter=baseline_filter,
        **filter_kwargs,
    )
    eps = np.finfo(output_dtype).eps
    ratio_denominator = np.where(reference_baseline == 0, reference_noise_floor,
                                 np.maximum(reference_baseline, eps))
    reference_ratio = reference_signal / ratio_denominator
    reference_masks = reference_ratio > float(cell_signal_threshold)
    cell_mask = (
        np.any(reference_masks, axis=1)
        if reference_mode == "union"
        else np.all(reference_masks, axis=1)
    )

    labeled_mask, n_cells = label(cell_mask.astype(np.int8))
    padded = np.concatenate(([False], cell_mask, [False]))
    transitions = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    stops = np.flatnonzero(transitions == -1)
    window_slices = [slice(int(start), int(stop)) for start, stop in zip(starts, stops)]
    if len(window_slices) != n_cells:
        raise RuntimeError("cell-window labeling produced inconsistent results")

    reference_score = np.mean(reference_ratio, axis=1)
    peak_frames = np.asarray(
        [slc.start + int(np.argmax(reference_score[slc])) for slc in window_slices],
        dtype=np.int64,
    )
    window_ranges = [(slc.start, slc.stop - 1) for slc in window_slices]
    windows = {
        "cell_mask": cell_mask, "labeled_mask": labeled_mask, "peak_frames": peak_frames,
        "window_ranges": window_ranges, "reference_baseline": reference_baseline,
        "reference_signal": reference_signal, "reference_ratio": reference_ratio,
        "reference_indices": reference_indices, "reference_mz_matched": matched_reference_mz,
        "reference_ppm_error": ppm_errors, "reference_noise_floor": float(reference_noise_floor),
        "reference_snr_threshold": float(reference_snr_threshold),
    }
    ref_columns = np.arange(len(references))
    peaks = denoise_cell_features(
        reference_data, windows, reference_indices=ref_columns, baseline_filter=baseline_filter,
        baseline_window=baseline_window, noise_window=noise_window, dtype=dtype,
        show_progress=False, return_apex_frames=True, **filter_kwargs,
    )
    apex = peaks["feature_apex_frames"]
    snr = peaks["snr"]
    above_ratio = reference_masks[apex, ref_columns]
    ref_passed = above_ratio & (snr > 0) & (snr >= reference_snr_threshold)
    combine = np.any if reference_mode == "union" else np.all
    widths = _reference_fwhm_seconds(reference_signal, reference_baseline, window_ranges, apex, above_ratio, rt_seconds)
    windows.update(reference_apex_frames=apex, reference_peak_snr=snr, reference_peak_fwhm_s=widths)
    if reference_min_height is not None:
        windows["reference_confirmed_before_height"] = combine(ref_passed, axis=1)
        height = reference_signal[apex, ref_columns] - reference_baseline[apex, ref_columns]
        ref_passed &= height >= np.asarray(reference_min_height)
    windows["reference_confirmed"] = combine(ref_passed, axis=1)
    return windows


def background_pulse_heights(signal, baseline_window, in_background=None):
    """Collect one positive, baseline-corrected maximum per background excursion."""
    if not len(signal):
        return [np.empty(0) for _ in range(signal.shape[1])]
    residual = signal - _filter(signal, size=baseline_window)
    heights = []
    for samples, trace in zip(signal.T, residual.T):
        positive = np.isfinite(trace) & (trace > 0) & (samples > 0)
        if in_background is not None:
            positive &= in_background
        edges = np.flatnonzero(np.diff(np.r_[False, positive, False]))
        heights.append(np.asarray([trace[start:stop].max() for start, stop in edges.reshape(-1, 2)]))
    return heights


def denoise_cell_features(
    data, windows, *, reference_indices=(), baseline_filter=median_filter,
    baseline_window=51, noise_window=51, dtype=np.float32, feature_block_size=256,
    return_full_baseline=False, return_feature_diagnostics=False, return_apex_frames=False,
    show_progress=True, progress_callback=None, parallel_workers=1, **filter_kwargs,
):
    """Measure baseline-corrected apex heights and SNR in preselected cell windows."""
    if feature_block_size < 1 or baseline_window < 1 or noise_window < 2:
        raise ValueError("window and block sizes must be positive, with noise_window at least 2")
    output_dtype = np.dtype(dtype)
    eps = np.finfo(output_dtype).eps
    X = data.to_numpy(dtype=output_dtype, copy=False)
    n_features = X.shape[1]
    cell_mask = windows.get("noise_exclusion_mask", windows["cell_mask"])
    window_slices = [slice(start, stop + 1) for start, stop in windows["window_ranges"]]
    n_cells = len(window_slices)
    reference_indices = np.asarray(reference_indices, dtype=np.int64)
    reference_noise_floor = windows["reference_noise_floor"]
    baseline_full = np.empty_like(X) if return_full_baseline else None
    noise_full = np.empty(X.shape, dtype=np.float64) if return_feature_diagnostics else None
    apex_frames = np.empty((n_cells, n_features), dtype=np.int64) if return_feature_diagnostics or return_apex_frames else None
    cell_matrix = np.zeros((n_cells, n_features), dtype=output_dtype)
    feature_snr = np.zeros((n_cells, n_features), dtype=np.float64)
    non_cell = (~cell_mask).astype(np.float64)[:, None]
    count = uniform_filter1d(non_cell, size=noise_window, axis=0, mode="constant", cval=0.0) * noise_window

    def extract_block(col_start):
        col_stop = min(col_start + feature_block_size, n_features)
        local_refs = reference_indices[(reference_indices >= col_start) & (reference_indices < col_stop)] - col_start
        X_block = X[:, col_start:col_stop]
        baseline = _filter(
            X_block,
            size=baseline_window,
            filter=baseline_filter,
            **filter_kwargs,
        )
        residual = X_block - baseline
        if baseline_full is not None:
            baseline_full[:, col_start:col_stop] = baseline

        sum_ = uniform_filter1d(
            residual * non_cell,
            size=noise_window,
            axis=0,
            mode="constant",
            cval=0.0,
        ) * noise_window
        sum_sq = uniform_filter1d(
            residual * residual * non_cell,
            size=noise_window,
            axis=0,
            mode="constant",
            cval=0.0,
        ) * noise_window
        mean = np.divide(sum_, count, out=np.zeros_like(sum_), where=count > 0)
        variance = (
            np.divide(sum_sq, count, out=np.zeros_like(sum_sq), where=count > 1)
            - mean * mean
        )
        noise = np.sqrt(np.maximum(variance, 0.0))

        background = residual[~cell_mask]
        if background.shape[0] > 1:
            global_noise = np.nanstd(background, axis=0, ddof=1)
        elif "noise_exclusion_mask" in windows:
            global_noise = np.full(col_stop - col_start, reference_noise_floor)
        else:
            global_noise = np.nanstd(residual, axis=0)
            global_noise[local_refs] = 0
        ref_global_noise = global_noise[local_refs]
        global_noise[local_refs] = np.where(ref_global_noise > eps, ref_global_noise, reference_noise_floor)
        global_noise = np.maximum(global_noise, eps)
        noise = np.where(
            (count > 1) & (noise > eps), noise, global_noise[None, :]
        )
        if noise_full is not None:
            noise_full[:, col_start:col_stop] = noise

        for cell_i, slc in enumerate(window_slices):
            corrected_window = residual[slc]
            apex_local = np.argmax(corrected_window, axis=0)
            feature_index = np.arange(col_stop - col_start)
            corrected_apex = np.maximum(
                corrected_window[apex_local, feature_index], 0.0
            )
            absolute_apex = slc.start + apex_local
            if apex_frames is not None:
                apex_frames[cell_i, col_start:col_stop] = absolute_apex
            local_noise = noise[absolute_apex, feature_index]
            snr = corrected_apex / np.maximum(local_noise, eps)
            cell_matrix[cell_i, col_start:col_stop] = corrected_apex
            feature_snr[cell_i, col_start:col_stop] = snr
    starts = range(0, n_features, feature_block_size)
    workers = min(worker_count(parallel_workers), max(1, len(starts)))
    progress = tqdm(ordered_map(extract_block, starts, workers), total=len(starts),
                    desc="Cell feature extraction", unit="block", disable=not show_progress)
    for block_number, _ in enumerate(progress, 1):
        if progress_callback is not None:
            progress_callback(block_number / len(starts), f"特征提取 block {block_number}/{len(starts)}")

    return {"intensity": cell_matrix, "snr": feature_snr, "baseline": baseline_full,
            "feature_noise": noise_full, "feature_apex_frames": apex_frames}


def quantify_cell_features(data, windows, peaks, feature_snr_threshold=3.0, max_zero_fraction=0.9):
    """Apply feature SNR and zero-fraction thresholds to the measured cell peaks."""
    if not 0 <= max_zero_fraction <= 1:
        raise ValueError("max_zero_fraction must be between 0 and 1")
    cell_matrix = np.where(peaks["snr"] >= float(feature_snr_threshold), peaks["intensity"], 0)
    if len(cell_matrix):
        zero_fraction_values = np.mean(cell_matrix == 0, axis=0)
    else:
        zero_fraction_values = np.ones(data.shape[1], dtype=np.float64)
    keep_mask = zero_fraction_values <= max_zero_fraction
    cell_df = pd.DataFrame(
        cell_matrix[:, keep_mask],
        index=pd.RangeIndex(len(cell_matrix), name="cell"),
        columns=data.columns[keep_mask],
        copy=False,
    )

    result = {
        **windows,
        "cell_df": cell_df,
        "baseline": peaks["baseline"],
        "feature_snr": peaks["snr"][:, keep_mask].astype(cell_matrix.dtype, copy=False),
        "zero_fraction": pd.Series(zero_fraction_values, index=data.columns),
        "kept_columns": pd.Series(keep_mask, index=data.columns),
    }
    if peaks["feature_noise"] is not None:
        result.update(feature_noise=peaks["feature_noise"], feature_apex_frames=peaks["feature_apex_frames"])
    return result
