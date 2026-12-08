from typing import Literal, Tuple, Dict, Any
from scipy.signal import find_peaks
from datetime import datetime
import pyopenms as oms
import pandas as pd
import numpy as np
import os
import logging
from .thermo_raw import load_thermo_raw
from .trim import selected_frames
from ..util.parallel import batches, ordered_map, worker_count

def load_single_file(
    path: str,
    format: Literal['auto', 'mzML', 'mzXML'] = 'mzML',
    msconvert_path=None,
    centroid_ms2=False,
) -> Tuple[oms.MSExperiment, Dict[str, Any]]:
    original_path = os.path.abspath(path)
    source_file = os.path.basename(os.path.normpath(path))
    exp = oms.MSExperiment()
    if format == 'auto':
        suffix = os.path.splitext(path)[1].lower()
        if suffix == '.mzml':
            format = 'mzML'
        elif suffix == '.mzxml':
            format = 'mzXML'
        elif suffix == '.raw':
            exp, raw_metadata = load_thermo_raw(path, centroid_ms2=True) if centroid_ms2 else load_thermo_raw(path)
            metadata = {
                "name": os.path.splitext(source_file)[0],
                "source_file": source_file,
                "path": original_path,
                "converted_from_raw": False,
                **raw_metadata,
            }
            logging.info(f"Loaded Thermo RAW file from: {original_path}")
            return exp, metadata
        else:
            raise ValueError(f"Unsupported MS file format: {suffix or path}")
    if format == 'mzML':
        oms.MzMLFile().load(path, exp)
    elif format == 'mzXML':
        oms.MzXMLFile().load(path, exp)

    timestamp_text = exp.getDateTime().get()
    try:
        timestamp = datetime.strptime(
            timestamp_text, "%Y-%m-%d %H:%M:%S"
        ).timestamp()
    except (TypeError, ValueError):
        timestamp = float("nan")
    metadata = {
        "name": os.path.splitext(source_file)[0],
        "source_file": source_file,
        "path": original_path,
        "timestamp": timestamp,
        "instrument": exp.getInstrument().getName(),
        "converted_from_raw": False,
    }
    logging.info(f"Loaded MS file from: {original_path}")

    return exp, metadata

def orbitrap_resolution_at_mz(mz: float, resolution_200: float) -> float:
    return resolution_200 * np.sqrt(200.0 / mz)

def orbitrap_fwhm_at_mz(mz: float, resolution_200: float) -> float:
    return mz / orbitrap_resolution_at_mz(mz, resolution_200)


def is_centroid_scan(spectrum, resolution_200):
    kind = spectrum.getType()
    if kind == oms.SpectrumSettings.SpectrumType.UNKNOWN and spectrum.size():
        kind = oms.PeakTypeEstimator().estimateType(spectrum)
        if kind == oms.SpectrumSettings.SpectrumType.UNKNOWN:
            # Short mzXML scans sometimes carry neither a type nor enough samples
            # for OpenMS to classify. Isolated ions have no sampled peak shoulders.
            mz = spectrum.get_peaks()[0]
            if not spectrum.isSorted():
                mz = np.sort(mz)
            widths = orbitrap_fwhm_at_mz((mz[1:] + mz[:-1]) / 2, resolution_200)
            return bool(np.all(np.diff(mz) > 3 * widths))
    return kind == oms.SpectrumSettings.SpectrumType.CENTROID

def build_orbitrap_grid(
    mz_range=(100.0, 1000.0),
    resolution_200: float = 70000.0,
    points_per_fwhm: float = 5.0,
) -> np.ndarray:

    mz_min, mz_max = map(float, mz_range)
    if mz_min <= 0 or mz_max <= mz_min:
        raise ValueError("Invalid mz_range.")
    if resolution_200 <= 0:
        raise ValueError("resolution_200 must be positive.")
    if points_per_fwhm <= 0:
        raise ValueError("points_per_fwhm must be positive.")

    grid = [mz_min]
    mz = mz_min
    while mz < mz_max:
        dm = orbitrap_fwhm_at_mz(mz, resolution_200) / points_per_fwhm
        if dm <= 0 or not np.isfinite(dm):
            raise ValueError("Invalid grid spacing encountered.")
        mz = mz + dm
        grid.append(mz)

    grid = np.asarray(grid, dtype=np.float64)
    if grid[-1] > mz_max:
        grid[-1] = mz_max
    elif grid[-1] < mz_max:
        grid = np.append(grid, mz_max)

    return grid


def _prepare_sorted_unique_peaks(mz: np.ndarray, inten: np.ndarray):

    mz = np.asarray(mz, dtype=np.float64)
    inten = np.asarray(inten, dtype=np.float64)

    valid = np.isfinite(mz) & np.isfinite(inten)
    mz = mz[valid]
    inten = inten[valid]

    if mz.size == 0:
        return mz, inten

    if np.any(np.diff(mz) < 0):
        order = np.argsort(mz)
        mz = mz[order]
        inten = inten[order]

    if mz.size > 1:
        uniq_mz, inverse = np.unique(mz, return_inverse=True)
        if uniq_mz.size != mz.size:
            new_inten = np.zeros_like(uniq_mz, dtype=np.float64)
            np.add.at(new_inten, inverse, inten)
            mz = uniq_mz
            inten = new_inten

    return mz, inten

def sum_spec(
    exp: oms.MSExperiment,
    mz_range=(100.0, 1000.0),
    resolution_200: float = 35000.0,
    points_per_fwhm: float = 5.0,
    ms_level: int = 1,
    normalize: bool = False,
    zero_outside: bool = True,
    intensity_dtype=np.float32,
    rt_range=None,
    frame_range=None,
    lockmass_factors=None,
    include_ms2=False,
    frame_ids=None,
    progress_callback=None,
    parallel_workers=1,
):

    mz_min, mz_max = map(float, mz_range)
    mz_grid = build_orbitrap_grid(mz_range=(mz_min, mz_max), resolution_200=resolution_200,
                                   points_per_fwhm=points_per_fwhm)
    frames = selected_frames(exp, ms_level=ms_level, include_ms2=include_ms2, rt_range=rt_range,
                             frame_range=frame_range, frame_ids=frame_ids)
    total = len(frame_ids) if frame_ids is not None else exp.getNrSpectra() if progress_callback else 0
    step = max(total // 100, 1)
    workers = worker_count(parallel_workers)

    def accumulate(selected):
        acc = np.zeros_like(mz_grid, dtype=np.float64)
        total_spectra = 0
        for frame_id, spec in selected:
            mz, inten = spec.get_peaks()
            mz, inten = _prepare_sorted_unique_peaks(mz, inten)

            if mz.size == 0:
                continue
            if lockmass_factors is not None:
                mz = mz / lockmass_factors.get(frame_id, 1.0)

            if mz[-1] < mz_min or mz[0] > mz_max:
                continue

            if lockmass_factors is not None and is_centroid_scan(spec, resolution_200):
                # Distribute each centroid between its two grid points. This preserves
                # intensity and the first mass moment without bridging gaps between ions.
                inside = (mz >= mz_min) & (mz <= mz_max)
                mass, height = mz[inside], inten[inside]
                right = np.clip(np.searchsorted(mz_grid, mass), 1, len(mz_grid) - 1)
                weight = (mass - mz_grid[right - 1]) / (mz_grid[right] - mz_grid[right - 1])
                np.add.at(acc, right - 1, height * (1 - weight))
                np.add.at(acc, right, height * weight)
                total_spectra += 1
                continue

            if zero_outside:
                interp_inten = np.interp(
                    mz_grid,
                    mz,
                    inten,
                    left=0.0,
                    right=0.0
                )
            else:
                interp_inten = np.interp(mz_grid, mz, inten)

            acc += interp_inten
            total_spectra += 1
        return acc, total_spectra

    if workers == 1:
        def tracked_frames():
            for position, frame in enumerate(frames, 1):
                if progress_callback is not None and position % step == 0:
                    progress_callback(position / total)
                yield frame

        acc, total_spectra = accumulate(tracked_frames())
    else:
        def sum_batch(batch):
            result, count = accumulate(batch)
            return result, count, len(batch)

        acc = np.zeros_like(mz_grid, dtype=np.float64)
        total_spectra = 0
        processed = 0
        for partial, count, scanned in ordered_map(sum_batch, batches(frames, 24), workers):
            acc += partial
            total_spectra += count
            processed += scanned
            if progress_callback is not None:
                progress_callback(processed / total)

    if total_spectra == 0:
        levels = f"MS{ms_level}/MS2" if include_ms2 else f"MS{ms_level}"
        raise ValueError(f"No {levels} spectra found.")

    out_intensity = acc / total_spectra if normalize else acc

    spec_out = oms.MSSpectrum()
    spec_out.setMSLevel(ms_level)
    spec_out.setRT(0.0)
    intensity_dtype = np.dtype(intensity_dtype)
    if intensity_dtype.kind != "f":
        raise TypeError("intensity_dtype must be a floating-point dtype.")

    spec_out.set_peaks((
        mz_grid.astype(np.float64, copy=False),
        out_intensity.astype(intensity_dtype, copy=False)
    ))

    spec_out.setMetaValue("n_summed_spectra", int(total_spectra))
    spec_out.setMetaValue("resolution_200", float(resolution_200))
    spec_out.setMetaValue("points_per_fwhm", float(points_per_fwhm))
    spec_out.setMetaValue("mz_min", float(mz_min))
    spec_out.setMetaValue("mz_max", float(mz_max))
    spec_out.setMetaValue("grid_type", "orbitrap_variable_fwhm")
    spec_out.setMetaValue("interpolation", "linear")
    spec_out.setMetaValue("normalized", int(bool(normalize)))

    return spec_out

def _valley_boundary(intensity, first, second):
    between = intensity[first + 1:second]
    minima = np.flatnonzero(between == between.min()) + first + 1
    if len(minima) == 1:
        return int(minima[0]) + 1
    plateaus = np.split(minima, np.flatnonzero(np.diff(minima) > 1) + 1)
    midpoints = np.asarray([(part[0] + part[-1]) // 2 for part in plateaus])
    return int(midpoints[np.argmin(np.abs(midpoints - (first + second) / 2))]) + 1


def _targeted_peak_positions(mz, intensity, peaks, intervals, resolution, window_factor):
    # With nonnegative heights, a weighted centroid cannot leave its sample
    # window. The envelope includes one extra point around the rounded radius.
    if (len(mz) < 3 or mz[0] <= 0 or not np.isfinite(mz).all()
            or not (np.isfinite(resolution) and resolution > 0 and np.isfinite(window_factor))):
        return np.arange(len(peaks))
    spacing = (mz[peaks + 1] - mz[peaks - 1]) / 2
    valid = spacing > 0
    points = np.divide(window_factor * orbitrap_fwhm_at_mz(mz[peaks], resolution), spacing,
                       where=valid, out=np.zeros(len(peaks)))
    radius = np.where(valid, np.clip(np.ceil(points) + 1, 2, len(mz)), 0).astype(np.intp)
    left = np.maximum(0, peaks - radius)
    right = np.minimum(len(mz) - 1, peaks + radius)
    closest = np.searchsorted(intervals[:, 1], mz[left])
    in_range = closest < len(intervals)
    in_range[in_range] = intervals[closest[in_range], 0] <= mz[right[in_range]]
    exceptional = ~np.isfinite(intensity) | (intensity < 0)
    if exceptional.any():
        # A signed peak window can place the centroid outside its m/z span.
        counts = np.r_[0, np.cumsum(exceptional)]
        in_range |= counts[right + 1] > counts[left]
    return np.flatnonzero(in_range)


def extract_peaks(
    spec: oms.MSSpectrum,
    dtype=np.float32,
    mz_dtype=np.float64,
    prominence_ratio: float = None,
    distance: int = 3,
    method: str = "centroid",    
    resolution_200: float = 35000.0, 
    window_fwhm_factor: float = 1.0,   
    centroid_intensity_mode: str = "apex",
    mass_divisor: float = 1.0,
    match_ranges: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:

    # m/z values remain float64 by default because centroid locations and ppm
    # matching are precision-sensitive.  ``dtype`` controls intensity storage and
    # defaults to float32, which is the large-memory path in raw-MS processing.
    intensity_dtype = np.dtype(dtype)
    mz_dtype = np.dtype(mz_dtype)
    if intensity_dtype.kind != "f" or mz_dtype.kind != "f":
        raise TypeError("dtype and mz_dtype must be floating-point dtypes.")

    masses, intensities = spec.get_peaks()
    mz = np.asarray(masses, dtype=mz_dtype)
    if mass_divisor != 1.0:
        mz = mz / mass_divisor
    # Peak localization/centroiding is kept in float64 to preserve the previous
    # numerical behavior near ppm-matching boundaries.  Only the returned peak
    # intensity vector is down-cast to the configurable storage dtype.
    intensity = np.asarray(intensities, dtype=np.float64)

    if mz.size == 0:
        return np.array([], dtype=mz_dtype), np.array([], dtype=intensity_dtype)

    # Ensure sorted
    if mz.size > 1 and np.any(np.diff(mz) < 0):
        order = np.argsort(mz)
        mz = mz[order]
        intensity = intensity[order]

    prom = None
    if prominence_ratio is not None:
        if intensity.size == 0 or np.max(intensity) <= 0:
            return np.array([], dtype=mz_dtype), np.array([], dtype=intensity_dtype)
        prom = np.max(intensity) * prominence_ratio

    peak_idx, _ = find_peaks(
        intensity,
        prominence=prom,
        distance=distance
    )

    if peak_idx.size == 0:
        return np.array([], dtype=mz_dtype), np.array([], dtype=intensity_dtype)

    peak_mz_out = []
    peak_int_out = []

    n = mz.size

    boundaries = {0: 0, len(peak_idx): n}
    positions = range(len(peak_idx))
    if match_ranges is not None:
        positions = _targeted_peak_positions(mz, intensity, peak_idx, match_ranges, resolution_200,
                                            window_fwhm_factor)

    for peak_number in positions:
        i = peak_idx[peak_number]
        mz0 = float(mz[i])

        fwhm = orbitrap_fwhm_at_mz(mz0, resolution_200)

        if i == 0:
            dm_local = float(mz[1] - mz[0]) if n > 1 else np.nan
        elif i == n - 1:
            dm_local = float(mz[-1] - mz[-2])
        else:
            dm_local = float((mz[i + 1] - mz[i - 1]) / 2.0)

        if (not np.isfinite(dm_local)) or dm_local <= 0:
            peak_mz_out.append(mz[i])
            peak_int_out.append(intensity[i])
            continue

        half_window_pts = max(
            1,
            int(np.ceil(window_fwhm_factor * fwhm / dm_local))
        )

        left = max(0, i - half_window_pts)
        right = min(n, i + half_window_pts + 1)
        if method == "centroid":
            for j in (peak_number, peak_number + 1):
                if j not in boundaries:
                    boundaries[j] = _valley_boundary(intensity, peak_idx[j - 1], peak_idx[j])
            left = max(left, boundaries[peak_number])
            right = min(right, boundaries[peak_number + 1])

        mz_win = mz[left:right]
        int_win = intensity[left:right]

        if mz_win.size == 0:
            peak_mz_out.append(mz[i])
            peak_int_out.append(intensity[i])
            continue

        if method == "centroid":
            s = np.sum(int_win)
            if s <= 0:
                peak_mz = mz[i]
            else:
                peak_mz = np.sum(mz_win * int_win) / s

            if centroid_intensity_mode == "apex":
                peak_int = intensity[i]
            elif centroid_intensity_mode == "sum":
                peak_int = s
            else:
                raise ValueError("centroid_intensity_mode must be 'apex' or 'sum'")

            peak_mz_out.append(peak_mz)
            peak_int_out.append(peak_int)
            continue

        elif method == "parabola":
            if i == 0 or i == n - 1:
                peak_mz_out.append(mz[i])
                peak_int_out.append(intensity[i])
                continue

            x1, x2, x3 = float(mz[i - 1]), float(mz[i]), float(mz[i + 1])
            y1, y2, y3 = float(intensity[i - 1]), float(intensity[i]), float(intensity[i + 1])

            x1l = x1 - x2
            x2l = 0.0
            x3l = x3 - x2

            denom = (x1l - x2l) * (x1l - x3l) * (x2l - x3l)
            if denom == 0:
                peak_mz_out.append(mz[i])
                peak_int_out.append(intensity[i])
                continue

            a = (x3l * (y2 - y1) + x2l * (y1 - y3) + x1l * (y3 - y2)) / denom
            b = (x3l**2 * (y1 - y2) + x2l**2 * (y3 - y1) + x1l**2 * (y2 - y3)) / denom
            c = y2

            if a >= 0:
                peak_mz_out.append(mz[i])
                peak_int_out.append(intensity[i])
                continue

            x_peak_local = -b / (2.0 * a)

            if x_peak_local < x1l or x_peak_local > x3l:
                peak_mz_out.append(mz[i])
                peak_int_out.append(intensity[i])
                continue

            peak_mz = x2 + x_peak_local
            peak_int = a * x_peak_local**2 + b * x_peak_local + c

            peak_mz_out.append(peak_mz)
            peak_int_out.append(peak_int)
            continue

        else:
            raise ValueError("method must be 'centroid' or 'parabola'")

    return (
        np.asarray(peak_mz_out, dtype=mz_dtype),
        np.asarray(peak_int_out, dtype=intensity_dtype),
    )

def _window_signal(mz, intensity, targets, half_width, limits, reduction, sigma_fraction, dtype):
    starts = np.searchsorted(mz, limits[0], side="left")
    counts = np.searchsorted(mz, limits[1], side="right") - starts
    covered = counts > 0
    result = np.zeros(len(targets), dtype=dtype)
    if not covered.any():
        return result
    counts = counts[covered]
    offsets = np.cumsum(counts) - counts
    indices = np.repeat(starts[covered] - offsets, counts) + np.arange(counts.sum())
    samples = intensity[indices].astype(np.float64, copy=False)
    if reduction == "max":
        result[covered] = np.maximum.reduceat(samples, offsets)
        return result
    if reduction in {"bartlett", "gaussian"}:
        distance = np.abs(mz[indices] - np.repeat(targets[covered], counts)) / np.repeat(half_width[covered], counts)
        weights = np.maximum(1. - distance, 0.) if reduction == "bartlett" else np.exp(-0.5 * (distance / sigma_fraction)**2)
        samples = samples * weights
    result[covered] = np.add.reduceat(samples, offsets)
    return result


def _nearest_peak_signal(mz, intensity, targets, ppm):
    position = np.searchsorted(mz, targets)
    left = np.maximum(position - 1, 0)
    right = np.minimum(position, len(mz) - 1)
    dl, dr = np.abs(mz[left] - targets), np.abs(mz[right] - targets)
    nearest = np.where(dl <= dr, left, right)
    inside = np.minimum(dl, dr) / targets * 1e6 <= ppm
    return np.where(inside, intensity[nearest], 0)


def align_frame(
        exp: oms.MSExperiment,
        mz_list,
        ppm: float = 10.0,
        ms_level: int = 1,
        aggregate: str = "max",   # "sum" | "max"
        dtype=np.float32,
        mz_dtype=np.float64,
        out=None,
        rt_range=None,
        frame_range=None,
        lockmass_factors=None,
        collect_tic=False,
        include_ms2=False,
        progress_callback=None,
        extraction_method="centroid",
        window_reduction="sum",
        gaussian_sigma_fraction=0.5,
        centroid_match="legacy_max",
        reuse_file_centroids=False,
        raw_centroid_peaks=None,
        parallel_workers=1,
        **kwargs
    ):
    """Align selected spectral frames to a target m/z list.

    Parameters
    ----------
    exp : pyopenms.MSExperiment
        Input experiment.
    mz_list : array-like
        Target m/z values. Their original order defines output columns.
    ppm : float, default=10.0
        Maximum nearest-target mass error in ppm.
    ms_level : int, default=1
        MS level to align.
    parallel_workers : int, default=1
        Worker threads for scan batches. Use 0 for all available logical CPUs.
    aggregate : {"sum", "max"}, default="max"
        Rule used when multiple extracted peaks map to the same target.
    dtype : numpy dtype, default=np.float32
        Intensity/output dtype.
    mz_dtype : numpy dtype, default=np.float64
        m/z computation dtype.
    out : numpy.ndarray, optional
        Writable preallocated array with shape ``(n_frames, n_targets)``.
        When supplied, alignment is written directly into this buffer and no
        separate frame x feature intensity matrix is allocated. The buffer is
        zero-filled before alignment.

    Returns
    -------
    data : pandas.DataFrame
        View-like DataFrame wrapper around the aligned output array.
    peak_meta : pandas.DataFrame
        Retention-time metadata indexed by original frame id.

    Notes
    -----
    Providing ``out`` changes only storage, not matching or aggregation logic.
    The returned DataFrame preserves the historical API.
    Centroid calculations are limited to peaks that could match a target.
    ``extraction_method`` selects centroid matching, profile interpolation, or
    independent ppm windows on the acquired samples. Gaussian sigma is a
    fraction of the ppm half-width, and weights are truncated at that window.
    """

    intensity_dtype = np.dtype(dtype)
    mz_dtype = np.dtype(mz_dtype)
    if intensity_dtype.kind != "f" or mz_dtype.kind != "f":
        raise TypeError("dtype and mz_dtype must be floating-point dtypes.")

    targets = np.asarray(mz_list, dtype=mz_dtype)
    if targets.ndim != 1 or targets.size == 0:
        raise ValueError("mz_list must be a non-empty 1D array-like.")
    if extraction_method not in {"centroid", "window", "linear"}:
        raise ValueError(f"Unknown EIC extraction method: {extraction_method}")
    if extraction_method == "window":
        if not np.isfinite(ppm) or ppm <= 0 or np.any(~np.isfinite(targets) | (targets <= 0)):
            raise ValueError("Window EIC requires positive, finite target masses and ppm tolerance.")
        if window_reduction not in {"sum", "max", "bartlett", "gaussian"}:
            raise ValueError(f"Unknown EIC window intensity rule: {window_reduction}")
        if window_reduction == "gaussian" and not (np.isfinite(gaussian_sigma_fraction) and gaussian_sigma_fraction > 0):
            raise ValueError("Gaussian sigma must be positive and finite.")
    if extraction_method == "centroid":
        if centroid_match not in {"legacy_max", "nearest"}:
            raise ValueError(f"Unknown centroid matching rule: {centroid_match}")
        if not np.isfinite(ppm) or ppm < 0 or np.any(~np.isfinite(targets) | (targets <= 0)):
            raise ValueError("Centroid EIC requires positive, finite target masses and finite nonnegative ppm.")

    order = np.argsort(targets)
    targets_sorted = targets[order]

    n_targets = targets_sorted.size
    resolution = kwargs.get("resolution_200", 70000.0)
    half_width = targets * ppm * 1e-6 if extraction_method == "window" else None
    limits = (targets - half_width, targets + half_width) if half_width is not None else None
    match_ranges = None
    if extraction_method == "centroid":
        padding = targets_sorted * ppm * 1e-6 + 8 * np.spacing(targets_sorted)
        match_ranges = np.column_stack((targets_sorted - padding, targets_sorted + padding))
        if ppm >= 1e6:
            match_ranges = np.array([[match_ranges[:, 0].min(), match_ranges[-1, 1]]])

    spectra = selected_frames(exp, ms_level=ms_level, include_ms2=include_ms2, rt_range=rt_range, frame_range=frame_range)
    if extraction_method != "centroid":
        raw_centroid_peaks = None
    if out is not None or rt_range is not None or not hasattr(exp, "getNrSpectra"):
        spectra = list(spectra)
        capacity = len(spectra)
    else:
        capacity = exp.getNrSpectra()
        if frame_range is not None:
            start, stop = frame_range
            capacity = max(0, min(capacity, int(stop) + 1) - max(0, int(np.ceil(start))))
    rt_list = []
    frame_ids = []
    native_ids = []
    ms_levels = []
    tics = []

    if out is None:
        X = np.zeros((capacity, n_targets), dtype=intensity_dtype)
    else:
        if not isinstance(out, np.ndarray):
            raise TypeError("out must be a writable numpy.ndarray or None.")
        if out.shape != (capacity, n_targets):
            raise ValueError(
                "out has incompatible shape: "
                f"expected {(capacity, n_targets)}, got {out.shape}."
            )
        if not out.flags.writeable:
            raise ValueError("out must be writable.")
        if np.dtype(out.dtype) != intensity_dtype:
            raise TypeError(
                "out dtype must match dtype exactly: "
                f"expected {intensity_dtype.name}, got {out.dtype}."
            )
        X = out
        # ``aligned_matrix`` is allocated with np.empty in the multi-file path.
        # Zero the assigned row slice before sparse peak writes so unmatched
        # frame-feature entries retain the same value as the historical
        # np.zeros-based implementation.
        X.fill(0)

    def align_one(row_idx, frame_id, spec, stored_peaks):
        divisor = 1.0 if lockmass_factors is None else lockmass_factors.get(frame_id, 1.0)
        if extraction_method != "centroid":
            mz, inten = spec.get_peaks()
            if not mz.size:
                return
            if extraction_method == "linear" and is_centroid_scan(spec, resolution):
                raise ValueError(f"Profile interpolation requires profile spectra (frame {frame_id} is centroided).")
            if divisor != 1.:
                mz = mz / divisor
            if not spec.isSorted():
                order_by_mass = np.argsort(mz, kind="stable")
                mz, inten = mz[order_by_mass], inten[order_by_mass]
            if extraction_method == "linear":
                X[row_idx] = np.interp(targets, mz, inten, left=0., right=0.)
            else:
                X[row_idx] = _window_signal(mz, inten, targets, half_width, limits, window_reduction,
                                            gaussian_sigma_fraction, intensity_dtype)
            return
        if stored_peaks is None and (
            (lockmass_factors is not None and is_centroid_scan(spec, resolution))
            or ((reuse_file_centroids or centroid_match == "nearest")
                and spec.getType() == oms.SpectrumSettings.SpectrumType.CENTROID)
        ):
            stored_peaks = spec.get_peaks()
        if stored_peaks is not None:
            mz, inten = stored_peaks
            if divisor != 1.:
                mz = mz / divisor
        else:
            mz, inten = extract_peaks(
                spec, dtype=dtype, mz_dtype=mz_dtype, mass_divisor=divisor,
                prominence_ratio=kwargs.get("prominence_ratio", None),
                distance=kwargs.get("distance", 3),
                method=kwargs.get("method", "centroid"),
                resolution_200=resolution,
                window_fwhm_factor=kwargs.get("window_fwhm_factor", 1.0),
                centroid_intensity_mode=kwargs.get("centroid_intensity_mode", "apex"),
                match_ranges=match_ranges,
            )

        if mz.size == 0:
            return

        mz = np.asarray(mz, dtype=mz_dtype)
        inten = np.asarray(inten, dtype=intensity_dtype)

        if mz.size >= 2 and np.any(np.diff(mz) < 0):
            idx = np.argsort(mz)
            mz = mz[idx]
            inten = inten[idx]

        if centroid_match == "nearest":
            X[row_idx] = _nearest_peak_signal(mz, inten, targets, ppm)
            return

        # For each extracted peak, find nearest target
        pos = np.searchsorted(targets_sorted, mz)

        left_idx = pos - 1
        right_idx = pos

        left_valid = left_idx >= 0
        right_valid = right_idx < n_targets

        left_ppm = np.full(mz.shape, np.inf, dtype=np.float64)
        right_ppm = np.full(mz.shape, np.inf, dtype=np.float64)

        if np.any(left_valid):
            t_left = targets_sorted[left_idx[left_valid]]
            left_ppm[left_valid] = np.abs(mz[left_valid] - t_left) / t_left * 1e6

        if np.any(right_valid):
            t_right = targets_sorted[right_idx[right_valid]]
            right_ppm[right_valid] = np.abs(mz[right_valid] - t_right) / t_right * 1e6

        choose_left = left_ppm <= right_ppm
        best_idx = np.where(choose_left, left_idx, right_idx)
        best_ppm = np.where(choose_left, left_ppm, right_ppm)

        matched = (best_idx >= 0) & (best_idx < n_targets) & (best_ppm <= ppm)
        if not np.any(matched):
            return

        # ``best_idx`` indexes the sorted target array.  Map matched indices back
        # to the original target-column order *before* writing.  This is
        # mathematically equivalent to the previous final ``X[:, inv_order]``
        # operation, but avoids allocating a second full frame x feature matrix.
        tgt_idx = order[best_idx[matched]]
        tgt_int = inten[matched].astype(intensity_dtype, copy=False)

        if aggregate == "sum":
            np.add.at(X[row_idx], tgt_idx, tgt_int)

        elif aggregate == "max":
            s = np.argsort(tgt_idx)
            tgt_idx_s = tgt_idx[s]
            tgt_int_s = tgt_int[s]

            uniq, start = np.unique(tgt_idx_s, return_index=True)
            max_vals = np.maximum.reduceat(tgt_int_s, start)
            X[row_idx, uniq] = np.maximum(X[row_idx, uniq], max_vals)

        else:
            raise ValueError("aggregate must be 'sum' or 'max'")

    def frame_rows():
        for row_idx, (frame_id, spec) in enumerate(spectra):
            rt_list.append(spec.getRT())
            frame_ids.append(frame_id)
            native_ids.append(spec.getNativeID())
            ms_levels.append(spec.getMSLevel())
            if collect_tic:
                tics.append(spec.calculateTIC())
            # Read from the RAW handle before dispatching rows to worker threads.
            stored_peaks = None
            if raw_centroid_peaks is not None and spec.metaValueExists("thermo_scan_number"):
                stored_peaks = raw_centroid_peaks(int(spec.getMetaValue("thermo_scan_number")))
            yield row_idx, frame_id, spec, stored_peaks

    workers = worker_count(parallel_workers)
    step = max(capacity // 100, 1)
    if workers == 1:
        for row in frame_rows():
            if progress_callback is not None and row[0] % step == 0:
                progress_callback(row[0] / capacity)
            align_one(*row)
    else:
        def align_batch(batch):
            for row in batch:
                align_one(*row)
            return batch[-1][0] + 1

        for done in ordered_map(align_batch, batches(frame_rows(), 24), workers):
            if progress_callback is not None:
                progress_callback(done / capacity)

    if not frame_ids:
        levels = f"MS{ms_level}/MS2" if include_ms2 else f"MS{ms_level}"
        raise ValueError(f"No {levels} spectra found.")
    if progress_callback is not None:
        progress_callback(1.)
    df = pd.DataFrame(X[:len(frame_ids)], index=frame_ids, columns=targets)
    df.index.name = "frame"

    rt_df = pd.DataFrame(
        {
            "rt": rt_list,
            "ms_level": np.asarray(ms_levels, dtype=np.int8),
            "native_id": native_ids,
        },
        index=frame_ids,
    )
    if collect_tic:
        rt_df["tic"] = tics

    return df, rt_df
