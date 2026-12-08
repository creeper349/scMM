from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def chromatogram_preview(
    path,
    reference_mz=(),
    *,
    ppm=10.0,
    msconvert_path=None,
    progress_callback=None,
    exclude_ms2=True,
    eic_settings=None,
    resolution=35000.,
):
    """Return TIC and EIC traces for the requested scan levels."""
    from scMM.file.io import load_single_file
    from scMM.file.trim import selected_frames

    if progress_callback is not None:
        progress_callback(0., "读取质谱文件")
    exp, metadata = load_single_file(
        str(path), format="auto", msconvert_path=msconvert_path
    )
    references = np.atleast_1d(reference_mz).astype(float)
    if eic_settings is not None and references.size:
        from scMM.file.eic import align_file_eic
        from scMM.processing_graph import EIC_DEFAULTS

        updates = (None if progress_callback is None else
                   lambda fraction: progress_callback(.2 + .8 * fraction, "提取 TIC / EIC"))
        values, frames = align_file_eic(
            path, exp, references, ppm, resolution=resolution, settings={**EIC_DEFAULTS, **eic_settings},
            include_ms2=not exclude_ms2, collect_tic=True, progress_callback=updates,
        )
        traces = pd.DataFrame({"scan": np.arange(len(frames)), "frame_id": frames.index,
                               "rt": frames["rt"].to_numpy(), "tic": frames["tic"].to_numpy()})
        for i, target in enumerate(references):
            traces[f"eic_{np.format_float_positional(target, trim='-')}"] = values.iloc[:, i].to_numpy()
        return traces, metadata
    tolerances = np.abs(references) * float(ppm) * 1e-6
    windows = [(f"eic_{np.format_float_positional(target, trim='-')}", low, high)
               for target, low, high in zip(references, references - tolerances, references + tolerances)]
    if hasattr(exp, "extractXICsFromMatrix") and exp.isSorted(True) and all(low <= high for _, low, high in windows):
        if progress_callback is not None:
            progress_callback(0.5, "提取 TIC / EIC")
        frame = _openms_chromatograms(exp, windows, exclude_ms2)
        if frame is not None:
            if progress_callback is not None:
                progress_callback(1.0, "提取 TIC / EIC")
            return frame, metadata

    spectra = list(selected_frames(exp, include_ms2=not exclude_ms2))
    rows = []
    total = max(1, len(spectra))
    for index, (frame_id, spec) in enumerate(spectra):
        mz, intensity = spec.get_peaks()
        mz = np.asarray(mz, dtype=float)
        intensity = np.asarray(intensity, dtype=float)
        if mz.size > 1 and np.any(np.diff(mz) < 0):
            order = np.argsort(mz)
            mz, intensity = mz[order], intensity[order]
        row = {
            "scan": index,
            "frame_id": frame_id,
            "rt": float(spec.getRT()),
            "tic": float(np.nansum(intensity)),
        }
        for name, low, high in windows:
            left = np.searchsorted(mz, low, side="left")
            right = np.searchsorted(mz, high, side="right")
            row[name] = float(np.nansum(intensity[left:right]))
        rows.append(row)
        if progress_callback is not None and (index % max(1, total // 100) == 0):
            progress_callback((index + 1) / total, f"读取质谱帧 {index + 1}/{total}")
    return pd.DataFrame(rows), metadata


def _openms_chromatograms(exp, windows, exclude_ms2):
    from pyopenms import MatrixDouble
    from scMM.file.trim import selected_frames

    selected = [(frame_id, spec.getMSLevel()) for frame_id, spec in
                selected_frames(exp, include_ms2=not exclude_ms2)]
    if not selected:
        return pd.DataFrame()

    frame_ids, levels = np.asarray(selected).T
    names = ["tic", *(name for name, _, _ in windows)]
    ranges = [[-np.inf, np.inf, -np.inf, np.inf],
              *[[low, high, -np.inf, np.inf] for _, low, high in windows]]
    matrix = MatrixDouble()
    matrix.set_matrix(np.asarray(ranges, dtype=np.float64))
    times = np.empty(len(selected))
    values = np.empty((len(selected), len(names)))
    # OpenMS returns each MS level in acquisition order. Reinsert its points
    # by scan position so duplicate retention times keep their own frame IDs.
    for level in np.unique(levels):
        rows = np.flatnonzero(levels == level)
        traces = exp.extractXICsFromMatrix(matrix, int(level), b"sum")
        if len(traces) != len(names):
            return None
        for column, trace in enumerate(traces):
            rt, intensity = trace.get_peaks()
            if len(rt) != len(rows) or not np.isfinite(intensity).all():
                return None
            values[rows, column] = intensity
            if column == 0:
                times[rows] = rt
    frame = pd.DataFrame({"scan": np.arange(len(selected)), "frame_id": frame_ids, "rt": times})
    for name, column in zip(names, values.T):
        frame[name] = column
    return frame


def spectrum_preview(path, scan_index=0, *, frame_id=None, msconvert_path=None):
    """Read a scan by its MS1 index or its original frame index."""
    from scMM.file.io import load_single_file

    exp, metadata = load_single_file(
        str(path), format="auto", msconvert_path=msconvert_path
    )
    if frame_id is not None:
        frame_id = int(frame_id)
        count = exp.getNrSpectra()
        if not 0 <= frame_id < count:
            raise ValueError(f"Original frame {frame_id} is outside the source file (0–{count - 1}).")
        spectrum = exp.getSpectrum(frame_id)
        if spectrum.getMSLevel() != 1:
            raise ValueError(f"Original frame {frame_id} is MS{spectrum.getMSLevel()}. This view shows MS1 spectra.")
    else:
        spectra = [spec for spec in exp if spec.getMSLevel() == 1]
        count = len(spectra)
        if not count:
            raise ValueError("No MS1 spectra were found")
        scan_index = min(max(0, int(scan_index)), count - 1)
        spectrum = spectra[scan_index]
        metadata["ms1_scan_index"] = scan_index
    mz, intensity = spectrum.get_peaks()
    frame = pd.DataFrame(
        {"mz": np.asarray(mz, dtype=float), "intensity": np.asarray(intensity, dtype=float)}
    )
    return frame, float(spectrum.getRT()), count, metadata


def cell_detection_preview(
    path,
    reference_mz,
    *,
    reference_mode="union",
    msconvert_path=None,
    progress_callback=None,
    **kwargs,
):
    """Run the production cell detector and return reference traces for preview."""
    from scMM.file.data import CyESIData

    captured = {}

    def hook(stage, payload):
        if stage != "find_cells":
            return
        signal = payload["signal"]
        references = np.asarray(payload["reference_mz"], dtype=float)
        columns = np.asarray(signal.columns, dtype=float)
        frame = pd.DataFrame(index=signal.index)
        frame_obs = payload.get("frame_obs")
        frame["x"] = (
            frame_obs.loc[signal.index, "rt"].to_numpy(dtype=float)
            if frame_obs is not None and "rt" in frame_obs
            else np.arange(len(signal), dtype=float)
        )
        for target in references:
            column = int(np.abs(columns - target).argmin())
            frame[f"m/z {np.format_float_positional(target, trim='-')}"] = signal.iloc[:, column].to_numpy(dtype=float)
        frame["cell_window"] = np.asarray(payload["cell_mask"], dtype=bool)
        frame["cell_apex"] = False
        apices = np.asarray(payload["cell_idx"], dtype=int)
        frame.iloc[apices, frame.columns.get_loc("cell_apex")] = True
        frame["confirmed_apex"] = False
        frame.iloc[apices[payload["cell_confirmed"]], frame.columns.get_loc("confirmed_apex")] = True
        captured["frame"] = frame

    data = CyESIData.load_from_file(
        Path(path),
        reference_mz=reference_mz,
        reference_mode=reference_mode,
        msconvert_path=msconvert_path,
        debug_hook=hook,
        show_progress=False,
        progress_callback=progress_callback,
        **kwargs,
    )
    if "frame" not in captured:
        raise RuntimeError("Cell preview was not produced")
    return captured["frame"], data
