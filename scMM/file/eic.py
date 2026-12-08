"""A bounded excerpt of the aligned frame signals that drove cell detection."""
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from scipy import sparse

from .io import align_frame
from .thermo_raw import open_thermo_centroids


def align_file_eic(path, experiment, targets, ppm, *, resolution, settings, **selection):
    """Apply the same extraction parameters to a workflow or a fresh preview."""
    reuse = settings["reuse_file_centroids"]
    native = reuse and settings["extraction_method"] == "centroid" and Path(path).suffix.lower() == ".raw"
    with (open_thermo_centroids(path) if native else nullcontext()) as peaks:
        return align_frame(
            experiment, targets, ppm, resolution_200=resolution,
            prominence_ratio=settings.get("prominence_ratio"), distance=settings.get("peak_distance", 3),
            extraction_method=settings["extraction_method"], window_reduction=settings["window_reduction"],
            gaussian_sigma_fraction=settings["gaussian_sigma_fraction"], centroid_match=settings["centroid_match"],
            centroid_intensity_mode=settings["centroid_intensity_mode"], reuse_file_centroids=reuse,
            raw_centroid_peaks=peaks, **selection,
        )


def extraction_preview(frame_data, rt_seconds, detection, source_file, *, shared_axis=False, tic=None,
                       reference_trace=None):
    rt = np.asarray(rt_seconds, dtype=float)
    valid = np.isfinite(rt) & (rt >= 0)
    if not valid.any():
        return None
    apex = np.zeros(len(rt), dtype=bool)
    apex[detection["peak_frames"]] = True
    confirmed_apex = np.zeros(len(rt), dtype=bool)
    confirmed_apex[detection["peak_frames"][detection["reference_confirmed"]]] = True
    start = float(rt[valid].min())
    if (valid & apex).any():
        first_cell = float(rt[valid & apex].min())
        if first_cell > start + 1200:
            start = first_cell - 60
    rows = np.flatnonzero(valid & (rt >= start) & (rt <= start + 1200))
    refs = list(dict.fromkeys(detection["reference_indices"].tolist()))
    retained = detection["kept_columns"].to_numpy(dtype=bool)
    keep = np.ones_like(retained) if shared_axis else retained.copy()
    if reference_trace is None:
        keep[refs] = True
    cols = np.flatnonzero(keep)
    values = frame_data.to_numpy(copy=False)[np.ix_(rows, cols)]
    ids = frame_data.columns[cols].astype(str).to_numpy(dtype=str)
    local_mz = np.asarray(frame_data.columns[cols], dtype=float)
    if not shared_axis:
        ids[~retained[cols]] = ""
    reference_columns = np.searchsorted(cols, refs)
    if reference_trace is not None:
        reference_columns = np.arange(len(cols), len(cols) + len(refs))
        values = np.column_stack((values, reference_trace.to_numpy(copy=False)[np.ix_(rows, refs)]))
        ids = np.concatenate((ids, np.full(len(refs), "")))
        local_mz = np.concatenate((local_mz, np.asarray(reference_trace.columns[refs], dtype=float)))
    if np.count_nonzero(values) * (values.itemsize + 4) + (values.shape[1] + 1) * 4 < values.nbytes:
        values = sparse.csc_matrix(values)
    preview = dict(source_file=Path(source_file).name, source_path=str(Path(source_file).resolve()),
                   rt_seconds=rt[rows], frame_id=frame_data.index.to_numpy(dtype=np.int64)[rows],
                   cell_window=np.asarray(detection["cell_mask"], dtype=bool)[rows], cell_apex=apex[rows],
                   confirmed_apex=confirmed_apex[rows],
                   feature_ids=ids, local_mz=local_mz,
                   reference_columns=reference_columns, intensity=values)
    if tic is not None:
        preview["tic"] = np.asarray(tic, dtype=float)[rows]
    return preview


def select_preview_features(preview, feature_map):
    """Keep final feature IDs and the reference traces, including filtered references."""
    local_ids = preview["feature_ids"]
    ids = np.asarray([feature_map.get(key, "") for key in local_ids], dtype=str)
    refs = preview["reference_columns"]
    keep = ids != ""
    keep[refs] = True
    cols = np.flatnonzero(keep)
    result = dict(preview, feature_ids=ids[cols], reference_columns=np.searchsorted(cols, refs))
    if len(cols) != len(ids):
        result.update(local_mz=preview["local_mz"][cols], intensity=preview["intensity"][:, cols])
    return result


def eic_trace(preview, columns):
    # The independent-axis merge uses the maximum when several local peaks map to one feature.
    values = preview["intensity"][:, columns]
    if sparse.issparse(values):
        values = values.toarray()
    return np.max(values, axis=1)
