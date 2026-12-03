"""Execute a processing graph with the existing acquisition and peak kernels."""
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyopenms as oms

from .acquisition import resolve_ms_files
from .data import CyESIData, _release_memory_to_os
from .io import align_frame, extract_peaks, load_single_file, sum_spec
from .lockmass import LockMassConfig, correction_factors, fit_lockmass, lockmass_metadata
from .mass_axis import cluster_mass_axes, read_mass_axis
from .thermo_raw import open_thermo_centroids
from .trim import ranges_for_file
from ..processing_graph import COMMON_PARAMETERS, EIC_DEFAULTS, NODE_TYPES, config_json, execution_order
from ..util.peak import denoise_cell_features, detect_cell_windows, filter_spectrum, quantify_cell_features, reference_matches


@dataclass
class Spectrum:
    mz: np.ndarray
    intensity: np.ndarray
    source: str
    resolution: float


@dataclass
class MassAxis:
    mz: np.ndarray
    source: str
    spectrum: Spectrum | None = None
    local_axes: dict | None = None
    reference_mz: list[float] | None = None


@dataclass
class FrameSource:
    files: list
    bounds: tuple[float, float]
    resolution: float
    exclude_ms2: bool
    lockmass: LockMassConfig | None


@dataclass
class Traces:
    axis: MassAxis | dict
    frames: dict
    metadata: dict
    ppm: float
    source: FrameSource

    def axis_for(self, path):
        return self.axis[path] if isinstance(self.axis, dict) else self.axis

    def read(self, path):
        item = self.frames[path]
        if isinstance(item, Path):
            return pd.DataFrame(np.load(item, allow_pickle=False), index=self.metadata[path].index,
                                columns=self.axis_for(path).mz, copy=False)
        return item


@dataclass
class Windows:
    eic: Traces
    reference_mz: np.ndarray
    reference_mode: str
    detected: dict

    def check_frames(self, path, index):
        if not self.eic.metadata[path].index.equals(index):
            raise ValueError(f"Cell windows and feature EIC use different frames in {path.name}.")


def _frame_source(files, params):
    bounds = float(params["mz_min"]), float(params["mz_max"])
    if not 0 < bounds[0] < bounds[1]:
        raise ValueError("m/z range must satisfy 0 < mz_min < mz_max")
    return FrameSource(files, bounds, float(params["resolution"]), params["exclude_ms2"],
                       LockMassConfig.from_settings(params["lockmass"]))


def _reference_values(values, bounds):
    from ..workflows import parse_reference_mz

    masses = np.asarray(parse_reference_mz(values) if isinstance(values, str) else values, dtype=float)
    if masses.ndim != 1 or not len(masses) or not np.all((masses > bounds[0]) & (masses < bounds[1])):
        raise ValueError(f"Reference m/z must lie strictly between {bounds[0]:g} and {bounds[1]:g}.")
    return masses


class ProcessingRun:
    def __init__(self, config, assets, directory, *, save_preview, metadata):
        self.config = config
        self.assets = assets
        self.directory = directory
        self.save_preview = save_preview
        self.metadata = metadata
        self.calibrations = {}
        self.records = {}
        self.current_path = self.experiment = None

    def source(self, path, frames, report):
        selection = ranges_for_file(path, self.config.file_ranges, rt_range=self.config.rt_range,
                                    frame_range=self.config.frame_range)
        if path != self.current_path:
            self.experiment = None
            if self.current_path is not None:
                _release_memory_to_os()
            report(0., f"读取质谱文件 · {path.name}")
            experiment, meta = load_single_file(str(path), format="auto", msconvert_path=self.config.msconvert_path or None)
            report(.35, path.name)
            self.experiment, self.current_path = experiment, path
            self.records[path] = {**meta, "source_file": path.name, "path": str(path.resolve())}
        calibration_key = (path, frames.lockmass, frames.resolution)
        if frames.lockmass is not None and calibration_key not in self.calibrations:
            self.calibrations[calibration_key] = fit_lockmass(self.experiment, frames.lockmass, path, selection,
                                                             frames.resolution,
                                                             lambda value, message: report(.35 + .65 * value, message))
        return self.experiment, {**selection, "include_ms2": not frames.exclude_ms2,
                                 "lockmass_factors": correction_factors(self.calibrations.get(calibration_key))}

    def summed_spectrum(self, frames, windows, params, report, *, per_file=False):
        mz, total = None, None
        combined = {}
        method = "sum" if windows is None else "sum_cell_frames"
        files = frames.files
        for i, path in enumerate(files):
            selected = None
            if windows is not None:
                detected = windows.detected[path]
                ids = windows.eic.metadata[path].index.to_numpy()
                selected = {frame for (start, stop), keep in zip(detected["window_ranges"], detected["reference_confirmed"])
                            if keep for frame in ids[start:stop + 1]}
                if not selected:
                    if per_file:
                        raise ValueError(f"No confirmed cell frames are available in {path.name}.")
                    continue
            file_report = lambda fraction, message: report((i + fraction) / len(files), message)
            experiment, selection = self.source(path, frames, lambda fraction, message: file_report(.12 * fraction, message))
            spectrum = sum_spec(
                experiment, mz_range=frames.bounds, resolution_200=frames.resolution,
                points_per_fwhm=params["resample_points_per_fwhm"], frame_ids=selected,
                progress_callback=lambda value: file_report(.12 + .88 * value, path.name), **selection,
            )
            grid, intensity = spectrum.get_peaks()
            if per_file:
                combined[path] = Spectrum(grid.copy(), intensity.copy(), method, frames.resolution)
            elif mz is None:
                mz, total = grid.copy(), intensity.astype(np.float64)
            else:
                total += intensity
            file_report(1., path.name)
        if per_file:
            return combined
        if mz is None:
            raise ValueError("No confirmed cell frames are available for the summed spectrum.")
        return Spectrum(mz, total.astype(np.float32), method, frames.resolution)

    def pick_masses(self, spectrum, params):
        if isinstance(spectrum, dict):
            return {path: self.pick_masses(value, params) for path, value in spectrum.items()}
        profile = oms.MSSpectrum()
        profile.setMSLevel(1)
        profile.set_peaks((spectrum.mz, spectrum.intensity))
        filtered = filter_spectrum(profile, snr_threshold=params["ms_peak_snr_threshold"], dtype=np.float32)
        mz, _ = extract_peaks(filtered, dtype=np.float32, mz_dtype=np.float64,
                              prominence_ratio=params["prominence_ratio"], distance=params["peak_distance"],
                              resolution_200=spectrum.resolution)
        if not len(mz):
            raise ValueError("No m/z features were detected in the summed spectrum.")
        if spectrum.source == "uploaded_spectrum":
            mz = np.unique(mz)
        return MassAxis(mz, spectrum.source, spectrum)

    def import_axis(self, key, spectrum, frames):
        if key not in self.assets:
            raise ValueError(f"Select a file for {key}.")
        mz, intensity = read_mass_axis(self.assets[key], spectrum=spectrum)
        keep = (mz >= frames.bounds[0]) & (mz <= frames.bounds[1])
        if not keep.any():
            raise ValueError("The uploaded mass axis has no values in the processing m/z range.")
        if spectrum:
            return Spectrum(mz[keep], intensity[keep].astype(np.float32), "uploaded_spectrum", frames.resolution)
        return MassAxis(mz[keep], "uploaded_mz_list")

    def eic(self, frames, axis, key, params, report):
        traces = Traces(axis, {}, {}, float(params["ppm_tol"]), frames)
        if traces.ppm <= 0 or not np.isfinite(traces.ppm):
            raise ValueError("ppm tolerance must be positive and finite.")
        files = frames.files
        for i, path in enumerate(files):
            file_report = lambda fraction, message: report((i + fraction) / len(files), message)
            experiment, selection = self.source(path, frames, lambda fraction, message: file_report(.12 * fraction, message))
            target = traces.axis_for(path)
            read_native = (params["reuse_file_centroids"] and params["extraction_method"] == "centroid"
                           and params["centroid_match"] == "nearest" and path.suffix.lower() == ".raw")
            with (open_thermo_centroids(path) if read_native else nullcontext()) as raw_centroid_peaks:
                values, meta = align_frame(
                    experiment, target.mz, traces.ppm, resolution_200=frames.resolution,
                    prominence_ratio=params["prominence_ratio"], distance=params["peak_distance"],
                    extraction_method=params["extraction_method"], window_reduction=params["window_reduction"],
                    gaussian_sigma_fraction=params["gaussian_sigma_fraction"], centroid_match=params["centroid_match"],
                    centroid_intensity_mode=params["centroid_intensity_mode"], raw_centroid_peaks=raw_centroid_peaks,
                    collect_tic=self.save_preview and i == 0,
                    progress_callback=lambda value: file_report(.12 + .88 * value, path.name),
                    targeted=True,
                    **selection,
                )
            if len(files) > 1 and target.source != "reference":
                destination = self.directory / f"{key}-{i}.npy"
                np.save(destination, values.to_numpy(copy=False), allow_pickle=False)
                traces.frames[path] = destination
            else:
                traces.frames[path] = values
            traces.metadata[path] = meta
            file_report(1., path.name)
        return traces

    def cells(self, traces, params, report):
        refs = _reference_values(params["reference_mz"], traces.source.bounds)
        threshold = params["reference_snr_threshold"]
        detected = {}
        for i, path in enumerate(traces.frames):
            detected[path] = detect_cell_windows(
                traces.read(path), refs, reference_mode=params["reference_mode"], ppm_tolerance=traces.ppm,
                baseline_window=params["baseline_window"], noise_window=params["noise_window"],
                cell_signal_threshold=params["cell_threshold"], reference_noise_floor=params["reference_noise_floor"],
                reference_snr_threshold=params["feature_snr"] if threshold is None else threshold,
            )
            report((i + 1) / len(traces.frames), path.name)
        if isinstance(traces.axis, MassAxis) and traces.axis.source == "reference" and not any(
            result["reference_signal"].any() for result in detected.values()
        ):
            raise ValueError("No reference peaks were observed within the EIC ppm tolerance in the selected frames.")
        return Windows(traces, refs, params["reference_mode"], detected)

    def denoise(self, traces, windows, params, report):
        self.experiment = self.current_path = None
        _release_memory_to_os()
        peaks = {}
        for i, path in enumerate(traces.frames):
            if path not in windows.detected:
                raise ValueError(f"Cell windows are missing for {path.name}.")
            values = traces.read(path)
            windows.check_frames(path, values.index)
            refs, _, matched = reference_matches(values.columns, windows.reference_mz, traces.ppm)
            peaks[path] = denoise_cell_features(
                values, windows.detected[path], reference_indices=refs[matched],
                baseline_window=params["baseline_window"], noise_window=params["noise_window"],
                feature_block_size=params["feature_block_size"], show_progress=False,
                progress_callback=lambda fraction, message: report((i + fraction) / len(traces.frames),
                                                                   f"{path.name} · {message}"),
            )
        return traces, windows, peaks

    def make_result(self, inputs, params, *, feature_snr, batch, report):
        traces, windows, peaks = inputs
        independent = batch and isinstance(traces.axis, dict)
        records, objects = [], []
        frame_fields = list(params["frame_metadata"])
        source = traces.source
        exclude_ms2 = source.exclude_ms2
        calibrations = {path: self.calibrations[path, source.lockmass, source.resolution]
                        for path in traces.frames if (path, source.lockmass, source.resolution) in self.calibrations}
        if not exclude_ms2 and "ms_level" not in frame_fields:
            frame_fields.append("ms_level")
        levels = {"ms_level": 1} if exclude_ms2 else {"ms_levels": [1, 2]}
        for i, path in enumerate(traces.frames):
            data, meta = traces.read(path), traces.metadata[path]
            preview = self.save_preview and i == 0
            quantified = quantify_cell_features(data, windows.detected[path], peaks[path],
                                                feature_snr, params["max_zero_fraction"])
            record = self.records[path].copy()
            frame_obs = CyESIData._frame_obs(meta, path, record, frame_fields, self.metadata)
            obj = CyESIData._from_aligned_frames(
                data, frame_obs, reference_mz=windows.reference_mz, reference_mode=windows.reference_mode,
                source_file=path, file_meta=record, dtype=np.float32, extraction_result=quantified,
                preview_rt=meta.get("rt") if preview else None, preview_tic=meta.get("tic"),
                shared_preview=batch and not independent,
                reference_trace=windows.eic.read(path) if preview and windows.eic is not traces else None,
            )
            axis = traces.axis_for(path)
            obj.uns["processing"].update(ppm_tol=traces.ppm, resolution=source.resolution, mz_range=list(source.bounds), **levels)
            if path in calibrations:
                obj.uns["lockmass"] = lockmass_metadata(source.lockmass, [calibrations[path]])
            if axis.spectrum is not None and (independent or not batch):
                obj.uns["summed_spectra"] = {path.name: self.spectrum_record(axis, obj, levels, source.bounds)}
            records.append((path, {**record, "n_cells": int(obj.n_obs)}))
            objects.append(obj)
            report((i + 1) / (len(traces.frames) + int(batch)), path.name)

        axis = traces.axis_for(records[0][0])
        spectrum = axis.spectrum
        if independent:
            inputs = self.config.input_path
            dataset = Path(inputs).name if isinstance(inputs, (str, Path)) else "selected_files"
            merge_ppm = params["feature_merge_ppm"]
            result = CyESIData._merge_independent_objects(objects, ppm_tolerance=merge_ppm, dataset_name=dataset)
            CyESIData._finish_independent_objects(result, objects, merge_ppm, source.resolution, exclude_ms2, source.bounds)
        elif batch:
            result = CyESIData._merge_shared_objects(
                objects, records, dataset=self.config.input_path, dtype=np.float32, reference_mz=windows.reference_mz,
                reference_mode=windows.reference_mode, ppm_tol=traces.ppm, resolution=source.resolution,
                mz_range=source.bounds, exclude_ms2=exclude_ms2, mz_list=axis.mz,
                spectrum_data=(spectrum.mz, spectrum.intensity) if spectrum else None,
                mass_axis=True if axis.source.startswith("uploaded_") else None,
                lockmass=source.lockmass, calibrations=calibrations,
            )
        else:
            result = objects[0]
        if axis.local_axes:
            result.uns["summed_spectra"] = {path.name: self.spectrum_record(local, result, levels, source.bounds)
                                            for path, local in axis.local_axes.items() if local.spectrum is not None}
        if axis.source.startswith("uploaded_"):
            result.uns["processing"]["mass_axis_source"] = axis.source
        elif axis.source == "candidate_union":
            result.uns["processing"]["mass_axis_source"] = axis.source
            result.uns["candidate_mz_union"] = axis.mz
        elif axis.source == "sum_cell_frames":
            result.uns["processing"]["mass_axis_source"] = axis.source
            for entry in result.uns["summed_spectra"].values():
                entry["aggregation"] = axis.source
        return result

    def spectrum_record(self, axis, result, levels, bounds):
        spectrum = axis.spectrum
        return {"mz": spectrum.mz, "intensity": spectrum.intensity, "candidate_mz": axis.mz,
                "retained_feature_mz": result.var["mz"].to_numpy(dtype=float), "mz_range": list(bounds), **levels,
                "aggregation": "uploaded" if spectrum.source == "uploaded_spectrum" else spectrum.source}


def _sample(x, y, limit=900):
    step = max(1, (len(x) + limit - 1) // limit)
    if step == 1:
        return np.asarray(x), np.asarray(y)
    starts = np.arange(0, len(x), step)
    idx = [start + int(np.argmax(y[start:start + step])) for start in starts]
    return np.asarray(x)[idx], np.asarray(y)[idx]


def _preview(value):
    if isinstance(value, dict):
        path, first = next(iter(value.items()))
        return {"source": path.name, **_preview(first)}
    if isinstance(value, Spectrum):
        x, y = _sample(value.mz, value.intensity)
        return {"mz": x, "intensity": y}
    if isinstance(value, MassAxis):
        return {"mz": value.mz[:200], "count": len(value.mz)}
    if isinstance(value, (Traces, Windows)):
        windows = value if isinstance(value, Windows) else None
        traces = windows.eic if windows else value
        path = next(iter(traces.frames))
        meta = traces.metadata[path]
        rt = meta["rt"].to_numpy(dtype=float)
        columns = windows.detected[path]["reference_indices"] if windows else np.arange(min(4, len(traces.axis_for(path).mz)))
        data = traces.read(path).iloc[:, list(dict.fromkeys(columns))]
        limit = np.searchsorted(rt, rt[0] + 1200, side="right") if np.all(np.diff(rt) >= 0) else len(rt)
        curves = {}
        for i, mass in enumerate(data.columns):
            x, y = _sample(rt[:limit] / 60., data.iloc[:limit, i].to_numpy())
            curves[str(i)] = {"rt": x, "intensity": y, "mz": float(mass)}
        summary = {"source": path.name, "curves": curves}
        if windows:
            detected = windows.detected[path]
            indices = detected["peak_frames"][detected["reference_confirmed"]]
            summary.update(confirmed_rt=rt[indices[indices < limit]] / 60.,
                           count=sum(int(entry["reference_confirmed"].sum()) for entry in windows.detected.values()))
        return summary
    return {}


def _execute_plan(plan, context, files, common, *, batch, report):
    outputs, previews, effective = {}, {}, {}
    consumers = Counter(parent for _, wires in plan for parent in wires.values())
    nodes = {node["id"]: (node, inputs) for node, inputs in plan}
    _, output_inputs = plan[-1]
    denoise_node, denoise_inputs = nodes[output_inputs["peaks"]]
    feature_snr = denoise_node.get("parameters", {}).get("feature_snr", common["feature_snr"])
    _, feature_eic = nodes[denoise_inputs["eic"]]
    feature_frames = nodes[feature_eic["frames"]][0]
    output_source = _frame_source(files, {**common, **feature_frames.get("parameters", {})})
    for i, (node, wires) in enumerate(plan):
        key, kind = node["id"], node["kind"]
        label = {"reference_eic": "参考离子 EIC", "features": "特征 EIC"}.get(key, NODE_TYPES[kind][0])
        last_percent = -1

        def step(fraction, message=""):
            nonlocal last_percent
            percent = min(100, int(fraction * 100))
            if percent <= last_percent:
                return
            last_percent = percent
            report((i + float(fraction)) / len(plan), f"[workflow:{key}] {label}: {percent}/100"
                   + (f" · {message}" if message else ""))

        step(0.)
        params = {**common, **node.get("parameters", {})}
        inputs = {port: outputs[parent] for port, parent in wires.items()}
        try:
            if kind == "frames":
                value = output_source if node is feature_frames else _frame_source(files, params)
            elif kind == "reference_mz":
                references = _reference_values(params["reference_mz"], (0, np.inf))
                value = MassAxis(np.unique(references), "reference", reference_mz=references.tolist())
            elif kind in {"sum_spectra", "sum_file_spectra"}:
                value = context.summed_spectrum(inputs["frames"], inputs.get("cells"), params, step,
                                                per_file=kind == "sum_file_spectra")
            elif kind in {"import_spectrum", "import_mz"}:
                value = context.import_axis(key, kind == "import_spectrum", output_source)
            elif kind == "pick_mz":
                value = context.pick_masses(inputs["spectrum"], params)
            elif kind == "merge_mz":
                axes = inputs["mz"]
                if isinstance(axes, dict):
                    clusters = cluster_mass_axes([axis.mz for axis in axes.values()], params["feature_merge_ppm"])
                    value = MassAxis(np.asarray([np.median(group["mz"]) for group in clusters]), "candidate_union", local_axes=axes)
                else:
                    value = axes
            elif kind == "eic":
                value = context.eic(inputs["frames"], inputs["mz"], key, params, step)
            elif kind == "cells":
                if params["reference_snr_threshold"] is None:
                    params["reference_snr_threshold"] = feature_snr
                axis = inputs["eic"].axis
                if isinstance(axis, MassAxis) and axis.reference_mz is not None:
                    params["reference_mz"] = axis.reference_mz
                value = context.cells(inputs["eic"], params, step)
            elif kind == "denoise":
                value = context.denoise(inputs["eic"], inputs["cells"], params, step)
            elif kind == "quantify":
                value = context.make_result(inputs["peaks"], params, feature_snr=feature_snr, batch=batch, report=step)
        except (ValueError, OSError, RuntimeError) as error:
            raise type(error)(f"{label} ({key}): {error}") from error
        effective[key] = {name: params[name] for name in NODE_TYPES[kind][3]}
        outputs[key] = value
        if context.save_preview and (preview := _preview(value)):
            previews[key] = preview
        for parent in wires.values():
            consumers[parent] -= 1
            if not consumers[parent]:
                outputs.pop(parent)
        step(1.)
    return value, previews, effective


def run_processing_graph(config, graph, assets, metadata, report, *, batch):
    from ..processing_graph import read_workflow

    graph = read_workflow(graph)
    plan = execution_order(graph)
    files = resolve_ms_files(config.input_path)
    if not files:
        raise FileNotFoundError("No mzML, mzXML or RAW files were found.")
    imported = {node["id"] for node, _ in plan if node["kind"] in {"import_spectrum", "import_mz"}}
    if missing := imported - assets.keys():
        raise ValueError(f"Select a file for each active import node: {', '.join(sorted(missing))}.")
    common = {**EIC_DEFAULTS, **{name: getattr(config, name) for name in COMMON_PARAMETERS}, **graph.get("parameters", {})}
    with TemporaryDirectory(prefix="scmm-workflow-") as directory:
        context = ProcessingRun(config, assets, Path(directory), save_preview=True, metadata=metadata)
        data, preview, effective = _execute_plan(plan, context, files, common, batch=batch, report=report)
        del context
    data.uns["processing_workflow"] = config_json({**graph, "parameters": {key: common[key] for key in COMMON_PARAMETERS},
                                                    "effective_node_parameters": effective})
    data.uns["workflow_preview"] = preview
    return data
