"""Estimate one relative mass correction per acquired MS1 frame."""
from dataclasses import asdict, dataclass
import logging
from pathlib import Path
import re

import numpy as np
import pyopenms as oms

from .io import extract_peaks, is_centroid_scan, orbitrap_fwhm_at_mz
from .trim import selected_frames


@dataclass(frozen=True)
class LockMassConfig:
    mz: tuple = ()
    positive_mz: tuple = ()
    negative_mz: tuple = ()
    search_ppm: float = 20.0
    min_intensity: float = 0.0
    min_hits: int = 1
    agreement_ppm: float = 3.0

    def __post_init__(self):
        for key in ("mz", "positive_mz", "negative_mz"):
            raw = getattr(self, key)
            if isinstance(raw, str):
                raw = [v for v in re.split(r"[\s,;，；]+", raw.strip()) if v]
            values = np.unique(np.atleast_1d(raw).astype(float))
            if not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError("Lock masses must be positive, finite m/z values.")
            object.__setattr__(self, key, tuple(values.tolist()))
        n_available = max(len(set(self.mz + masses)) for masses in (self.positive_mz, self.negative_mz))
        if not 1 <= self.min_hits <= n_available:
            raise ValueError("Specify enough distinct lock masses for the minimum number of hits in one polarity.")
        if not (np.isfinite([self.search_ppm, self.agreement_ppm, self.min_intensity]).all()
                and self.search_ppm > 0 and self.agreement_ppm >= 0 and self.min_intensity >= 0):
            raise ValueError("Lock mass search tolerance must be positive; agreement and intensity must be nonnegative.")

    def settings(self):
        return {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(self).items()}

    @classmethod
    def from_settings(cls, value):
        return cls(**value) if isinstance(value, dict) else value


def _lock_peak(mz, intensity, target, config, centroid, resolution):
    radius = target * config.search_ppm * 1e-6
    # Include both shoulders when centroiding a profile peak at the search boundary.
    padding = 0 if centroid else 2 * orbitrap_fwhm_at_mz(target, resolution)
    left = mz.searchsorted(target - radius - padding)
    right = mz.searchsorted(target + radius + padding, side="right")
    masses, heights = mz[left:right], intensity[left:right]
    if not len(masses):
        return np.nan, -1
    if not centroid:
        local = oms.MSSpectrum()
        local.set_peaks((masses, heights))
        masses, heights = extract_peaks(local, resolution_200=resolution, distance=1)
    valid = (np.abs(masses - target) <= radius) & (heights > 0) & (heights >= config.min_intensity)
    candidates = masses[valid]
    # A lone lock cannot distinguish competing peaks inside its search window.
    if len(candidates) != 1:
        return np.nan, -1
    center = float(candidates[0])
    # Identify the native sample so one peak cannot count as two nearby locks.
    sample = left + int(np.abs(mz[left:right] - center).argmin())
    return (center / target - 1) * 1e6, sample


def _consensus(errors, config):
    hits = np.flatnonzero(np.isfinite(errors))
    if len(hits) < config.min_hits:
        return hits[:0], "insufficient"
    ordered = hits[np.argsort(errors[hits])]
    shifts = errors[ordered]
    stops = np.searchsorted(shifts, shifts + config.agreement_ppm, side="right")
    lengths = stops - np.arange(len(hits))
    start = int(lengths.argmax())
    size = lengths[start]
    if size < config.min_hits or size * 2 <= len(hits) or np.count_nonzero(lengths == size) > 1:
        return hits[:0], "conflict"
    return ordered[start:stops[start]], "calibrated"


def fit_lockmass(exp, config, path, selection, resolution, report=None):
    if config is None:
        return None
    targets = np.unique(config.mz + config.positive_mz + config.negative_mz)
    applicable = {key: np.flatnonzero(np.isin(targets, config.mz + extra))
                  for key, extra in ((0, ()), (1, config.positive_mz), (2, config.negative_mz))}
    frames, times, polarities, shifts, errors, used, states = [], [], [], [], [], [], []
    first, last = selection.get("frame_range") or (0, exp.size() - 1)
    last = min(last, exp.size() - 1)
    next_percent = 0
    source = Path(path).name
    for frame, spectrum in selected_frames(exp, **selection):
        polarity = spectrum.getInstrumentSettings().getPolarity()
        mz, intensity = spectrum.get_peaks()
        if not spectrum.isSorted():
            order = np.argsort(mz)
            mz, intensity = mz[order], intensity[order]
        centroid = is_centroid_scan(spectrum, resolution)
        observed = np.full(len(targets), np.nan)
        assignments = {}
        for col in applicable.get(polarity, applicable[0]):
            error, sample = _lock_peak(mz, intensity, targets[col], config, centroid, resolution)
            if sample >= 0:
                assignments.setdefault(sample, []).append(col)
                observed[col] = error
        for cols in assignments.values():
            if len(cols) > 1:
                observed[cols] = np.nan
        accepted, status = _consensus(observed, config)
        mask = np.zeros(len(targets), dtype=bool)
        mask[accepted] = True
        frames.append(frame)
        times.append(spectrum.getRT())
        polarities.append(polarity)
        errors.append(observed)
        used.append(mask)
        shifts.append(np.median(observed[accepted]) if accepted.size else np.nan)
        states.append(status)
        if report is not None:
            fraction = (frame - first + 1) / max(last - first + 1, 1)
            percent = int(100 * fraction)
            if percent >= next_percent:
                report(fraction, f"逐帧 lockmass 校正 · {source} {percent}/100")
                next_percent = percent + 5
    count = states.count("calibrated")
    message = f"{source} · lockmass: {count}/{len(frames)} MS1"
    if count == 0:
        message += " · 无有效校正帧，使用原始质量轴"
        logging.warning(message)
    if report is not None:
        report(1.0, message)
    return dict(source_file=source, path=str(Path(path).resolve()), frame_id=np.asarray(frames, dtype=np.int64),
                rt_seconds=np.asarray(times), polarity=np.asarray(polarities, dtype=np.uint8), target_mz=targets,
                error_ppm=np.asarray(errors).reshape(-1, len(targets)), used=np.asarray(used, dtype=bool).reshape(-1, len(targets)),
                shift_ppm=np.asarray(shifts), status=np.asarray(states, dtype=str))


def correction_factors(record):
    if record is None:
        return None
    valid = np.isfinite(record["shift_ppm"])
    if not valid.any():
        return None
    return dict(zip(record["frame_id"][valid], 1 + record["shift_ppm"][valid] * 1e-6))


def lockmass_metadata(config, records):
    return {"parameters": config.settings(), "files": {str(i): record for i, record in enumerate(records)}}
