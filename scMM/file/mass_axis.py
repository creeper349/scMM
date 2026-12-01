"""Upload formats and peak extraction for a predefined mass axis."""

from io import BytesIO

import numpy as np
import pandas as pd
import pyopenms as oms

from .io import extract_peaks
from ..util.peak import filter_spectrum


def cluster_mass_axes(axes, ppm_tolerance):
    """Group nearby masses using the running median of each cluster."""
    if not np.isfinite(ppm_tolerance) or ppm_tolerance < 0:
        raise ValueError("Mass-axis merge tolerance must be finite and nonnegative.")
    entries = sorted((float(mz), file, column) for file, axis in enumerate(axes)
                     for column, mz in enumerate(axis))
    clusters = []
    for mz, file, column in entries:
        center = float(np.median(clusters[-1]["mz"])) if clusters else 0.
        if not clusters or (mz - center) / center * 1e6 > ppm_tolerance:
            clusters.append({"mz": [], "members": []})
        clusters[-1]["mz"].append(mz)
        clusters[-1]["members"].append((file, column))
    return clusters


def mass_axis_csv(mz, intensity=None):
    columns = {"mz": mz}
    if intensity is not None:
        columns["intensity"] = intensity
    return pd.DataFrame(columns).to_csv(index=False).encode("utf-8")


def read_mass_axis(content, *, spectrum=False):
    """Read one m/z column, or a profile with m/z and intensity columns."""
    table = pd.read_csv(BytesIO(content), sep=r"[,;\s]+", header=None, engine="python", encoding="utf-8-sig")
    if str(table.iloc[0, 0]).strip().lower() in {"mz", "m/z"}:
        table = table.iloc[1:]
    expected = 2 if spectrum else 1
    if table.shape[1] != expected or table.empty:
        raise ValueError(f"Expected {expected} numeric column(s) in the mass-axis file.")
    values = table.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values[:, 0] <= 0):
        raise ValueError("Mass-axis values must be finite and m/z must be positive.")
    if not spectrum:
        return np.unique(values[:, 0]), None
    values = values[np.argsort(values[:, 0], kind="stable")]
    if np.any(np.diff(values[:, 0]) == 0) or np.any(values[:, 1] < 0):
        raise ValueError("A profile spectrum requires unique m/z and nonnegative intensity.")
    return values[:, 0], values[:, 1]


def resolve_mass_axis(axis, mz_range, *, dtype, snr, resolution, prominence_ratio, distance):
    masses, intensities = axis
    masses = np.asarray(masses, dtype=np.float64)
    if masses.ndim != 1 or not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("The predefined axis requires positive, finite m/z values.")
    inside = (masses >= mz_range[0]) & (masses <= mz_range[1])
    if intensities is not None:
        intensities = np.asarray(intensities, dtype=dtype)
        if intensities.shape != masses.shape or not np.isfinite(intensities).all() or np.any(intensities < 0):
            raise ValueError("A profile spectrum requires one finite, nonnegative intensity per m/z.")
    masses = masses[inside]
    if not len(masses):
        raise ValueError("The uploaded mass axis has no values in the processing m/z range.")
    if intensities is None:
        return np.unique(masses), None
    order = np.argsort(masses)
    masses, intensities = masses[order], intensities[inside][order]
    if np.any(np.diff(masses) == 0):
        raise ValueError("A profile spectrum requires unique m/z values.")
    spectrum = oms.MSSpectrum()
    spectrum.setMSLevel(1)
    spectrum.set_peaks((masses, intensities))
    filtered = filter_spectrum(spectrum, snr_threshold=snr, dtype=dtype)
    peaks, _ = extract_peaks(filtered, dtype=dtype, mz_dtype=np.float64, prominence_ratio=prominence_ratio,
                             distance=distance, resolution_200=resolution)
    if not len(peaks):
        raise ValueError("No peaks were detected in the uploaded summed spectrum.")
    return np.unique(peaks), (masses, intensities)
