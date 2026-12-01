"""Redistribute measured isotope signal on an unresolved double-bond series."""

from math import comb

import numpy as np
import pandas as pd
from scipy import sparse

from scMM.file.io import orbitrap_fwhm_at_mz


_CARBON_SPACING = 1.003354835
_H2_MASS = 2.015650064


def _isotope_families(data, mz, q, charge):
    """Recover the accepted family assignments and estimate C from their lowest order."""
    marked = data.var["annotation_isotope"].to_numpy(dtype=bool)
    parents = data.var_names.get_indexer(data.var["isotope_parent"].astype("string").fillna(""))
    order = pd.to_numeric(data.var["isotope_order"], errors="coerce").fillna(0).to_numpy(dtype=int)
    slopes = pd.to_numeric(data.var["isotope_slope_A"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    assigned = np.flatnonzero(marked & (parents >= 0) & (order > 0))
    assigned = assigned[(~marked[parents[assigned]]) & (mz[parents[assigned]] < mz[assigned])]
    children = {}
    carbon = np.zeros(len(mz), dtype=int)
    for iso in sorted(assigned, key=lambda i: (order[i], mz[i])):
        parent, k = parents[iso], order[iso]
        children.setdefault(parent, set()).add(k)
        if carbon[parent] or not np.isfinite(slopes[iso]) or slopes[iso] <= 0:
            continue
        upper = int(mz[parent] * charge / 12)
        if upper >= k:
            carbon[parent] = min(range(k, upper + 1), key=lambda n: abs(comb(n, k) * q**k - slopes[iso]))
    return marked, parents, order, assigned, children, carbon


def _overlap_pairs(mz, marked, parents, orders, children, carbon, *, spacing, charge, q, max_order,
                   ppm, resolution):
    """Locate a single unresolved slot for each missing isotope order."""
    ranked = np.argsort(mz, kind="stable")
    masses = mz[ranked]

    def slots(start, end):
        margin = end * ppm * 1e-6
        left = masses.searchsorted(start - margin)
        right = masses.searchsorted(end + margin, side="right")
        return ranked[left:right]

    pairs = []
    ambiguous = 0
    for parent in np.flatnonzero(carbon):
        base = mz[parent]
        for k in range(2, min(max_order, carbon[parent]) + 1):
            if k in children[parent]:
                continue
            isotope_mz = base + k * spacing
            targets = set()
            for double_bonds in range(1, k // 2 + 1):
                other_order = k - 2 * double_bonds
                other_base = base + double_bonds * _H2_MASS / charge
                other_mz = other_base + other_order * spacing
                if other_mz - isotope_mz > orbitrap_fwhm_at_mz(other_mz, resolution):
                    continue
                possible_parents = slots(isotope_mz - other_order * spacing, other_base)
                possible_parents = possible_parents[~marked[possible_parents]]
                if other_order == 0:
                    targets.update(possible_parents.tolist())
                elif len(possible_parents):
                    for target in slots(isotope_mz, other_mz):
                        if ((not marked[target] and len(possible_parents) == 1)
                                or (marked[target] and orders[target] == other_order and parents[target] in possible_parents)):
                            targets.add(int(target))
            if len(targets) == 1:
                target = targets.pop()
                if mz[target] > base:
                    pairs.append((int(parent), target, k, comb(int(carbon[parent]), k) * q**k))
            elif len(targets) > 1:
                ambiguous += 1
    return pairs, ambiguous


def _redistribute(raw, mz, parents, assigned, pairs, progress):
    """Remove lighter isotopic contributions before using each slot as a source."""
    involved = np.unique([*assigned, *parents[assigned], *(i for a, b, _, _ in pairs for i in (a, b))]).astype(int)
    if not len(involved):
        return raw.copy(), np.empty(0), np.empty(0, dtype=int)
    is_sparse = sparse.issparse(raw)
    dtype = np.result_type(raw.dtype, np.float32)
    output = [] if is_sparse else raw.astype(dtype, copy=True)
    untouched = np.setdiff1d(np.arange(raw.shape[1]), involved)
    inverse = np.argsort(np.r_[untouched, involved])
    index = {feature: pos for pos, feature in enumerate(involved)}
    incoming = {}
    for row, (source, target, _, ratio) in enumerate(pairs):
        incoming.setdefault(target, []).append((row, index[source], ratio))
    target_order = sorted(incoming, key=mz.__getitem__)
    moved = np.zeros(len(pairs))
    clipped = np.zeros(len(pairs), dtype=int)
    block_size = max(1, 262_144 // max(1, len(involved)))
    for start in range(0, raw.shape[0], block_size):
        block = raw[start:start + block_size]
        part = block[:, involved]
        residual = np.asarray(part.toarray() if is_sparse else part, dtype=float).copy()
        if np.any(residual < 0) or np.isinf(residual).any():
            raise ValueError("Isotope deconvolution requires finite nonnegative intensities or missing values.")
        added = np.zeros_like(residual)
        for target in target_order:
            rows, sources, ratios = zip(*incoming[target])
            observed = residual[:, index[target]]
            predicted = np.nan_to_num(residual[:, sources], nan=0., posinf=0.) * ratios
            total = predicted.sum(axis=1)
            available = np.where(np.isfinite(observed), observed, 0.)
            with np.errstate(divide="ignore", invalid="ignore"):
                factor = np.divide(available, total, out=np.ones_like(total), where=total > available)
            transfer = predicted * factor[:, None]
            take = np.minimum(available, transfer.sum(axis=1))
            residual[:, index[target]] -= take
            np.add.at(added.T, np.asarray(sources), transfer.T)
            moved[list(rows)] += transfer.sum(axis=0)
            clipped[list(rows)] += ((factor < 1)[:, None] & (predicted > 0)).sum(axis=0)
        for child in assigned:
            added[:, index[parents[child]]] += np.nan_to_num(residual[:, index[child]], nan=0., posinf=0.)
            residual[:, index[child]] = 0.
        corrected = residual + added
        # A measured child can support its family even when the monoisotopic slot is missing.
        corrected = np.where(np.isnan(residual) & (added > 0), added, corrected).astype(dtype)
        if is_sparse:
            output.append(sparse.hstack([block[:, untouched], sparse.csr_matrix(corrected)], format="csr")[:, inverse])
        else:
            output[start:start + len(block), involved] = corrected
        progress(.3 + .68 * (start + corrected.shape[0]) / max(raw.shape[0], 1), "校正并合并同位素强度")
    if is_sparse:
        output = sparse.vstack(output, format="csr") if output else raw.astype(dtype, copy=True)
    return output, moved, clipped


def deconvolve_isotopes(data, *, resolution, layer_key="isotope_deconvolved", progress=None):
    """Write a carbon-isotope-corrected layer based on the latest accepted annotations."""
    params = data.uns.get("annotation_deisotope_params")
    if not params:
        raise ValueError("Run isotope identification before deconvolution.")
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Resolving power must be positive.")
    if "/" in layer_key:
        raise ValueError("数据层名称不能包含斜线。")
    spacing = float(params["isotope_diff"])
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Use the 13C spacing for the selected charge.")
    charge = round(_CARBON_SPACING / spacing)
    if charge < 1 or not np.isclose(spacing, _CARBON_SPACING / charge, rtol=.002):
        raise ValueError("Use the 13C spacing for the selected charge.")
    abundance = float(params["carbon13_abundance"])
    if not 0 < abundance < 1:
        raise ValueError("Carbon-13 abundance must be between zero and one.")
    q = abundance / (1 - abundance)
    mz = data.var["mz"].to_numpy(dtype=float)
    if not np.all(np.isfinite(mz) & (mz > 0)):
        raise ValueError("Deconvolution requires positive, finite feature m/z values.")
    report = progress or (lambda *_: None)
    report(.08, "根据已确认的同位素估计碳数")
    marked, parents, orders, assigned, children, carbon = _isotope_families(data, mz, q, charge)
    report(.2, "查找未分辨的同位素重叠")
    pairs, ambiguous = _overlap_pairs(
        mz, marked, parents, orders, children, carbon, spacing=spacing, charge=charge, q=q,
        max_order=int(params["max_isotope_order"]), ppm=float(params["ppm_tol"]), resolution=resolution,
    )
    source_layer = "raw" if "raw" in data.layers else None
    raw = data.layers[source_layer] if source_layer else data.X
    output, moved, clipped = _redistribute(raw, mz, parents, assigned, pairs, report)
    records = pd.DataFrame(
        [(str(data.var_names[a]), str(data.var_names[b]), mz[a], mz[b], mz[a] + k * spacing, k, carbon[a], ratio,
          moved[i], clipped[i]) for i, (a, b, k, ratio) in enumerate(pairs)],
        columns=["source_feature", "overlap_feature", "source_mz", "overlap_mz", "theoretical_isotope_mz", "isotope_order",
                 "estimated_carbons", "isotope_ratio", "transferred_intensity", "limited_cells"],
    )
    settings = dict(resolution_200=float(resolution), charge=charge, isotope_diff=spacing,
                    carbon13_abundance=abundance, ppm_tol=float(params["ppm_tol"]),
                    max_isotope_order=int(params["max_isotope_order"]), merged_children=len(assigned),
                    overlap_count=len(pairs), ambiguous_orders=ambiguous)
    destination = data._store_processed_layer(output, layer_key, "isotope_deconvolution", settings,
                                              source_layer=source_layer or "X", activate=False)
    data.var["isotope_estimated_carbons"] = np.where(carbon > 0, carbon, np.nan)
    data.uns["annotation_isotope_deconvolution"] = dict(layer=destination, overlaps=records, **settings)
    return destination, records
