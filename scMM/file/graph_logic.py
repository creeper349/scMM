"""Set operations for mass lists and detected cell windows."""
import numpy as np


def match_mass_lists(axes, ppm, *, intersection=False):
    """Match each peak to at most one peak per other list within the full group span."""
    axes = [np.unique(values) for values in axes]
    fraction = ppm / 1e6
    if intersection:
        groups = []
        heads = [0] * len(axes)
        sizes = [len(axis) for axis in axes]
        while all(pos < size for pos, size in zip(heads, sizes)):
            candidates = [(axis[pos], i) for i, (axis, pos) in enumerate(zip(axes, heads))]
            low, first = min(candidates)
            if max(candidates)[0] - low <= low * fraction:
                groups.append(candidates)
                heads = [pos + 1 for pos in heads]
            else:
                heads[first] += 1
        return groups

    entries = sorted((float(mz), axis) for axis, values in enumerate(axes) for mz in values)
    groups = []
    first = 0
    for mass, axis in entries:
        while first < len(groups) and mass - groups[first][0][0] > groups[first][0][0] * fraction:
            first += 1
        compatible = (i for i in range(first, len(groups)) if all(item[1] != axis for item in groups[i]))
        match = min(compatible, key=lambda i: (mass - groups[i][-1][0], i), default=None)
        if match is None:
            groups.append([(mass, axis)])
        else:
            groups[match].append((mass, axis))
    return groups


def evaluate_mass_expression(tree, axes, ppm):
    """Return original-mass groups and the number removed by EXCEPT operations."""
    fraction = ppm * 1e-6
    excluded = 0

    def joined(groups):
        members = sorted(set(item for group in groups for item in group))
        low, high = members[0][0], members[-1][0]
        if high - low <= low * fraction and len({port for _, port in members}) == len(members):
            return members
        return None

    def evaluate(node):
        nonlocal excluded
        if isinstance(node, str):
            return [[(mass, node)] for mass in np.unique(axes[node])]
        operation, *parts = node
        operands = [evaluate(part) for part in parts]
        if operation == "EXCEPT":
            left, right = operands
            blacklist = np.unique([mass for group in right for mass, _ in group])
            if not len(blacklist) or not left:
                return left
            masses = np.array([mass for group in left for mass, _ in group])
            at = blacklist.searchsorted(masses)
            lower = blacklist[np.maximum(at - 1, 0)]
            upper = blacklist[np.minimum(at, len(blacklist) - 1)]
            hits = (np.abs(masses - lower) <= np.minimum(masses, lower) * fraction)
            hits |= np.abs(masses - upper) <= np.minimum(masses, upper) * fraction
            starts = np.cumsum([0, *(len(group) for group in left[:-1])])
            kept = [group for group, hit in zip(left, np.logical_or.reduceat(hits, starts)) if not hit]
            excluded += len(left) - len(kept)
            return kept
        if operation == "AND":
            heads = [0] * len(operands)
            output = []
            while all(head < len(axis) for head, axis in zip(heads, operands)):
                groups = [axis[head] for axis, head in zip(operands, heads)]
                if (group := joined(groups)) is not None:
                    output.append(group)
                    heads = [head + 1 for head in heads]
                else:
                    heads[min(range(len(groups)), key=lambda index: groups[index][0][0])] += 1
            return output
        entries = sorted((group[0][0], index, group) for index, axis in enumerate(operands) for group in axis)
        output, used = [], []
        first = 0
        for mass, index, group in entries:
            while first < len(output) and mass - output[first][0][0] > output[first][0][0] * fraction:
                first += 1
            options = []
            for i in range(first, len(output)):
                if index not in used[i] and (merged := joined((output[i], group))) is not None:
                    options.append((max(0., mass - output[i][-1][0]), i, merged))
            if options:
                _, chosen, output_group = min(options)
                output[chosen] = output_group
                used[chosen].add(index)
            else:
                output.append(group)
                used.append({index})
        return output

    return evaluate(tree), excluded


def _confirmed_ranges(detection):
    return [window for window, keep in zip(detection["window_ranges"], detection["reference_confirmed"]) if keep]


def _combine_ranges(detections, operation):
    ranges = [_confirmed_ranges(entry) for entry in detections]
    if operation == "OR":
        merged = []
        for start, stop in sorted(window for branch in ranges for window in branch):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
            else:
                merged.append((start, stop))
        return merged

    left, right = ranges
    intersections = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        start, stop = max(a, c), min(b, d)
        if start <= stop:
            intersections.append((start, stop))
        i += int(b <= d)
        j += int(d <= b)
    return intersections


def combine_detections(branches, operation):
    """Combine confirmed intervals on an already aligned sequence of frames."""
    entries = list(branches.values())
    windows = _combine_ranges(entries, operation)
    if not windows:
        return None

    labeled = np.zeros_like(entries[0]["labeled_mask"])
    peaks = np.empty(len(windows), dtype=int)
    scores = [entry["reference_ratio"].mean(axis=1) for entry in entries]
    support = []
    for entry, score in zip(entries, scores):
        confirmed = np.r_[False, entry["reference_confirmed"]]
        support.append(np.where(confirmed[entry["labeled_mask"]], score, 0.))
    score = np.minimum.reduce(support) if operation == "AND" else np.maximum.reduce(support)
    chosen = np.full((len(windows), len(entries)), -1, dtype=int)
    for i, (start, stop) in enumerate(windows):
        part = slice(start, stop + 1)
        labeled[part] = i + 1
        peaks[i] = start + np.argmax(score[part])
        for j, entry in enumerate(entries):
            source = np.unique(entry["labeled_mask"][part])
            source = source[source > 0] - 1
            source = source[entry["reference_confirmed"][source]]
            if len(source):
                chosen[i, j] = source[np.argmax(scores[j][entry["peak_frames"][source]])]

    apex, snr, fwhm, labels = [], [], [], []
    for j, (branch, entry) in enumerate(branches.items()):
        supported = chosen[:, j] >= 0
        n_refs = len(entry["reference_mz_matched"])
        ref_apex = np.full((len(windows), n_refs), -1, dtype=int)
        ref_snr = np.full((len(windows), n_refs), np.nan)
        ref_fwhm = np.full((len(windows), n_refs), np.nan)
        ref_apex[supported] = entry["reference_apex_frames"][chosen[supported, j]]
        ref_snr[supported] = entry["reference_peak_snr"][chosen[supported, j]]
        ref_fwhm[supported] = entry["reference_peak_fwhm_s"][chosen[supported, j]]
        apex.append(ref_apex)
        snr.append(ref_snr)
        fwhm.append(ref_fwhm)
        labels.extend(f"{mass:.6f}".rstrip("0").rstrip(".") + f"_{branch}" for mass in entry["reference_mz_matched"])

    result = {key: np.concatenate([entry[key] for entry in entries], axis=-1)
              for key in ("reference_signal", "reference_ratio", "reference_mz_matched", "reference_ppm_error")}
    thresholds = {entry["reference_snr_threshold"] for entry in entries}
    result.update(
        window_ranges=windows, labeled_mask=labeled, cell_mask=labeled > 0, peak_frames=peaks,
        reference_confirmed=np.ones(len(windows), dtype=bool),
        noise_exclusion_mask=np.logical_or.reduce([entry.get("noise_exclusion_mask", entry["cell_mask"]) for entry in entries]),
        reference_apex_frames=np.column_stack(apex), reference_peak_snr=np.column_stack(snr),
        reference_peak_fwhm_s=np.column_stack(fwhm),
        reference_indices=np.arange(len(labels)), reference_labels=labels,
        reference_snr_threshold=thresholds.pop() if len(thresholds) == 1 else None,
        reference_noise_floor=max(entry["reference_noise_floor"] for entry in entries),
    )
    return result
