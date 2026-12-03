"""Serializable processing graphs shared by the web editor and the runner."""
from collections import defaultdict, deque
from copy import deepcopy
import json
from math import isfinite
import re


NODE_TYPES = {
    "frames": ("有效质谱帧", "frames", {}, ("mz_min", "mz_max", "resolution", "exclude_ms2", "lockmass")),
    "reference_mz": ("参考 m/z", "mz", {}, ("reference_mz",)),
    "sum_spectra": ("跨文件叠加质谱", "spectrum", {"frames": "frames", "cells": "cells"}, ("resample_points_per_fwhm",)),
    "sum_file_spectra": ("逐文件叠加质谱", "spectrum", {"frames": "frames", "cells": "cells"}, ("resample_points_per_fwhm",)),
    "import_spectrum": ("导入叠加谱", "spectrum", {}, ()),
    "import_mz": ("导入 m/z 清单", "mz", {}, ()),
    "pick_mz": ("提取候选 m/z", "mz", {"spectrum": "spectrum"}, ("ms_peak_snr_threshold", "prominence_ratio", "peak_distance")),
    "merge_mz": ("合并候选 m/z", "mz", {"mz": "mz"}, ("feature_merge_ppm",)),
    "eic": ("提取 EIC", "eic", {"frames": "frames", "mz": "mz"}, ("extraction_method", "ppm_tol", "window_reduction", "gaussian_sigma_fraction", "centroid_match", "reuse_file_centroids", "centroid_intensity_mode", "prominence_ratio", "peak_distance")),
    "cells": ("识别细胞脉冲", "cells", {"eic": "eic"}, ("reference_mz", "reference_mode", "cell_threshold", "reference_snr_threshold", "reference_noise_floor", "baseline_window", "noise_window")),
    "denoise": ("特征降噪", "peaks", {"eic": "eic", "cells": "cells"}, ("feature_snr", "baseline_window", "noise_window", "feature_block_size")),
    "quantify": ("定量并输出 H5AD", "result", {"peaks": "peaks"}, ("max_zero_fraction", "feature_merge_ppm", "frame_metadata", "create_qc")),
}
PORT_LABELS = {"frames": "质谱帧", "spectrum": "质谱图", "mz": "目标 m/z", "eic": "EIC",
               "cells": "细胞窗口", "peaks": "降噪后的特征", "result": "H5AD"}

COMMON_PARAMETERS = (
    "reference_mz", "reference_mode", "feature_merge_ppm", "ppm_tol",
    "mz_min", "mz_max", "resolution", "resample_points_per_fwhm", "ms_peak_snr_threshold",
    "prominence_ratio", "peak_distance", "cell_threshold", "feature_snr", "baseline_window",
    "noise_window", "max_zero_fraction", "feature_block_size", "frame_metadata", "create_qc",
    "reference_snr_threshold", "reference_noise_floor", "exclude_ms2", "lockmass",
)
EIC_DEFAULTS = {"extraction_method": "centroid", "window_reduction": "sum", "gaussian_sigma_fraction": 0.5,
                "centroid_match": "legacy_max", "reuse_file_centroids": False, "centroid_intensity_mode": "apex"}


WORKFLOW_TEMPLATES = {
    "all": "先叠总谱，再找细胞",
    "cells": "先找细胞，再叠细胞谱",
    "union": "逐文件寻峰，取候选 m/z 并集",
    "independent": "逐文件寻峰与定量，再合并结果",
}


def workflow_template(template="all"):
    if template == "cells":
        nodes = [
            ("frames", "frames", 24, 181), ("reference", "reference_mz", 24, 24),
            ("reference_eic", "eic", 210, 24), ("cells", "cells", 396, 24),
            ("spectrum", "sum_spectra", 210, 181), ("candidates", "pick_mz", 396, 181),
            ("features", "eic", 582, 181), ("denoise", "denoise", 768, 40),
            ("output", "quantify", 954, 40),
        ]
        wires = [
            ("frames", "reference_eic", "frames"), ("reference", "reference_eic", "mz"),
            ("reference_eic", "cells", "eic"), ("cells", "spectrum", "cells"),
            ("frames", "spectrum", "frames"), ("spectrum", "candidates", "spectrum"),
            ("candidates", "features", "mz"), ("frames", "features", "frames"),
            ("features", "denoise", "eic"), ("cells", "denoise", "cells"),
            ("denoise", "output", "peaks"),
        ]
    else:
        nodes = [
            ("frames", "frames", 24, 35), ("spectrum", "sum_spectra", 210, 35),
            ("candidates", "pick_mz", 396, 35), ("features", "eic", 582, 35),
            ("cells", "cells", 582, 179), ("denoise", "denoise", 768, 65),
            ("output", "quantify", 954, 65),
        ]
        wires = [
            ("frames", "spectrum", "frames"), ("spectrum", "candidates", "spectrum"),
            ("frames", "features", "frames"), ("candidates", "features", "mz"),
            ("features", "cells", "eic"), ("features", "denoise", "eic"),
            ("cells", "denoise", "cells"), ("denoise", "output", "peaks"),
        ]
    if template in {"union", "independent"}:
        nodes = [(key, "sum_file_spectra" if kind == "sum_spectra" else kind, x, y)
                 for key, kind, x, y in nodes]
    if template == "union":
        nodes = [(key, kind, x + (186 if x >= 582 else 0), y) for key, kind, x, y in nodes]
        nodes.append(("mass_union", "merge_mz", 582, 35))
        wires.remove(("candidates", "features", "mz"))
        wires.extend((("candidates", "mass_union", "mz"), ("mass_union", "features", "mz")))
    return {
        "format": "scmm-workflow", "version": 1,
        "name": WORKFLOW_TEMPLATES[template],
        "nodes": [{"id": key, "kind": kind, "x": x, "y": y, "parameters": {}} for key, kind, x, y in nodes],
        "connections": [{"source": src, "target": dst, "port": port} for src, dst, port in wires],
    }


def _check_parameters(values, allowed):
    if not isinstance(values, dict) or values.keys() - set(allowed):
        raise ValueError("Unknown or invalid processing parameters.")


def _move_legacy_feature_snr(graph, settings):
    kinds = {node["id"]: node["kind"] for node in graph["nodes"]}
    for wire in graph["connections"]:
        src, dst = wire["source"], wire["target"]
        old = settings.get(dst, {})
        if wire["port"] == "peaks" and kinds.get(src) == "denoise" and kinds.get(dst) == "quantify" and "feature_snr" in old:
            settings.setdefault(src, {}).setdefault("feature_snr", old.pop("feature_snr"))


def read_workflow(graph):
    """Validate the saved structure, allowing incomplete connections while editing."""
    if not isinstance(graph, dict) or graph.get("format") != "scmm-workflow" or graph.get("version") != 1:
        raise ValueError("Unsupported SCMM workflow file or version.")
    if not isinstance(graph.get("name"), str) or not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("connections"), list):
        raise ValueError("A workflow must include a name, nodes and connections.")
    _check_parameters(graph.get("parameters", {}), COMMON_PARAMETERS)
    nodes = {}
    for node in graph["nodes"]:
        key, kind = node.get("id"), node.get("kind")
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", key) or key in nodes or kind not in NODE_TYPES:
            raise ValueError("Invalid or duplicate workflow node.")
        allowed = NODE_TYPES[kind][3] + (("feature_snr",) if kind == "quantify" else ())
        _check_parameters(node.get("parameters", {}), allowed)
        if any(type(node.get(axis)) not in {int, float} or not isfinite(node[axis]) or node[axis] < 0 for axis in ("x", "y")):
            raise ValueError("Workflow nodes require valid canvas positions.")
        nodes[key] = node
    connected = set()
    for wire in graph["connections"]:
        src, dst, port = (wire.get(field) for field in ("source", "target", "port"))
        if src not in nodes or dst not in nodes:
            raise ValueError("A connection references a missing node.")
        source_type = NODE_TYPES[nodes[src]["kind"]][1]
        if source_type == "result" or NODE_TYPES[nodes[dst]["kind"]][2].get(port) != source_type or (dst, port) in connected:
            raise ValueError(f"Invalid connection to {dst}.{port}.")
        connected.add((dst, port))
    if any(node["kind"] == "quantify" and "feature_snr" in node.get("parameters", {}) for node in graph["nodes"]):
        graph = deepcopy(graph)
        settings = {node["id"]: node.setdefault("parameters", {}) for node in graph["nodes"]}
        _move_legacy_feature_snr(graph, settings)
    return graph


def execution_order(graph):
    graph = read_workflow(graph)
    nodes = {node["id"]: node for node in graph["nodes"]}
    parents, children = defaultdict(dict), defaultdict(list)
    for wire in graph["connections"]:
        src, dst = wire["source"], wire["target"]
        parents[dst][wire["port"]] = src
        children[src].append(dst)
    counts = {key: len(parents[key]) for key in nodes}
    ready = deque(key for key, count in counts.items() if count == 0)
    ordered = []
    while ready:
        key = ready.popleft()
        ordered.append(key)
        for child in children[key]:
            counts[child] -= 1
            if counts[child] == 0:
                ready.append(child)
    if len(ordered) != len(nodes):
        raise ValueError("The processing workflow contains a cycle.")
    outputs = [key for key, node in nodes.items() if node["kind"] == "quantify"]
    if len(outputs) != 1:
        raise ValueError("Connect the workflow to one H5AD output node.")
    active = {outputs[0]}
    for key in reversed(ordered):
        if key in active:
            active.update(parents[key].values())
    plan = []
    for key in ordered:
        if key not in active:
            continue
        node = nodes[key]
        required = set(NODE_TYPES[node["kind"]][2])
        if node["kind"] in {"sum_spectra", "sum_file_spectra"}:
            required.remove("cells")
        if missing := required - parents[key].keys():
            ports = ", ".join(PORT_LABELS[NODE_TYPES[node["kind"]][2][port]] for port in sorted(missing))
            raise ValueError(f"{NODE_TYPES[node['kind']][0]}缺少输入：{ports}")
        plan.append((node, parents[key]))
    return plan


def parameters_file(graph, common):
    return {"format": "scmm-parameters", "version": 1, "parameters": common,
            "nodes": {node["id"]: {"kind": node["kind"], "parameters": node.get("parameters", {})}
                      for node in graph["nodes"] if NODE_TYPES[node["kind"]][3]}}


def reference_source(graph, node_id):
    """Find the explicit reference m/z node connected through a cell detector's EIC."""
    incoming = {(wire["target"], wire["port"]): wire["source"] for wire in graph["connections"]}
    nodes = {node["id"]: node for node in graph["nodes"]}
    source = nodes.get(incoming.get((incoming.get((node_id, "eic")), "mz")))
    visited = set()
    while source and source["kind"] == "merge_mz" and source["id"] not in visited:
        visited.add(source["id"])
        source = nodes.get(incoming.get((source["id"], "mz")))
    return source if source and source["kind"] == "reference_mz" else None


def resolve_node_settings(graph, defaults):
    """Fill node settings using current defaults and any values in older method files."""
    graph = deepcopy(graph)
    inherited = {**defaults, **graph.pop("parameters", {})}
    for node in graph["nodes"]:
        individual = node.get("parameters", {})
        settings = {name: inherited[name] for name in NODE_TYPES[node["kind"]][3] if name in inherited}
        if node["kind"] == "cells" and reference_source(graph, node["id"]) and "reference_mz" not in individual:
            settings.pop("reference_mz", None)
        node["parameters"] = {**settings, **individual}
    return graph


def apply_parameters(graph, profile):
    if not isinstance(profile, dict) or profile.get("format") != "scmm-parameters" or profile.get("version") != 1:
        raise ValueError("Unsupported SCMM parameter file or version.")
    common = profile.get("parameters", {})
    _check_parameters(common, COMMON_PARAMETERS)
    graph = deepcopy(graph)
    entries = profile.get("nodes", {})
    explicit = {}
    skipped = set(entries)
    for node in graph["nodes"]:
        key, kind = node["id"], node["kind"]
        entry = entries.get(key, {})
        if entry.get("kind") == kind:
            allowed = NODE_TYPES[kind][3] + (("feature_snr",) if kind == "quantify" else ())
            _check_parameters(entry["parameters"], allowed)
            explicit[key] = entry["parameters"].copy()
            skipped.discard(key)
    _move_legacy_feature_snr(graph, explicit)
    changed = []
    for node in graph["nodes"]:
        key, kind = node["id"], node["kind"]
        current = node.get("parameters", {})
        overrides = explicit.get(key, {})
        inherited = {name: common[name] for name in NODE_TYPES[kind][3] if name in common}
        if kind == "cells" and reference_source(graph, key) and "reference_mz" not in overrides:
            inherited.pop("reference_mz", None)
        values = {**current, **inherited, **overrides}
        if values != current:
            changed.append(key)
        node["parameters"] = values
    return graph, dict(common), changed, sorted(skipped)


def config_json(document):
    return json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
