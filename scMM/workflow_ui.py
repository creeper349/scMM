"""Processing workflow editor embedded in the data import page."""
from copy import deepcopy
import json
import math
from pathlib import Path
from uuid import uuid4

from .i18n import tr
from .processing_graph import (
    NODE_TYPES, PORT_LABELS, WORKFLOW_TEMPLATES, apply_parameters, config_json, execution_order,
    parameters_file, read_workflow, reference_source, resolve_node_settings, workflow_template,
)


FIELDS = {
    "reference_mz": ("参考离子 m/z", "reference_mz", "734.5929"),
    "reference_mode": ("多个参考离子的细胞判定", "reference_mode", "union", {
        "union": "只要检出一个就判定为细胞", "intersection": "多个均检出"}),
    "feature_merge_ppm": ("文件间合并 ppm", "merge_ppm", 10., (.01, 1000.)),
    "mz_min": ("处理 m/z 下限", "mz_min", 100., (.000001, 100000.)),
    "mz_max": ("处理 m/z 上限", "mz_max", 1000., (.000001, 100000.)),
    "ppm_tol": ("特征匹配 ppm", "ppm", 10., (.01, 1000.)),
    "resolution": ("分辨率 @ m/z 200", "resolution", 35000., (100., 2_000_000.)),
    "resample_points_per_fwhm": ("每 FWHM 重采样点", "resample_points", 5., (1., 50.)),
    "ms_peak_snr_threshold": ("总谱峰 SNR", "spectrum_snr", 10., (0., 1000.)),
    "prominence_ratio": ("峰 prominence ratio（0=自动）", "prominence", 0., (0., 1.)),
    "peak_distance": ("峰最小点距", "peak_distance", 3, (1, 1000)),
    "cell_threshold": ("Reference/基线阈值", "cell_threshold", 5., (0., 100000.)),
    "feature_snr": ("Feature SNR 阈值", "feature_snr", 3., (0., 1000.)),
    "max_zero_fraction": ("特征最大零比例", "max_zero", .9, (0., 1.)),
    "baseline_window": ("基线滑窗", "baseline_window", 51, (3, 10001)),
    "noise_window": ("噪声滑窗", "noise_window", 51, (3, 10001)),
    "feature_block_size": ("Feature block size", "block_size", 256, (1, 100000)),
    "reference_snr_threshold": ("参考离子最低 SNR", "reference_snr", None, (0., 1000.)),
    "reference_noise_floor": ("参考离子最小噪声", "reference_noise_floor", 1., (.000001, 1e12)),
    "frame_metadata": ("写入 obs 的帧元数据", "frame_metadata", ["rt"], ("rt", "ms_level", "native_id")),
    "exclude_ms2": ("排除 MS2 帧", "exclude_ms2", True),
    "create_qc": ("生成 QC PDF", "create_qc", True),
    "extraction_method": ("EIC 提取方法", "extraction_method", "centroid", {
        "centroid": "质心匹配", "window": "窗口提取", "linear": "Profile 线性插值"}),
    "window_reduction": ("窗口强度算法", "window_reduction", "sum", {
        "sum": "求和", "max": "最大值", "bartlett": "Bartlett 加权求和", "gaussian": "Gaussian 加权求和"}),
    "gaussian_sigma_fraction": ("Gaussian σ / 窗口半宽", "gaussian_sigma_fraction", .5, (.01, 10.)),
    "centroid_match": ("质心匹配规则", "centroid_match", "legacy_max", {
        "nearest": "每个目标取最近质心", "legacy_max": "峰分配给最近目标，再取最高峰"}),
    "reuse_file_centroids": ("复用文件中的质心峰表", "reuse_file_centroids", False),
    "centroid_intensity_mode": ("质心峰强度", "centroid_intensity_mode", "apex", {"apex": "峰顶强度", "sum": "峰内强度之和"}),
}
ACQUISITION = {name: f"data.{name}" for name in ("mz_min", "mz_max", "resolution")}
WORKFLOW_WIDGETS = {"input_path", "processing_output_path", "data_input_mode_widget", "data_metadata_csv",
                    "workflow_selected", "workflow_template_choice"}


def _read_defaults(parameter):
    values = {name: parameter(f"data.{id_}", fallback)[0] for name, (_, id_, fallback, *_) in FIELDS.items()}
    if values["prominence_ratio"] == 0:
        values["prominence_ratio"] = None
    values["lockmass"] = ({name: parameter(f"lockmass.{name}", fallback)[0] for name, fallback in
                           {"mz": "", "positive_mz": "", "negative_mz": "", "search_ppm": 20.,
                            "min_intensity": 0., "min_hits": 1, "agreement_ppm": 3.}.items()}
                          if parameter("lockmass.enabled", False)[0] else None)
    return values


def _text(value):
    return ", ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)


def _field(st, name, value, key, parameter, *, on_change=None, disabled=False):
    label, id_, fallback, *options = FIELDS[name]
    custom_help = {
        "extraction_method": "选择在原始采样点上做窗口提取、匹配峰质心，或在相邻 Profile 采样点之间线性插值。",
        "gaussian_sigma_fraction": "高斯权重的 σ 与 ppm 窗口半宽之比。权重在窗口边界截断。",
        "centroid_match": "最近质心按目标独立选择。兼容规则先把峰分配给最近目标，同一目标命中多峰时取最高强度。",
    }
    help_text = parameter(f"data.{id_}", fallback, custom_help.get(name, ""))[1]
    shared = {"key": key, "help": help_text, "on_change": on_change, "disabled": disabled}
    if isinstance(fallback, bool):
        return st.checkbox(label, value=bool(value), **shared)
    if name == "frame_metadata":
        return st.multiselect(label, options[0], default=value, **shared)
    if options and isinstance(options[0], dict):
        choices = list(options[0])
        return st.selectbox(label, choices, index=choices.index(value), format_func=options[0].get, **shared)
    if name == "reference_mz":
        return st.text_area(label, value=_text(value), height=85,
                            placeholder="893.5417, 874.7863", **shared)
    if name == "reference_snr_threshold":
        return st.number_input(label, *options[0], value=None if value is None else float(value),
                               placeholder=tr("沿用特征 SNR 阈值"), **shared)
    lower, upper = options[0]
    kwargs = {"step": 2} if name in {"baseline_window", "noise_window"} else {}
    if name in {"feature_snr", "reference_noise_floor"}:
        kwargs["format"] = "%.6g"
    value = st.number_input(label, lower, upper, type(fallback)(0 if value is None else value),
                            **shared, **kwargs)
    return None if name == "prominence_ratio" and value == 0 else value


def _load_config(data, graph):
    doc = json.loads(data.decode("utf-8-sig"))
    if doc.get("format") == "scmm-parameters":
        entries = doc.get("nodes", {})
        changed_graph, values, changed, skipped = apply_parameters(graph, doc)
        result = changed_graph, values, (changed, skipped), False, entries
    else:
        result = read_workflow(doc), doc.get("parameters", {}), None, True, {}
    updated, values, _, _, _ = result
    _validate_settings(values)
    for node in updated["nodes"]:
        _validate_settings(node.get("parameters", {}))
    return result


def _validate_settings(values):
    for name, value in values.items():
        if value is None and name in {"reference_snr_threshold", "prominence_ratio", "lockmass"}:
            continue
        if name == "lockmass":
            valid = isinstance(value, dict)
        elif name == "reference_mz":
            valid = isinstance(value, (str, list))
        else:
            _, _, default, *options = FIELDS[name]
            if options and isinstance(options[0], dict):
                valid = value in options[0]
            elif name == "frame_metadata":
                valid = isinstance(value, list) and all(item in options[0] for item in value)
            elif isinstance(default, bool):
                valid = isinstance(value, bool)
            else:
                lower, upper = options[0]
                numeric_type = (int,) if isinstance(default, int) else (int, float)
                valid = type(value) in numeric_type and math.isfinite(value) and lower <= value <= upper
        if not valid:
            raise ValueError(f"Invalid value for {tr(FIELDS[name][0]) if name in FIELDS else 'lockmass'}.")


def _canvas(graph, *, revision=0, selected=None, result=None, progress=None):
    import streamlit.components.v1 as components

    component = components.declare_component("scmm_processing_graph", path=str(Path(__file__).with_name("components") / "processing_graph"))
    types = {
        kind: {"label": tr(label), "output": output, "outputLabel": tr(PORT_LABELS[output]),
               "inputs": {name: {"type": type_, "label": tr(PORT_LABELS[type_])} for name, type_ in inputs.items()}}
        for kind, (label, output, inputs, _) in NODE_TYPES.items()
    }
    completed = []
    if result is not None and (saved := result.uns.get("processing_workflow")):
        saved = json.loads(saved)
        if saved["nodes"] == graph["nodes"] and saved["connections"] == graph["connections"]:
            completed = [node["id"] for node, _ in execution_order(graph)]
    return component(
        nodes=graph["nodes"], connections=graph["connections"], types=types, selected=selected,
        revision=revision, completed=completed, progress=progress or {}, readOnly=progress is not None,
        key="processing_workflow_progress" if progress is not None else "processing_workflow_canvas",
        labels={"hint": tr("拖动节点排列。拖线或依次点击输出端和输入端即可连接。"),
                "choose": tr("选择高亮的输入端完成连线，按 Esc 取消。"),
                "disconnect": tr("点击断开"), "referenceEic": tr("参考离子 EIC"), "featureEic": tr("特征 EIC")},
    )


def render_workflow_progress(st, graph, progress):
    st.subheader("处理流程")
    _canvas(graph, progress=progress)


def _edit_graph(graph, event):
    graph = deepcopy(graph)
    kind = event["type"]
    key = event.get("key")
    if kind == "move":
        node = next(node for node in graph["nodes"] if node["id"] == key)
        node.update(x=int(event["x"]), y=int(event["y"]))
    elif kind in {"connect", "disconnect"}:
        target, port = event["target"], event["port"]
        graph["connections"] = [wire for wire in graph["connections"] if (wire["target"], wire["port"]) != (target, port)]
        if kind == "connect":
            graph["connections"].append({"source": event["source"], "target": target, "port": port})
        key = target
    return read_workflow(graph), key


def _node_preview(st, result, node):
    if result is None or "workflow_preview" not in result.uns:
        return
    preview = result.uns["workflow_preview"].get(node["id"])
    if not preview:
        return
    import plotly.graph_objects as go

    st.caption("上次运行的节点预览")
    if "source" in preview:
        st.caption(preview["source"])
    if "curves" in preview:
        fig = go.Figure()
        for curve in preview["curves"].values():
            fig.add_scatter(x=curve["rt"], y=curve["intensity"], mode="lines", name=f"m/z {curve['mz']:.6f}")
        if "confirmed_rt" in preview:
            st.metric("通过参考离子判定的细胞数", preview["count"])
            observed = preview["confirmed_rt"]
            fig.add_scatter(x=observed, y=[0.] * len(observed), mode="markers", name=tr("确认细胞"),
                            marker={"symbol": "line-ns-open", "size": 11})
        fig.update_layout(xaxis_title="RT (min)", yaxis_title=tr("强度"))
    elif "intensity" in preview:
        fig = go.Figure(go.Scattergl(x=preview["mz"], y=preview["intensity"], mode="lines"))
        fig.update_layout(xaxis_title="m/z", yaxis_title=tr("强度"))
    else:
        st.metric("m/z 数量", preview["count"])
        st.dataframe({"m/z": preview["mz"]}, height=170)
        return
    fig.update_layout(height=240, margin={"l": 12, "r": 12, "t": 8, "b": 12})
    st.plotly_chart(fig, key=f"workflow_preview_{node['id']}")


def _inspector(st, graph, acquired, parameter):
    state = st.session_state
    nodes = {node["id"]: node for node in graph["nodes"]}
    if not nodes:
        return
    special = {"reference_eic": "参考离子 EIC", "features": "特征 EIC"}
    names = {id_: special.get(id_, NODE_TYPES[node["kind"]][0]) for id_, node in nodes.items()}
    duplicates = list(names.values())
    selected = st.selectbox("选中节点", options=list(nodes), key="workflow_selected",
                            format_func=lambda id_: tr(names[id_]) + (f" · {list(nodes).index(id_) + 1}"
                                                                      if duplicates.count(names[id_]) > 1 else ""))
    node = nodes[selected]
    st.subheader(tr("节点参数 · {0}").format(tr(names[selected])))
    if st.button("删除节点", key=f"workflow_delete_{selected}"):
        graph["nodes"] = [item for item in graph["nodes"] if item["id"] != selected]
        graph["connections"] = [wire for wire in graph["connections"] if selected not in (wire["source"], wire["target"])]
        state.workflow_assets.pop(selected, None)
        state.workflow_revision += 1
        st.rerun()

    if node["kind"] in {"import_spectrum", "import_mz"}:
        label = "选择叠加谱文件" if node["kind"] == "import_spectrum" else "选择 m/z 清单文件"
        upload = st.file_uploader(label, type=["csv", "tsv", "txt"], key=f"workflow_asset_{state.workflow_generation}_{selected}")
        if upload is not None:
            state.workflow_assets[selected] = (upload.name, upload.getvalue())
        if selected in state.workflow_assets:
            st.caption(state.workflow_assets[selected][0])
            if st.button("移除文件", key=f"workflow_remove_asset_{selected}"):
                state.workflow_assets.pop(selected)
                state.workflow_generation += 1
                st.rerun()

    original = node["parameters"]
    key = f"workflow_node_{state.workflow_generation}_{selected}"
    fields = [name for name in NODE_TYPES[node["kind"]][3] if name != "lockmass"]
    if node["kind"] == "frames" and st.button("使用文件的采集参数", key=f"{key}_reset_acquisition"):
        original.update(acquired)
        state.setdefault("workflow_auto_acquisition", {})[selected] = set(ACQUISITION)
        state.workflow_generation += 1
        st.rerun()
    if node["kind"] == "eic":
        method = _field(st, "extraction_method", original["extraction_method"], f"{key}_extraction_method", parameter)
        original["extraction_method"] = method
        if method == "linear":
            fields = ["ppm_tol"]
            st.caption("线性插值使用相邻的 Profile 采样点，超出采样范围时取 0。ppm 仅用于下游匹配参考 m/z 与特征列。")
        elif method == "window":
            reduction = _field(st, "window_reduction", original["window_reduction"], f"{key}_window_reduction", parameter)
            original["window_reduction"] = reduction
            fields = ["ppm_tol"] + (["gaussian_sigma_fraction"] if reduction == "gaussian" else [])
        else:
            match = _field(st, "centroid_match", original["centroid_match"], f"{key}_centroid_match", parameter)
            original["centroid_match"] = match
            fields = ["ppm_tol", "centroid_intensity_mode", "prominence_ratio", "peak_distance"]
        can_reuse = method == "centroid" and original["centroid_match"] == "nearest"
        original["reuse_file_centroids"] = _field(
            st, "reuse_file_centroids", original["reuse_file_centroids"],
            f"{key}_reuse_file_centroids", parameter, disabled=not can_reuse,
        )
        if not can_reuse:
            st.caption("选择「质心匹配」和「每个目标取最近质心」后可启用。")
    if node["kind"] == "cells" and (source := reference_source(graph, selected)) is not None:
        fields.remove("reference_mz")
        st.caption(tr("参考 m/z 来自已连接的参考离子节点：{0}").format(_text(source["parameters"]["reference_mz"])))
        if st.button("前往参考 m/z 节点", key=f"{key}_edit_reference",
                     on_click=lambda: state.update(workflow_selected=source["id"])):
            st.rerun()
    columns = st.columns(3)
    for i, name in enumerate(fields):
        widget_key = f"{key}_{state.get('workflow_acquisition_revision', 0)}_{name}" if name in ACQUISITION else f"{key}_{name}"
        callback = None
        if node["kind"] == "frames" and name in ACQUISITION:
            def mark_manual(name=name):
                state.setdefault("workflow_auto_acquisition", {}).setdefault(selected, set(ACQUISITION)).discard(name)
            callback = mark_manual
        original[name] = _field(columns[i % len(columns)], name, original[name], widget_key, parameter, on_change=callback)
        if name == "reference_mz":
            from .workflows import parse_reference_mz

            try:
                masses = parse_reference_mz(original[name])
            except ValueError:
                st.caption("请填写有效的 m/z。可用逗号、分号或换行分隔多个值。")
            else:
                st.caption(tr("已识别 {0} 个参考离子").format(len(masses)))
    if node["kind"] == "frames":
        from .eic_ui import lockmass_controls

        original["lockmass"] = lockmass_controls(st, f"{key}_lockmass", settings=original.get("lockmass"), configured=True)

    _node_preview(st, state.data, node)


def _reusable_workflow(graph, auto_acquisition):
    method = deepcopy(graph)
    for node in method["nodes"]:
        if node["kind"] == "frames":
            for name in auto_acquisition.get(node["id"], ACQUISITION):
                node["parameters"].pop(name, None)
    return method


def render_processing_workflow(st, paths, *, batch, parameter, acquisition_defaults, default_template="all"):
    state = st.session_state
    for key, value in {"workflow_graph": workflow_template(default_template), "workflow_generation": 0, "workflow_revision": 0,
                       "workflow_assets": {}}.items():
        state.setdefault(key, value)
    defaults = _read_defaults(parameter)
    previous_signature = state.get("processing_acquisition_signature")
    acquisition_defaults(st, paths, "processing", ACQUISITION)
    acquisition_changed = previous_signature != state.get("processing_acquisition_signature")
    acquired = {name: state[f"processing_{name}"] for name in ACQUISITION}
    defaults.update(acquired)
    graph = resolve_node_settings(state.workflow_graph, defaults)
    if acquisition_changed:
        for node in graph["nodes"]:
            if node["kind"] == "frames":
                node["parameters"].update({name: acquired[name] for name in ACQUISITION if name in state.get("workflow_auto_acquisition", {}).get(node["id"], ACQUISITION)})
        state.workflow_acquisition_revision = state.get("workflow_acquisition_revision", 0) + 1
    state.workflow_graph = graph

    st.subheader("处理流程")
    st.caption(tr(graph["name"]))
    with st.expander("编辑处理流程", expanded=False):
        left, right = st.columns([3, 2])
        with left:
            templates = list(WORKFLOW_TEMPLATES)
            template = st.selectbox("内置流程", options=templates, index=templates.index(default_template),
                                    format_func=WORKFLOW_TEMPLATES.get, key="workflow_template_choice")
            if st.button("应用模板", key="workflow_apply_template"):
                state.workflow_graph = workflow_template(template)
                state.workflow_generation += 1
                state.workflow_revision += 1
                state.workflow_assets = {}
                state.workflow_auto_acquisition = {}
                state.pop("workflow_selected", None)
                st.rerun()
        with right:
            uploaded = st.file_uploader("加载流程或参数文件", type=["json"], key="workflow_upload_config")
            if st.button("加载配置", disabled=uploaded is None, key="workflow_load_config"):
                try:
                    loaded, values, summary, replace, entries = _load_config(uploaded.getvalue(), graph)
                except (ValueError, TypeError, AttributeError, KeyError) as exc:
                    st.error(str(exc))
                else:
                    state.workflow_graph = resolve_node_settings(loaded, defaults)
                    for node in loaded["nodes"]:
                        if node["kind"] == "frames":
                            auto = state.setdefault("workflow_auto_acquisition", {})
                            if replace:
                                auto[node["id"]] = set(ACQUISITION) - set(node["parameters"]) - set(values)
                            else:
                                node_profile = entries.get(node["id"], {})
                                auto.setdefault(node["id"], set(ACQUISITION)).difference_update(set(values) | set(node_profile.get("parameters", {})))
                    if replace:
                        state.workflow_assets = {}
                        state.pop("workflow_selected", None)
                    state.workflow_generation += 1
                    state.workflow_revision += 1
                    state.workflow_load_summary = summary
                    st.rerun()

        if "workflow_load_summary" in state:
            summary = state.pop("workflow_load_summary")
            if summary is None:
                st.success("已加载处理流程。")
            else:
                changed, skipped = summary
                st.success(tr("已加载参数，更新 {0} 个节点。").format(len(changed)))
                if skipped:
                    st.warning(tr("当前流程中找不到对应节点：{0}").format(", ".join(skipped)))

        display_name = tr(graph["name"])
        name_key = f"workflow_name_{state.workflow_generation}"

        def rename():
            state.workflow_graph = {**state.workflow_graph, "name": state[name_key].strip() or "SCMM"}

        st.text_input("流程名称", value=display_name, key=name_key, on_change=rename)
        events = _canvas(graph, revision=state.workflow_revision, selected=state.get("workflow_selected"), result=state.data)
        if events and events.get("nonce") != state.get("workflow_event"):
            state.workflow_event = events["nonce"]
            if events.get("revision") == state.workflow_revision:
                try:
                    updated, selected = _edit_graph(graph, events)
                except (ValueError, KeyError, StopIteration) as exc:
                    st.error(str(exc))
                else:
                    state.workflow_graph = updated
                    if selected:
                        state.workflow_selected = selected
                    state.workflow_revision += 1
                    st.rerun()

        a, b = st.columns([3, 2])
        with a:
            kind = st.selectbox("节点类型", options=list(NODE_TYPES), format_func=lambda key: NODE_TYPES[key][0], key="workflow_node_kind")
        if b.button("添加节点", key="workflow_add_node"):
            id_ = f"node_{uuid4().hex[:10]}"
            graph["nodes"].append({"id": id_, "kind": kind, "parameters": {}, "x": 30 + 24 * (len(graph["nodes"]) % 6), "y": 45 + 18 * (len(graph["nodes"]) % 6)})
            state.workflow_selected = id_
            state.workflow_revision += 1
            st.rerun()

        _inspector(st, graph, acquired, parameter)
        try:
            plan = execution_order(graph)
        except ValueError as exc:
            st.info(str(exc))
        else:
            attached = [node for node, _ in plan if node["kind"] in {"import_spectrum", "import_mz"}]
            if attached and batch:
                st.caption("批量处理时，导入的叠加谱或 m/z 清单由各文件共用。")

        downloads = st.columns(2)

    method = _reusable_workflow(graph, state.get("workflow_auto_acquisition", {}))
    downloads[0].download_button("保存流程", config_json(method), "method.scmm-workflow.json", "application/json", key="workflow_save")
    downloads[1].download_button("保存参数", config_json(parameters_file(graph, {})), "method.scmm-params.json", "application/json", key="workflow_save_params")
    state.extraction_reference = next((_text(node["parameters"]["reference_mz"]) for node in graph["nodes"]
                                       if node["kind"] in {"reference_mz", "cells"} and "reference_mz" in node["parameters"]),
                                      _text(defaults["reference_mz"]))
    state.data_exclude_ms2 = next((node["parameters"]["exclude_ms2"] for node in graph["nodes"] if node["kind"] == "frames"),
                                  defaults["exclude_ms2"])
    return deepcopy(graph), {key: content for key, (_, content) in state.workflow_assets.items()}
