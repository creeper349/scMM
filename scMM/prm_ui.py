"""PRM method preparation from the annotation results."""
import subprocess

import numpy as np

from scMM.file.prm import (
    DIRECT_RESOLUTIONS, INSTRUMENTS, PRMSettings, annotation_targets,
    build_exploris_method, export_prm, parse_collision_energy,
)
from scMM.i18n import tr


def _settings(st, model, polarity_default):
    instrument = INSTRUMENTS[model]
    a, b, c = st.columns(3)
    polarity = a.selectbox("离子极性", ["Positive", "Negative"], index=int(polarity_default == "neg"),
                          format_func=lambda value: tr({"Positive": "正离子", "Negative": "负离子"}[value]),
                          key="ann_prm_polarity")
    default_resolution = 17500 if model == "q_exactive" else 30000
    resolution = b.selectbox("分辨率 @ m/z 200", instrument.resolutions,
                             index=instrument.resolutions.index(default_resolution), key=f"ann_prm_resolution_{model}")
    max_it = c.number_input("最大注入时间（ms）", 1, instrument.max_it, 100, key=f"ann_prm_it_{model}")
    a, b, c = st.columns(3)
    agc_range = instrument.normalized_agc_range
    if agc_range is not None:
        mode = a.selectbox("AGC 模式", ["Standard", "Custom"], key=f"ann_prm_agc_mode_{model}",
                           format_func=lambda value: tr({"Standard": "标准（自动）", "Custom": "自定义（百分比）"}[value]))
        agc = None
        if mode == "Custom":
            agc = a.number_input("归一化 AGC 靶值（%）", *agc_range, 100., step=.001, format="%.3f",
                                 key=f"ann_prm_agc_{model}", help="tMS² 扫描中，100% 对应约 100,000 个电荷。")
    else:
        agc = a.selectbox("AGC 靶值（离子数）", instrument.agc_targets,
                          index=instrument.agc_targets.index(200000), key=f"ann_prm_agc_{model}")
    microscans = b.number_input("微扫描次数", 1, 10, 1, key="ann_prm_microscans")
    spectrum_type = c.selectbox("谱图类型", ["Centroid", "Profile"], key="ann_prm_spectrum_type")
    a, b, c = st.columns(3)
    runtime = a.number_input("方法总时长（分钟）", .01, instrument.time_max, 10., format="%.4f", key=f"ann_prm_runtime_{model}")
    scheduled = b.checkbox("设置每个离子的采集时段", key="ann_prm_scheduled")
    hcd_mode = c.selectbox("HCD 能量类型", ["Normalized", "Absolute"], key="ann_prm_hcd_mode",
                          format_func=lambda value: tr({"Normalized": "归一化（NCE）", "Absolute": "绝对能量"}[value]))
    low, high, steps = instrument.hcd_range
    unit = "NCE" if hcd_mode == "Normalized" else "V" if instrument.exploris else "eV"
    energy = st.text_input(f"HCD ({unit})", "30", key=f"ann_prm_energy_{model}",
                           help=tr("范围 {0}–{1}，最多 {2} 级。用逗号分隔多级能量。").format(f"{low:g}", f"{high:g}", steps))
    a, b, c = st.columns(3)
    modes = ["自动", "指定起始 m/z", "指定碎片 m/z 范围"] if instrument.exploris else ["自动", "指定起始 m/z"]
    scan_range = a.selectbox("碎片扫描范围", modes, key=f"ann_prm_fragment_range_{model}")
    first = last = None
    if scan_range != "自动":
        low, high = instrument.fragment_range
        first_max = 2500. if instrument.exploris and scan_range == "指定起始 m/z" else high
        first = b.number_input("碎片起始 m/z", low, first_max, max(low, 100.), key=f"ann_prm_first_{model}_{scan_range}")
    if scan_range == "指定碎片 m/z 范围":
        last = c.number_input("碎片结束 m/z", low, high, 1000., key=f"ann_prm_last_{model}")
    a, b = st.columns(2)
    isolation = a.number_input("隔离窗口宽度（m/z）", .4, instrument.isolation_limit(first), 1.0, step=.1,
                               key=f"ann_prm_isolation_{model}")
    offset = b.number_input("隔离偏移（m/z）", -instrument.offset_max, instrument.offset_max, 0., step=.1,
                            key=f"ann_prm_offset_{model}")
    try:
        hcd = parse_collision_energy(energy, instrument)
    except ValueError as exc:
        st.error(str(exc))
        return None
    return PRMSettings(model, polarity, resolution, agc, max_it, isolation, offset, hcd_mode, hcd, microscans,
                       spectrum_type, runtime, scheduled, first, last)


def _preview(st, table, isotope_flags, settings):
    instrument = INSTRUMENTS[settings.model]
    a, b = st.columns(2)
    missing = a.checkbox("仅选择没有实测 MS/MS 的离子", True, key="ann_prm_missing")
    exclude = b.checkbox("排除同位素", True, key="ann_prm_isotopes")
    targets = annotation_targets(table, isotope_flags, missing_msms=missing, exclude_isotopes=exclude)
    supported = targets["mz"].between(*instrument.precursor_range)
    if (~supported).any():
        st.caption(tr("有 {0} 个离子超出机型的前体 m/z 范围。").format(int((~supported).sum())))
    preselect = st.checkbox("默认勾选可采集离子", True, key="ann_prm_preselect")
    targets.insert(0, "collect", supported & preselect)
    targets["charge"] = 1
    order = ["collect", "feature_id", "mz", "name", "has_msms", "isotope", "charge"]
    if settings.scheduled:
        targets = targets.assign(start=0., stop=settings.runtime)
        order += ["start", "stop"]
    col = st.column_config
    edited = st.data_editor(targets[order], hide_index=True, height=290, width="stretch",
                           disabled=["feature_id", "mz", "name", "has_msms", "isotope"],
                           column_config={
                               "collect": col.CheckboxColumn(tr("采集"), required=True),
                               "feature_id": col.TextColumn(tr("特征 ID")),
                               "mz": col.NumberColumn(tr("实测前体 m/z"), format="%.6f"),
                               "name": col.TextColumn(tr("注释名称")),
                               "has_msms": col.CheckboxColumn(tr("有实测 MS/MS")),
                               "isotope": col.CheckboxColumn(tr("同位素")),
                               "charge": col.NumberColumn(tr("电荷数"), min_value=0 if instrument.exploris else 1,
                                                           max_value=100, step=1, required=True),
                               "start": col.NumberColumn(tr("开始（分钟）"), min_value=0., max_value=settings.runtime,
                                                          format="%.4f", required=True),
                               "stop": col.NumberColumn(tr("结束（分钟）"), min_value=0., max_value=settings.runtime,
                                                         format="%.4f", required=True),
                           }, key=f"ann_prm_targets_{settings.model}_{missing}_{exclude}_{settings.scheduled}_{preselect}")
    return edited.loc[edited["collect"]]


def _cycle_estimate(st, settings, targets):
    size = len(targets)
    if settings.scheduled:
        changes = sorted([(time, 1) for time in targets["start"]] + [(time, -1) for time in targets["stop"]])
        size = int(np.cumsum([change for _, change in changes]).max())
    # Approximate transient durations at the base resolution; instrument overhead is separate.
    detection = (64 * settings.resolution / 17500 if settings.model == "q_exactive" else
                 32 * settings.resolution / 15000)
    estimate = size * settings.microscans * (settings.max_it + detection) / 1000
    st.caption(tr("已选 {0} 个离子，最多 {1} 个同时启用。串行周期估计 {2} 秒，按最大注入时间计算，未计仪器额外开销。").format(
        len(targets), size, f"{estimate:.2f}"))


def _native_method(st, settings, targets, filename):
    with st.expander("从模板生成 Thermo .meth"):
        st.markdown(f"[{tr('Thermo 官方方法修改工具')}](https://github.com/thermofisherlsms/meth-modifications)")
        st.caption("使用支持 Exploris 4.4 方法修改格式的 Thermo XmlMethodChanger。模板需已有 tMS² 扫描，并设定极性、总时长、AGC、谱图类型、隔离偏移和碎片范围。最大注入时间模式设为 Custom。")
        agc = f"Custom · {settings.agc:g}%" if settings.agc is not None else "Standard"
        st.caption(tr("直接生成 .meth 时沿用模板的 AGC。请将模板设为 {0}，与此处的选择一致。").format(agc))
        if settings.resolution not in DIRECT_RESOLUTIONS:
            st.info("此分辨率请使用 PRM 文件包，在 Thermo Method Editor 中生成方法。")
            return
        template = st.file_uploader("Thermo .meth 模板", type=["meth"], key="ann_prm_method_template")
        a, b = st.columns(2)
        experiment = a.number_input("模板中 tMS² 实验的编号", 1, 1000, 1, key="ann_prm_experiment")
        version = b.text_input("控制软件版本（可选）", placeholder="4.4", key="ann_prm_version").strip()
        if st.button("生成 .meth", disabled=template is None, key="ann_prm_build"):
            try:
                result = build_exploris_method(template.getvalue(), settings, targets, experiment - 1, version)
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                st.error(str(exc))
            else:
                st.download_button("下载 .meth", result, filename + ".meth", "application/octet-stream",
                                   key="ann_prm_download_meth", on_click="ignore")


def prm_dialog(st, annotation, isotope_flags):
    @st.dialog("导出 PRM 方法", width="large")
    def show():
        model = st.selectbox("质谱仪型号", list(INSTRUMENTS), format_func=lambda name: INSTRUMENTS[name].label,
                             key="ann_prm_model")
        st.markdown(f"[{tr('查看机型的 PRM / tMS² 手册')}]({INSTRUMENTS[model].manual})")
        settings = _settings(st, model, annotation.get("parameters", {}).get("mode"))
        if settings is None:
            return
        targets = _preview(st, annotation["table"], isotope_flags, settings)
        try:
            payload = export_prm(settings, targets)
        except ValueError as exc:
            st.info(str(exc))
            return
        _cycle_estimate(st, settings, targets)
        filename = f"SCMM_PRM_{model}"
        st.caption("将文件包中的靶离子清单导入 Thermo Method Editor，应用采集参数后保存为 .meth。")
        st.download_button("下载 PRM 文件包", payload, filename + ".zip", "application/zip",
                           key="ann_prm_download", on_click="ignore")
        if model == "exploris_480":
            _native_method(st, settings, targets, filename)

    show()
