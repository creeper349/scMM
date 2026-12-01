"""Acquisition controls and plots for the results of frame-level extraction."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative

from scMM.file.eic import eic_trace
from scMM.util.peak import DEFAULT_REFERENCE_NOISE_FLOOR


def reference_qc_controls(st, namespace, prefix):
    from scMM.i18n import tr
    from scMM.webapp import _parameter

    a, b = st.columns(2)
    value, help_text = _parameter(f"{namespace}.reference_snr", None)
    snr = a.number_input("参考离子最低 SNR", min_value=0.0, value=None if value is None else float(value),
                         placeholder=tr("沿用特征 SNR 阈值"), key=f"{prefix}_reference_snr", help=help_text)
    value, help_text = _parameter(f"{namespace}.reference_noise_floor", DEFAULT_REFERENCE_NOISE_FLOOR)
    floor = b.number_input("参考离子最小噪声", min_value=0.000001, value=float(value), format="%.6g",
                           key=f"{prefix}_reference_noise_floor", help=help_text)
    return snr, floor


def lockmass_controls(st, prefix, *, settings=None, configured=False):
    from scMM.webapp import _parameter

    enabled, help_text = _parameter("lockmass.enabled", False)
    if configured:
        enabled = settings is not None
    if not st.checkbox("启用逐帧 lockmass 校正", value=enabled, help=help_text, key=f"{prefix}_enabled"):
        return None
    st.caption("输入稳定背景离子的理论 m/z。")
    values = {}
    columns = st.columns(3)
    for column, (field, label) in zip(columns, [
        ("mz", "通用背景离子 m/z"), ("positive_mz", "正离子模式背景 m/z"), ("negative_mz", "负离子模式背景 m/z"),
    ]):
        value, help_text = _parameter(f"lockmass.{field}", "")
        value = (settings or {}).get(field, value)
        if isinstance(value, (tuple, list)):
            value = ", ".join(map(str, value))
        values[field] = column.text_input(label, value=str(value), help=help_text, key=f"{prefix}_{field}")
    columns = st.columns(4)
    for column, (field, label, low, default) in zip(columns, [
        ("search_ppm", "锁离子搜索半宽（ppm）", 0.01, 20.0), ("min_intensity", "锁离子最低强度", 0., 0.),
        ("min_hits", "每帧最少锁离子数", 1, 1), ("agreement_ppm", "锁离子间最大偏差（ppm）", 0., 3.),
    ]):
        value, help_text = _parameter(f"lockmass.{field}", default)
        value = (settings or {}).get(field, value)
        values[field] = column.number_input(label, min_value=low, value=type(default)(value),
                                              help=help_text, key=f"{prefix}_{field}")
    return values


def eic_figure(preview, traces, *, title="细胞提取 EIC", export_title="Cell extraction EIC", mark_cells=True):
    rt = np.asarray(preview["rt_seconds"]) / 60
    frames = np.asarray(preview["frame_id"])
    apex = np.asarray(preview["cell_apex"], dtype=bool) & mark_cells
    confirmed = apex & preview.get("confirmed_apex", apex)
    window = np.asarray(preview["cell_window"], dtype=bool) & mark_cells
    edges = np.r_[rt[0], (rt[:-1] + rt[1:]) / 2, rt[-1]]
    bounds = np.flatnonzero(np.diff(np.r_[False, window, False])).reshape(-1, 2)
    spans = edges[bounds]
    figure = go.Figure()
    for i, (label, cols) in enumerate(traces):
        y = preview["tic"] if cols is None else eic_trace(preview, cols)
        color = qualitative.Dark24[i % len(qualitative.Dark24)]
        hover = "RT %{x:.3f} min<br>Frame %{customdata}<br>%{y:.6g}<extra>%{meta}</extra>"
        figure.add_scatter(x=rt, y=y, mode="lines", line=dict(color=color), name=label, meta=label,
                           customdata=frames, hovertemplate=hover, showlegend=len(traces) > 1)
        for mask, name, marker_color in ((confirmed, "细胞帧", color), (apex & ~confirmed, "参考峰未达标", "#c46b24")):
            if mask.any():
                figure.add_scatter(x=rt[mask], y=y[mask], mode="markers", customdata=frames[mask], meta=label,
                                   name=name, showlegend=i == 0, marker=dict(color=marker_color, symbol="x", size=9),
                                   hovertemplate=hover)
    if len(spans):
        path = " ".join(f"M {a},0 L {a},1 L {b},1 L {b},0 Z" for a, b in spans)
        figure.add_shape(type="path", path=path, xref="x", yref="y domain", layer="below",
                         fillcolor="#8ab7cd", opacity=.24, line_width=0)
    figure.update_layout(title=title, xaxis_title="采集时间（min）", yaxis_title="信号强度",
                         meta={"scmm_cell_windows": spans.tolist(), "scmm_export_title": export_title},
                         height=460)
    if rt.max() > rt.min():
        figure.update_xaxes(range=[rt.min(), rt.max()], minallowed=rt.min(), maxallowed=rt.max())
    return figure


def chromatogram_figure(x, intensity, frames, marked, *, title, x_label, confirmed=None):
    x, intensity, frames = (np.asarray(values) for values in (x, intensity, frames))
    marked = np.asarray(marked, dtype=bool)
    confirmed = marked if confirmed is None else marked & np.asarray(confirmed, dtype=bool)
    hover = "%{x:.6g}<br>Frame %{customdata}<br>%{y:.6g}<extra>%{fullData.name}</extra>"
    figure = go.Figure(go.Scatter(x=x, y=intensity, name=title, mode="lines", line=dict(color="#245c88"),
                                  customdata=frames, hovertemplate=hover, showlegend=False))
    for mask, name, color in ((confirmed, "细胞帧", "#263344"), (marked & ~confirmed, "参考峰未达标", "#c46b24")):
        if mask.any():
            figure.add_scatter(x=x[mask], y=intensity[mask], mode="markers", name=name,
                               marker=dict(size=8, symbol="x", color=color),
                               customdata=frames[mask], hovertemplate=hover)
    figure.update_layout(title=title, xaxis_title=x_label, yaxis_title="信号强度", height=420)
    return figure


def processed_eic_panel(st, data, *, chromatogram=False):
    from scMM.webapp import _plotly_with_export

    if data is None:
        return
    preview = data.uns.get("eic_preview")
    if not preview:
        if not chromatogram:
            st.info("当前结果没有保存逐帧 EIC。可在下方打开原始质谱，或重新提取以保存示例。")
        return
    rt = np.asarray(preview["rt_seconds"]) / 60
    n = int(np.count_nonzero(preview["cell_apex"]))
    st.caption(f"首文件 {preview['source_file']} · {rt.min():.2f}–{rt.max():.2f} min · {n} 个细胞帧")
    prefix = "processed_chrom" if chromatogram else "processed_eic"
    if chromatogram and "tic" in preview:
        kind = st.radio("本次处理的色谱示例", ["TIC", "EIC"], horizontal=True, key="processed_chrom_type")
        if kind == "TIC":
            figure = eic_figure(preview, [("TIC", None)], title="示例 TIC",
                                export_title="Example TIC", mark_cells=False)
            _plotly_with_export(st, figure, "processed_tic")
            st.divider()
            return
    if not chromatogram and n:
        if "confirmed_apex" in preview:
            n_confirmed = int(np.count_nonzero(preview["confirmed_apex"]))
            st.caption(f"当前预览中有 {n_confirmed} 个事件通过参考离子判定，{n - n_confirmed} 个为低置信度候选。")
            st.caption("阴影为候选窗口，橙色叉号为参考峰未达标的候选帧。")
        else:
            st.caption("阴影为细胞检测窗口，叉号为写入结果的细胞帧。切换特征可查看同一帧上的强度。")
    elif not chromatogram:
        st.info("首文件的有效采集时段内未检测到细胞。")
    key = st.selectbox("EIC 特征名称使用的 var 字段", ["feature_id", *[k for k in data.var if k != "feature_id"]],
                       key="chrom_var_key" if chromatogram else "eic_var_key")
    names = {f"ref:{i}": f"Reference · m/z {preview['local_mz'][i]:.7f}" for i in preview["reference_columns"]}
    refs = list(names)
    feature_ids = np.asarray(preview["feature_ids"], dtype=str)
    # Always use captured local columns for matching; labels can be edited after extraction.
    labels = data.var[key] if key != "feature_id" else data.var_names
    masses = data.var["mz"] if "mz" in data.var else [np.nan] * data.n_vars
    for feature, label, mass in zip(data.var_names, labels, masses):
        text = str(label) if pd.notna(label) and str(label).strip() else str(feature)
        names[f"var:{feature}"] = f"{text} · m/z {mass:.7f}" if pd.notna(mass) else text
    chosen = st.multiselect("示例 EIC 特征", list(names), default=refs, format_func=names.get,
                            key=f"{prefix}_features_{id(data)}")
    missing = []
    for token in chosen:
        cols = [int(token[4:])] if token.startswith("ref:") else np.flatnonzero(feature_ids == token[4:])
        label = names[token]
        if not len(cols):
            missing.append(names[token])
            continue
        export_title = f"{'Example EIC' if chromatogram else 'Cell extraction EIC'} · {label}"
        figure = eic_figure(preview, [(label, cols)], title=label, export_title=export_title,
                            mark_cells=not chromatogram)
        _plotly_with_export(st, figure, f"{prefix}_{token}")
    if missing:
        st.info("首文件未提取到以下特征：" + "、".join(missing))
    st.divider()


def lockmass_report(st, data):
    from scMM.plot.lockmass import lockmass_coverage, lockmass_drift, lockmass_error_distribution
    from scMM.webapp import _plotly_with_export

    results = data.uns.get("lockmass") if data is not None else None
    if not results or not results["files"]:
        st.info("启用 lockmass 并完成提峰后，可在这里查看校正质控图。")
        return
    files = [results["files"][k] for k in sorted(results["files"], key=int)]
    coverage, summary = lockmass_coverage(files)
    _plotly_with_export(st, coverage, "lockmass_coverage")

    index = st.selectbox("校正报告来源文件", range(len(files)), format_func=lambda i: files[i]["path"],
                         key="lockmass_report_file")
    record = files[index]
    if not np.isfinite(record["shift_ppm"]).any():
        st.warning("此文件所有帧均使用原始质量轴。请核对背景离子、极性和搜索窗口。")
    drift = lockmass_drift(record)
    if drift is not None:
        _plotly_with_export(st, drift, "lockmass_drift")
    distribution = lockmass_error_distribution(record)
    if distribution is not None:
        st.caption("校正前后比较同一批已校正帧中命中的锁离子。")
        _plotly_with_export(st, distribution, "lockmass_error_distribution")

    with st.expander("校正统计明细"):
        st.dataframe(summary, hide_index=True, width="stretch")
        params = results["parameters"]
        errors = np.asarray(record["error_ppm"])
        used = np.asarray(record["used"])
        polarity = np.asarray(record["polarity"])
        ions = []
        for col, mass in enumerate(record["target_mz"]):
            applicable = ((mass in params["mz"]) | ((polarity == 1) & (mass in params["positive_mz"]))
                          | ((polarity == 2) & (mass in params["negative_mz"])))
            count = np.count_nonzero(applicable)
            hits = np.isfinite(errors[:, col])
            ions.append({"m/z": mass, "适用帧数": count, "命中帧数": hits.sum(),
                         "命中率（%）": round(100 * hits.sum() / count, 2) if count else np.nan,
                         "参与校正帧数": np.count_nonzero(used[:, col])})
        st.dataframe(pd.DataFrame(ions), hide_index=True, width="stretch")
