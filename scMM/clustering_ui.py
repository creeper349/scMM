"""Current-partition diagnostics and a controlled parameter comparison."""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .analysis.clustering import SWEEP_DEFAULTS, evaluate_clustering, parse_values, preferred_value, scan_parameters, suggested_values
from .i18n import tr
from .plot.cluster_quality import BLUE, FRACTIONS, NAMES, cluster_profile, reference_figure, scan_figure


PARAMETER_HELP = {
    "n_clusters": "较小的聚类数会合并细胞群。尝试增大聚类数，观察新增的簇能否在重抽样中重现。",
    "resolution": "较高的分辨率通常会产生更多簇。比较新增簇的分离度和重抽样稳健性。",
    "n_neighbors": "较少的邻居强调局部结构，较多的邻居连接更大范围的细胞。可在固定分辨率下比较。",
    "eps": "增大 eps 可将更多细胞纳入簇，也可能连接原本分开的簇。请同时查看覆盖率和聚类数。",
    "min_samples": "提高 min_samples 会提高核心点的密度要求。降低它有助于保留稀疏细胞群。",
}


def _display_value(key, value):
    if pd.isna(value):
        return "—"
    if key in FRACTIONS:
        return f"{value:.1%}"
    if key in {"n_clusters", "n_cells", "n_noise", "min_cluster_size", "reference_cells", "stability_valid"}:
        return str(int(value))
    return f"{value:.3f}"


def _display_table(frame):
    frame = frame.copy()
    for key in FRACTIONS.intersection(frame):
        frame[key] = (frame[key] * 100).round(1)
    names = {**NAMES, "cells": "细胞数", "cluster": "聚类标签", "error": "拟合错误",
             "recovery": "簇恢复度（Jaccard）", "recovery_repeats": "包含该簇的抽样次数"}
    return frame.rename(columns={k: tr(v) + (" (%)" if k in FRACTIONS else "") for k, v in names.items()})


def _show_diagnostics(st, result, repeats):
    from .webapp import _plotly_with_export

    metrics, counts, silhouettes, reference, stability = result
    cards = ["n_clusters", "coverage", "silhouette", "stability_mean"]
    if reference is not None:
        cards.append("adjusted_rand_index")
    for col, key in zip(st.columns(len(cards)), cards):
        col.metric(NAMES[key], _display_value(key, metrics.get(key)))
    st.caption(tr("有效细胞 {0} 个，其中噪声 {1} 个。覆盖率为归入簇的细胞占比。").format(
        metrics["n_cells"], metrics["n_noise"]))
    if not silhouettes.empty:
        weakest = counts.dropna(subset=["silhouette"]).nsmallest(1, "silhouette").iloc[0]
        st.write(tr("簇 {0} 的平均轮廓系数最低（{1}），其中 {2} 的受评细胞更接近相邻簇。").format(
            weakest.cluster, f"{weakest.silhouette:.3f}", f"{weakest.negative_fraction:.1%}"))
        st.caption(tr("轮廓系数使用欧氏距离，本次覆盖 {0} 个细胞。紧凑且分离的簇通常得分较高。").format(len(silhouettes)))
    else:
        st.info("轮廓系数需要至少两个非噪声簇，且受评细胞数须多于簇数。")
    _plotly_with_export(st, cluster_profile(counts, silhouettes), "cluster_qc_profile")
    if len(counts) > 24:
        st.caption("图中优先展示平均轮廓系数最低的 24 个簇，完整结果见指标表。")
    with st.expander("各簇明细与全部指标"):
        st.caption("Calinski–Harabasz 越高，簇间差异相对簇内变异越大。Davies–Bouldin 越低，簇相对其相邻簇越紧凑。ARI 接近 1 表示两种划分一致，接近 0 表示与随机一致水平相近。")
        if "recovery" in counts:
            st.caption("簇恢复度取每次抽样中与原簇最吻合的簇，计算细胞集合的交并比后求平均。原簇被拆分、合并或变成噪声都会降低恢复度。")
        st.dataframe(_display_table(counts), hide_index=True)
        st.dataframe(pd.DataFrame({tr("指标"): [tr(NAMES[k]) for k in metrics],
                                   tr("数值"): [_display_value(k, v) for k, v in metrics.items()]}), hide_index=True)
    if not stability.empty:
        st.caption(tr("在 {0} 次重抽样中，{1} 次可计算 ARI，两次均归入簇的细胞平均占 {2}。").format(
            len(stability), metrics["stability_valid"], f"{metrics['stability_overlap']:.1%}"))
        recovery = counts.dropna(subset=["recovery"])
        if not recovery.empty and recovery.recovery.min() < 1.:
            weakest = recovery.nsmallest(1, "recovery").iloc[0]
            st.write(tr("重抽样中最难重现的是簇 {0}（{1} 个细胞），平均 Jaccard 恢复度为 {2}。").format(
                weakest.cluster, weakest.cells, f"{weakest.recovery:.3f}"))
        fig = go.Figure(go.Scatter(x=stability.repeat, y=stability.ari, mode="markers", name="ARI",
                                   marker=dict(size=9, color=BLUE), customdata=stability.overlap,
                                   hovertemplate="ARI %{y:.3f}<br>" + tr("重抽样共同归簇比例") + " %{customdata:.1%}<extra></extra>"))
        if "stability_mean" in metrics:
            fig.add_hline(y=metrics["stability_mean"], line_dash="dot")
            fig.update_layout(title=tr("重抽样稳健性"), xaxis_title=tr("重抽样轮次"), yaxis_title="ARI")
            _plotly_with_export(st, fig, "cluster_qc_stability")
    elif repeats:
        st.info("当前有效细胞或聚类数量不足，无法评估重抽样稳健性。")
    if reference is not None:
        st.caption("每行显示一个簇内的参考类别占比，悬停可查细胞数。同质性低提示簇内混有多个类别，完整性低提示同一类别分散在多个簇。")
        if "row_totals" in reference.attrs:
            st.caption("热图显示细胞最多的 30 个簇和 30 个类别，百分比按完整行计算。")
        _plotly_with_export(st, reference_figure(reference), "cluster_qc_comparison")
    if "reference_cells" in metrics and "adjusted_rand_index" not in metrics:
        st.caption("参考 ARI 需要重叠细胞中有至少两个参考类别，且至少有一个类别包含多个细胞。")


def _show_scan(st, data, label, run, scan, parameter, current, repeats, reference, fraction, seed):
    from .webapp import _bounded_default, _choice, _engine, _plotly_with_export

    table = scan.table
    if table.error.ne("").any():
        st.warning("部分参数未能完成拟合，具体原因见比较表。")
    goals = ["silhouette", "davies_bouldin", "calinski_harabasz"]
    if repeats:
        goals.append("stability_mean")
    if reference is not None:
        goals.append("adjusted_rand_index")
    a, b = st.columns(2)
    index, help_text = _choice("discovery.qc_objective", goals)
    objective = a.selectbox("优先优化的指标", goals, index=index, help=help_text,
                            format_func=lambda k: tr(NAMES[k]), key="cluster_scan_goal")
    default, help_text = _bounded_default("discovery.qc_coverage", 80, 0, 100)
    coverage = b.slider("最低细胞覆盖率（%）", 0, 100, int(default), step=1, help=help_text, key="cluster_scan_min_coverage")
    best = preferred_value(table, objective, coverage / 100, current, repeats)
    if best is None:
        st.info("当前候选中没有同时满足覆盖率、有效簇数和所选指标要求的结果。可调整范围或更换指标。")
        fitted = table.loc[table.error.eq("")]
        if not fitted.empty:
            if parameter in {"eps", "min_samples"} and (fitted.coverage.max() < coverage / 100 or fitted.n_clusters.max() == 0):
                st.write(tr("本轮最高覆盖率为 {0}。下一轮可增加 eps 或降低 min_samples，让更多细胞进入簇。").format(
                    f"{fitted.coverage.max():.1%}"))
            elif fitted.n_clusters.max() == 1 and parameter in {"eps", "min_samples"}:
                st.write("本轮至多得到一个簇。下一轮可减小 eps 或提高 min_samples，检验稠密区域能否分开。")
            elif fitted.n_clusters.max() == 1 and parameter in {"resolution", "n_neighbors"}:
                st.write("本轮至多得到一个簇。可固定邻居数，向更高的 resolution 扩展比较。")
            elif objective == "stability_mean":
                st.write("可提高每次抽取的细胞比例，并查看各簇明细，判断较小的簇是否在重抽样中消失。")
    else:
        if best == current:
            st.success(tr("在已测试范围内，建议保留 {0} = {1}。").format(parameter, f"{best:g}"))
        else:
            st.success(tr("在已测试范围内，建议将 {0} 从 {1} 调为 {2}。").format(parameter, f"{current:g}", f"{best:g}"))
        keys = list(dict.fromkeys([objective, "silhouette", "coverage", "n_clusters", "stability_mean", "adjusted_rand_index"]))
        keys = [k for k in keys if k in table]
        for col, key in zip(st.columns(len(keys)), keys):
            old, new = table.at[current, key], table.at[best, key]
            delta = None
            if best != current and pd.notna(old) and pd.notna(new):
                delta = f"{100*(new-old):+.1f} pp" if key in FRACTIONS else f"{new-old:+.3g}"
            col.metric(NAMES[key], _display_value(key, new), delta=delta,
                       delta_color="off" if key == "n_clusters" else "inverse" if key == "davies_bouldin" else "normal")
        if best != current and best in (table.index.min(), table.index.max()):
            st.caption("建议值位于本次测试范围边缘，可沿该方向补测相邻值。")
    st.caption("在达到覆盖率且形成有效划分的候选中，Davies–Bouldin 取最低值，其他目标取最高值。同分时选最接近当前的值。以稳健性为目标时，每次重抽样须能计算 ARI，平均共同归簇比例也须达到覆盖率要求。")
    figure = scan_figure(table, parameter, current, best, objective)
    if figure is not None:
        _plotly_with_export(st, figure, "cluster_qc_sensitivity")
        st.caption("虚线标出当前参数，橙色菱形标出建议值。各图沿用指标的原始单位。")
    display = _display_table(table).rename_axis(parameter).reset_index()
    st.dataframe(display, hide_index=True)
    st.download_button("下载参数比较表", display.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{label}_{parameter}.csv", mime="text/csv", key="cluster_scan_csv")
    if not scan.labels:
        return
    available = list(scan.labels)
    a, b = st.columns(2)
    choice = a.selectbox("采用的参数值", available, index=available.index(best) if best in available else 0,
                         key=f"cluster_apply_{label}_{parameter}_{objective}_{best}")
    name = b.text_input("新聚类标签列名", value=f"{label}_{parameter}_{choice:g}", key=f"cluster_dest_{label}_{parameter}_{choice}")
    name = name.strip()
    if st.button("将所选结果写入新 obs 列", disabled=not name or name in data.obs, key="cluster_scan_apply"):
        settings = {**run, "parameters": {**run["parameters"], parameter: choice}}
        metrics = table.loc[choice].drop(labels="error").dropna().to_dict()
        metrics.update(evaluation_seed=seed, subsample_repeats=repeats, subsample_fraction=fraction)
        if reference is not None:
            metrics["reference_key"] = reference
        _engine(data).store_cluster_labels(name, scan.positions, scan.labels[choice], settings, metrics)
        st.success(tr("已将所选聚类写入 obs 列 {0}。").format(name))
    elif name in data.obs:
        st.caption("该列名已存在，请填写一个新名称。")


def render_cluster_evaluation(st, data, algorithms):
    from .webapp import _bounded_default, _engine, _execute, _terminal

    runs = data.uns.get("cluster_runs", {})
    choices = list(dict.fromkeys([*(key for key in runs if key in data.obs), *data.obs.columns]))
    if not choices:
        st.info("请先运行聚类或导入聚类标签。")
        return
    a, b, c = st.columns(3)
    label = a.selectbox("聚类标签", choices, key="cluster_qc_label")
    reference = b.selectbox("参考标签（可选）", [None, *(key for key in choices if key != label)],
                            format_func=lambda key: key or "无", key="cluster_qc_reference")
    run = json.loads(runs.get(label, "{}"))
    reps = [None, *data.obsm.keys()]
    default = run.get("representation")
    rep = c.selectbox("评估输入", reps, index=reps.index(default) if default in reps else 0,
                      format_func=lambda key: key or "当前 X（所选 layer）", key=f"cluster_qc_rep_{label}")
    method = run.get("method")
    extension = algorithms.get(method)
    layer = str(data.uns.get("active_layer", "X"))
    can_refit = (bool(run) and rep == default and (not run.get("plugin") or extension is not None)
                 and (rep is not None or run.get("layer") == layer))
    if not can_refit:
        st.caption("当前标签可用于分离度和参考类别评估。重抽样和参数比较需要该聚类的原算法、参数与输入表示。")
    with st.expander("重抽样设置"):
        a, b, c = st.columns(3)
        value, help_text = _bounded_default("discovery.qc_repeats", 5, 0, 100)
        repeats = a.number_input("重抽样次数（0=跳过）", 0, 100, int(value), help=help_text, disabled=not can_refit, key="cluster_qc_repeats")
        value, help_text = _bounded_default("discovery.qc_fraction", .8, .5, .95)
        fraction = b.slider("每次抽取的细胞比例", .5, .95, float(value), step=.05, help=help_text, disabled=not can_refit, key="cluster_qc_fraction")
        value, help_text = _bounded_default("discovery.qc_seed", 42, 0, 2_147_483_647)
        seed = c.number_input("随机种子", 0, 2_147_483_647, int(value), help=help_text, key="cluster_qc_seed")
        st.caption("重抽样 ARI 比较全量聚类与子样本重新拟合的标签，仅使用两次均归入簇的细胞。另行报告共同归簇比例。")
    repeats = repeats if can_refit else 0
    mask = data.cell_keep_mask()
    labels = data.obs[label].to_numpy()[mask]
    truth = None if reference is None else data.obs[reference].to_numpy()[mask]
    source = data.obsm[rep] if rep is not None else data.X
    signature = (id(data), label, reference, rep, json.dumps(run), layer, id(source), id(extension),
                 np.packbits(mask).tobytes(), None if rep else np.packbits(data.feature_keep_mask()).tobytes(),
                 pd.util.hash_array(labels).tobytes(), None if truth is None else pd.util.hash_array(truth).tobytes(),
                 repeats, fraction, seed)
    mode = st.radio("评估方式", ["当前聚类诊断", "参数比较与建议"], horizontal=True, key="cluster_qc_mode")
    engine = _engine(data)
    def fit(x, state, settings):
        return engine.fit_clusters(x, method, random_state=state, algorithm=extension.run if extension else None, **settings)

    options = dict(reference=truth, repeats=repeats, fraction=fraction, seed=seed)
    if mode == "当前聚类诊断":
        if st.button("评估聚类", type="primary"):
            def compute(progress):
                progress(.05, "计算聚类评估指标")
                matrix = engine._get_rep(rep) if rep is not None else engine._get_X()
                params = run.get("parameters", {})
                return evaluate_clustering(matrix, labels, fit=(lambda x, state: fit(x, state, params)) if can_refit else None,
                                           min_fit_cells=params.get("n_clusters") or 2, progress=progress,
                                           reference_limit=30, **options)
            _execute(st, _terminal(st), "聚类评估", compute,
                     on_success=lambda result: st.session_state.update(cluster_evaluation=(signature, result)))
        stored = st.session_state.get("cluster_evaluation")
        if stored is not None and stored[0] == signature:
            _show_diagnostics(st, stored[1], repeats)
        return

    if not can_refit or method not in SWEEP_DEFAULTS:
        st.info("参数比较支持使用原输入表示的 K-means、层次聚类、DBSCAN、Leiden 和 Louvain。")
        return
    if run.get("random_state") is None:
        run["random_state"] = seed
    settings = {**SWEEP_DEFAULTS[method], **run["parameters"]}
    tunable = [k for k in SWEEP_DEFAULTS[method] if settings[k] is not None]
    if not tunable:
        st.info("该运行使用了自定义停止条件，可在聚类页指定聚类数后比较。")
        return
    a, b = st.columns([1, 2])
    parameter = a.selectbox("调整参数", tunable, key=f"cluster_scan_parameter_{method}")
    current = settings[parameter]
    defaults = suggested_values(parameter, current, int(mask.sum()))
    text = b.text_input("候选值（逗号分隔）", value=", ".join(f"{v:g}" for v in defaults),
                        key=f"cluster_values_{label}_{parameter}_{current}", help=PARAMETER_HELP[parameter])
    st.caption(PARAMETER_HELP[parameter])
    st.caption(tr("算法 {0}，当前 {1} = {2}。每个候选值均在同一批有效细胞上重新拟合，其余参数固定，共用抽样和随机种子。").format(
        method, parameter, f"{current:g}"))
    try:
        values = parse_values(text, parameter, current)
    except ValueError as exc:
        st.info(str(exc))
        return
    scan_key = (signature, parameter, tuple(values))
    if st.button("运行参数比较", type="primary", key="cluster_scan_run"):
        def compute(progress):
            matrix = engine._get_rep(rep) if rep is not None else engine._get_X()
            return scan_parameters(matrix, labels, positions=np.flatnonzero(mask), parameter=parameter,
                                   values=values, parameters=run["parameters"], fit=fit,
                                   fit_seed=run["random_state"], progress=progress, **options)
        _execute(st, _terminal(st), "运行参数比较", compute,
                 on_success=lambda result: st.session_state.update(cluster_scan=(scan_key, result)))
    stored = st.session_state.get("cluster_scan")
    if stored is not None and stored[0] == scan_key:
        _show_scan(st, data, label, run, stored[1], parameter, current, repeats, reference, fraction, seed)
