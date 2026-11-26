"""Controls and results for weighted feature co-expression networks."""

import numpy as np
import pandas as pd

from scMM.analysis.wgcna import module_trait_associations, run_wgcna, save_wgcna, scan_wgcna, wgcna_feature_mask
from scMM.plot.wgcna import dendrogram_figure, matrix_figure, module_summary_figure, network_figure, power_figure, redraw_dendrogram


def _network_panel(st, data, result, names, all_features):
    from scMM.webapp import _plotly_with_export

    table = result["features"]
    prefix = "wgcna_all_network" if all_features else "wgcna_hubs"
    a, b, c = st.columns(3)
    if all_features:
        module = "全部模块"
        members = table
        edges = b.number_input("每个特征保留的最强边数", 1, 20, 3, key=f"{prefix}_edges")
    else:
        module = a.selectbox("查看模块", [*result["eigengenes"].columns, "全部模块"], key="wgcna_hub_module")
        eligible = table.module.ne("grey") if module == "全部模块" else table.module.eq(module)
        members = table.loc[eligible].sort_values("kWithin", ascending=False)
        cap = min(80, len(members))
        count = b.number_input("显示枢纽特征数", 1, cap, min(cap, 20), key="wgcna_hub_count")
        members = members.head(count)
        edges = c.number_input("显示最强的边数", 1, 500, 60, key="wgcna_hub_edges")

    labels = c.slider("网络标注数量", 0, 30, 6, key=f"{prefix}_labels")
    layouts = {"modules": "按模块分区", "spring": "力导向", "circle": "环形"}
    layout = a.selectbox("网络布局", list(layouts), format_func=layouts.get, key=f"{prefix}_layout")
    color_key = b.selectbox("网络节点颜色", [None, *data.var.columns],
                            format_func=lambda key: "WGCNA 模块" if key is None else str(key), key=f"{prefix}_node_colors")
    colors = data.var[color_key] if color_key is not None else None
    cmap = "viridis"
    if colors is not None and pd.api.types.is_numeric_dtype(colors) and colors.reindex(members.index).nunique() > 8:
        cmap = c.selectbox("节点色图", ["viridis", "plasma", "cividis", "RdBu_r"], key=f"{prefix}_cmap")

    correlation = result.get("correlation")
    widths = {"TOM": "拓扑重叠（TOM）", "|r|": "相关系数绝对值 |r|", "fixed": "等宽"}
    edge_colors = {"TOM": "拓扑重叠（TOM）", "r": "相关系数 r（蓝负、红正）", "neutral": "灰色"}
    a, b, c = st.columns(3)
    scores = ["TOM", "|r|"] if correlation is not None else ["TOM"]
    score = a.selectbox("保留连线的依据", scores, format_func=widths.get, key=f"{prefix}_edge_score")
    width = b.selectbox("连线粗细", [*scores, "fixed"], format_func=widths.get, key=f"{prefix}_edge_width")
    palette = ["neutral", "TOM", "r"] if correlation is not None else ["neutral", "TOM"]
    color = c.selectbox("连线颜色", palette, format_func=edge_colors.get, key=f"{prefix}_edge_color")
    cutoff = a.number_input("网络最小边权", 0., 1., .65 if score == "|r|" else (.1 if all_features else 0.),
                            .025, format="%.3f", key=f"{prefix}_cutoff_{score}")
    if correlation is None:
        st.caption("此 WGCNA 结果保存于旧版本。重新运行 WGCNA 可用相关系数调整连线。")

    positions = table.index.get_indexer(members.index)
    index = np.ix_(positions, positions)
    figure = network_figure(result["tom"][index], members, names.loc[members.index],
                            "All modules" if module == "全部模块" else module, edges, cutoff=cutoff,
                            layout_method=layout, label_count=labels, all_features=all_features,
                            correlation=correlation[index] if correlation is not None else None,
                            edge_score=score, edge_width=width, edge_color=color,
                            correlation_name="Spearman ρ" if result["parameters"]["method"] == "spearman" else "Pearson r",
                            colors=colors, color_label="Module" if color_key is None else str(color_key), cmap=cmap)
    meta = figure.layout.meta
    st.caption(f"{len(members)} 个特征 · {meta['wgcna_displayed_edges']} 条边 · {meta['wgcna_isolates']} 个孤立特征")
    st.caption("节点大小随图中连接数变化。悬停节点可查看特征信息，悬停连线可查看权重。")
    _plotly_with_export(st, figure, prefix)


def render_wgcna(st, data, terminal):
    from scMM.webapp import _execute, _parameter, _plotly_with_export, _var_labels

    result = data.uns.get("wgcna")
    with st.expander("WGCNA 参数", expanded=result is None):
        sample_keys = ["", *data.obs.columns.astype(str)]
        cells = data.cell_keep_mask()
        default_sample = "source_file" if "source_file" in data.obs and data.obs.loc[cells, "source_file"].nunique() >= 4 else ""
        sample_key = st.selectbox("建网分析单位", sample_keys, index=sample_keys.index(default_sample),
                                  format_func=lambda key: key or "单个细胞", key="wgcna_sample",
                                  help="选择 obs 字段后，按其取值聚合为样本并计算平均强度。")
        a, b = st.columns([1, 2])
        filter_key = a.selectbox("建网特征筛选字段（var）", [None, *data.var.columns],
                                 format_func=lambda key: "全部启用特征" if key is None else str(key),
                                 key="wgcna_filter_key")
        feature_filter = None
        if filter_key is not None:
            levels = data.var.loc[data.feature_keep_mask(), filter_key].astype("string")
            values = b.multiselect("纳入建网的取值", levels.dropna().unique().tolist(),
                                   key=f"wgcna_filter_values_{filter_key}")
            include_missing = a.checkbox("纳入缺失值", disabled=not levels.isna().any(),
                                         key=f"wgcna_filter_na_{filter_key}")
            feature_filter = dict(key=filter_key, values=values, include_missing=include_missing)
        feature_mask = wgcna_feature_mask(data, feature_filter)
        n = int(feature_mask.sum())
        if filter_key is not None:
            st.caption(f"{n} 个启用特征符合建网筛选条件。")
        if n < 3:
            st.info("至少需要 3 个特征才能预览软阈值或运行 WGCNA。")
        a, b, c = st.columns(3)
        network = a.selectbox("WGCNA 网络类型", ["signed", "unsigned", "signed hybrid"], key="wgcna_network")
        method = b.selectbox("WGCNA 相关系数", ["pearson", "spearman"], key="wgcna_method")
        limit = max(3, min(n, 2500))
        value, help_text = _parameter("wgcna.top_features", 1000)
        features = c.number_input("最多参与建网的特征数", 3, limit, min(int(value), limit),
                                  key="wgcna_features", help=help_text)
        a, b, c = st.columns(3)
        value, help_text = _parameter("wgcna.power", 0)
        st.session_state.setdefault("wgcna_power", int(value))
        power = a.number_input("软阈值 β（0 为自动）", 0, 50, key="wgcna_power", help=help_text)
        value, help_text = _parameter("wgcna.r2_target", .8)
        r2_target = b.number_input("无标度拟合 R² 目标", .0, 1., float(value), .05, key="wgcna_r2", help=help_text)
        value, help_text = _parameter("wgcna.min_module_size", 10)
        minimum = c.number_input("模块最小特征数", 2, features, min(int(value), features), key="wgcna_minimum", help=help_text)
        value, help_text = _parameter("wgcna.deep_split", 2)
        deep = a.slider("动态剪枝灵敏度", 0, 4, int(value), key="wgcna_deep", help=help_text)
        value, help_text = _parameter("wgcna.merge_height", .25)
        merge = b.number_input("模块合并距离", 0., 1., float(value), .05, key="wgcna_merge", help=help_text)
        bounds = c.slider("候选 β 范围", 1, 50, (1, 30), key="wgcna_power_range")
        powers = list(range(bounds[0], bounds[1] + 1))
        scan_settings = (id(data), id(data.X), cells.tobytes(), feature_mask.tobytes(), sample_key,
                         tuple(data.obs.loc[cells, sample_key].astype("string").fillna("")) if sample_key else (),
                         features, method, network, bounds, r2_target)
        if st.button("预览软阈值", key="wgcna_scan", disabled=n < 3):
            _execute(st, terminal, "预览软阈值",
                     lambda progress: scan_wgcna(data, sample_key=sample_key, top_features=features,
                                                 method=method, network=network, powers=powers, r2_target=r2_target,
                                                 progress=progress, feature_filter=feature_filter),
                     on_success=lambda value: st.session_state.update(wgcna_scan_result=(scan_settings, value)))
        scan = st.session_state.get("wgcna_scan_result")
        if scan and scan[0] == scan_settings:
            diag, suggested = scan[1]
            use_beta = st.selectbox("诊断图候选 β", powers, index=powers.index(suggested) if suggested else 0,
                                    key="wgcna_preview_beta")
            st.button("将此 β 应用于建网", key="wgcna_apply_beta",
                      on_click=lambda: st.session_state.update(wgcna_power=st.session_state.wgcna_preview_beta))
            _plotly_with_export(st, power_figure(diag, {"power": use_beta, "r2_target": r2_target}), "wgcna_power_scan")
            with st.expander("软阈值诊断数值"):
                st.dataframe(diag, hide_index=True, width="stretch")
        if st.button("运行 WGCNA", key="wgcna_run", type="primary", disabled=n < 3):
            def compute(progress):
                return run_wgcna(data, sample_key=sample_key, top_features=features, method=method, network=network,
                                 power=power, r2_target=r2_target, min_module_size=minimum, deep_split=deep,
                                 merge_height=merge, powers=powers, progress=progress, feature_filter=feature_filter)

            def finish(value):
                save_wgcna(data, value)
                if st.session_state.data is data:
                    st.session_state.result_table = value["features"].rename_axis("feature_id").reset_index()

            _execute(st, terminal, "WGCNA", compute, "analysis", on_success=finish)

    result = data.uns.get("wgcna")
    if result is None:
        return
    table, scores, params = result["features"], result["eigengenes"], result["parameters"]
    current_cells = data.cell_keep_mask()
    fitted_key = params["sample_key"]
    groups_changed = False
    if fitted_key in data.obs:
        current_cells &= data.obs[fitted_key].notna().to_numpy()
        groups_changed = not np.array_equal(data.obs.loc[current_cells, fitted_key].astype(str),
                                            scores.index.to_numpy()[result["sample_codes"]])
    fitted_filter = params.get("feature_filter")
    filter_removed = bool(fitted_filter and fitted_filter["key"] not in data.var)
    if (str(data.uns.get("active_layer", "X")) != params["layer"]
            or not np.array_equal(result["cell_ids"], data.obs_names[current_cells].astype(str))
            or filter_removed or not np.array_equal(
                result["feature_scope"], data.var_names[wgcna_feature_mask(data, fitted_filter)].astype(str))
            or groups_changed or (fitted_key and fitted_key not in data.obs)):
        st.warning("当前数据层或筛选范围与 WGCNA 运行时不同。重新运行可更新结果。")
    st.caption(f"数据层 {params['layer']} · {len(scores)} 个分析单位 · {len(table)} 个特征 · β = {params['power']}")
    if not params["requested_power"] and not params["suggested_power"]:
        st.info(f"扫描的 β 均未达到无标度拟合目标。本次采用 β = {params['power']}，可查看诊断图后手动重算。")
    if scores.shape[1] == 0:
        st.info("当前参数下未检出模块。可检查 TOM 或调整软阈值及模块最小特征数。")

    key = st.selectbox("WGCNA 特征名称字段", ["feature_id", *[key for key in data.var if key != "feature_id"]],
                       key="wgcna_labels")
    names = pd.Series(_var_labels(data, table.index, key), index=table.index)
    view = st.radio("WGCNA 图形", ["软阈值诊断", "模块树状图", "TOM 热图", "模块关联", "全特征网络", "枢纽特征网络", "模块概览"],
                    horizontal=True, key="wgcna_view")
    if view == "软阈值诊断":
        _plotly_with_export(st, power_figure(result["diagnostics"], params), "wgcna_power_diagnostic")
    elif view == "模块树状图":
        a, b = st.columns(2)
        scope = a.selectbox("树状图显示范围", [None, *table.module.unique()],
                            format_func=lambda label: "全部模块" if label is None else label, key="wgcna_tree_scope")
        full_tips = b.checkbox("显示完整叶端", key="wgcna_tree_tips",
                               help="缩短末端枝条可以减少密集线条，分支合并高度和色条顺序保持一致。")
        tracks = st.multiselect("树状图附加色条（var）", data.var.columns.tolist(), max_selections=3, key="wgcna_tracks")
        figure = dendrogram_figure(result, data.var[tracks], module=scope, full_tips=full_tips)
        _plotly_with_export(st, figure, "wgcna_dendrogram", redraw=redraw_dendrogram)
    elif view == "TOM 热图":
        a, b, c = st.columns(3)
        module = a.selectbox("查看模块", ["全部模块", *scores.columns, "grey"], key="wgcna_tom_module")
        cmap = c.selectbox("热图 cmap", ["Viridis", "RdBu", "Plasma", "Cividis", "Inferno"], key="wgcna_tom_cmap")
        order = np.asarray(result["order"])
        if module != "全部模块":
            order = order[table.module.to_numpy()[order] == module]
        if len(order):
            cap = min(300, len(order))
            size = b.number_input("热图最多显示特征数", 1, cap, min(cap, 100), key="wgcna_tom_size")
            shown = order[np.linspace(0, len(order) - 1, size, dtype=int)]
            labels = names.iloc[shown]
            figure = matrix_figure(result["tom"][np.ix_(shown, shown)], labels, labels,
                                   title="WGCNA topological overlap", cmap=cmap, limits=(0, 1), label="TOM")
            _plotly_with_export(st, figure, "wgcna_tom")
        else:
            st.info("此模块没有可绘制的特征。")
    elif view == "模块关联" and scores.shape[1]:
        traits = st.multiselect("关联的 obs 指标", data.obs.columns.astype(str), key="wgcna_traits")
        cmap = st.selectbox("热图 cmap", ["RdBu", "Viridis", "Plasma", "Cividis"], key="wgcna_trait_cmap")
        if traits:
            correlations = module_trait_associations(data, result, traits)
            if len(correlations):
                matrix = correlations.pivot(index="module", columns="trait", values="r").reindex(scores.columns)
                q = correlations.pivot(index="module", columns="trait", values="FDR").reindex_like(matrix)
                n = correlations.pivot(index="module", columns="trait", values="n").reindex_like(matrix)
                counts = "n = " + n.astype(str)
                detail = np.where(q.notna(), counts + " · FDR = " + np.char.mod("%.3g", q.to_numpy()), counts)
                figure = matrix_figure(matrix, matrix.index, matrix.columns, title="WGCNA module–trait correlations",
                                       cmap=cmap, limits=(-1, 1), label="Pearson r", detail=detail)
                _plotly_with_export(st, figure, "wgcna_traits")
                if not fitted_key:
                    st.caption("细胞级关联展示描述性相关系数。按独立样本聚合后可查看 p 值与 FDR。")
                st.dataframe(correlations, hide_index=True, width="stretch")
                st.download_button("下载模块关联 CSV", correlations.to_csv(index=False).encode("utf-8-sig"),
                                   "wgcna_traits.csv", key="wgcna_traits_csv")
            else:
                st.info("所选指标在当前样本中没有可用取值。")
        else:
            matrix = scores.corr()
            figure = matrix_figure(matrix, matrix.index, matrix.columns, title="WGCNA module eigengene correlations",
                                   cmap=cmap, limits=(-1, 1), label="Pearson r")
            _plotly_with_export(st, figure, "wgcna_eigengene")
    elif view == "全特征网络" or (view == "枢纽特征网络" and scores.shape[1]):
        _network_panel(st, data, result, names, view == "全特征网络")
    elif view == "模块概览" and scores.shape[1]:
        _plotly_with_export(st, module_summary_figure(result["modules"]), "wgcna_modules")

    with st.expander("WGCNA 结果表"):
        summary = table.assign(feature_label=names).rename_axis("feature_id").reset_index()
        st.dataframe(result["modules"], width="stretch")
        st.dataframe(summary, hide_index=True, width="stretch")
        a, b, c = st.columns(3)
        a.download_button("下载模块成员 CSV", summary.to_csv(index=False).encode("utf-8-sig"), "wgcna_features.csv")
        b.download_button("下载模块特征向量 CSV", scores.rename_axis("sample_id").to_csv().encode("utf-8-sig"),
                          "wgcna_eigengenes.csv")
        c.download_button("下载软阈值诊断 CSV", result["diagnostics"].to_csv(index=False).encode("utf-8-sig"),
                          "wgcna_soft_thresholds.csv")
