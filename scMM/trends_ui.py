"""Trend analysis panel."""

from functools import partial

import numpy as np
import pandas as pd

from .analysis.trends import cluster_trends, numeric_coordinate, profiles, trend_data
from .i18n import tr
from .plot.density import CONTOUR_PALETTES
from .plot.trends import cluster_panels, enlarged_cluster_panel, feature_plot, redraw_clusters, redraw_features


def render_trends(st, data, terminal):
    from .webapp import _bounded_default, _choice, _execute, _plotly_with_export

    axes = [k for k in data.obs if numeric_coordinate(data.obs[k]).nunique() >= 2]
    features = data.var_names[data.feature_keep_mask()].tolist()
    if not axes or not features:
        st.info("请选择含数值型细胞信息和有效特征的数据。")
        return
    keep = data.cell_keep_mask()
    registered = data.uns.get("trajectory_branch_keys", ())
    branch_keys = [key for key in data.obs if key in registered or "branch" in key.lower()
                   or (not pd.api.types.is_numeric_dtype(data.obs[key]) and 2 <= data.obs[key].nunique() <= 100)]
    if branch_keys:
        branch = st.selectbox("按分支标签筛选趋势", ["", *branch_keys], format_func=lambda key: key or tr("全部细胞"),
                              key="trend_branch_key")
        if branch:
            values = data.obs[branch].astype("string")
            levels = values[keep].dropna().unique().tolist()
            selected_branches = st.multiselect("纳入趋势分析的分支", levels, default=levels,
                                               key=f"trend_branches_{branch}")
            keep &= values.isin(selected_branches).to_numpy()
            if np.count_nonzero(keep) < 2:
                st.info("所选分支需要至少两个有效细胞。")
                return
            axes = [key for key in axes if numeric_coordinate(data.obs.loc[keep, key]).nunique() >= 2]
            if not axes:
                st.info("所选分支中没有变化的数值型横轴。")
                return
    a, b, c = st.columns(3)
    axis = a.selectbox(
        "趋势横轴（obs）",
        axes,
        index=next((i for i, k in enumerate(axes) if "time" in k.lower()), 0),
        key="trend_axis",
    )
    axis_label = axis
    if pd.api.types.is_datetime64_any_dtype(data.obs[axis]) or pd.api.types.is_timedelta64_dtype(
        data.obs[axis]
    ):
        axis_label = f"{axis} (h)"
        st.caption("日期时间按距最早记录的小时数绘制，时间间隔以小时表示。")
    value, help_text = _bounded_default("trends.bins", 20, 2, 200)
    bins = b.number_input("趋势分箱数", 2, 200, int(value), help=help_text, key="trend_bins")
    index, help_text = _choice("trends.statistic", ["median", "mean"])
    statistic_names = {"median": "中位数", "mean": "平均值"}
    statistic = c.selectbox("箱内统计量", list(statistic_names), index=index, help=help_text,
                            format_func=lambda value: tr(statistic_names[value]), key="trend_stat")
    spacing_names = {"quantile": "等频分箱", "equal width": "等宽分箱"}
    spacing = a.selectbox("分箱方式", list(spacing_names), format_func=lambda value: tr(spacing_names[value]),
                          key="trend_spacing")
    st.caption("不同横轴取值少于分箱数时，直接按实际时间或浓度汇总。")
    scope = (
        id(data),
        id(data.X),
        np.packbits(keep).tobytes(),
        tuple(features),
        pd.util.hash_pandas_object(data.obs[axis], index=False).to_numpy().tobytes(),
        axis,
        bins,
        spacing,
        statistic,
    )
    mode = st.radio("趋势分析方式", ["指定特征趋势", "趋势聚类"], horizontal=True, key="trend_mode")
    if mode == "指定特征趋势":
        selected = st.multiselect("绘制的特征", features, default=features[:1], key="trend_features")
        styles = ["Scatter", "Hexbin", "Contour"]
        index, help_text = _choice("trends.style", styles)
        style = b.selectbox("趋势图样式", styles, index=index, help=help_text, key="trend_style")
        palettes = CONTOUR_PALETTES if style == "Contour" else ["viridis", "plasma", "magma", "coolwarm", "tab20"]
        cmap = c.selectbox("趋势色图", palettes, key=f"trend_cmap_{style}")
        contour_filled = contour_points = True
        if style == "Contour":
            contour_filled = b.checkbox("填充等高线色带", value=True, key="trend_contour_fill")
            contour_points = c.checkbox("叠加原始散点", value=True, key="trend_contour_points")
        show_points = style == "Scatter" or (style == "Contour" and contour_points)
        line = a.color_picker("趋势线颜色", "#AC3F2F", key="trend_line")
        point = a.color_picker("散点颜色", "#365F91", key="trend_point_color", disabled=not show_points)
        gridsize = b.slider("密度网格数", 8, 100, 35, key="trend_grid", disabled=style == "Scatter")
        size = c.slider("趋势散点大小", 1, 80, 12, key="trend_point", disabled=not show_points)
        colors_by = {"单色": "单色", "obs": "obs", "feature": "特征强度"}
        source = st.selectbox("散点着色来源", list(colors_by), format_func=lambda value: tr(colors_by[value]),
                              disabled=style != "Scatter", key="trend_colors")
        by = None
        if source != "单色":
            by = st.selectbox("散点着色字段", list(data.obs) if source == "obs" else features, key="trend_by",
                              disabled=style != "Scatter")
        if not selected:
            return
        signature = (
            scope,
            tuple(selected),
            source,
            by,
            pd.util.hash_pandas_object(data.obs[by], index=False).to_numpy().tobytes()
            if by and source == "obs"
            else None,
        )
        if st.button("绘制特征趋势", key="trend_draw"):

            def draw(progress):
                progress(0.15, "提取特征趋势")
                columns = list(dict.fromkeys([*selected, *([by] if by and source == "feature" else [])]))
                time, frame = trend_data(data, axis, columns, cell_mask=keep)
                colors = (data.obs.loc[frame.index, by] if source == "obs" else frame[by]) if by else None
                profile = profiles(time, frame[selected], bins, spacing, statistic)
                progress(0.65, "绘制特征趋势")
                return time, frame[selected], profile, colors

            _execute(
                st,
                terminal,
                "绘制特征趋势",
                draw,
                on_success=lambda result: st.session_state.update(trend_plot=(signature, result)),
            )
        saved = st.session_state.get("trend_plot")
        if saved and saved[0] == signature:
            time, values, profile, colors = saved[1]
            fig = feature_plot(
                time,
                values,
                profile,
                axis=axis_label,
                style=style,
                colors=colors,
                color_label=by or "",
                line=line,
                point=point,
                cmap=cmap,
                gridsize=gridsize,
                size=size,
                contour_filled=contour_filled,
                contour_points=contour_points,
            )
            redraw = partial(
                redraw_features,
                time=time,
                values=values,
                profile=profile,
                style=style,
                colors=colors,
                color_label=by or "",
                gridsize=gridsize,
                contour_filled=contour_filled,
                contour_points=contour_points,
            )
            _plotly_with_export(st, fig, "trend_feature_panels", redraw=redraw)

        return

    methods = {"average": "平均连接", "complete": "完全连接", "single": "单连接",
               "kmeans": "K-means", "leiden": "Leiden", "louvain": "Louvain"}
    method = a.selectbox("趋势聚类算法", list(methods), format_func=lambda value: tr(methods[value]), key="trend_method")
    distances = {"correlation": "相关距离", "euclidean": "欧氏距离", "cosine": "余弦距离", "cityblock": "曼哈顿距离"}
    metric = b.selectbox(
        "特征趋势距离",
        ["euclidean"] if method == "kmeans" else ["correlation", "euclidean", "cosine", "cityblock"],
        format_func=lambda value: tr(distances[value]),
        key="trend_distance",
    )
    scale = c.checkbox("逐特征标准化趋势", value=True, key="trend_scale")
    if len(features) < 2:
        st.info("趋势聚类至少需要两个特征。")
        return
    graph = method in {"leiden", "louvain"}
    value, help_text = _bounded_default("trends.clusters", 4, 2, len(features))
    k = a.number_input(
        "趋势簇数", 2, len(features), int(value), help=help_text, disabled=graph, key="trend_k"
    )
    neighbors = b.number_input(
        "趋势图邻居数", 1, len(features) - 1, min(12, len(features) - 1), disabled=not graph, key="trend_knn"
    )
    resolution = c.number_input("趋势图分辨率", 0.01, 20.0, 1.0, disabled=not graph, key="trend_res")
    signature = (scope, method, metric, scale, k, neighbors, resolution)
    if st.button("计算趋势聚类", key="trend_fit"):

        def compute(progress):
            progress(0.15, "提取特征趋势")
            x, frame = trend_data(data, axis, features, cell_mask=keep)
            profile = profiles(x, frame, bins, spacing, statistic)
            progress(0.6, "计算趋势聚类")
            return cluster_trends(
                profile,
                method,
                metric,
                standardize=scale,
                n_clusters=k,
                neighbors=neighbors,
                resolution=resolution,
            )

        _execute(
            st,
            terminal,
            "计算趋势聚类",
            compute,
            on_success=lambda result: st.session_state.update(trend_clusters=(signature, result)),
        )
    saved = st.session_state.get("trend_clusters")
    if not saved or saved[0] != signature:
        return
    curves, labels = saved[1]
    ordered = labels.sort_values(kind="stable")
    groups = st.multiselect(
        "显示的趋势簇", sorted(labels.unique()), default=sorted(labels.unique()), key="trend_groups"
    )
    label_key = st.selectbox(
        "热图特征标签（var）",
        [None, *data.var],
        format_func=lambda key: key or "特征 ID",
        key="trend_feature_label",
    )
    mz = pd.to_numeric(ordered.index, errors="coerce")
    names = {feature: f"{mass:.5f}" if np.isfinite(mass) else feature for feature,mass in zip(ordered.index,mz)}
    if label_key is not None:
        annotations = data.var[label_key].reindex(ordered.index)
        if label_key == "mz":
            names.update(annotations.dropna().map(lambda mass:f"{float(mass):.5f}").to_dict())
        else:
            names.update(annotations.dropna().astype(str).replace("", np.nan).dropna().to_dict())
    cmap = st.selectbox("热图配色", ["Spectral_r", "RdBu_r", "viridis", "plasma"], key="trend_heat_cmap")
    center = st.color_picker("总体趋势线颜色", "#B74031", key="trend_cluster_line")
    if groups:
        run = id(labels)
        if st.session_state.get("trend_heat_selections", (None,))[0] != run:
            st.session_state.trend_heat_selections = (run, {})
        selections = st.session_state.trend_heat_selections[1]
        chosen = []
        focus = None
        tabs = st.tabs([f"{tr('趋势簇')} {group}" for group in groups])
        for row, (group, tab) in enumerate(zip(groups, tabs), start=1):
            features_in_cluster = labels.index[labels.eq(group)].tolist()
            selections[group] = tab.multiselect(
                "热图特征",
                features_in_cluster,
                default=selections.get(group, features_in_cluster[:8]),
                format_func=lambda key: f"{names[key]} [{key}]" if names[key] != key else key,
                key=f"trend_heat_features_{run}_{group}",
            )
            chosen.extend(selections[group])
            left, right = tab.columns(2)
            if left.button("放大趋势曲线", key=f"trend_zoom_curve_{group}"):
                focus = (row, 1, tr("总体趋势"))
            if right.button("放大特征热图", key=f"trend_zoom_heat_{group}", disabled=not selections[group]):
                focus = (row, 2, tr("特征趋势热图"))
        figure, panels = cluster_panels(
            curves,
            labels,
            chosen,
            names,
            groups,
            axis_label,
            "Z-score" if scale else "Intensity",
            cmap,
            center,
        )
        overview = _plotly_with_export(
            st, figure, "trend_cluster_panels", redraw=partial(redraw_clusters, panels=panels, names=names)
        )
        if focus is not None and overview is not None:
            row, column, kind = focus

            @st.dialog(f"{panels[row - 1][0]} · {kind}", width="large")
            def show_panel():
                st.plotly_chart(enlarged_cluster_panel(overview, row, column), width="stretch",
                                key="trend_cluster_enlarged")

            show_panel()
    destination = st.text_input("趋势簇 var 列名", "trend_cluster", key="trend_var").strip()
    if st.button("将趋势簇写入 var", disabled=not destination, key="trend_write"):
        column = destination
        suffix = 2
        while column in data.var:
            column = f"{destination}_{suffix}"
            suffix += 1
        data.var[column] = pd.Categorical(labels.reindex(data.var_names))
        st.success(f"趋势簇已写入 {column}。")
    st.download_button(
        "下载趋势聚类结果", curves.join(labels).to_csv().encode("utf-8-sig"), "trend_clusters.csv"
    )
