"""Web controls for condition spaces, perturbation distances and cell-level analysis."""

import subprocess
import sys

import numpy as np
import pandas as pd

from .analysis import METRICS, calculate, cell_space, perturbation_space, similarity_matrix, store_cell_space
from .composition import analyze_composition
from .runtime import uv_command


def _run(ctx, action, label, selected, group, control, settings, source, columns, calculate_result):
    st, data = ctx.st, ctx.data
    scope = (
        id(data),
        group,
        tuple(selected),
        control,
        tuple(settings.items()),
        id(source) if source is not None else None,
        tuple(columns),
        np.packbits(data.cell_keep_mask()).tobytes(),
        None if settings.get("rep") or source is None else np.packbits(data.feature_keep_mask()).tobytes(),
        pd.util.hash_pandas_object(data.obs[list(dict.fromkeys(columns))], index=False).to_numpy().tobytes(),
    )
    key = f"{ctx.key}_{action}"
    if st.button(label, key=key + "_run", type="primary"):
        ctx.execute(
            label,
            calculate_result,
            on_success=lambda result: st.session_state.update({key + "_result": (scope, result)}),
        )
    stored = st.session_state.get(key + "_result")
    return stored[1] if stored and stored[0] == scope else None


def _download(ctx, frame, label, name, *, index=True):
    ctx.st.download_button(
        label,
        frame.to_csv(index=index).encode("utf-8-sig"),
        f"pertpy_{name}.csv",
        key=f"{ctx.key}_{name}_csv",
    )


def _heatmap(ctx, frame, title, key, *, limits=None, cmap="Viridis"):
    from scMM.analysis.heatmaps import heatmap_figure

    ctx.plot(
        heatmap_figure(
            frame, title=title, cluster_rows=False, cluster_columns=False, value_range=limits, cmap=cmap
        ),
        key,
    )


def _input(ctx, group, prefix, *, latent=False, centroid=False):
    st, data = ctx.st, ctx.data
    a, b, c = st.columns(3)
    options = [*data.obsm] if centroid else [None, *data.obsm]
    rep = a.selectbox(
        "扰动分析输入",
        options,
        format_func=lambda v: v or "当前 X（所选 layer）",
        key=f"{ctx.key}_{prefix}_rep",
    )
    unit = b.selectbox(
        "潜空间对照匹配字段（obs）" if latent else "扰动分析重复单位（obs）",
        [None, *(key for key in data.obs if key != group)],
        format_func=lambda v: v or ("全局对照" if latent else "细胞"),
        key=f"{ctx.key}_{prefix}_unit",
    )
    seed = c.number_input("随机种子", 0, 2147483647, 42, key=f"{ctx.key}_{prefix}_seed")
    cap = 0
    if not latent:
        cap = a.number_input(
            "每组最多细胞数（0=全部）",
            0,
            1000000,
            250 if prefix == "distance" else 0,
            disabled=unit is not None,
            key=f"{ctx.key}_{prefix}_cap",
        )
        if unit:
            st.caption("同一条件和重复单位内的细胞先取均值，再以重复单位为观测进行分析。")
    return rep, unit, seed, cap


def _perturbation_space(ctx, group, selected, control):
    import plotly.express as px
    from scMM.i18n import tr

    st, data, key = ctx.st, ctx.data, ctx.key
    a, b, c = st.columns(3)
    method = a.selectbox(
        "扰动空间方法", ["PseudobulkSpace", "CentroidSpace", "DistanceSpace"], key=key + "_space_method"
    )
    if method == "CentroidSpace" and not len(data.obsm):
        st.info("CentroidSpace 需要已有的细胞降维。可先计算 PCA 或细胞潜空间。")
        return
    rep, unit, seed, cap = _input(ctx, group, "space", centroid=method == "CentroidSpace")
    metric = statistic = None
    center = scale = False
    if method == "DistanceSpace":
        metric = b.selectbox("扰动距离", METRICS, key=key + "_space_metric")
        st.caption("DistanceSpace 用条件间距离构建扰动表示，并通过 PCoA 展示。")
    elif method == "CentroidSpace":
        st.caption("CentroidSpace 使用最接近本条件几何中心的观测代表该条件。")
    else:
        statistic = b.selectbox("Pseudobulk 汇总", ["mean", "median", "sum"], key=key + "_space_stat")
    if method != "DistanceSpace":
        center = b.checkbox("用相对对照的差值表示条件", value=True, key=key + "_space_center")
        scale = c.checkbox("空间计算前按特征标准化", key=key + "_space_scale")
    settings = dict(
        rep=rep,
        method=method,
        statistic=statistic,
        metric=metric,
        center=center,
        scale=scale,
        unit=unit,
        cap=cap,
        seed=seed,
    )
    result = _run(
        ctx,
        "space",
        "计算扰动空间",
        selected,
        group,
        control,
        settings,
        data.X if rep is None else data.obsm[rep],
        [group, *([unit] if unit else [])],
        lambda progress: perturbation_space(data, group, selected, control, progress=progress, **settings),
    )
    if result is None:
        return
    positions = result["condition_coordinates"]
    levels = positions.rename_axis("condition").reset_index()
    levels["Control"] = levels["condition"].eq(control)
    x, y = positions.columns
    figure = px.scatter(
        levels,
        x=x,
        y=y,
        text="condition",
        color="Control",
        hover_name="condition",
        labels={"Control": tr("对照条件")},
        title=f"Perturbation space · {method}",
    )
    figure.update_traces(textposition="top center", marker=dict(size=11))
    figure.update_xaxes(automargin=True)
    figure.update_yaxes(automargin=True)
    ctx.plot(figure, "space_coordinates")
    query = st.selectbox("查找相邻扰动", selected, index=selected.index(control), key=key + "_space_query")
    distance = result["space_distances"].loc[query].drop(query).sort_values()
    st.dataframe(distance.rename("distance").to_frame(), height="content")
    _download(ctx, positions.join(result["counts"]), "下载扰动空间坐标", "space_coordinates")
    _download(ctx, result["profile"], "下载扰动表示", "space_profiles")


def _distance(ctx, group, selected, control):
    import plotly.graph_objects as go

    st, data, key = ctx.st, ctx.data, ctx.key
    rep, unit, seed, cap = _input(ctx, group, "distance")
    a, b, c = st.columns(3)
    metric = a.selectbox("扰动距离", METRICS, key=key + "_distance_metric")
    cell_metric = b.selectbox(
        "能量距离的点间度量",
        ["euclidean", "cityblock"],
        disabled=metric != "edistance",
        key=key + "_cell_metric",
    )
    perms = c.number_input("对照组置换检验次数（0=跳过）", 0, 10000, 99, key=key + "_perms")
    bootstrap = a.number_input("扰动距离 Bootstrap 次数（0=跳过）", 0, 1000, 0, key=key + "_bootstrap")
    settings = dict(
        rep=rep,
        unit=unit,
        cap=cap,
        seed=seed,
        metric=metric,
        permutations=perms,
        bootstrap=bootstrap,
        cell_metric=cell_metric if metric == "edistance" else "euclidean",
    )
    result = _run(
        ctx,
        "distance",
        "运行扰动分析",
        selected,
        group,
        control,
        settings,
        data.X if rep is None else data.obsm[rep],
        [group, *([unit] if unit else [])],
        lambda progress: calculate(data, group, selected, control, progress=progress, **settings),
    )
    if result is None:
        return
    matrix, tests, counts, uncertainty, signatures = result
    st.dataframe(counts)
    _heatmap(ctx, matrix, f"Pertpy · {metric}", "distances")
    _download(ctx, matrix, "下载扰动距离", "distances")
    if tests is not None:
        st.dataframe(tests)
        _download(ctx, tests, "下载扰动检验", "control_tests")
    if uncertainty is not None:
        _heatmap(ctx, uncertainty, "Bootstrap SD", "bootstrap_sd")
        _download(ctx, uncertainty, "下载 Bootstrap 标准差", "bootstrap_sd")
    query = st.selectbox(
        "距离排名参照条件", selected, index=selected.index(control), key=key + "_distance_query"
    )
    distances = matrix.loc[query].drop(query).sort_values(ascending=False)
    ctx.plot(
        go.Figure(go.Bar(x=distances.index, y=distances)).update_layout(
            title=f"{query} · {metric}", xaxis_title="Condition", yaxis_title="Distance"
        ),
        "vs_condition",
    )
    similarity = st.selectbox(
        "扰动相似性度量",
        ["distance", "cosine", "pearson", "spearman"],
        key=key + "_similarity",
        format_func=lambda name: "距离转换（Gaussian）" if name == "distance" else name,
    )
    bandwidth = None
    if similarity == "distance":
        bandwidth = st.number_input(
            "高斯核带宽（0=使用正距离中位数）",
            min_value=0.0,
            value=0.0,
            format="%.6g",
            key=key + "_bandwidth",
        )
    else:
        st.caption("相似性比较相对对照的特征差值。全零差值的条件不参与比较。")
    scores, width = similarity_matrix(matrix, signatures, similarity, bandwidth)
    if len(scores) >= 2 and scores.notna().sum().sum() > len(scores):
        from scMM.i18n import tr

        if width is not None:
            st.caption(tr("实际高斯核带宽为 {0}。").format(f"{width:.6g}"))
        limits = (0, 1) if similarity == "distance" else (-1, 1)
        _heatmap(
            ctx,
            scores,
            f"{tr('扰动相似性')} · {similarity}",
            "similarity",
            limits=limits,
            cmap="Viridis" if width is not None else "RdBu_r",
        )
        _download(ctx, scores, "下载扰动相似性", "similarity")
    else:
        st.info("相似性至少需要两个可比较的条件。")
    condition = st.selectbox(
        "查看相对对照的特征变化", [name for name in selected if name != control], key=key + "_signature"
    )
    effects = signatures.loc[condition].sort_values(key=np.abs, ascending=False)
    st.dataframe(effects.rename("Δ mean").to_frame().head(30))
    _download(ctx, signatures, "下载相对对照的特征变化", "control_signatures")


def _latent(ctx, group, selected, control):
    import plotly.express as px
    from scMM.i18n import tr

    st, data, key = ctx.st, ctx.data, ctx.key
    rep, batch, seed, _ = _input(ctx, group, "latent", latent=True)
    a, b, c = st.columns(3)
    method = a.selectbox("扰动潜空间降维", ["PCA", "UMAP", "LDA"], key=key + "_latent_method")
    dimensions = b.number_input("潜空间维数", 2, 20, 2, key=key + "_latent_dims")
    scale = c.checkbox("标准化细胞扰动差值", value=True, key=key + "_latent_scale")
    neighbors, min_dist = 15, 0.3
    if method == "UMAP":
        neighbors = a.number_input("UMAP 邻居数", 2, 200, 15, key=key + "_latent_neighbors")
        min_dist = b.number_input("UMAP 最小距离", 0.0, 1.0, 0.3, 0.05, key=key + "_latent_dist")
    st.caption("每个细胞减去同一匹配层内的对照均值。对照匹配可使用批次或具有对照的供体。")
    if method == "LDA":
        st.caption("LDA 使用已知扰动标签拟合，坐标用于探索组间分离。")
    settings = dict(
        rep=rep,
        method=method,
        batch=batch,
        dimensions=dimensions,
        scale=scale,
        seed=seed,
        umap_neighbors=neighbors,
        min_dist=min_dist,
    )
    frame = _run(
        ctx,
        "latent",
        "计算细胞扰动潜空间",
        selected,
        group,
        control,
        settings,
        data.X if rep is None else data.obsm[rep],
        [group, *([batch] if batch else [])],
        lambda progress: cell_space(data, group, selected, control, progress=progress, **settings),
    )
    if frame is None:
        return
    color_by = st.selectbox(
        "潜空间着色字段（obs）",
        [group, *(name for name in data.obs if name != group)],
        key=key + "_latent_color",
    )
    visual = frame.copy()
    visual["color_value"] = data.obs.loc[frame.index, color_by]
    if color_by == group:
        visual["color_value"] = visual["color_value"].astype(str)
    visual["cell_label"] = visual.index
    dims = frame.columns.tolist()
    x_axis = a.selectbox("潜空间横轴", dims, key=key + "_latent_x")
    y_axis = b.selectbox("潜空间纵轴", dims, index=1, key=key + "_latent_y")
    ctx.plot(
        px.scatter(
            visual,
            x=x_axis,
            y=y_axis,
            color="color_value",
            hover_name="cell_label",
            labels={"color_value": color_by},
            title=f"Pertpy · {method}",
        ),
        "latent_coordinates",
    )
    st.caption(tr("潜空间包含 {0} 个细胞。").format(len(frame)))
    destination = st.text_input(
        "潜空间 obsm 键名", f"X_pertpy_{method.lower()}", key=key + f"_latent_key_{method}"
    ).strip()
    if c.button(
        "将潜空间写入 obsm", key=key + "_latent_save", disabled=not destination or "/" in destination
    ):
        output = store_cell_space(
            data,
            frame,
            destination,
            {
                **settings,
                "group_key": group,
                "conditions": selected,
                "control": control,
                "source_layer": str(data.uns.get("active_layer", "X")) if rep is None else None,
            },
        )
        st.success(tr("细胞潜空间已写入 {0}。").format(output))
    _download(ctx, frame, "下载细胞扰动坐标", "latent_coordinates")


def _composition(ctx, group, selected, control):
    import plotly.express as px
    from scMM.i18n import tr

    st, data, key = ctx.st, ctx.data, ctx.key
    labels = [
        name
        for name in data.obs
        if name != group and data.obs.loc[data.cell_keep_mask(), name].nunique() >= 2
    ]
    if not labels:
        st.info("请选择含聚类标签或细胞类型字段的数据。")
        return
    a, b, c = st.columns(3)
    preferred = next(
        (name for name in labels if "leiden" in name or "cluster" in name or "cell_type" in name), labels[0]
    )
    subgroup = a.selectbox(
        "细胞亚群标签（obs）", labels, index=labels.index(preferred), key=key + "_subgroup"
    )
    unit = b.selectbox(
        "亚群分析重复单位（obs）",
        [None, *(name for name in labels if name != subgroup)],
        format_func=lambda v: v or "按条件汇总",
        key=key + "_composition_unit",
    )
    labels_by_method = {
        "descriptive": "组成汇总",
        "permutation": "重复级置换检验",
        "paired": "配对重复置换检验",
        "scCODA": "scCODA",
    }
    options = list(labels_by_method) if unit is not None else ["descriptive"]
    method = c.selectbox(
        "亚群变化分析方法", options, format_func=labels_by_method.get, key=key + "_composition_method"
    )
    min_cells = a.number_input("每个观测至少包含的细胞数", 1, 1000000, 1, key=key + "_composition_min")
    permutations, seed, draws, warmup, reference, fdr = 999, 42, 1000, 500, None, 0.05
    if method != "descriptive":
        seed = b.number_input("随机种子", 0, 2147483647, 42, key=key + "_composition_seed")
    if method in {"permutation", "paired"}:
        permutations = c.number_input("亚群组成置换次数", 99, 10000, 999, key=key + "_composition_perms")
        st.caption("检验使用每个重复的细胞亚群比例，结果报告平均比例差与 BH 校正。")
    elif method == "scCODA":
        types = data.obs.loc[
            data.cell_keep_mask() & data.obs[group].astype("string").isin(selected), subgroup
        ]
        reference = a.selectbox(
            "scCODA 参考亚群",
            [None, *sorted(types.dropna().astype(str).unique())],
            format_func=lambda name: name or "自动选择",
            key=key + "_coda_ref",
        )
        warmup = b.number_input("scCODA 预热步数", 100, 10000, 500, key=key + "_coda_warmup")
        draws = c.number_input("scCODA 后验抽样次数", 100, 20000, 1000, key=key + "_coda_draws")
        fdr = a.number_input("scCODA 期望 FDR", 0.01, 0.5, 0.05, 0.01, key=key + "_coda_fdr")
        st.caption("首次运行 scCODA 需要下载 JAX 依赖。模型比较各亚群相对参考亚群的组成变化。")
    settings = dict(
        method=method,
        min_cells=min_cells,
        permutations=permutations,
        seed=seed,
        unit=unit,
        reference=reference,
        warmup=warmup,
        draws=draws,
        fdr=fdr,
    )
    result = _run(
        ctx,
        "composition",
        "分析细胞亚群变化",
        selected,
        group,
        control,
        settings,
        None,
        [group, subgroup, *([unit] if unit else [])],
        lambda progress: analyze_composition(
            data, group, selected, control, subgroup, progress=progress, **settings
        ),
    )
    if result is None:
        return
    counts, fractions = result["counts"], result["fractions"]
    proportions = fractions.groupby(level="condition", sort=False).mean() if unit else fractions
    tall = (
        proportions.mul(100)
        .rename_axis(columns="subgroup")
        .reset_index()
        .melt(id_vars="condition", var_name="subgroup", value_name="percent")
    )
    ctx.plot(
        px.bar(
            tall,
            x="condition",
            y="percent",
            color="subgroup",
            title=tr("细胞亚群组成"),
            labels={"percent": "Cells (%)"},
            category_orders={"condition": selected},
        ),
        "composition",
    )
    if unit:
        target = st.selectbox("查看重复间比例分布", fractions.columns, key=key + "_composition_subgroup")
        values = fractions[target].mul(100).rename("percent").reset_index()
        ctx.plot(
            px.box(
                values,
                x="condition",
                y="percent",
                points="all",
                hover_name="replicate",
                category_orders={"condition": selected},
                title=str(target),
                labels={"percent": "Cells (%)"},
            ),
            "replicate_fractions",
        )
    _download(ctx, counts, "下载亚群计数", "subgroup_counts")
    _download(ctx, fractions, "下载亚群比例", "subgroup_fractions")
    if "changes" in result:
        changes = result["changes"]
        if "fit" in result:
            st.dataframe(result["fit"], hide_index=True)
        metric = "delta_pp" if "delta_pp" in changes else "log2-fold change"
        if metric in changes:
            effects = changes.pivot(index="subgroup", columns="condition", values=metric)
            if effects.notna().any().any():
                limit = max(1e-10, float(effects.abs().max().max()))
                _heatmap(
                    ctx,
                    effects,
                    tr("细胞亚群变化"),
                    "subgroup_changes",
                    limits=(-limit, limit),
                    cmap="RdBu_r",
                )
        st.dataframe(changes, hide_index=True)
        _download(ctx, changes, "下载亚群变化检验", "subgroup_changes", index=False)


def render(ctx):
    st, data, key = ctx.st, ctx.data, ctx.key
    if data is None:
        st.info("请先加载数据。")
        return
    st.caption("Pertpy 在本机独立的 Python 3.13 环境运行。首次运行需要联网下载依赖。")
    if not uv_command():
        if st.button("安装 Pertpy 环境管理器 uv", key=key + "_install"):

            def install(progress):
                subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)
                return True

            if ctx.execute("安装 uv", install):
                st.rerun()
        return
    a, b, c = st.columns([1, 2, 1])
    active = data.obs.loc[data.cell_keep_mask()]
    keys = [name for name in active.columns if active[name].nunique() >= 2]
    if not keys:
        st.info("请选择至少两个条件。")
        return
    default = next(
        (name for name in keys if name.lower() in {"perturbation", "condition", "treatment"}), keys[0]
    )
    group = a.selectbox("扰动分组字段", keys, index=keys.index(default), key=key + "_group")
    choices = active[group].dropna().astype(str).unique().tolist()
    default_control = next(
        (
            name
            for name in choices
            if name.lower() in {"ctrl", "control", "对照", "vehicle", "untreated", "nt"}
        ),
        choices[0],
    )
    selected = b.multiselect(
        "参与比较的条件",
        choices,
        default=[default_control, *(g for g in choices if g != default_control)][:8],
        key=key + f"_conditions_{group}",
    )
    if len(selected) < 2:
        st.info("请选择至少两个条件。")
        return
    control = c.selectbox(
        "对照条件",
        selected,
        index=selected.index(default_control) if default_control in selected else 0,
        key=key + f"_control_{group}",
    )
    modes = {
        "扰动空间": _perturbation_space,
        "距离与相似性": _distance,
        "细胞扰动潜空间": _latent,
        "细胞亚群变化": _composition,
    }
    mode = st.radio("Pertpy 分析", list(modes), horizontal=True, key=key + "_mode")
    modes[mode](ctx, group, selected, control)
