"""Branch inference, graph inspection and manual trajectory paths."""

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative

from scMM.analysis.trajectory import infer_branches, store_branches


def trajectory_figure(coordinates, positions, obs_names, result=None, anchors=()):
    colors = qualitative.Dark24
    figure = go.Figure()
    assignments = np.full(len(positions), "Cells", dtype=object)
    palette = {"Cells": "#a5b1bf", "Unassigned": "#a5b1bf"}
    if result is not None:
        order = sorted(result["paths"], key=lambda label: 0 if label == "Trunk" else int(label.split()[-1]))
        assignments = result["cells"].branch.reindex(obs_names[positions]).astype("string").fillna("Unassigned").to_numpy()
        palette.update({label: colors[i % len(colors)] for i, label in enumerate(order)})
    for label in dict.fromkeys(assignments):
        selected = positions[assignments == label]
        figure.add_scattergl(x=coordinates[selected, 0], y=coordinates[selected, 1], name=str(label), showlegend=False,
                             mode="markers", marker=dict(size=5, color=palette[label], opacity=.48),
                             meta={"scmm_marker_area": .32, "scmm_alpha_scale": .6},
                             customdata=selected, text=obs_names[selected],
                             hovertemplate="%{text}<extra>%{fullData.name}</extra>")
    if result is not None:
        centers = result["centers"]
        for label in order:
            edges = result["paths"][label]
            xy = np.concatenate((centers[edges, :2], np.full((len(edges), 1, 2), np.nan)), axis=1).reshape(-1, 2)
            figure.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", line=dict(color=palette[label], width=3.5),
                               name=label, hoverinfo="name", meta={"scmm_line_scale": 1.7})
        for key, indices, color in (("Trajectory root", [result["root_index"]], "#1c2838"),
                                     ("Branch points", result["junctions"], "#d1782a")):
            if len(indices):
                figure.add_scatter(x=centers[indices, 0], y=centers[indices, 1], name=key, mode="markers",
                                   marker=dict(size=12, symbol="diamond", color=color, line=dict(color="white", width=1.4)),
                                   meta={"scmm_marker_outline": True, "scmm_marker_area": 2., "scmm_marker_symbol": "D"},
                                   text=result["node_labels"][indices], hovertemplate="%{text}<extra>%{fullData.name}</extra>")
    if anchors:
        figure.add_scatter(x=coordinates[anchors, 0], y=coordinates[anchors, 1], name="Manual trajectory",
                           mode="lines+markers", marker=dict(size=9, color="#a8276b"),
                           line=dict(color="#a8276b", width=3.5, dash="dash"))
    figure.update_layout(title="Trajectory inference", height=600, clickmode="event+select",
                         legend=dict(orientation="h", y=-.17),
                         meta={"scmm_equal_aspect": True, "scmm_legend_below": True})
    return figure


def render_trajectory_inference(st, data, terminal):
    from scMM.webapp import _execute, _gate_selected_cells, _plotly_with_export

    representations = [key for key in data.obsm if getattr(data.obsm[key], "ndim", 0) == 2 and data.obsm[key].shape[1] >= 2]
    groups = [key for key in data.obs if 2 <= data.obs[key].nunique() <= 100]
    if not representations or not groups:
        st.info("轨迹推断需要二维以上的降维表示和一个聚类标签字段。")
        return
    a, b, c = st.columns(3)
    result = data.uns.get("trajectory_inference")
    previous_rep = result["embedding"] if result else ("X_umap" if "X_umap" in representations else representations[0])
    representation = a.selectbox("推断使用的降维表示", representations, key="branch_rep",
                                 index=representations.index(previous_rep) if previous_rep in representations else 0)
    previous_group = result["cluster_key"] if result else next((key for key in groups if "cluster" in key.lower()), groups[0])
    cluster = b.selectbox("推断使用的聚类标签", groups, key="branch_groups",
                          index=groups.index(previous_group) if previous_group in groups else 0)
    coordinates = np.asarray(data.obsm[representation], dtype=float)
    keep = data.cell_keep_mask() & np.isfinite(coordinates[:, :2]).all(axis=1)
    levels = data.obs.loc[keep, cluster].dropna().astype(str).unique().tolist()
    if len(levels) < 2:
        st.info("所选数据中至少需要两个有效聚类。")
        return
    root = c.selectbox("轨迹根聚类", levels, key="branch_root",
                       index=levels.index(result["root"]) if result and result["root"] in levels else 0)
    maximum = min(100, coordinates.shape[1])
    default_dimensions = min(maximum, result.get("dimensions", 2)) if result and previous_rep == representation else 2
    dims = a.number_input("推断使用的成分数", 2, maximum, default_dimensions, key="branch_dimensions")
    max_edge = b.number_input("最大连接距离（0 不限）", min_value=0., value=float(result["max_edge"]) if result else 0., key="branch_distance")
    column = c.text_input("分支标签写入 obs 的列名", result["branch_key"] if result else "trajectory_branch", key="branch_destination").strip()

    if st.button("推断轨迹并写入分支", key="branch_infer", type="primary", disabled=not column):
        def compute(progress):
            if column not in data.uns.get("trajectory_branch_keys", ()) and {column, f"{column}_pseudotime"} & set(data.obs):
                raise ValueError("请选择新的分支列名，或使用已有的轨迹分支列名。")
            progress(.2, "拟合聚类轨迹树")
            return infer_branches(data, representation, cluster, root, dimensions=dims, max_edge=max_edge)
        _execute(st, terminal, "轨迹推断与分支", compute, "trajectory", on_success=lambda value: store_branches(data, value, column))
    result = data.uns.get("trajectory_inference")
    result = result if result and (result["embedding"], result["cluster_key"], result["root"]) == (representation, cluster, root) else None
    if result:
        key = result["branch_key"]
        st.caption(f"分支与伪时间已写入 {key} 和 {key}_pseudotime。")
        st.dataframe(data.obs.loc[keep, key].value_counts().rename("Cells"), width="stretch")

    positions = np.flatnonzero(keep)
    if len(positions) > 25000:
        positions = np.random.default_rng(42).choice(positions, 25000, replace=False)
    if not len(positions):
        return
    state_key = f"manual_trajectory_{id(data)}_{representation}"
    saved_cells = data.uns.get("trajectory_manual_paths", {}).get(representation, [])
    anchors = [i for i in data.obs_names.get_indexer(saved_cells) if i >= 0 and keep[i]]
    version = st.session_state.get(f"{state_key}_revision", 0)
    figure = trajectory_figure(coordinates, positions, data.obs_names, result, anchors)
    figure.update_xaxes(title_text=f"{representation} 1")
    figure.update_yaxes(title_text=f"{representation} 2", scaleanchor="x")
    st.caption("点击图上的细胞点，再添加为路径控制点。沿途依次添加可绘制手动趋势线。")
    event = st.plotly_chart(figure, width="stretch", key=f"{state_key}_{version}",
                            on_select="rerun", selection_mode=("points",))
    clicked = _gate_selected_cells(event)
    a, b, c = st.columns(3)
    next_points = clicked[np.isin(clicked, positions)]
    updated = None
    if a.button("添加路径控制点", key="branch_anchor_add", disabled=len(next_points) != 1):
        updated = anchors + [int(next_points[0])]
    if b.button("撤销最后一个控制点", key="branch_anchor_undo", disabled=not anchors):
        updated = anchors[:-1]
    if c.button("清除手动趋势线", key="branch_anchor_clear", disabled=not anchors):
        updated = []
    if updated is not None:
        data.uns.setdefault("trajectory_manual_paths", {})[representation] = data.obs_names[updated].to_numpy(dtype=str)
        st.session_state[f"{state_key}_revision"] = version + 1
        st.rerun()
    _plotly_with_export(st, figure, "trajectory_inference", render=False)
