"""Explore Palantir outputs and calculate lineage-specific feature trends."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .trajectory import branch_analysis


def render_fates(context):
    st, data, key = context.st, context.data, context.key
    fates = list(data.uns.get("palantir_fate_labels", []))
    time = data.obs["palantir_pseudotime"]
    entropy = data.obs["palantir_entropy"]
    valid = data.cell_keep_mask() & time.notna().to_numpy()
    if not valid.any():
        return
    frame = pd.DataFrame({"Pseudotime": time[valid], "Entropy": entropy[valid]})
    context.plot(
        px.scatter(frame, x="Pseudotime", y="Entropy", hover_name=frame.index, title="Palantir · Entropy"),
        "entropy",
    )
    if not fates:
        return
    probabilities = pd.DataFrame(
        data.obsm["palantir_fate_probabilities"], index=data.obs_names, columns=fates
    )
    probabilities = probabilities.loc[valid]
    mapping = st.selectbox(
        "命运图坐标",
        [name for name in data.obsm if name.startswith("X_")],
        index=list(name for name in data.obsm if name.startswith("X_")).index("X_palantir_diffusion"),
        key=key + "_fate_rep",
    )
    fate = st.selectbox("显示的终末命运", fates, key=key + "_fate")
    if np.asarray(data.obsm[mapping]).shape[1] >= 2:
        xy = np.asarray(data.obsm[mapping])[valid, :2]
        coords = pd.DataFrame(
            {"x": xy[:, 0], "y": xy[:, 1], "Probability": probabilities[fate]}, index=probabilities.index
        )
        figure = px.scatter(
            coords,
            x="x",
            y="y",
            color="Probability",
            range_color=(0, 1),
            hover_name=coords.index,
            title=f"Palantir · {fate}",
            labels={"x": mapping + " 1", "y": mapping + " 2"},
        )
        context.plot(figure, "fates")
    result = pd.concat([frame, probabilities.add_prefix("fate:")], axis=1)
    st.download_button(
        "下载伪时间与命运概率",
        result.to_csv().encode("utf-8-sig"),
        "palantir_cells.csv",
        key=key + "_fate_csv",
    )
    st.subheader("Palantir 分支与特征趋势")
    a, b, c = st.columns(3)
    q = a.number_input("分支筛选分位数 q", 0.0, 0.99, 0.05, 0.01, key=key + "_q")
    eps = b.number_input("分支筛选容差 ε", 0.0, 0.99, 0.05, 0.01, key=key + "_eps")
    length_scale = c.number_input("趋势长度尺度", 0.01, 10.0, 1.0, 0.05, key=key + "_ls")
    branches = st.multiselect("拟合趋势的分支", fates, default=fates[:1], key=key + "_branches")
    features = st.multiselect(
        "拟合趋势的特征", data.var_names[data.feature_keep_mask()].tolist(), key=key + "_features"
    )
    signature = (
        id(data),
        id(data.X),
        id(data.obsm["palantir_fate_probabilities"]),
        valid.tobytes(),
        tuple(features),
        tuple(branches),
        q,
        eps,
        length_scale,
    )
    if st.button("计算分支与特征趋势", key=key + "_fit_trends"):
        context.execute(
            "Palantir",
            lambda progress: branch_analysis(data, features, branches, q, eps, length_scale, progress),
            on_success=lambda result: st.session_state.update(
                {key + "_branches_result": (signature, result)}
            ),
        )
    stored = st.session_state.get(key + "_branches_result")
    if stored is None or stored[0] != signature:
        return
    masks, trends = stored[1]
    st.dataframe(masks.sum().rename("Cells"))
    if st.button("保存分支细胞标签", key=key + "_save_branches"):
        data.obsm["palantir_branch_masks"] = masks.reindex(data.obs_names, fill_value=False).to_numpy(
            dtype=bool
        )
        for i, name in enumerate(fates, 1):
            calls = masks[name].reindex(data.obs_names)
            data.obs[f"palantir_branch_{i}"] = pd.Categorical(calls.map({True: "in", False: "out"}))
            if name in trends:
                frame = trends[name]
                data.varm[f"palantir_trend_{i}"] = frame.reindex(data.var_names).to_numpy()
                data.uns.setdefault("palantir_trend_grids", {})[str(i)] = frame.columns.to_numpy()
        st.success("分支标签已保存。")
    if features and set(branches) - trends.keys():
        st.info("部分分支的有效伪时间取值不足，无法拟合趋势。")
    for i, name in enumerate(trends):
        trend = trends[name]
        figure = go.Figure()
        for feature, row in trend.iterrows():
            figure.add_scatter(x=row.index, y=row.values, mode="lines", name=str(feature))
        figure.update_layout(title=f"Palantir · {name}", xaxis_title="Pseudotime", yaxis_title="Intensity")
        context.plot(figure, f"branch_{i}")
        st.download_button(
            f"CSV · {name}",
            trend.to_csv().encode("utf-8-sig"),
            f"palantir_branch_{i + 1}.csv",
            key=key + f"_trend_csv_{i}",
        )
