"""Alternative multi-group displays for differential features."""

import numpy as np
import pandas as pd

from scMM.analysis.statistics import forest_effects
from scMM.i18n import tr
from scMM.plot.group_comparison import bubble_figure, forest_figure


def render_group_comparison(st, data, features, group_key, plot_kind):
    from scMM.webapp import _execute, _plotly_with_export, _terminal, _var_labels

    if not features:
        st.info("请至少选择一个特征。")
        return
    a, b = st.columns(2)
    obs_keys = data.obs.columns.tolist()
    group_key = a.selectbox("比较分组（obs）", obs_keys, index=obs_keys.index(group_key), key="group_comparison_group")
    feature_key = b.selectbox("特征文字使用的 var", ["feature_id", *[k for k in data.var if k != "feature_id"]],
                              key="group_comparison_names")
    active = data.cell_keep_mask()
    groups = data.obs[group_key].astype("string")
    levels = groups[active].dropna().unique().tolist()
    selected = st.multiselect("显示的组别与顺序", levels, default=levels[:min(6, len(levels))], max_selections=9,
                              key=f"group_comparison_levels_{group_key}")
    if len(selected) < 2:
        st.info("请至少选择两个有效组别。")
        return
    labels = _var_labels(data, features, feature_key)
    shown = b.number_input("图中最多显示的特征数", 1, min(100, len(features)), min(24, len(features)),
                           key="group_comparison_display_count")
    is_forest = plot_kind == "森林图矩阵"
    if is_forest:
        control = a.selectbox("森林图对照组", selected, key="forest_control")
        units = ["", *[key for key in obs_keys if key != group_key]]
        unit = b.selectbox("森林图分析单位", units, index=units.index("source_file") if "source_file" in units else 0,
                           format_func=lambda key: key or tr("单个细胞"), key="forest_unit")
        c, d, e = st.columns(3)
        ci = c.number_input("效应量置信水平", .80, .999, .95, step=.01, key="forest_ci")
        scale = d.selectbox("森林图效应量", ["强度均值差", "log2 强度均值差"], key="forest_scale")
        offset = e.number_input("取对数前的正偏移量", min_value=0.00000001, value=1., format="%.8g",
                                disabled=scale == "强度均值差", key="forest_offset")
        st.caption("区间使用 Welch 方法。若细胞来自同一文件或供体，请按独立样本字段聚合后比较。")
    else:
        cmap = a.selectbox("气泡图配色", ["Viridis", "Cividis", "Plasma", "RdBu"], key="group_bubble_cmap")
        st.caption("颜色表示当前数据层的组内平均强度，气泡面积表示原始强度大于零的细胞比例。")

    keep = active & groups.isin(selected).to_numpy()
    rows = np.flatnonzero(keep)
    columns = data.var_names.get_indexer(features)
    settings = (control, unit, ci, scale, offset) if is_forest else ()
    signature = (id(data), id(data.X), tuple(features), tuple(selected), group_key, plot_kind, settings, rows.tobytes(),
                 tuple(groups.iloc[rows]), tuple(data.obs[unit].iloc[rows].astype("string").fillna("")) if is_forest and unit else ())

    def compute(progress):
        def matrix(source):
            values = source[np.ix_(rows, columns)]
            return pd.DataFrame(values.toarray() if hasattr(values, "toarray") else values, columns=features)

        progress(.15, "汇总组内特征强度")
        values = matrix(data.X).replace([np.inf, -np.inf], np.nan)
        group = groups.iloc[rows].reset_index(drop=True)
        if not is_forest:
            raw = matrix(data.layers["raw"] if "raw" in data.layers else data.X)
            detected = raw.gt(0).where(np.isfinite(raw))
            return values.groupby(group).mean().reindex(selected), detected.groupby(group).mean().reindex(selected)
        excluded = 0
        if unit:
            ids = data.obs[unit].iloc[rows].astype("string").reset_index(drop=True)
            by_unit = group.groupby(ids, sort=False)
            pure = by_unit.first().where(by_unit.nunique().eq(1))
            excluded = int(pure.isna().sum())
            values = values.groupby(ids, sort=False).mean().reindex(pure.dropna().index)
            group = pure.dropna()
        contrast = [level for level in selected if level != control]
        return forest_effects(values, group, control, contrast, confidence=ci,
                              log_offset=offset if scale == "log2 强度均值差" else None), excluded

    if st.button("绘制多组比较图", key="group_comparison_run"):
        _execute(st, _terminal(st), plot_kind, compute,
                 on_success=lambda value: st.session_state.update(group_comparison=(signature, value)))
    stored = st.session_state.get("group_comparison")
    if not stored or stored[0] != signature:
        return
    if is_forest:
        table, excluded = stored[1]
        if excluded:
            st.info(f"已排除 {excluded} 个含多个组别的分析单位。")
        if table.lower.isna().any():
            st.caption("重复数或方差不足的比较仅显示可计算的效应量。")
        axis = "Mean difference in log₂ intensity" if scale == "log2 强度均值差" else "Mean difference"
        view_table = table[table.feature_id.isin(features[:shown])]
        figure = forest_figure(view_table, features[:shown], labels[:shown], control=control,
                               title=f"Forest plot matrix · {ci:.0%} CI · Control", axis=axis)
        _plotly_with_export(st, figure, "differential_forest")
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("下载效应量和区间 CSV", table.to_csv(index=False).encode("utf-8-sig"), "forest_effects.csv")
    else:
        means, detected = stored[1]
        _plotly_with_export(st, bubble_figure(means.iloc[:, :shown], detected.iloc[:, :shown], labels[:shown], cmap),
                            "differential_bubbles")
