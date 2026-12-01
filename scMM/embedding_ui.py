"""Embedding controls and feature-level views for linear methods."""

import numpy as np
import pandas as pd

from .analysis.linear import linear_result
from .plot.linear import EIGENVALUE_LABELS, component_labels, loading_figure


def _loading_view(st, data, key, record, axes, labels):
    from .webapp import _plotly_with_export, _safe_filter_suffix, _var_labels

    loadings = np.asarray(data.varm[record["matrices"]["loadings"]])
    available = np.isfinite(loadings[:, axes]).all(axis=1)
    obs_names = list(record.get("obs_predictor_names", ()))
    if not available.any() and not obs_names:
        st.info("当前数据中没有参与拟合的特征可供绘制。")
        return
    features = data.var_names[available]
    displayed = loadings[available]
    columns = list(dict.fromkeys(["feature_id", *data.var.columns.astype(str)]))
    left, right = st.columns(2)
    label_key = left.selectbox("载荷标注使用的 var", columns, key=f"loading_names_{key}")
    count = len(features) + len(obs_names)
    top = right.number_input("载荷标注数量" if len(axes) == 2 else "展示的特征数",
                             0 if len(axes) == 2 else 1, min(count, 100), min(count, 12),
                             key=f"loading_count_{key}_{len(axes)}")
    feature_labels = _var_labels(data, features, label_key)
    if obs_names:
        displayed = np.vstack([displayed, record["obs_predictor_loadings"]])
        features = [*features, *obs_names]
        feature_labels = [*feature_labels, *obs_names]
    figure = loading_figure(displayed[:, axes], feature_labels, features, labels, top=int(top))
    _plotly_with_export(st, figure, f"loading_{_safe_filter_suffix(key, 'embedding')}")
    table = pd.DataFrame(displayed, index=features, columns=record["components"])
    if label_key != "feature_id":
        table.insert(0, "label", feature_labels)
    st.download_button("下载载荷 CSV", table.to_csv(index_label="feature_id").encode("utf-8-sig"),
                       f"{key}_loadings.csv", key=f"loading_csv_{key}")


def _component_summary(st, data, key, record):
    with st.expander("成分统计与保存位置"):
        st.caption(EIGENVALUE_LABELS[record["eigenvalue_basis"]])
        st.caption(f"拟合数据层：{record['source_layer']}")
        table = pd.DataFrame({"Component": record["components"], "Eigenvalue": record["eigenvalues"],
                              "Eigenvalue share (%)": 100 * np.asarray(record["eigenvalue_ratio"])})
        st.dataframe(table, hide_index=True)
        keys = [f"obsm[{key!r}]"]
        keys.extend(f"varm[{saved_key!r}]" for saved_key in record["matrices"].values())
        if f"{key}_linear" in data.uns:
            keys.extend(f"uns[{key + '_linear'!r}][{name!r}]" for name in ("eigenvalues", "eigenvalue_ratio"))
        elif key == "X_pca" and "pca" in data.uns:
            keys.extend(("uns['pca']['variance']", "uns['pca']['variance_ratio']"))
        else:
            keys.append(f"uns[{key + '_params'!r}]['explained_variance_ratio']")
        st.code("\n".join(keys), language="python")
        st.download_button("下载成分统计 CSV", table.to_csv(index=False).encode("utf-8-sig"),
                           f"{key}_components.csv", key=f"component_csv_{key}")


def render_embedding(st, data, key):
    from .webapp import _choice, _plot_embedding

    record = linear_result(data, key)
    axes = labels = None
    if record is not None:
        dimensions = list(range(len(record["components"])))
        options = ["细胞得分图"]
        if record["matrices"].get("loadings") in data.varm:
            options.append("特征载荷图")
        view = st.radio("嵌入图类型", options, horizontal=True, key=f"linear_view_{key}") if len(options) > 1 else options[0]
        a, b, c = st.columns(3)
        names = list(record["components"])
        first = a.selectbox("横轴成分", dimensions, format_func=names.__getitem__, key=f"linear_x_{key}")
        axes = [first]
        if len(dimensions) > 1:
            axes.append(b.selectbox("纵轴成分", [i for i in dimensions if i != first],
                                    format_func=names.__getitem__, key=f"linear_y_{key}_{first}"))
        show_ratio = c.checkbox("轴标题显示特征值占比", value=True, key=f"linear_ratio_{key}")
        component_titles = component_labels(record, show_ratio=show_ratio)
        labels = [component_titles[i] for i in axes]
        if view == "特征载荷图":
            _loading_view(st, data, key, record, axes, labels)
            _component_summary(st, data, key, record)
            return

    options = ["none", "obs", "feature"]
    index, help_text = _choice("discovery.color_mode", options)
    color_mode = st.radio("上色方式", options, index=index, horizontal=True, help=help_text)
    a, b = st.columns(2)
    cmap_options = ["Viridis", "Plasma", "Inferno", "Magma", "Cividis", "Turbo", "RdBu", "Spectral"]
    index, help_text = _choice("discovery.cmap", cmap_options)
    cmap = a.selectbox("连续变量 cmap", cmap_options, index=index, help=help_text)
    palettes = ["Plotly", "D3", "G10", "Safe", "Dark24", "Alphabet"]
    index, help_text = _choice("discovery.palette", palettes)
    palette = b.selectbox("分类变量配色", palettes, index=index, help=help_text)
    color_key = feature = None
    if color_mode == "obs":
        options = data.obs.columns.astype(str).tolist()
        index, help_text = _choice("discovery.color_obs", options)
        color_key = st.selectbox("obs 项", options, index=index, help=help_text)
    elif color_mode == "feature":
        options = data.var_names.astype(str).tolist()
        index, help_text = _choice("discovery.color_feature", options)
        feature = st.selectbox("特征", options, index=index, help=help_text)
    continuous = color_mode == "feature" or (color_mode == "obs" and pd.api.types.is_numeric_dtype(data.obs[color_key]))
    index, help_text = _choice("discovery.color_scale", ["linear", "log10", "symlog"])
    color_scale = st.selectbox("伪色 colorbar 尺度", ["linear", "log10", "symlog"], index=index,
                               disabled=not continuous, help=help_text,
                               format_func=lambda scale: {"linear": "线性", "log10": "对数（log10）", "symlog": "对称对数（含负值）"}[scale])
    threshold = st.number_input("对称对数线性区阈值", min_value=1e-12, value=1.0, format="%.6g") if continuous and color_scale == "symlog" else 1.0
    _plot_embedding(st, data, key, color_mode, color_key, feature, cmap, palette, color_scale, threshold,
                    dimensions=axes, axis_labels=labels)
    if record is not None:
        _component_summary(st, data, key, record)
