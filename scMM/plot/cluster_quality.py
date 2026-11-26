"""Figures shared by the clustering workbench and its figure exporter."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..i18n import tr


NAMES = {
    "n_cells": "有效细胞数", "n_clusters": "聚类数", "n_noise": "噪声细胞数",
    "coverage": "细胞覆盖率", "min_cluster_size": "最小簇细胞数", "silhouette": "轮廓系数",
    "negative_fraction": "负轮廓细胞比例", "calinski_harabasz": "Calinski–Harabasz",
    "davies_bouldin": "Davies–Bouldin", "adjusted_rand_index": "参考标签 ARI",
    "homogeneity": "参考标签同质性", "completeness": "参考标签完整性",
    "reference_cells": "匹配参考标签的细胞数", "stability_mean": "稳健性平均 ARI",
    "stability_sd": "稳健性 ARI 标准差", "stability_valid": "有效重抽样次数",
    "stability_overlap": "重抽样共同归簇比例",
}
FRACTIONS = {"coverage", "negative_fraction", "stability_overlap"}
TEAL, BLUE, ORANGE = "#13796F", "#42689A", "#BE642A"


def cluster_profile(counts, silhouettes):
    # Show ambiguous clusters first; the accompanying table contains every cluster.
    ordered = counts.sort_values("silhouette", na_position="last") if "silhouette" in counts else counts
    shown = ordered.head(24)
    groups = shown.cluster.tolist()
    fig = make_subplots(rows=2 if not silhouettes.empty else 1, cols=1,
                        shared_xaxes=True, vertical_spacing=.08)
    fig.add_trace(go.Bar(x=groups, y=shown.cells, marker_color=BLUE, name=tr("细胞数")), row=1, col=1)
    fig.update_yaxes(title_text=tr("细胞数"), row=1, col=1)
    if not silhouettes.empty:
        sample = silhouettes.loc[silhouettes.cluster.isin(groups)]
        fig.add_trace(go.Box(x=sample.cluster, y=sample.silhouette, boxpoints=False, marker_color=TEAL,
                             name=tr("轮廓系数")), row=2, col=1)
        fig.add_hline(y=0, line_dash="dot", line_color=ORANGE, row=2, col=1)
        fig.update_yaxes(title_text=tr("轮廓系数"), range=[-1, 1], row=2, col=1)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=groups)
    fig.update_xaxes(title_text=tr("聚类标签"), row=2 if not silhouettes.empty else 1, col=1)
    fig.update_layout(title=tr("各簇规模与细胞分离度"), showlegend=False,
                      height=460 if not silhouettes.empty else 300, margin=dict(t=50, b=45))
    return fig


def reference_figure(counts):
    rows = counts.sum(axis=1).nlargest(30).index
    cols = counts.sum(axis=0).nlargest(30).index
    totals = counts.attrs.get("row_totals", counts.sum(axis=1))
    percentages = counts.div(totals, axis=0).mul(100).loc[rows, cols]
    fig = go.Figure(go.Heatmap(x=cols.tolist(), y=rows.tolist(), z=percentages.to_numpy(),
                               customdata=counts.loc[rows, cols].to_numpy(), zmin=0, zmax=100,
                               colorscale="Blues", colorbar_title="%",
                               hovertemplate="%{y} · %{x}<br>%{z:.1f}% (n=%{customdata})<extra></extra>"))
    fig.update_layout(title=tr("各簇的参考标签组成"), xaxis_title=tr("参考标签"), yaxis_title=tr("聚类标签"),
                      xaxis_type="category", yaxis_type="category", margin=dict(t=50))
    return fig


def scan_figure(table, parameter, current, best, objective):
    candidates = [objective, "silhouette", "stability_mean", "coverage", "n_clusters", "negative_fraction"]
    metrics = [key for key in dict.fromkeys(candidates) if key in table and table[key].notna().any()][:4]
    if not metrics:
        return None
    fig = make_subplots(rows=(len(metrics) + 1) // 2, cols=2, horizontal_spacing=.15, vertical_spacing=.19)
    ticks = sorted({*table.index[::max(1, int(np.ceil(len(table) / 7)))], table.index[-1], current}
                   | ({best} if best is not None else set()))
    for index, key in enumerate(metrics):
        row, col = index // 2 + 1, index % 2 + 1
        factor = 100 if key in FRACTIONS else 1
        values = table[key] * factor
        name = tr(NAMES[key]) + (" (%)" if key in FRACTIONS else "")
        fig.add_trace(go.Scatter(x=table.index, y=values, mode="lines+markers", name=name,
                                 line=dict(color=BLUE, width=2), marker=dict(size=7)), row=row, col=col)
        fig.add_vline(x=current, line_dash="dot", line_color="#7B8694", row=row, col=col)
        if best is not None and np.isfinite(values.loc[best]):
            fig.add_trace(go.Scatter(x=[best], y=[values.loc[best]], mode="markers", name=tr("建议值"),
                                     meta={"scmm_recommended_setting": True},
                                     marker=dict(color=ORANGE, size=12, symbol="diamond")), row=row, col=col)
        fig.update_yaxes(title_text=name, row=row, col=col)
        if key in FRACTIONS:
            fig.update_yaxes(range=[-3, 103], tickvals=[0, 25, 50, 75, 100],
                             ticktext=["0", "25", "50", "75", "100"], row=row, col=col)
        fig.update_xaxes(title_text=parameter, tickvals=ticks, ticktext=[f"{v:g}" for v in ticks], row=row, col=col)
    fig.update_layout(title=tr("参数变化与聚类表现"), showlegend=False, hovermode="closest",
                      height=510 if len(metrics) > 2 else 320, margin=dict(t=50, b=40))
    return fig
