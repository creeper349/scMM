"""Figures for linear embeddings and model interpretation."""

import numpy as np
import plotly.graph_objects as go


EIGENVALUE_LABELS = {
    "covariance": "PCA 输入协方差的特征值",
    "discriminant": "LDA 判别特征值",
    "x_score_covariance": "PLS-DA 拟合 X 得分协方差的特征值。占比按保留潜变量合计计算。",
}


def component_labels(record, *, show_ratio=True):
    return [f"{name} ({ratio:.1%})" if show_ratio and np.isfinite(ratio) else name
            for name, ratio in zip(record["components"], record["eigenvalue_ratio"])]


def feature_bars(values, labels, *, title, axis_title, top, error=None):
    values = np.asarray(values)
    ranked = np.argsort(np.abs(values), kind="stable")[-top:]
    plotted = values[ranked]
    figure = go.Figure()
    for mask, color in [(plotted >= 0, "#3475a8"), (plotted < 0, "#bd5942")]:
        if mask.any():
            errors = dict(array=np.asarray(error)[ranked][mask]) if error is not None else None
            figure.add_bar(x=plotted[mask], y=np.flatnonzero(mask), orientation="h", marker_color=color,
                           error_x=errors, customdata=np.asarray(labels)[ranked][mask],
                           hovertemplate="%{customdata}<br>%{x:.5g}<extra></extra>")
    figure.update_layout(title=title, template="plotly_white", showlegend=False,
                         height=max(360, len(ranked) * 24 + 120), xaxis_title=axis_title,
                         margin=dict(l=20, r=30, t=55, b=55),
                         yaxis=dict(tickvals=list(range(len(ranked))), ticktext=np.asarray(labels)[ranked].tolist(),
                                    automargin=True))
    figure.add_vline(x=0, line_width=1, line_color="#808080")
    return figure


def loading_figure(loadings, labels, feature_ids, axes, *, top=12):
    if len(axes) == 1:
        return feature_bars(loadings[:, 0], labels, title="特征载荷图", axis_title=axes[0], top=top)
    ranked = np.argsort(np.linalg.norm(loadings, axis=1), kind="stable")[-top:] if top else []
    text = np.full(len(labels), "", dtype=object)
    text[ranked] = np.asarray(labels)[ranked]
    figure = go.Figure(go.Scatter(
        x=loadings[:, 0], y=loadings[:, 1], mode="markers+text", text=text, textposition="top center",
        customdata=np.column_stack((feature_ids, labels)), marker=dict(color="#3475a8", size=7, opacity=.78),
        hovertemplate="%{customdata[1]}<br>ID: %{customdata[0]}<br>x=%{x:.5g}<br>y=%{y:.5g}<extra></extra>",
    ))
    figure.update_layout(title="特征载荷图", xaxis_title=axes[0], yaxis_title=axes[1], height=560,
                         template="plotly_white", showlegend=False)
    figure.add_hline(y=0, line_width=1, line_color="#adb5bd")
    figure.add_vline(x=0, line_width=1, line_color="#adb5bd")
    return figure


def permutation_figure(result):
    scores = result["scores"]
    low, high = scores.min(), scores.max()
    edges = np.linspace(low - .01, high + .01, min(20, max(5, int(len(scores)**.5))) + 1)
    counts, _ = np.histogram(scores, bins=edges)
    observed = result["observed"]
    figure = go.Figure(go.Bar(x=(edges[1:] + edges[:-1]) / 2, y=counts, width=np.diff(edges),
                              name="Permuted labels", marker_color="#759db9"))
    figure.add_scatter(x=[observed, observed], y=[0, max(counts) * 1.1], mode="lines",
                       name=f"Observed = {observed:.3f} (p = {result['p_value']:.3g})",
                       line=dict(color="#bd5942", width=2.5, dash="dash"))
    figure.update_layout(title="PLS-DA 置换检验", xaxis_title="Cross-validated balanced accuracy",
                         yaxis_title="Permutations", height=470, template="plotly_white")
    return figure
