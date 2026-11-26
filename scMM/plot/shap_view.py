"""Interactive views of a cached, single-output SHAP explanation."""

import numpy as np
import plotly.graph_objects as go

from .heatmap import heatmap_limits


def _axis_labels(labels):
    labels = list(map(str, labels))
    if len(set(labels)) != len(labels):
        return [f"{name} [{position}]" for position, name in enumerate(labels, 1)]
    return labels


def _feature_rows(figure, labels, *, bottom=56, right=32):
    # Numeric m/z identifiers are discrete labels, just like annotated feature names.
    figure.update_yaxes(type="category", categoryorder="array", categoryarray=labels,
                        autorange="reversed", tickmode="linear", dtick=1, automargin=True)
    figure.update_layout(height=max(360, 23 * len(labels) + 78 + bottom),
                         margin=dict(l=20, r=right, t=62, b=bottom))
    return figure


def interactive_shap(
    explanation, cells, kind, top, *, feature=None, color_feature=None, sample=0, cmap="RdBu_r"
):
    from .trends import _plotly_scale

    cmap = _plotly_scale(cmap)
    names = np.asarray(explanation.feature_names)
    values = np.asarray(explanation.values)
    X = np.asarray(explanation.data)
    importance = np.abs(values).mean(axis=0)
    ranked = np.argsort(-importance, kind="stable")[:top]
    if kind == "waterfall":
        effects = values[sample]
        order = np.argsort(-np.abs(effects), kind="stable")
        steps = names[order[:top]].tolist()
        contributions = effects[order[:top]].tolist()
        if len(order) > top:
            steps.append("Other features")
            contributions.append(float(effects[order[top:]].sum()))
        bases = np.asarray(explanation.base_values).reshape(-1)
        base = float(bases[0 if len(bases) == 1 else sample])
        end = base + float(effects.sum())
        labels = _axis_labels(["Baseline", *steps, "Output"])
        endpoint_hover = "%{y}<br>Model output: %{final:.5g}<extra></extra>"
        step_hover = "%{y}<br>SHAP: %{delta:+.5g}<br>Model output: %{final:.5g}<extra></extra>"
        fig = go.Figure(
            go.Waterfall(
                orientation="h",
                x=[base, *contributions, 0],
                y=labels,
                measure=["absolute", *(["relative"] * len(steps)), "total"],
                text=[f"{base:.4g}", *(f"{value:+.4g}" for value in contributions), f"{end:.4g}"],
                textposition="auto",
                hovertemplate=[endpoint_hover, *([step_hover] * len(steps)), endpoint_hover],
                increasing=dict(marker=dict(color="#C84956")),
                decreasing=dict(marker=dict(color="#3F69AC")),
                totals=dict(marker=dict(color="#697581")),
            )
        ).update_layout(title=str(cells[sample]), xaxis_title="Model output")
        return _feature_rows(fig, labels)
    if kind == "heatmap":
        features = _axis_labels(names[ranked])
        cell_labels = _axis_labels(cells)
        contributions = values[:, ranked].T
        limit = float(np.abs(contributions).max()) or 1.0
        fig = go.Figure(
            go.Heatmap(
                x=cell_labels,
                y=features,
                z=contributions,
                colorscale=cmap,
                zmin=-limit,
                zmax=limit,
                colorbar=dict(title="SHAP", thickness=14, len=0.9),
                hovertemplate="Cell: %{x}<br>Feature: %{y}<br>SHAP: %{z:+.5g}<extra></extra>",
            )
        )
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=cell_labels,
                         title_text="Cell", nticks=10, tickangle=-45, automargin=True)
        return _feature_rows(fig, features, bottom=74, right=70)
    if kind == "bar":
        labels = _axis_labels(names[ranked])
        fig = go.Figure(go.Bar(
            x=importance[ranked], y=labels, orientation="h",
            hovertemplate="%{y}<br>Mean |SHAP|: %{x:.5g}<extra></extra>",
        )).update_layout(xaxis_title="Mean |SHAP|")
        fig.update_xaxes(rangemode="tozero")
        return _feature_rows(fig, labels)
    if kind == "dependence":
        j = list(names).index(feature)
        k = list(names).index(color_feature or feature)
        return go.Figure(
            go.Scattergl(
                x=X[:, j],
                y=values[:, j],
                mode="markers",
                text=cells,
                customdata=X[:, k],
                hovertemplate="%{text}<br>%{x:.4g}<br>SHAP=%{y:.4g}<br>"
                + str(names[k])
                + "=%{customdata:.4g}<extra></extra>",
                marker=dict(color=X[:, k], colorscale=cmap, showscale=True, colorbar_title=str(names[k])),
            )
        ).update_layout(xaxis_title=feature, yaxis_title="SHAP")
    fig = go.Figure()
    rng = np.random.default_rng(42)
    for row, j in enumerate(ranked):
        scores = values[:, j]
        bins = np.digitize(scores, np.linspace(scores.min(), scores.max(), 35))
        offset = np.zeros(len(scores))
        for group in np.unique(bins):
            ix = rng.permutation(np.flatnonzero(bins == group))
            offset[ix] = np.arange(len(ix)) - (len(ix) - 1) / 2
        offset *= 0.38 / max(1, np.abs(offset).max())
        low, high = np.quantile(X[:, j], [0.05, 0.95])
        scaled = np.clip((X[:, j] - low) / (high - low or 1), 0, 1)
        fig.add_trace(
            go.Scattergl(
                x=scores,
                y=row + offset,
                mode="markers",
                name=str(names[j]),
                text=cells,
                customdata=X[:, j],
                hovertemplate="%{text}<br>SHAP=%{x:.3g}<br>x=%{customdata:.3g}",
                marker=dict(color=scaled, coloraxis="coloraxis", size=5),
            )
        )
    fig.update_layout(
        yaxis=dict(tickvals=list(range(len(ranked))), ticktext=names[ranked], autorange="reversed"),
        coloraxis=dict(colorscale=cmap, cmin=0, cmax=1, colorbar_title="Feature value (scaled)"),
        showlegend=False,
        xaxis_title="SHAP",
        height=max(380, 29 * len(ranked) + 110),
    )
    fig.add_vline(x=0, line_color="#808080", line_width=1)
    return fig


def redraw_shap(
    figure,
    *,
    analyzer,
    kind,
    class_index,
    top,
    feature,
    color_feature,
    sample,
    file_format,
    dpi,
    width,
    height,
    font_family,
    font_size,
    title,
    xlabel,
    ylabel,
    marker_size,
    alpha,
    cmap,
    xlim,
    ylim,
    **_,
):
    from matplotlib import rc_context
    from matplotlib import pyplot as plt
    from io import BytesIO

    with rc_context({"svg.fonttype": "none", "font.family": font_family}):
        canvas = analyzer.shap_figure(
            plot_type=kind,
            class_index=class_index,
            max_display=top,
            feature=feature,
            color_feature=color_feature,
            sample=sample,
            width=width,
            height=height,
            point_size=marker_size,
            alpha=alpha,
            cmap=cmap,
            font_size=font_size,
        )
        try:
            axes = canvas.axes[0]
            if kind == "heatmap":
                axes.images[0].set_clim(*heatmap_limits(figure))
            if title:
                axes.set_title(title)
            if xlabel:
                axes.set_xlabel(xlabel)
            if ylabel:
                axes.set_ylabel(ylabel)
            if xlim:
                axes.set_xlim(xlim)
            if ylim:
                axes.set_ylim(ylim)
            buffer = BytesIO()
            canvas.savefig(buffer, format=file_format, dpi=dpi, bbox_inches="tight")
            return buffer.getvalue()
        finally:
            plt.close(canvas)
