"""Interactive trend panels and their Matplotlib renderers."""

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..analysis.trends import feature_figure, trend_line
from ..i18n import english_plot_label, tr, translate
from .density import plotly_density, plotly_scale as _plotly_scale


def _save(render, file_format, dpi, font_family, font_size):
    import matplotlib as mpl
    from .ticks import tidy_numeric_ticks

    with mpl.rc_context({"svg.fonttype": "none", "font.family": [font_family, "Microsoft YaHei", "DejaVu Sans"], "font.size": font_size}):
        canvas = render()
        tidy_numeric_ticks(canvas)
        buffer = io.BytesIO()
        canvas.savefig(buffer, format=file_format, dpi=dpi)
    return buffer.getvalue()


def _stacked_rows(heights, gap):
    plot_height = sum(heights) + gap * (len(heights) - 1)
    return plot_height, dict(row_heights=heights, vertical_spacing=gap / plot_height)


def feature_plot(
    time, values, profile, *, axis, style, colors, color_label, line, point, cmap, gridsize, size,
    contour_filled=True, contour_points=True,
):
    rows = values.shape[1]
    plot_height, spacing = _stacked_rows([420] * rows, gap=90)
    uses_colorbar = style != "Scatter" or (colors is not None and pd.api.types.is_numeric_dtype(colors))
    margin = dict(l=72, r=140 if uses_colorbar else 40, t=100, b=72)
    fig = make_subplots(rows=rows, cols=1, subplot_titles=values.columns.tolist(), **spacing)
    fig.update_annotations(yshift=9, font_size=15)
    for row, feature in enumerate(values, 1):
        keep = np.isfinite(values[feature])
        x, y = time[keep], values.loc[keep, feature]
        low, high = fig.get_subplot(row, 1).yaxis.domain
        colorbar = dict(len=.85 * (high - low), y=(low + high) / 2, thickness=15)
        if len(y) and style in {"Hexbin", "Contour"}:
            plotly_density(fig, x, y, style=style, gridsize=gridsize, cmap=cmap, filled=contour_filled,
                           row=row, colorbar=colorbar)
        if style == "Scatter" or (style == "Contour" and contour_points):
            groups = {None: np.ones(len(y), bool)}
            marker = dict(size=size**0.5 + 2, color=point, opacity=0.65)
            if style == "Scatter" and colors is not None and pd.api.types.is_numeric_dtype(colors):
                marker.update(
                    color=colors[keep].to_numpy(dtype=float, na_value=np.nan),
                    colorscale=_plotly_scale(cmap),
                    showscale=True,
                    colorbar=dict(colorbar, title=color_label),
                )
            elif style == "Scatter" and colors is not None:
                series = colors[keep].astype("string").fillna("NA")
                groups = {str(group): series.eq(group).to_numpy(dtype=bool) for group in series.unique()}
            palette = _plotly_scale(cmap)
            for idx, (group, mask) in enumerate(groups.items()):
                current = (
                    marker
                    if group is None
                    else dict(marker, color=palette[round(idx * 23 / max(1, len(groups) - 1))])
                )
                fig.add_scattergl(
                    x=x[mask],
                    y=y[mask],
                    text=y.index[mask],
                    mode="markers",
                    marker=current,
                    name=group,
                    showlegend=group is not None and row == 1,
                    legendgroup=group,
                    hovertemplate="%{text}<br>%{x:.4g}, %{y:.4g}<extra>%{fullData.name}</extra>",
                    row=row,
                    col=1,
                )
        if len(y):
            curve = trend_line(profile.loc[feature], x.min(), x.max())
            fig.add_scatter(
                x=curve.index, y=curve, mode="markers" if len(curve) == 1 else "lines",
                marker=dict(color=line), line=dict(color=line, width=2.5),
                name=tr("总体趋势"), showlegend=False, row=row, col=1,
            )
        fig.update_xaxes(title_text=axis, automargin=True, row=row, col=1)
        fig.update_yaxes(title_text="Intensity", automargin=True, row=row, col=1)
    fig.update_layout(
        title=tr("指定特征趋势"),
        height=plot_height + margin["t"] + margin["b"],
        margin=margin,
        meta=dict(scmm_cmap=cmap, scmm_trend_colors=[line, point], scmm_trend_style=style,
                  scmm_export_height=max(6., 3.2 * rows),
                  scmm_density_style=style if style != "Scatter" else "",
                  scmm_overlay_points=style == "Scatter" or (style == "Contour" and contour_points)),
    )
    if style != "Scatter":
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_color="#263344")
        fig.update_xaxes(gridcolor="#e8ebf0", zerolinecolor="#e8ebf0")
        fig.update_yaxes(gridcolor="#e8ebf0", zerolinecolor="#e8ebf0")
    return fig


def redraw_features(
    figure,
    time,
    values,
    profile,
    *,
    style,
    colors,
    color_label,
    gridsize,
    width,
    height,
    dpi,
    font_family,
    font_size,
    file_format,
    title,
    xlabel,
    ylabel,
    cmap,
    marker_size,
    line_width,
    line_color,
    point_color,
    xlim,
    ylim,
    contour_filled=True,
    contour_points=True,
    **_,
):
    def draw():
        fig = feature_figure(
            time,
            values,
            profile,
            axis=xlabel or figure.layout.xaxis.title.text,
            style=style,
            colors=colors,
            color_label=color_label,
            gridsize=gridsize,
            width=width,
            height=height / values.shape[1],
            color=line_color,
            point_color=point_color,
            cmap=cmap,
            point_size=marker_size,
            line_width=line_width,
            contour_filled=contour_filled,
            contour_points=contour_points,
        )
        for ax in fig.axes[: values.shape[1]]:
            if ylabel:
                ax.set_ylabel(ylabel)
            if xlim:
                ax.set_xlim(xlim)
            if ylim:
                ax.set_ylim(ylim)
        if title:
            fig.suptitle(title)
        return fig

    return _save(draw, file_format, dpi, font_family, font_size)


def _heatmap_time_edges(heat):
    x = heat.columns.to_numpy(dtype=float)
    if bounds := heat.attrs.get("trend_bounds"):
        start, stop = bounds
    elif len(x) > 1:
        start, stop = x[0] - (x[1] - x[0]) / 2, x[-1] + (x[-1] - x[-2]) / 2
    else:
        start, stop = x[0] - .5, x[0] + .5
    return np.r_[start, (x[:-1] + x[1:]) / 2, stop]


def cluster_panels(curves, labels, features, names, groups, axis, y_label, cmap, line):
    line_profiles = curves
    if bounds := curves.attrs.get("trend_bounds"):
        centers = np.unique(np.r_[bounds[0], curves.columns.to_numpy(dtype=float), bounds[1]])
        line_profiles = curves.reindex(columns=centers, method="nearest")
    panels = [
        (
            f"{tr('趋势簇')} {group} (n={int(labels.eq(group).sum())})",
            line_profiles.loc[labels.eq(group)],
            curves.loc[[key for key in features if labels[key] == group]],
        )
        for group in groups
    ]
    values = curves.to_numpy()
    low, high = np.quantile(values, [0.02, 0.98])
    if low == high:
        low, high = values.min(), values.max()
    plot_height, spacing = _stacked_rows([max(400, len(heat) * 22) for _, _, heat in panels], gap=96)
    margin = dict(l=78, r=100, t=94, b=72)
    fig = make_subplots(
        rows=len(panels),
        cols=2,
        column_widths=[0.39, 0.61],
        horizontal_spacing=0.22,
        **spacing,
    )
    for row, (title, members, heat) in enumerate(panels, 1):
        count = len(members)
        xs = np.tile(np.r_[np.asarray(members.columns, dtype=float), np.nan], count)
        ys = np.column_stack([members, np.full(count, np.nan)]).ravel()
        fig.add_scattergl(
            x=xs,
            y=ys,
            mode="lines",
            line=dict(color=f"rgba(95,95,95,{min(.24,2/count**.5):.3f})", width=1),
            hoverinfo="skip",
            showlegend=False,
            row=row,
            col=1,
        )
        fig.add_scatter(
            x=members.columns,
            y=members.median(axis=0),
            mode="lines",
            line=dict(color=line, width=3),
            name=title,
            showlegend=False,
            row=row,
            col=1,
        )
        if len(heat):
            fig.add_trace(
                go.Heatmap(
                    x=_heatmap_time_edges(heat) if heat.attrs.get("trend_bounds") else heat.columns,
                    y=np.arange(len(heat)),
                    z=heat.to_numpy(),
                    coloraxis="coloraxis",
                    text=np.repeat([[names[k]] for k in heat.index], heat.shape[1], axis=1),
                    hovertemplate="%{text}<br>%{x:.4g}: %{z:.4g}<extra></extra>",
                ),
                row=row,
                col=2,
            )
            fig.update_yaxes(
                tickmode="array",
                tickvals=list(range(len(heat))),
                ticktext=[names[k] for k in heat.index],
                autorange="reversed",
                tickfont=dict(size=11),
                row=row,
                col=2,
            )
        else:
            fig.add_annotation(
                text=tr("请选择该簇的热图特征。"),
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=0.5,
                showarrow=False,
                row=row,
                col=2,
            )
        fig.update_yaxes(title_text=y_label, row=row, col=1)
        fig.add_annotation(
            text=title,
            xref="x domain",
            yref="y domain",
            x=0,
            y=1,
            yshift=9,
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font=dict(size=15),
            row=row,
            col=1,
        )
        fig.update_xaxes(title_text=axis, automargin=True, row=row)
        fig.update_xaxes(matches="x" if row == 1 else f"x{2 * row - 1}", row=row, col=2)
        if bounds:
            fig.update_xaxes(range=list(bounds), row=row)
    fig.update_layout(
        title=tr("趋势聚类"),
        coloraxis=dict(cmin=low, cmax=high, colorscale=_plotly_scale(cmap),
                       colorbar=dict(title=y_label, lenmode="pixels", len=290, y=1, yanchor="top", thickness=15)),
        height=plot_height + margin["t"] + margin["b"],
        margin=margin,
        meta=dict(scmm_cmap=cmap, scmm_trend_colors=[line, "#999999"],
                  scmm_export_height=max(6., sum(max(270, len(heat) * 16 + 70) for _, _, heat in panels) / 100)),
    )
    return fig, panels


def enlarged_cluster_panel(overview, row, column):
    """Use the displayed traces and color scale in a standalone interactive panel."""
    subplot = overview.get_subplot(row, column)
    figure = go.Figure(list(overview.select_traces(row=row, col=column)))
    figure.update_traces(xaxis="x", yaxis="y")
    for axis in ("xaxis", "yaxis"):
        settings = getattr(subplot, axis).to_plotly_json()
        for field in ("anchor", "domain", "matches"):
            settings.pop(field, None)
        figure.update_layout({axis: dict(settings, automargin=True)})
    height = 650
    if column == 2:
        figure.update_layout(coloraxis=overview.layout.coloraxis)
        figure.update_coloraxes(colorbar=dict(lenmode="fraction", len=.8, y=.5, yanchor="middle"))
        figure.update_yaxes(tickfont_size=12)
        height = max(height, 24 * len(figure.data[0].y) + 100)
    figure.update_layout(height=height, margin=dict(l=62, r=44, t=24, b=66))
    return figure


def redraw_clusters(
    figure,
    panels,
    names,
    *,
    width,
    height,
    dpi,
    font_family,
    font_size,
    file_format,
    title,
    xlabel,
    ylabel,
    cmap,
    line_color,
    point_color,
    line_width,
    xlim,
    ylim,
    **_,
):
    from matplotlib.figure import Figure
    from .heatmap import heatmap_limits

    def draw():
        fig = Figure(figsize=(width, height), layout="constrained")
        axs = fig.subplots(
            len(panels),
            2,
            squeeze=False,
            width_ratios=[1, 1.25],
            height_ratios=[max(7, len(heat)) for _, _, heat in panels],
        )
        vmin, vmax = heatmap_limits(figure) if any(len(heat) for _, _, heat in panels) else (None, None)
        plotted = [heat.to_numpy() for _, _, heat in panels if len(heat)]
        if plotted:
            vmin = min(values.min() for values in plotted) if vmin is None else vmin
            vmax = max(values.max() for values in plotted) if vmax is None else vmax
        image = None
        for (left, right), (label, members, heat) in zip(axs, panels):
            left.plot(members.columns, members.T, color=point_color, alpha=min(.24, 2/len(members)**.5),
                      lw=max(0.2, line_width / 2))
            left.plot(members.columns, members.median(axis=0), color=line_color, lw=line_width)
            left.set(title=english_plot_label(label), xlabel=xlabel, ylabel=ylabel or figure.layout.yaxis.title.text)
            if ylim:
                left.set_ylim(ylim)
            right.set_xlabel(xlabel)
            if len(heat):
                edges = _heatmap_time_edges(heat)
                image = right.pcolormesh(
                    edges,
                    np.arange(len(heat) + 1) - 0.5,
                    heat,
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                )
                right.set_yticks(np.arange(len(heat)), [names[feature] for feature in heat.index])
                right.invert_yaxis()
                if not xlim:
                    left.set_xlim(edges[0], edges[-1])
                    right.set_xlim(edges[0], edges[-1])
            else:
                right.text(0.5, 0.5, translate("请选择该簇的热图特征。", "en"), ha="center", transform=right.transAxes)
                right.set_yticks([])
            if xlim:
                left.set_xlim(xlim)
                right.set_xlim(xlim)
        if image is not None:
            colorbar = fig.colorbar(image, ax=axs[:,1].tolist(), label=figure.layout.yaxis.title.text)
            colorbar.ax.xaxis.set_visible(False)
        if title:
            fig.suptitle(title)
        return fig

    return _save(draw, file_format, dpi, font_family, font_size)
