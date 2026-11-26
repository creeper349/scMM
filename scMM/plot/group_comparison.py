"""Feature-by-group displays designed for shared Plotly and Matplotlib output."""

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative
from plotly.subplots import make_subplots


def bubble_figure(means, detected, labels, cmap):
    x, y = np.meshgrid(np.arange(len(means)), np.arange(len(labels)), indexing="xy")
    values = means.to_numpy(dtype=float).T
    rates = detected.to_numpy(dtype=float).T
    visible = np.isfinite(values) & np.isfinite(rates)
    sizes = rates[visible] * 18
    tags = np.empty((*x.shape, 3), dtype=object)
    tags[:, :, 0] = np.asarray(labels)[:, None]
    tags[:, :, 1] = means.index.to_numpy()
    tags[:, :, 2] = rates
    figure = go.Figure(go.Scatter(
        x=x[visible], y=y[visible], mode="markers", showlegend=False,
        marker=dict(size=np.sqrt(sizes) * 6, color=values[visible], colorscale=cmap,
                    colorbar=dict(title="Mean intensity"), showscale=True,
                    line=dict(color="#536071", width=.55)),
        meta={"scmm_marker_area": sizes.tolist()}, customdata=tags[visible].tolist(),
        hovertemplate="%{customdata[0]} · %{customdata[1]}<br>Mean %{marker.color:.4g}<br>Detected %{customdata[2]:.1%}<extra></extra>",
    ))
    for rate in (.25, .5, 1.):
        area = rate * 18
        figure.add_scatter(x=[None], y=[None], mode="markers", name=f"{rate:.0%}",
                           marker=dict(color="#8391a2", size=np.sqrt(area) * 6), meta={"scmm_marker_area": [area]})
    figure.update_xaxes(tickvals=list(range(len(means))), ticktext=means.index, range=[-.55, len(means) - .45],
                        tickangle=-35, title_text="Group")
    figure.update_yaxes(tickvals=list(range(len(labels))), ticktext=labels, range=[len(labels) - .45, -.55],
                        showgrid=True, gridcolor="#eceff2", title_text="Feature")
    figure.update_layout(title="Group intensity and detection", height=max(440, 22 * len(labels) + 185),
                         margin=dict(b=120), legend=dict(title="Cell detection", orientation="h", y=-.24),
                         meta={"scmm_cmap": cmap, "scmm_legend_below": True,
                               "scmm_export_height": max(5, .31 * len(labels) + 2)})
    return figure


def forest_figure(table, features, labels, *, control, title, axis):
    groups = table.group.unique()
    columns = min(3, len(groups))
    rows = int(np.ceil(len(groups) / columns))
    figure = make_subplots(rows=rows, cols=columns, shared_yaxes=True, horizontal_spacing=.09,
                           vertical_spacing=.16 / rows, subplot_titles=groups.tolist())
    positions = np.arange(len(features))
    bounds = table[["effect", "lower", "upper"]].to_numpy(dtype=float)
    extent = max(.000001, float(np.nanmax(np.abs(bounds)))) if np.isfinite(bounds).any() else 1.
    for i, level in enumerate(groups):
        row, col = divmod(i, columns)
        selected = table.loc[table.group.eq(level)].set_index("feature_id").reindex(features)
        effect = selected.effect.to_numpy(dtype=float)
        amber = qualitative.Dark24[i % len(qualitative.Dark24)]
        figure.add_trace(go.Scatter(
            x=effect, y=positions, mode="markers", marker=dict(color=amber, size=7), name=level, showlegend=False,
            error_x=dict(type="data", symmetric=False, thickness=1.4, width=3,
                         array=(selected.upper - effect).fillna(0), arrayminus=(effect - selected.lower).fillna(0)),
            customdata=list(zip(labels, selected.lower, selected.upper, selected.n_group, selected.n_control)),
            hovertemplate="%{customdata[0]}<br>Effect %{x:.4g}<br>CI [%{customdata[1]:.4g}, %{customdata[2]:.4g}]"
                          "<br>n = %{customdata[3]} / %{customdata[4]}<extra>%{fullData.name}</extra>",
        ), row=row + 1, col=col + 1)
        figure.add_vline(x=0, line_color="#8996a5", line_dash="dash", line_width=1, row=row + 1, col=col + 1)
        figure.update_yaxes(tickvals=positions, ticktext=labels, range=[len(features) - .45, -.55],
                            showticklabels=(col == 0), showgrid=True, gridcolor="#eceff2", row=row + 1, col=col + 1)
        figure.update_xaxes(range=[-1.1 * extent, 1.1 * extent], title_text=axis, row=row + 1, col=col + 1)
    figure.update_layout(title=f"{title} · {control}", height=max(400, rows * (23 * len(features) + 130)),
                         margin=dict(l=125, r=35), meta={"scmm_export_height": rows * max(4, .31 * len(features) + 2)})
    return figure
