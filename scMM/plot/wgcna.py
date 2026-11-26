"""Interactive WGCNA diagnostics with SCMM's Matplotlib export."""

from functools import lru_cache

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative, sample_colorscale
from plotly.subplots import make_subplots


_NODE_COLORS = ("#0072b2", "#e69f00", "#009e73", "#cc79a7", "#d55e00", "#56b4e9", "#7b61a8", "#62778b",
                *qualitative.Dark24)


def _color(module):
    return "#adb5bd" if module == "grey" else _NODE_COLORS[(int(module[1:]) - 1) % len(_NODE_COLORS)]


def power_figure(diag, params):
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.13)
    for row, column, label, color in (
        (1, "signed_r2", "Signed scale-free R²", "#386b9e"),
        (2, "mean_connectivity", "Mean connectivity", "#23877b"),
    ):
        figure.add_trace(go.Scatter(x=diag.power, y=diag[column], mode="lines+markers", line_color=color,
                                    showlegend=False), row=row, col=1)
        figure.update_yaxes(title_text=label, row=row, col=1)
        if params["power"]:
            figure.add_vline(x=params["power"], line_color="#8b5936", line_dash="dash", row=row, col=1)
    figure.add_hline(y=params["r2_target"], line_color="#a5a5a5", line_dash="dot", row=1, col=1)
    figure.update_yaxes(range=[-1.03, 1.03], row=1, col=1)
    figure.update_xaxes(title_text="Soft-threshold power β", row=2, col=1)
    figure.update_layout(title="WGCNA soft-threshold diagnostics", height=570, showlegend=False)
    return figure


def _tree_branches(tree, n, leaf_order, full_tips):
    # A missing child collapses its parent onto the remaining child in a module-only view.
    nodes = {leaf: (position, 0., True) for position, leaf in enumerate(leaf_order)}
    tip_length = .045 * float(tree[-1, 2])
    x, y = [], []
    for node, (left, right, height, _) in enumerate(tree, n):
        left, right = int(left), int(right)
        if left not in nodes or right not in nodes:
            if left in nodes or right in nodes:
                nodes[node] = nodes[left] if left in nodes else nodes[right]
            continue
        lx, ly, left_leaf = nodes[left]
        rx, ry, right_leaf = nodes[right]
        nodes[node] = ((lx + rx) / 2, height, False)
        if not full_tips:
            ly = max(0., height - tip_length) if left_leaf else ly
            ry = max(0., height - tip_length) if right_leaf else ry
        x.extend([lx, lx, rx, rx, None])
        y.extend([ly, height, height, ry, None])
    return x, y


def dendrogram_figure(result, annotations=None, *, module=None, full_tips=False):
    order = np.asarray(result["order"])
    table = result["features"]
    all_ids = table.index[order]
    if module is not None:
        order = order[table.module.to_numpy()[order] == module]
    features = table.iloc[order]
    x, y = _tree_branches(result["tree"], len(table), order, full_tips)
    if not x:
        x, y = [0], [0.]
    tracks = {"Module": table.module.reindex(all_ids)}
    for key in ([] if annotations is None else annotations.columns):
        tracks[f"var · {key}"] = annotations[key].reindex(all_ids)
    figure = make_subplots(rows=1 + len(tracks), cols=1, shared_xaxes=True,
                           row_heights=[.83] + [.05] * len(tracks), vertical_spacing=.013)
    line_width = .7 if len(features) >= 250 else 1.3
    figure.add_trace(go.Scattergl(x=x, y=y, mode="lines", line=dict(color="#425466", width=line_width),
                                 hoverinfo="skip", showlegend=False), row=1, col=1)
    for row, (name, values) in enumerate(tracks.items(), 2):
        if row != 2 and pd.api.types.is_numeric_dtype(values) and np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).any():
            clean = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float)
            bins = pd.cut(clean, bins=5, precision=4)
            labels = bins.astype("string").fillna("Missing")
            scale = ["#e0ecf4", "#b3cde3", "#8c96c6", "#8856a7", "#810f7c"]
            palette = {str(interval): color for interval, color in zip(bins.cat.categories, scale)}
        else:
            labels = values.astype("string").fillna("Missing")
            if row != 2 and labels.nunique() > 14:
                labels = labels.where(labels.isin(labels.value_counts().head(12).index) | labels.eq("Missing"), "Other")
            palette = {label: (_color(label) if row == 2 else _NODE_COLORS[i % len(_NODE_COLORS)])
                       for i, label in enumerate(labels.unique())}
        labels = labels.reindex(features.index)
        values = values.reindex(features.index)
        ordered = list(palette)
        ordered.extend(label for label in labels.unique() if label not in palette)
        for label in ordered:
            positions = np.flatnonzero(labels.eq(label).to_numpy(dtype=bool))
            if not len(positions):
                continue
            figure.add_trace(go.Bar(x=positions, y=np.ones(len(positions)), width=1, name=str(label),
                                    marker_color=palette.get(label, "#adb5bd"), legendgroup=f"track_{row}",
                                    legendgrouptitle_text=name, customdata=values.iloc[positions].astype(str),
                                    text=features.index[positions],
                                    hovertemplate="%{text} · %{customdata}<extra>%{fullData.name}</extra>"), row=row, col=1)
        figure.update_yaxes(range=[0, 1], tickmode="array", tickvals=[.5], ticktext=[name],
                            showgrid=False, zeroline=False, row=row, col=1)
    figure.update_xaxes(range=[-.5, len(features) - .5], showticklabels=False)
    figure.update_yaxes(title_text="1 − TOM", showgrid=True, gridcolor="#e6edf3", zeroline=False, row=1, col=1)
    title = "WGCNA feature dendrogram and modules"
    figure.update_layout(title=title, height=610 + 38 * (len(tracks) - 1), plot_bgcolor="white",
                         meta=dict(scmm_export_title=f"{title} · {module}" if module is not None else title),
                         barmode="overlay", legend=dict(groupclick="toggleitem", tracegroupgap=15))
    return figure


def redraw_dendrogram(figure, *, file_format="svg", width=8, height=6, dpi=300, font_family="Arial",
                     font_size=10, title="", ylabel="", line_width=1.5, legend=True, **_):
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from .trends import _save

    groups = {}
    for trace in figure.data[1:]:
        groups.setdefault(trace.legendgrouptitle.text, []).append(trace)
    legend_rows = sum(1.7 + np.ceil(len(traces) / 2) for traces in groups.values())

    def draw():
        panel_height = max(height, legend_rows * .21) if legend else height
        canvas = Figure(figsize=(width, panel_height), layout="constrained")
        grid = canvas.add_gridspec(len(groups) + 1, 2 if legend else 1, height_ratios=[14] + [1] * len(groups),
                                   width_ratios=[4, 2] if legend else [1])
        tree = canvas.add_subplot(grid[0, 0])
        trace = figure.data[0]
        tree.plot(np.asarray(trace.x, float), np.asarray(trace.y, float), color=trace.line.color,
                  linewidth=line_width * trace.line.width / 2)
        tree.set_xlim(*figure.layout.xaxis.range)
        tree.set_ylabel(ylabel or "1 − TOM")
        tree.tick_params(axis="x", bottom=False, labelbottom=False)
        tree.spines[["top", "right", "bottom"]].set_visible(False)
        tree.grid(axis="y", color="#e6edf3", linewidth=.5)
        legend_ax = canvas.add_subplot(grid[:, 1]) if legend else None
        if legend_ax is not None:
            legend_ax.set_axis_off()
        position = 1.
        for row, (label, traces) in enumerate(groups.items(), 1):
            strip = canvas.add_subplot(grid[row, 0], sharex=tree)
            for trace in traces:
                indices = np.asarray(trace.x, dtype=int)
                runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
                strip.broken_barh([(run[0] - .5, len(run)) for run in runs], (0, 1),
                                  facecolors=trace.marker.color, linewidth=0)
            strip.set_ylim(0, 1)
            strip.set_yticks([.5], [label])
            strip.tick_params(axis="both", length=0, labelbottom=False)
            strip.spines[:].set_visible(False)
            if legend_ax is not None:
                box = legend_ax.legend(handles=[Patch(color=t.marker.color, label=str(t.name)) for t in traces],
                                       title=str(label), loc="upper left", bbox_to_anchor=(0., position),
                                       frameon=False, ncols=2, fontsize=max(6, font_size - 2))
                legend_ax.add_artist(box)
                position -= (1.7 + np.ceil(len(traces) / 2)) * .21 / panel_height
        canvas.suptitle(title or figure.layout.meta["scmm_export_title"])
        return canvas

    return _save(draw, file_format, dpi, font_family, font_size)


def matrix_figure(matrix, rows, columns, *, title, cmap, limits, label, detail=None):
    matrix = np.asarray(matrix, float)
    rows, columns = list(rows), list(columns)
    x, y = np.arange(len(columns)), np.arange(len(rows))
    tooltips = np.empty((*matrix.shape, 2), dtype=object)
    tooltips[:, :, 0], tooltips[:, :, 1] = np.asarray(rows)[:, None], columns
    hover = "%{customdata[0]} · %{customdata[1]}<br>%{z:.3f}"
    if detail is not None:
        hover += "<br>%{text}"
    figure = go.Figure(go.Heatmap(x=x, y=y, z=matrix, zmin=limits[0], zmax=limits[1], colorscale=cmap,
                                  customdata=tooltips, text=detail, hovertemplate=hover + "<extra></extra>",
                                  colorbar=dict(title=label)))
    figure.update_xaxes(tickvals=x, ticktext=columns, showticklabels=len(columns) <= 42,
                        tickangle=-45, range=[-.5, len(columns) - .5])
    figure.update_yaxes(tickvals=y, ticktext=rows, showticklabels=len(rows) <= 42, range=[len(rows) - .5, -.5])
    figure.update_layout(title=title, height=590, meta={"scmm_cmap": cmap})
    return figure


def _display_edges(scores, count, cutoff, per_feature):
    n = len(scores)
    if n < 2:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    if per_feature:
        count = min(count, n - 1)
        np.fill_diagonal(scores, -np.inf)
        targets = np.argpartition(-scores, count - 1, axis=1)[:, :count]
        sources = np.repeat(np.arange(n), count)
        targets = targets.ravel()
        pairs = np.unique(np.minimum(sources, targets) * n + np.maximum(sources, targets))
        i, j = divmod(pairs, n)
    else:
        i, j = np.triu_indices(n, 1)
        strongest = np.argsort(-scores[i, j], kind="stable")[:count]
        i, j = i[strongest], j[strongest]
    keep = (scores[i, j] > 0) & (scores[i, j] >= cutoff)
    return i[keep], j[keep]


@lru_cache(maxsize=8)
def _network_layout(modules, method, edges):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(modules)))
    graph.add_weighted_edges_from(edges)
    if method == "circle":
        return np.asarray(list(nx.circular_layout(graph).values()))
    modules = np.asarray(modules)
    blocks = [list(graph)] if method == "spring" else [
        np.flatnonzero(modules == group).tolist() for group in pd.unique(modules)
    ]
    columns = int(np.ceil(np.sqrt(len(blocks))))
    points = np.empty((len(graph), 2))
    for index, nodes in enumerate(blocks):
        subgraph = graph.subgraph(nodes)
        iterations = 35 if len(nodes) > 500 else 55
        layout = (nx.spring_layout(subgraph, seed=42, weight="weight", iterations=iterations, k=1.5 / np.sqrt(len(nodes)))
                  if subgraph.number_of_edges() else nx.circular_layout(nodes))
        offset = np.array([index % columns, -(index // columns)]) * 2.55
        points[nodes] = [layout[node] + offset for node in nodes]
    return points


def _edge_colorbar(figure, palette, label, low, anchor):
    ticks = [-1., -.5, 0., .5, 1.] if low < 0 else [0., .5, 1.]
    figure.add_scattergl(x=[anchor[0]] * 2, y=[anchor[1]] * 2, mode="markers", hoverinfo="skip",
                         showlegend=False, marker=dict(color=[low, 1.], opacity=0, colorscale=palette,
                         cmin=low, cmax=1., showscale=True, colorbar=dict(
                             title=label, orientation="h", len=.45, thickness=9, y=-.06,
                             yanchor="top", tickvals=ticks)),
                         meta={"scmm_colorbar_only": palette})


def network_figure(tom, features, names, module, edges, *, cutoff=0., layout_method="modules", label_count=6,
                   all_features=False, correlation=None, edge_score="TOM", edge_width="TOM", edge_color="neutral",
                   correlation_name="Pearson r", colors=None, color_label="Module", cmap="viridis"):
    names = np.asarray(names, dtype=str)
    modules = features.module.to_numpy()
    scores = np.abs(correlation) if edge_score == "|r|" else tom.copy()
    i, j = _display_edges(scores, edges, cutoff, all_features)
    weights = scores[i, j]
    positions = _network_layout(tuple(modules), layout_method, tuple(zip(i.tolist(), j.tolist(), weights.tolist())))
    degree = np.bincount(np.r_[i, j], minlength=len(features))
    tom_values = tom[i, j]
    r = correlation[i, j] if correlation is not None else None
    figure = go.Figure()
    if len(i):
        strength = np.abs(r) if edge_width == "|r|" else tom_values
        width_bins = np.digitize(strength, [.25, .5, .75]) if edge_width != "fixed" else np.ones(len(i), dtype=int)
        if edge_color == "r":
            color_bins = np.digitize(r, [-.75, -.5, -.25, 0., .25, .5, .75])
            color_bins[r == 0] = 8
            palette = "RdBu_r"
            hues = [*sample_colorscale(palette, [.08, .195, .31, .41, .59, .69, .805, .92]), "#abb6c1"]
        elif edge_color == "TOM":
            color_bins = np.digitize(tom_values, [.2, .4, .6, .8])
            palette = "Blues"
            hues = sample_colorscale(palette, np.linspace(.25, .95, 5))
        else:
            color_bins = np.zeros(len(i), dtype=int)
            hues = ["#7e8da0"]
        for shade, band in sorted(set(zip(color_bins, width_bins)), key=lambda pair: pair[1]):
            select = (color_bins == shade) & (width_bins == band)
            ends = np.stack([positions[i[select]], positions[j[select]], np.full((select.sum(), 2), np.nan)], axis=1)
            width = (.42 + .41 * band) if all_features else (.60 + .56 * band)
            opacity = (.27 if all_features else .48) + .08 * band
            figure.add_scattergl(x=ends[:, :, 0].ravel(), y=ends[:, :, 1].ravel(), mode="lines",
                                 line=dict(color=hues[shade], width=width), opacity=opacity,
                                 meta={"scmm_line_scale": width / 1.5, "scmm_alpha_scale": opacity},
                                 hoverinfo="skip", showlegend=False)
        midpoint = (positions[i] + positions[j]) / 2
        hover = [f"{names[left]} · {names[right]}<br>TOM {tom_values[k]:.3f}" +
                 (f"<br>{correlation_name} {r[k]:+.3f}" if r is not None else "")
                 for k, (left, right) in enumerate(zip(i, j))]
        figure.add_scattergl(x=midpoint[:, 0], y=midpoint[:, 1], mode="markers",
                             marker=dict(color="#8295a5", size=7, opacity=.06), showlegend=False,
                             text=hover, hovertemplate="%{text}<extra></extra>", meta={"scmm_hover_only": True})
        if edge_color != "neutral":
            _edge_colorbar(figure, palette, correlation_name if edge_color == "r" else "TOM", -1. if edge_color == "r" else 0.,
                           positions[0])

    area = .65 + (2.8 if all_features else 4.) * degree / max(1, degree.max())
    labels = features.module if colors is None else colors.reindex(features.index)
    label_text = labels.astype("string").fillna("Missing")
    numeric = pd.api.types.is_numeric_dtype(labels) and labels.nunique() > 8
    custom = np.column_stack([features.index, modules, degree, label_text])

    def add_nodes(selected, color, name, **marker):
        figure.add_scattergl(x=positions[selected, 0], y=positions[selected, 1], mode="markers", name=name,
                             text=names[selected], customdata=custom[selected],
                             marker=dict(color=color, size=(4.5 if all_features else 7) * np.sqrt(area[selected]),
                                         line=dict(color="white", width=.7 if all_features else 1.2), **marker),
                             showlegend=not marker.get("showscale", False),
                             meta={"scmm_marker_area": area[selected].tolist(), "scmm_marker_outline": True},
                             hovertemplate="%{text}<br>%{customdata[0]}<br>Module %{customdata[1]}"
                                           "<br>Displayed degree %{customdata[2]}<br>%{customdata[3]}<extra></extra>")

    if numeric:
        values = labels.to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(values)
        add_nodes(finite, values[finite], color_label, colorscale=cmap, showscale=True, colorbar=dict(title=color_label))
        if not finite.all():
            add_nodes(~finite, "#b2bec9", "Missing")
    else:
        if colors is not None and label_text.nunique() > 18:
            label_text = label_text.where(label_text.isin(label_text.value_counts().head(16).index) |
                                          label_text.eq("Missing"), "Other")
        for position, label in enumerate(label_text.unique()):
            color = _color(label) if colors is None else (
                "#b2bec9" if label in {"Missing", "Other"} else _NODE_COLORS[position % len(_NODE_COLORS)])
            add_nodes(label_text.eq(label).to_numpy(dtype=bool), color, label)

    selected = []
    span = max(1., np.ptp(positions, axis=0).max())
    texts = np.asarray([name if len(name) <= 26 else f"{name[:25]}…" for name in names])
    text_widths = .011 * span * np.asarray([len(text) for text in texts])
    for node in np.argsort(-degree, kind="stable"):
        if len(selected) >= label_count:
            break
        delta = np.abs(positions[selected] - positions[node])
        if np.all((delta[:, 0] >= text_widths[selected] + text_widths[node]) | (delta[:, 1] >= .056 * span)):
            selected.append(node)
    if selected:
        figure.add_scattergl(x=positions[selected, 0], y=positions[selected, 1], mode="text", text=texts[selected],
                             textposition="top center", textfont=dict(color="#203146", size=11),
                             hoverinfo="skip", showlegend=False, meta={"scmm_text_offset": 8})
    title = "WGCNA all-feature network" if all_features else "WGCNA module network"
    figure.update_layout(title=title, height=640, showlegend=True, legend_title_text=color_label,
                         margin=dict(t=65, b=96 if edge_color != "neutral" else 40), plot_bgcolor="white",
                         meta={"scmm_equal_aspect": True, "scmm_cmap": cmap, "scmm_color_label": color_label,
                               "scmm_legend_outside": True,
                               "scmm_export_title": title if all_features else f"{title} · {module}",
                               "wgcna_displayed_edges": len(i), "wgcna_isolates": int(np.count_nonzero(degree == 0))})
    limits = np.vstack((positions.min(axis=0) - .085 * span, positions.max(axis=0) + .085 * span))
    figure.update_xaxes(visible=False, range=limits[:, 0].tolist())
    figure.update_yaxes(visible=False, scaleanchor="x", range=limits[:, 1].tolist())
    return figure


def module_summary_figure(modules):
    figure = make_subplots(rows=1, cols=2, subplot_titles=("Module size", "Variance explained by PC1"))
    positions = np.arange(len(modules))
    for col, measure, title in ((1, modules.features, "Features"), (2, modules.PC1_fraction * 100, "Explained variance (%)")):
        for position, (label, value) in enumerate(measure.items()):
            figure.add_trace(go.Bar(x=[value], y=[position], orientation="h", width=.62,
                                    marker_color=_color(label), name=label, showlegend=False), row=1, col=col)
        figure.update_xaxes(title_text=title, row=1, col=col)
        figure.update_yaxes(tickvals=positions, ticktext=modules.index, range=[len(positions) - .5, -.5], row=1, col=col)
    figure.update_layout(height=max(430, len(modules) * 28 + 145), title="WGCNA module overview", showlegend=False)
    return figure
