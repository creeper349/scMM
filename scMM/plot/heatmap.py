"""Color limits shared by interactive heatmaps and Matplotlib exports."""

import plotly.graph_objects as go


def colorbar_title(figure, trace_or_marker):
    scale = figure.layout[trace_or_marker.coloraxis] if trace_or_marker.coloraxis else trace_or_marker
    return scale.colorbar.title.text or ""


def heatmap_limits(figure, trace=None):
    trace = trace if trace is not None else next(t for t in figure.data if t.type == "heatmap")
    if trace.coloraxis:
        axis = figure.layout[trace.coloraxis]
        return axis.cmin, axis.cmax
    return trace.zmin, trace.zmax


def with_heatmap_limits(figure, vmin, vmax):
    if vmin is not None and vmax is not None and vmin >= vmax:
        raise ValueError("色标最小值应小于最大值。")
    result = go.Figure(figure)
    for trace in result.data:
        if trace.type == "heatmap":
            trace.update(zmin=vmin, zmax=vmax, zauto=vmin is None and vmax is None)
            if trace.coloraxis:
                result.layout[trace.coloraxis].update(cmin=vmin, cmax=vmax,
                                                     cauto=vmin is None and vmax is None)
    return result


def render_heatmap(figure, *, file_format="svg", width=8, height=6, dpi=300,
                   font_family="sans-serif", font_size=10, title="", xlabel="", ylabel="",
                   cmap="viridis", line_width=1.5, legend=True, label_size=10,
                   title_size=12, legend_size=9, xlim=None, ylim=None, **kwargs):
    import io

    import matplotlib as mpl
    import numpy as np
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    from .ticks import tidy_numeric_ticks

    trace = next(trace for trace in figure.data if trace.type == "heatmap")
    values = np.asarray(trace.z, float)
    tracks = figure.layout.meta["scmm_heatmap_tracks"]
    trees = {direction: [item for item in figure.data if isinstance(item.meta, dict)
                         and item.meta.get("scmm_dendrogram") == direction] for direction in ("row", "column")}
    xaxis = figure.layout["xaxis" + (trace.xaxis or "x")[1:]]
    yaxis = figure.layout["yaxis" + (trace.yaxis or "y")[1:]]
    with mpl.rc_context({"font.family": font_family, "font.size": font_size, "svg.fonttype": "none"}):
        canvas = Figure(figsize=(width, max(height, len(values) * font_size / 72 * 1.15 + 1.5)),
                        dpi=dpi, layout="constrained")
        heights = ([.18] if trees["column"] else []) + [.035] * len(tracks) + [1]
        widths = [.14 if trees["row"] else .005, 1, .035, .3]
        grid = canvas.add_gridspec(len(heights), 4, height_ratios=heights, width_ratios=widths,
                                   hspace=.025, wspace=.05)
        ax = canvas.add_subplot(grid[-1, 1])
        image = ax.imshow(values, cmap=cmap, aspect="auto", interpolation="nearest",
                          vmin=trace.zmin, vmax=trace.zmax)
        ax.set_xlim(xlim if xlim is not None else (-.5, values.shape[1] - .5))
        ax.set_ylim(ylim if ylim is not None else (len(values) - .5, -.5))
        if xaxis.showticklabels is not False:
            ax.set_xticks(np.arange(values.shape[1]), xaxis.ticktext, rotation=60, ha="right", fontsize=font_size)
        else:
            ax.set_xticks([])
            ax.xaxis.set_major_formatter(mpl.ticker.NullFormatter())
        if yaxis.showticklabels is not False:
            ax.set_yticks(np.arange(len(values)), yaxis.ticktext, fontsize=font_size)
            ax.yaxis.tick_right()
        else:
            ax.set_yticks([])
            ax.yaxis.set_major_formatter(mpl.ticker.NullFormatter())
        ax.set_xlabel(xlabel, fontsize=label_size)
        ax.set_ylabel(ylabel, fontsize=label_size)
        ax.set_xticks(np.arange(values.shape[1] + 1) - .5, minor=True)
        ax.set_yticks(np.arange(len(values) + 1) - .5, minor=True)
        ax.grid(which="minor", color="#999999", linewidth=line_width * .25)
        ax.tick_params(which="minor", length=0)
        if trace.texttemplate:
            for row, column in np.ndindex(values.shape):
                if np.isfinite(values[row, column]):
                    ax.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center", fontsize=label_size)

        for position, track in enumerate(tracks):
            strip = canvas.add_subplot(grid[int(bool(trees["column"])) + position, 1], sharex=ax)
            strip.imshow([track["values"]], cmap=ListedColormap(track["colors"]), aspect="auto",
                         interpolation="nearest", vmin=-.5, vmax=len(track["colors"]) - .5)
            strip.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
            strip.set_yticks([0], [track["name"]], fontsize=label_size)
            strip.yaxis.tick_right()
            strip.tick_params(axis="y", length=0)
            for spine in strip.spines.values():
                spine.set_linewidth(line_width * .4)

        if trees["column"]:
            top = canvas.add_subplot(grid[0, 1], sharex=ax)
            for branch in trees["column"]:
                top.plot(branch.x, branch.y, color="#444444", linewidth=line_width)
            top.set_axis_off()
        if trees["row"]:
            left = canvas.add_subplot(grid[-1, 0], sharey=ax)
            for branch in trees["row"]:
                left.plot(branch.x, branch.y, color="#444444", linewidth=line_width)
            left.invert_xaxis()
            left.set_axis_off()

        colorbar_axis = canvas.add_subplot(grid[-1, 2])
        colorbar = canvas.colorbar(image, cax=colorbar_axis, label=colorbar_title(figure, trace))
        colorbar.ax.tick_params(labelsize=font_size)
        colorbar_axis.xaxis.set_visible(False)
        if legend:
            legend_heights = [len(track["categories"]) + 2 for track in tracks]
            legend_space = max(1, canvas.get_figheight() * 72 / (legend_size * 1.7) - sum(legend_heights))
            legend_grid = grid[:, 3].subgridspec(len(tracks) + 1, 1, height_ratios=[*legend_heights, legend_space])
            for position, track in enumerate(tracks):
                legend_axis = canvas.add_subplot(legend_grid[position, 0])
                handles = [Patch(facecolor=color, label=category) for category, color in zip(track["categories"], track["colors"])]
                legend_axis.legend(handles=handles, title=track["name"], loc="upper left",
                                   fontsize=legend_size, title_fontsize=label_size, frameon=False)
                legend_axis.set_axis_off()
        canvas.suptitle(title or figure.layout.title.text or "", fontsize=title_size)
        tidy_numeric_ticks(canvas)
        output = io.BytesIO()
        canvas.savefig(output, format=file_format, dpi=dpi, bbox_inches="tight")
        return output.getvalue()
