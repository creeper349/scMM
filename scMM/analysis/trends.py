"""Feature profiles along a numeric cell annotation."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans


def numeric_coordinate(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return (series - series.min()).dt.total_seconds() / 3600
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds() / 3600
    return pd.to_numeric(series, errors="coerce")


def trend_data(data, axis, features, *, cell_mask=None):
    coordinate = numeric_coordinate(data.obs[axis]).to_numpy(dtype=float, na_value=np.nan)
    keep = data.cell_keep_mask() & np.isfinite(coordinate)
    if cell_mask is not None:
        keep &= cell_mask
    if len(np.unique(coordinate[keep])) < 2 or not len(features):
        raise ValueError("Select a varying numeric axis and at least one active feature.")
    cols = data.var_names.get_indexer(features)
    if (cols < 0).any() or not data.feature_keep_mask()[cols].all():
        raise ValueError("Selected features must be present and active.")
    values = data.X[keep][:, cols]
    if hasattr(values, "toarray"):
        values = values.toarray()
    return coordinate[keep], pd.DataFrame(values, index=data.obs_names[keep], columns=features).replace(
        [np.inf, -np.inf], np.nan
    )


def profiles(coordinate, values, bins=20, spacing="quantile", statistic="median"):
    if len(np.unique(coordinate)) <= bins:
        groups = coordinate
    elif spacing == "quantile":
        groups = pd.qcut(coordinate, bins, labels=False, duplicates="drop")
    else:
        groups = pd.cut(coordinate, bins, labels=False)
    pooled = values.groupby(groups, sort=True).agg(statistic)
    pooled.index = pd.Series(coordinate).groupby(groups, sort=True).mean().to_numpy()
    result = pooled.groupby(level=0).mean().T
    result.attrs["trend_bounds"] = (float(np.min(coordinate)), float(np.max(coordinate)))
    return result


def trend_line(summary, start, stop):
    """Extend the outer estimates to the feature's observed endpoints."""
    valid = np.flatnonzero(np.isfinite(summary))
    if not len(valid):
        return summary.iloc[:0]
    section = summary.iloc[valid[0]:valid[-1] + 1]
    centers = np.clip(section.index.to_numpy(dtype=float), start, stop)
    line = pd.Series(section.to_numpy(), index=centers)
    if not line.index.is_unique:
        line = line.groupby(level=0, sort=False).mean()
    if start < line.index[0]:
        line.loc[start] = line.iloc[0]
    if stop > line.index.max():
        line.loc[stop] = line.loc[line.index.max()]
    return line.sort_index()


def cluster_trends(
    profile, method, metric, *, n_clusters=4, standardize=True, seed=42, neighbors=12, resolution=1.0
):
    valid = profile.notna().all(axis=1) & profile.max(axis=1).gt(profile.min(axis=1))
    curves = profile.loc[valid].astype(float)
    if len(curves) < 2:
        raise ValueError("At least two varying and complete feature profiles are required.")
    if standardize:
        curves = curves.sub(curves.mean(axis=1), axis=0).div(curves.std(axis=1, ddof=0), axis=0)
    if method == "kmeans" and metric != "euclidean":
        raise ValueError("This algorithm uses Euclidean distance.")
    if method == "kmeans":
        labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(curves)
    elif method in {"leiden", "louvain"}:
        from scMM.plot.engine import PlotEngine

        labels = PlotEngine._community_labels(
            curves.to_numpy(),
            method=method,
            metric=metric,
            n_neighbors=neighbors,
            resolution=resolution,
            random_state=seed,
        )
    else:
        if not 1 <= n_clusters <= len(curves):
            raise ValueError("Cluster count exceeds the number of eligible feature trends.")
        tree = linkage(pdist(curves, metric=metric), method=method)
        labels = cut_tree(tree, n_clusters=n_clusters).ravel()
    curves.attrs.update(profile.attrs)
    return curves, pd.Series(labels + 1, index=curves.index, name="trend_cluster")


def contour_density(x, y, gridsize, bandwidth=1.2):
    from scipy.ndimage import gaussian_filter

    counts, xx, yy = np.histogram2d(x, y, bins=gridsize)
    pad = max(4, int(np.ceil(4 * bandwidth)))
    positions = np.arange(-pad, gridsize + pad) + .5
    density = gaussian_filter(np.pad(counts.T, pad), bandwidth, mode="constant")
    return xx[0] + positions * (xx[1] - xx[0]), yy[0] + positions * (yy[1] - yy[0]), density


def feature_figure(
    time,
    values,
    profile,
    *,
    axis,
    style,
    colors=None,
    color_label="",
    color="#336699",
    cmap="viridis",
    gridsize=35,
    width=8,
    height=3.3,
    point_size=12,
    point_color=None,
    line_width=2.2,
    contour_filled=True,
    contour_points=True,
):
    from matplotlib.figure import Figure
    from scMM.plot.density import matplotlib_density

    fig = Figure(figsize=(width, height * len(values.columns)), layout="constrained")
    for ax, name in zip(fig.subplots(len(values.columns), squeeze=False).flat, values):
        keep = np.isfinite(values[name])
        x, y = time[keep], values.loc[keep, name]
        if not len(y):
            ax.set_title(str(name))
            continue
        if style in {"Hexbin", "Contour"}:
            matplotlib_density(ax, x, y, style=style, gridsize=gridsize, cmap=cmap, filled=contour_filled)
            if style == "Contour" and contour_points:
                ax.scatter(x, y, s=point_size, color=point_color or color, alpha=.55)
        elif colors is None:
            ax.scatter(x, y, s=point_size, color=point_color or color, alpha=0.55)
        elif pd.api.types.is_numeric_dtype(colors):
            image = ax.scatter(
                x,
                y,
                c=colors[keep].to_numpy(dtype=float, na_value=np.nan),
                s=point_size,
                cmap=cmap,
                alpha=0.7,
            )
            fig.colorbar(image, ax=ax, label=color_label)
        else:
            from matplotlib import colormaps

            groups = colors[keep].astype("string").fillna("NA")
            palette = colormaps[cmap].resampled(groups.nunique())
            for i, group in enumerate(groups.unique()):
                mask = groups.eq(group).to_numpy(dtype=bool)
                ax.scatter(x[mask], y[mask], s=point_size, color=palette(i), alpha=0.7, label=str(group))
            ax.legend(title=color_label, bbox_to_anchor=(1, 1), loc="upper left")
        line = trend_line(profile.loc[name], x.min(), x.max())
        ax.plot(line.index, line, color=color, lw=line_width, marker="o" if len(line) == 1 else None)
        ax.set(xlabel=axis, ylabel="Intensity", title=str(name))
    return fig
