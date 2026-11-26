"""Rooted cluster trees and projection of cells onto inferred branch segments."""

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist


def infer_branches(data, embedding, cluster_key, root, *, dimensions=2, max_edge=0):
    coordinates = np.asarray(data.obsm[embedding], dtype=float)[:, :dimensions]
    clusters = data.obs[cluster_key].astype("string")
    keep = data.cell_keep_mask() & clusters.notna().to_numpy() & np.isfinite(coordinates).all(axis=1)
    rows = np.flatnonzero(keep)
    x = coordinates[rows]
    codes, names = pd.factorize(clusters.iloc[rows], sort=True)
    if len(names) < 2 or root not in names:
        raise ValueError("轨迹推断需要至少两个有效聚类和一个有效根聚类。")
    centers = np.stack([np.median(x[codes == i], axis=0) for i in range(len(names))])
    i, j = np.triu_indices(len(names), 1)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(names)))
    graph.add_weighted_edges_from((int(a), int(b), float(d)) for a, b, d in zip(i, j, pdist(centers))
                                  if max_edge == 0 or d <= max_edge)
    tree = nx.minimum_spanning_tree(graph)
    origin = names.get_loc(root)
    oriented = nx.bfs_tree(tree, origin, sort_neighbors=sorted)
    if not oriented.number_of_edges():
        raise ValueError("根聚类没有可连接的边。请调整最大连接距离。")
    distance = nx.single_source_dijkstra_path_length(tree, origin)
    length_total = max(distance.values())
    if length_total <= 0:
        raise ValueError("有效聚类中心重合，无法推断轨迹。")

    paths = {}
    group = {}
    next_label = 1
    junctions = [node for node in oriented if oriented.out_degree(node) > 1]
    for parent, child in oriented.edges():
        if parent != origin and oriented.out_degree(parent) == 1:
            label = group[parent]
        elif parent == origin and oriented.out_degree(origin) == 1 and junctions:
            label = "Trunk"
        else:
            label = f"Branch {next_label}"
            next_label += 1
        group[child] = label
        paths.setdefault(label, []).append((parent, child))

    residual = np.full(len(rows), np.inf)
    time = np.full(len(rows), np.nan)
    labels = np.full(len(rows), "", dtype=object)
    for label, edges in paths.items():
        for parent, child in edges:
            candidates = np.flatnonzero((codes == parent) | (codes == child))
            direction = centers[child] - centers[parent]
            length = np.linalg.norm(direction)
            delta = x[candidates] - centers[parent]
            fraction = np.clip(delta @ direction / length**2, 0, 1) if length else np.zeros(len(delta))
            error = np.linalg.norm(delta - fraction[:, None] * direction, axis=1)
            better = error < residual[candidates]
            chosen = candidates[better]
            residual[chosen], labels[chosen] = error[better], label
            time[chosen] = (distance[parent] + length * fraction[better]) / length_total
    return {
        "embedding": embedding, "cluster_key": cluster_key, "root": str(root), "max_edge": float(max_edge),
        "dimensions": int(dimensions),
        "centers": centers, "node_labels": names.to_numpy(dtype=str), "root_index": int(origin),
        "junctions": np.asarray(junctions, dtype=int),
        "paths": {label: np.asarray(edges, dtype=int) for label, edges in paths.items()},
        "cells": pd.DataFrame({"branch": pd.Categorical(np.where(labels != "", labels, None)),
                               "pseudotime": time}, index=data.obs_names[rows]),
    }


def store_branches(data, result, column):
    cells = result["cells"].reindex(data.obs_names)
    data.obs[column] = cells.branch
    data.obs[f"{column}_pseudotime"] = cells.pseudotime
    data.uns.setdefault("trajectory_branch_keys", [])
    data.uns["trajectory_branch_keys"] = list(dict.fromkeys([*data.uns["trajectory_branch_keys"], column]))
    data.uns["trajectory_inference"] = dict(result, branch_key=column)
