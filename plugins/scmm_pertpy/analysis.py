"""Prepare active SCMM cells for condition- and cell-level analyses."""

import numpy as np
import pandas as pd

from .runtime import run_analysis


METRICS = (
    "edistance",
    "euclidean",
    "mean_absolute_error",
    "mse",
    "cosine_distance",
    "pearson_distance",
    "spearman_distance",
    "mmd",
)


def _matrix(data, group, selected, rep, cap, seed):
    labels = data.obs[group].astype("string")
    include = data.cell_keep_mask() & labels.isin(selected).to_numpy()
    rows = np.flatnonzero(include)
    if rep is None:
        features = data.feature_keep_mask()
        names = data.var_names[features].tolist()
    else:
        source = data.obsm[rep]
        names = [f"{rep}:{i + 1}" for i in range(source.shape[1])]
    if not names:
        raise ValueError("Select an input with at least one active feature or embedding dimension.")

    def take(positions):
        if rep is None:
            block = data.X[positions][:, features]
        else:
            block = source.iloc[positions] if isinstance(source, pd.DataFrame) else source[positions]
        return block.toarray() if hasattr(block, "toarray") else np.asarray(block)

    groups = labels.iloc[rows].to_numpy(dtype=str)
    if cap:
        rng = np.random.default_rng(seed)
        chosen = []
        for name in selected:
            candidates = rng.permutation(rows[groups == name])
            remaining = cap
            for offset in range(0, len(candidates), cap):
                subset = candidates[offset : offset + cap]
                valid = subset[np.isfinite(take(subset)).all(axis=1)][:remaining]
                chosen.extend(valid)
                remaining -= len(valid)
                if not remaining:
                    break
        rows = np.sort(chosen).astype(int)
        groups = labels.iloc[rows].to_numpy(dtype=str)
    matrix = take(rows)
    finite = np.isfinite(matrix).all(axis=1)
    for name in selected:
        if not np.any(finite & (groups == name)):
            raise ValueError(f"No cells with finite input for condition {name!r}.")
    return matrix[finite].astype(float, copy=False), groups[finite], rows[finite], names


def _observations(data, group, selected, rep, cap, unit, seed, *, inference):
    matrix, groups, rows, features = _matrix(data, group, selected, rep, 0 if unit else cap, seed)
    cells = pd.Series(groups).value_counts().reindex(selected)
    if unit is not None:
        units = data.obs[unit].iloc[rows]
        if units.isna().any():
            raise ValueError("All included cells need a replicate ID.")
        counts = pd.MultiIndex.from_arrays([groups, units.astype(str)], names=["condition", "replicate"])
        pooled = pd.DataFrame(matrix, index=counts).groupby(level=[0, 1], sort=False).mean()
        if inference and pooled.index.get_level_values("replicate").duplicated().any():
            raise ValueError(
                "For an unpaired distance test, use replicate IDs unique to each condition. Shared IDs can be analyzed descriptively."
            )
        groups = pooled.index.get_level_values("condition").to_numpy(dtype=str)
        matrix = pooled.to_numpy()
    counts = cells.rename("cells").to_frame()
    counts["observations"] = pd.Series(groups).value_counts().reindex(selected)
    return matrix, groups, features, counts


def calculate(
    data,
    group,
    selected,
    control,
    rep,
    metric,
    cap,
    permutations,
    seed,
    progress,
    *,
    unit=None,
    bootstrap=0,
    cell_metric="euclidean",
):
    x, groups, features, counts = _observations(
        data, group, selected, rep, cap, unit, seed, inference=bool(permutations)
    )
    if (bootstrap or permutations) and counts["observations"].min() < 2:
        raise ValueError("Bootstrap and permutation testing require at least two observations per condition.")
    progress(0.15, "准备 Pertpy 输入")
    result = run_analysis(
        "distance",
        {"matrix": x, "groups": groups},
        progress,
        conditions=list(selected),
        metric=metric,
        control=control,
        permutations=permutations,
        bootstrap=bootstrap,
        cell_metric=cell_metric,
        seed=seed,
    )
    signatures = result["signatures"]
    signatures.columns = features
    return (result["distances"], result.get("tests"), counts, result.get("bootstrap_sd"), signatures)


def perturbation_space(
    data,
    group,
    selected,
    control,
    rep,
    progress,
    *,
    method,
    statistic,
    metric,
    center,
    scale,
    unit,
    cap,
    seed,
):
    x, groups, features, counts = _observations(data, group, selected, rep, cap, unit, seed, inference=False)
    progress(0.15, "准备 Pertpy 输入")
    result = run_analysis(
        "space",
        {"matrix": x, "groups": groups},
        progress,
        conditions=list(selected),
        control=control,
        method=method,
        statistic=statistic,
        metric=metric,
        center=center,
        scale=scale,
        seed=seed,
    )
    if method != "DistanceSpace":
        result["profile"].columns = features
    result["counts"] = counts
    return result


def cell_space(
    data,
    group,
    selected,
    control,
    rep,
    progress,
    *,
    batch,
    method,
    dimensions,
    scale,
    umap_neighbors,
    min_dist,
    seed,
):
    x, groups, rows, _ = _matrix(data, group, selected, rep, 0, seed)
    strata = np.full(len(rows), "all")
    if batch is not None:
        batches = data.obs[batch].iloc[rows]
        if batches.isna().any():
            raise ValueError("All cells included in the latent space need a matching stratum.")
        strata = batches.astype(str).to_numpy(dtype=str)
    no_control = set(strata) - set(strata[groups == control])
    if no_control:
        raise ValueError(
            "Select strata containing control cells. Missing controls in: " + ", ".join(sorted(no_control))
        )
    progress(0.15, "准备 Pertpy 输入")
    result = run_analysis(
        "latent",
        {"matrix": x, "groups": groups, "strata": strata},
        progress,
        conditions=list(selected),
        control=control,
        method=method,
        dimensions=dimensions,
        scale=scale,
        umap_neighbors=umap_neighbors,
        min_dist=min_dist,
        seed=seed,
    )
    coordinates = result["coordinates"]
    prefix = {"LDA": "LD", "PCA": "PC", "UMAP": "UMAP"}[method]
    axes = [f"{prefix}{i + 1}" for i in range(coordinates.shape[1])]
    if len(axes) == 1:
        coordinates = np.column_stack([coordinates, np.zeros(len(coordinates))])
        axes.append("constant")
    return pd.DataFrame(coordinates, index=data.obs_names[rows], columns=axes)


def store_cell_space(data, coordinates, key, metadata):
    key = key.strip()
    if not key or "/" in key:
        raise ValueError("Use a nonempty obsm key without slashes.")
    if not key.startswith("X_"):
        key = "X_" + key
    candidate, suffix = key, 2
    while candidate in data.obsm:
        candidate = f"{key}_{suffix}"
        suffix += 1
    data.obsm[candidate] = coordinates.reindex(data.obs_names).to_numpy()
    data.uns.setdefault("pertpy_cell_spaces", {})[candidate] = {
        **{k: v for k, v in metadata.items() if v is not None},
        "dimensions": list(coordinates.columns),
        "cells": len(coordinates),
    }
    return candidate


def similarity_matrix(distances, signatures, method, bandwidth=None):
    if method == "distance":
        d = distances.to_numpy().clip(min=0)
        positive = d[d > 0]
        width = bandwidth if bandwidth else (float(np.median(positive)) if positive.size else 1.0)
        scores = np.exp(-0.5 * (d / width) ** 2)
        return pd.DataFrame(scores, index=distances.index, columns=distances.columns), width
    signatures = signatures.loc[signatures.abs().max(axis=1) > 0]
    if method != "cosine":
        return signatures.T.corr(method=method, min_periods=2), None
    from sklearn.metrics.pairwise import cosine_similarity

    scores = cosine_similarity(signatures) if len(signatures) else np.empty((0, 0))
    return pd.DataFrame(scores, index=signatures.index, columns=signatures.index), None
