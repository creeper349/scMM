"""Pertpy condition representations and control-relative cell coordinates."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _pcoa(distances):
    squared = distances**2
    centered = squared - squared.mean(axis=0) - squared.mean(axis=1, keepdims=True) + squared.mean()
    values, vectors = np.linalg.eigh(-0.5 * centered)
    order = np.argsort(values)[::-1]
    positive = order[values[order] > np.finfo(float).eps * max(abs(values).max(), 1.0) * len(values)]
    plot_dims = positive[:2]
    return vectors[:, plot_dims] * np.sqrt(values[plot_dims])


def condition_space(data, pertpy, options):
    method = options["method"]
    conditions = options["conditions"]
    if method == "DistanceSpace":
        result = pertpy.tl.DistanceSpace().compute(
            data,
            target_col="condition",
            metric=options["metric"],
            embedding_key="input",
            groups=conditions,
            n_jobs=1,
        )
    elif method == "CentroidSpace":
        result = pertpy.tl.CentroidSpace().compute(
            data, target_col="condition", embedding_key="input", keep_obs=False
        )
    else:
        result = pertpy.tl.PseudobulkSpace().compute(data, target_col="condition", mode=options["statistic"])
    profile = pd.DataFrame(np.asarray(result.X, dtype=float), index=result.obs["condition"].astype(str))
    if method == "DistanceSpace":
        profile.columns = result.var_names
        profile = profile.loc[conditions, conditions]
        matrix = profile.to_numpy()
        if not np.isfinite(matrix).all() or (matrix < -1e-10).any():
            raise ValueError("PCoA requires finite, nonnegative distances. Choose another metric.")
        distances = profile
        coords = _pcoa(matrix.clip(min=0))
    else:
        profile = profile.loc[conditions]
        if options["center"]:
            profile = profile.sub(profile.loc[options["control"]], axis=1)
        matrix = profile.to_numpy()
        geometry = StandardScaler().fit_transform(matrix) if options["scale"] else matrix
        distances = pd.DataFrame(squareform(pdist(geometry)), index=conditions, columns=conditions)
        coords = PCA(n_components=min(2, len(conditions) - 1, geometry.shape[1])).fit_transform(geometry)
    axes = ["PCoA1", "PCoA2"] if method == "DistanceSpace" else ["PC1", "PC2"]
    if coords.shape[1] < 2:
        coords = np.pad(coords, [(0, 0), (0, 2 - coords.shape[1])])
    return {
        "profile": profile,
        "space_distances": distances,
        "condition_coordinates": pd.DataFrame(coords, index=conditions, columns=axes),
    }


def latent_space(data, pertpy, options):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    pertpy.tl.Mixscape().perturbation_signature(
        data, "condition", options["control"], ref_selection_mode="split_by", split_by="stratum"
    )
    signatures = -np.asarray(data.layers["X_pert"])
    if not np.isfinite(signatures).all() or not np.any(np.ptp(signatures, axis=0)):
        raise ValueError(
            "The control-relative signatures need finite values and at least one varying feature."
        )
    values = StandardScaler().fit_transform(signatures) if options["scale"] else signatures
    method, dimensions = options["method"], options["dimensions"]
    if method == "LDA":
        from collections import Counter

        labels = data.obs["condition"].astype(str).to_numpy()
        if min(Counter(labels).values()) < 2:
            raise ValueError("LDA requires at least two cells per perturbation condition.")
        limit = min(dimensions, len(options["conditions"]) - 1, values.shape[1])
        coordinates = LinearDiscriminantAnalysis(n_components=limit).fit_transform(values, labels)
    elif method == "UMAP":
        from umap import UMAP

        if len(values) < 4:
            raise ValueError("UMAP requires at least four cells. Use PCA for smaller datasets.")
        if values.shape[1] > 50 and len(values) > 50:
            values = PCA(n_components=50, random_state=options["seed"]).fit_transform(values)
        coordinates = UMAP(
            n_components=min(dimensions, len(values) - 1),
            n_neighbors=min(options["umap_neighbors"], len(values) - 1),
            min_dist=options["min_dist"],
            random_state=options["seed"],
            n_jobs=1,
            init="random",
        ).fit_transform(values)
    else:
        limit = min(dimensions, len(values) - 1, values.shape[1])
        coordinates = PCA(n_components=limit, random_state=options["seed"]).fit_transform(values)
    if not np.isfinite(coordinates).all() or coordinates.shape[1] == 0:
        raise ValueError(
            "No finite latent coordinates could be estimated. Try PCA or check the input features."
        )
    return coordinates
