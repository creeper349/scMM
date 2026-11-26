"""Calculate and store Palantir trajectory outputs."""

import numpy as np
import pandas as pd


def calculate(
    data,
    representation,
    root,
    neighbors,
    components,
    waypoints,
    seed,
    progress,
    *,
    terminals=None,
    alpha=0.0,
    exact_root=True,
    max_iterations=25,
):
    from palantir import core, utils
    from sklearn.decomposition import PCA

    keep = data.cell_keep_mask()
    if representation is None:
        matrix = data.X[keep][:, data.feature_keep_mask()]
        matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    else:
        matrix = np.asarray(data.obsm[representation])[keep]
    names = data.obs_names[keep]
    finite = np.isfinite(matrix).all(axis=1)
    matrix, names = matrix[finite], names[finite]
    if len(names) < 5 or root not in names:
        raise ValueError("Palantir requires at least five valid cells and a root with finite input values.")
    if terminals and any(cell not in names or cell == root for cell in terminals):
        raise ValueError("Each terminal must have finite input values and differ from the root.")
    if representation is None and matrix.shape[1] > 20:
        matrix = PCA(n_components=min(20, len(matrix) - 1), random_state=seed).fit_transform(matrix)
    neighbors = min(neighbors, len(names) - 1)
    components = min(components, len(names) - 2)
    progress(0.15, "Palantir 扩散映射")
    maps = utils.run_diffusion_maps(
        pd.DataFrame(matrix, index=names), knn=neighbors, n_components=components, alpha=alpha, seed=seed
    )
    multiscale = utils.determine_multiscale_space(maps, n_eigs=components)
    progress(0.5, "Palantir 伪时间与命运概率")
    result = core.run_palantir(
        multiscale,
        root,
        knn=neighbors,
        num_waypoints=min(len(names), max(components, waypoints)),
        seed=seed,
        n_jobs=1,
        use_early_cell_as_start=exact_root,
        max_iterations=max_iterations,
        terminal_states=terminals or None,
    )
    return result, maps["EigenVectors"]


def store_result(data, answer):
    result, diffusion = answer
    index = data.obs_names
    data.obs["palantir_pseudotime"] = result.pseudotime.reindex(index)
    data.obs["palantir_entropy"] = result.entropy.reindex(index)
    data.obsm["X_palantir_diffusion"] = diffusion.reindex(index).to_numpy()
    probabilities = result.branch_probs.reindex(index)
    data.obsm["palantir_fate_probabilities"] = probabilities.to_numpy()
    data.uns["palantir_fate_labels"] = probabilities.columns.astype(str).tolist()
    for i in data.uns.pop("palantir_trend_grids", {}):
        if f"palantir_trend_{i}" in data.varm:
            del data.varm[f"palantir_trend_{i}"]
    if "palantir_branch_masks" in data.obsm:
        del data.obsm["palantir_branch_masks"]
        old = data.obs.columns[data.obs.columns.str.fullmatch(r"palantir_branch_\d+")]
        data.obs.drop(columns=old, inplace=True)


def branch_analysis(data, features, branches, q, eps, length_scale, progress):
    from anndata import AnnData
    from palantir import presults

    names = list(data.uns["palantir_fate_labels"])
    obs = data.obs[["palantir_pseudotime"]]
    probabilities = np.asarray(data.obsm["palantir_fate_probabilities"])
    keep = data.cell_keep_mask() & np.isfinite(obs.iloc[:, 0]) & np.isfinite(probabilities).all(axis=1)
    matrix = data.X[keep.to_numpy()][:, data.var_names.get_indexer(features)]
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    if not len(matrix) or not np.isfinite(matrix).all():
        raise ValueError(
            "Branch analysis requires active cells with finite pseudotime, fates and intensities."
        )
    work = AnnData(matrix, obs=obs.loc[keep].copy(), var=pd.DataFrame(index=features))
    work.obsm["palantir_fate_probabilities"] = pd.DataFrame(
        probabilities[keep], index=work.obs_names, columns=names
    )
    progress(0.2, "Palantir 分支细胞筛选")
    masks = presults.select_branch_cells(work, q=q, eps=eps)
    mask_frame = pd.DataFrame(masks, index=work.obs_names, columns=names)
    trends = {}
    if features:
        eligible = [
            name for name in branches if work.obs.loc[mask_frame[name], "palantir_pseudotime"].nunique() >= 4
        ]
        if eligible:
            progress(0.5, "Palantir 分支特征趋势")
            results = presults.compute_gene_trends(work, lineages=eligible, ls=length_scale)
            trends = {name: result["trends"] for name, result in results.items()}
    return mask_frame, trends
