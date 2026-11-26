"""Weighted correlation networks for cell-level and pseudobulk metabolomics."""

import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform


def _standardize(values):
    centered = values - values.mean(axis=0)
    return centered / np.linalg.norm(centered, axis=0)


def _expression(data, rows, features, codes, n_samples, limit):
    groups = None
    if n_samples != len(rows):
        weights = 1 / np.bincount(codes)[codes]
        groups = sparse.csr_matrix((weights, (codes, np.arange(len(rows)))), shape=(n_samples, len(rows)))

    def read(columns):
        block = data.X[np.ix_(rows, columns)]
        if groups is not None:
            block = groups @ block
        return np.asarray(block.toarray() if sparse.issparse(block) else block, dtype=float)

    variances = np.empty(len(features))
    for start in range(0, len(features), 128):
        selection = slice(start, start + 128)
        block = read(features[selection])
        finite = np.isfinite(block).all(axis=0)
        block_variance = np.full(len(finite), -np.inf)
        block_variance[finite] = block[:, finite].var(axis=0)
        variances[selection] = block_variance
    usable = np.flatnonzero(np.isfinite(variances) & (variances > 0))
    ranked = usable[np.argsort(-variances[usable], kind="stable")[:limit]]
    selected = features[np.sort(ranked)]
    if len(selected) < 3:
        raise ValueError("WGCNA 至少需要 3 个完整且有变化的特征。")
    matrix = np.empty((n_samples, len(selected)))
    for start in range(0, len(selected), 128):
        matrix[:, start:start + 128] = read(selected[start:start + 128])
    return matrix, selected, len(usable)


def _correlation(matrix, method):
    values = stats.rankdata(matrix, axis=0) if method == "spearman" else matrix
    normalized = _standardize(values)
    return np.clip(normalized.T @ normalized, -1, 1)


def _similarity(correlation, network):
    if network == "signed":
        similarity = (1 + correlation) / 2
    elif network == "signed hybrid":
        similarity = np.maximum(correlation, 0)
    else:
        similarity = np.abs(correlation)
    np.fill_diagonal(similarity, 0)
    return similarity.astype(np.float32)


def _soft_threshold(similarity, powers):
    records = []
    for power in powers:
        degree = np.power(similarity, float(power)).sum(axis=0, dtype=float)
        counts, edges = np.histogram(degree, bins=10)
        occupied = counts > 0
        bins = np.searchsorted(edges[1:-1], degree, side="right")
        means = np.bincount(bins, weights=degree, minlength=len(counts))[occupied] / counts[occupied]
        valid = means > 0
        slope = fit = np.nan
        if np.count_nonzero(valid) >= 3 and np.ptp(counts[occupied][valid]) > 0:
            model = stats.linregress(np.log10(means[valid]), np.log10(counts[occupied][valid] / len(degree)))
            slope = float(model.slope)
            fit = float(-np.sign(slope) * model.rvalue ** 2)
        records.append((power, fit, slope, degree.mean()))
    return pd.DataFrame(records, columns=["power", "signed_r2", "slope", "mean_connectivity"])


def topological_overlap(adjacency):
    """Standard weighted TOM with the minimum connectivity denominator."""
    strength = adjacency.sum(axis=1)
    numerator = adjacency @ adjacency + adjacency
    denominator = np.minimum.outer(strength, strength) + 1 - adjacency
    np.divide(numerator, denominator, out=numerator, where=denominator > 0)
    np.clip(numerator, 0, 1, out=numerator)
    np.fill_diagonal(numerator, 1)
    return numerator


def _eigengenes(matrix, labels):
    scores, fractions = {}, {}
    for module in np.unique(labels[labels > 0]):
        members = matrix[:, labels == module]
        correlation = members.T @ members
        k = len(correlation) - 1
        eigenvalue, vector = linalg.eigh(correlation, subset_by_index=(k, k))
        score = members @ vector[:, 0]
        direction = np.dot(score, members.mean(axis=1))
        if direction == 0:
            direction = score[np.argmax(np.abs(score))]
        scores[int(module)] = score * (-1 if direction < 0 else 1)
        fractions[int(module)] = float(eigenvalue[0] / len(correlation))
    return scores, fractions


def _merge_modules(matrix, labels, height):
    while True:
        scores, fractions = _eigengenes(matrix, labels)
        if len(scores) < 2 or height <= 0:
            return labels, scores, fractions
        values = _standardize(np.column_stack(list(scores.values())))
        distance = np.clip(1 - values.T @ values, 0, 2)
        tree = linkage(squareform(distance, checks=False), method="average")
        merged = fcluster(tree, height, criterion="distance")
        if np.unique(merged).size == len(scores):
            return labels, scores, fractions
        previous = labels.copy()
        for old, new in zip(scores, merged):
            labels[previous == old] = new


def wgcna_feature_mask(data, feature_filter=None):
    keep = data.feature_keep_mask()
    if not feature_filter:
        return keep
    values = data.var[feature_filter["key"]].astype("string")
    selected = values.isin(feature_filter["values"])
    if feature_filter["include_missing"]:
        selected |= values.isna()
    return keep & selected.to_numpy(dtype=bool)


def _prepare(data, sample_key, top_features, method, report, feature_filter=None):
    cell_mask = data.cell_keep_mask()
    if sample_key:
        cell_mask &= data.obs[sample_key].notna().to_numpy()
    rows = np.flatnonzero(cell_mask)
    cells = data.obs_names[rows].astype(str)
    if sample_key:
        codes, sample_ids = pd.factorize(data.obs[sample_key].iloc[rows].astype(str), sort=False)
    else:
        codes, sample_ids = np.arange(len(rows)), cells
    sample_ids = pd.Index(sample_ids, dtype=str)
    if len(sample_ids) < 4:
        raise ValueError("WGCNA 至少需要 4 个有效分析单位。")
    features = np.flatnonzero(wgcna_feature_mask(data, feature_filter))
    universe = data.var_names[features].astype(str)
    report(.06, "WGCNA · Preparing feature intensities")
    raw, selected, usable = _expression(data, rows, features, codes, len(sample_ids), top_features)
    names = data.var_names[selected].astype(str)
    report(.22, "WGCNA · Computing feature correlations")
    return raw, _correlation(raw, method), names, cells, sample_ids, codes, universe, usable


def _power_diagnostic(similarity, powers, power, r2_target):
    powers = powers if powers is not None else (*range(1, 11), *range(12, 21, 2), 24, 30)
    candidates = {*powers, int(power)} if power else set(powers)
    diagnostic = _soft_threshold(similarity, sorted(candidates))
    suitable = diagnostic.loc[(diagnostic.slope < 0) & (diagnostic.signed_r2 >= r2_target), "power"]
    suggested = int(suitable.iloc[0]) if len(suitable) else 0
    return diagnostic, suggested


def scan_wgcna(data, *, sample_key, top_features, method, network, powers, r2_target, progress, feature_filter=None):
    prepared = _prepare(data, sample_key, top_features, method, progress, feature_filter)
    progress(.52, "WGCNA · Evaluating soft-threshold powers")
    return _power_diagnostic(_similarity(prepared[1], network), powers, 0, r2_target)


def run_wgcna(data, *, sample_key="", top_features=1000, method="pearson", network="signed",
              power=0, r2_target=.8, min_module_size=10, deep_split=2, merge_height=.25, powers=None,
              progress=None, feature_filter=None):
    from dynamicTreeCut import cutreeHybrid

    report = progress or (lambda *_: None)
    raw, correlation, names, cells, sample_ids, codes, universe, usable = _prepare(
        data, sample_key, top_features, method, report, feature_filter)
    similarity = _similarity(correlation, network)
    correlation = correlation.astype(np.float32)
    layer = str(data.uns.get("active_layer", "X"))
    report(.36, "WGCNA · Evaluating soft-threshold powers")
    diagnostic, suggested = _power_diagnostic(similarity, powers, power, r2_target)
    chosen = int(power or suggested or (6 if network == "unsigned" else 12))
    diagnostic["selected"] = diagnostic.power.eq(chosen)
    adjacency = np.power(similarity, float(chosen))
    del similarity
    report(.52, "WGCNA · Calculating topological overlap")
    tom = topological_overlap(adjacency)
    report(.67, "WGCNA · Cutting the feature dendrogram")
    dissimilarity = np.subtract(1., tom, dtype=float)
    distances = squareform(dissimilarity, checks=False)
    tree = linkage(distances, method="average")
    labels = np.zeros(len(names), dtype=int)
    if len(names) >= min_module_size and np.ptp(distances) > 1e-12:
        cut = cutreeHybrid(tree, dissimilarity, minClusterSize=min_module_size, deepSplit=deep_split, verbose=0)
        labels = np.asarray(cut["labels"] if isinstance(cut, dict) else cut, dtype=int)
    del dissimilarity, distances
    report(.84, "WGCNA · Merging modules and calculating eigengenes")
    standardized = _standardize(raw)
    del raw
    labels, scores, fractions = _merge_modules(standardized, labels, merge_height)
    modules = sorted(scores, key=lambda i: (-np.count_nonzero(labels == i), i))
    table = pd.DataFrame({"module": "grey", "kME": np.nan, "kWithin": np.nan}, index=names)
    eigengenes = pd.DataFrame(index=sample_ids)
    summary = []
    for index, module in enumerate(modules, 1):
        label = f"M{index}"
        members = np.flatnonzero(labels == module)
        score = scores[module]
        eigengenes[label] = score * np.sqrt(len(sample_ids) - 1)
        membership = np.clip(standardized[:, members].T @ _standardize(score), -1, 1)
        connectivity = adjacency[np.ix_(members, members)].sum(axis=0)
        table.loc[names[members], "module"] = label
        table.loc[names[members], "kME"] = membership
        table.loc[names[members], "kWithin"] = connectivity
        summary.append((label, len(members), fractions[module]))
    modules_table = pd.DataFrame(summary, columns=["module", "features", "PC1_fraction"]).set_index("module")
    report(.98, "WGCNA · Preparing results")
    return {
        "features": table, "modules": modules_table, "eigengenes": eigengenes, "diagnostics": diagnostic,
        "tom": tom, "correlation": correlation, "tree": tree, "order": leaves_list(tree), "cell_ids": cells.to_numpy(dtype=str),
        "sample_codes": codes, "feature_scope": universe.to_numpy(dtype=str),
        "parameters": dict(layer=layer, sample_key=sample_key, top_features=int(top_features), method=method,
                           network=network, power=chosen, requested_power=int(power), suggested_power=suggested,
                           r2_target=float(r2_target), min_module_size=int(min_module_size), deep_split=int(deep_split),
                           merge_height=float(merge_height), usable_features=int(usable),
                           feature_filter=feature_filter or {}),
    }


def save_wgcna(data, result):
    table = result["features"].reindex(data.var_names)
    data.var["wgcna_module"] = pd.Categorical(table.module)
    data.var["wgcna_kME"] = table.kME
    data.var["wgcna_kWithin"] = table.kWithin
    scores = result["eigengenes"]
    if not result["parameters"]["sample_key"] and len(scores.columns):
        data.obsm["X_wgcna"] = scores.reindex(data.obs_names).to_numpy()
    else:
        data.obsm.pop("X_wgcna", None)
    data.uns["wgcna"] = result


def module_trait_associations(data, result, keys):
    """Associate saved module scores with numeric traits or one-vs-rest categories."""
    scores = result["eigengenes"]
    codes = np.asarray(result["sample_codes"])
    obs = data.obs.reindex(result["cell_ids"])
    inferential = bool(result["parameters"]["sample_key"])
    traits = {}
    for key in keys:
        series = obs[key]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
            traits[key] = values.groupby(codes).mean().reindex(range(len(scores))).to_numpy(dtype=float, na_value=np.nan)
        else:
            values = series.astype("string")
            grouped = values.groupby(codes)
            pure = grouped.first().where(grouped.nunique().eq(1)).reindex(range(len(scores)))
            counts = pure.value_counts()
            eligible = counts.between(2, counts.sum() - 2)
            for level in counts.index[eligible]:
                traits[f"{key} = {level}"] = pure.eq(level).to_numpy(dtype=float, na_value=np.nan)
    records = []
    for trait, values in traits.items():
        mask = np.isfinite(values)
        x = values[mask]
        for module in scores:
            y = scores[module].to_numpy()[mask]
            n = len(x)
            r = p = np.nan
            if n >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
                test = stats.pearsonr(x, y)
                r = float(test.statistic)
                if inferential:
                    p = float(test.pvalue)
            records.append((module, trait, n, r, p))
    table = pd.DataFrame(records, columns=["module", "trait", "n", "r", "p"])
    table["FDR"] = np.nan
    valid = table.p.notna()
    if valid.any():
        table.loc[valid, "FDR"] = stats.false_discovery_control(table.loc[valid, "p"].to_numpy())
    return table
