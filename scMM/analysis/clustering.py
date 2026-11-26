"""Clustering diagnostics and one-parameter sensitivity analysis."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, completeness_score,
    davies_bouldin_score, homogeneity_score, silhouette_samples,
)


def _cluster_labels(labels):
    labels = np.asarray(labels, dtype=str)
    return np.where(labels == "-1.0", "-1", labels)


def _internal_metrics(matrix, labels, seed):
    labels = _cluster_labels(labels)
    assigned = labels != "-1"
    counts = pd.Series(labels[assigned]).value_counts()
    metrics = {"n_cells": len(labels), "n_clusters": len(counts), "n_noise": int((~assigned).sum()),
               "coverage": float(assigned.mean()), "min_cluster_size": int(counts.min()) if len(counts) else 0}
    # Choose cells before removing noise so parameter settings share the same sampling frame.
    sample = np.flatnonzero(assigned)
    if len(labels) > 3000:
        sample = np.random.default_rng(seed).choice(len(labels), 3000, replace=False)
        sample = sample[assigned[sample]]
    silhouettes = pd.DataFrame(columns=["cluster", "silhouette"])
    if 1 < len(np.unique(labels[sample])) < len(sample):
        scores = silhouette_samples(matrix[sample], labels[sample])
        silhouettes = pd.DataFrame({"cluster": labels[sample], "silhouette": scores})
        metrics.update(silhouette=float(scores.mean()), negative_fraction=float((scores < 0).mean()))
    if 1 < len(counts) < assigned.sum():
        x, y = (matrix, labels) if assigned.all() else (matrix[assigned], labels[assigned])
        metrics.update(calinski_harabasz=float(calinski_harabasz_score(x, y)),
                       davies_bouldin=float(davies_bouldin_score(x, y)))
    return metrics, silhouettes


def internal_metrics(matrix, labels, *, seed=42):
    return _internal_metrics(matrix, labels, seed)[0]


def _cluster_recovery(original, refitted):
    """Best Jaccard overlap for each observed original cluster, including losses to noise."""
    a, b = pd.Series(original), pd.Series(refitted)
    sizes_a, sizes_b = a[a != "-1"].value_counts(), b[b != "-1"].value_counts()
    pairs = pd.DataFrame({"a": a, "b": b}).loc[(a != "-1") & (b != "-1")]
    overlap = pairs.value_counts().rename("intersection").reset_index()
    union = overlap.a.map(sizes_a) + overlap.b.map(sizes_b) - overlap.intersection
    best = (overlap.intersection / union).groupby(overlap.a).max()
    return best.reindex(sizes_a.index, fill_value=0.)


def evaluate_clustering(matrix, labels, *, reference=None, fit=None, repeats=10,
                        fraction=.8, seed=42, min_fit_cells=2, progress=None, cluster_details=True,
                        reference_limit=None):
    labels = np.asarray(labels)
    valid = pd.notna(labels) & np.isfinite(matrix).all(axis=1)
    matrix = matrix if valid.all() else matrix[valid]
    labels = _cluster_labels(labels[valid])
    if len(labels) < 2:
        raise ValueError("Clustering evaluation requires two or more cells with valid labels and inputs.")
    metrics, silhouettes = _internal_metrics(matrix, labels, seed)
    clustered = labels != "-1"
    counts = pd.Series(labels).value_counts().rename_axis("cluster").reset_index(name="cells")
    if cluster_details and not silhouettes.empty:
        groups = silhouettes.groupby("cluster")["silhouette"]
        counts = counts.join(groups.mean().rename("silhouette"), on="cluster").join(
            groups.agg(lambda values: (values < 0).mean()).rename("negative_fraction"), on="cluster")
    comparison = None
    if reference is not None:
        reference = np.asarray(reference)[valid]
        overlap = pd.notna(reference) & clustered & (_cluster_labels(reference) != "-1")
        truth, predicted = reference[overlap].astype(str), labels[overlap]
        metrics["reference_cells"] = len(truth)
        n_classes = len(np.unique(truth))
        if cluster_details and 0 < n_classes < len(truth):
            groups, classes = pd.Series(predicted, name="cluster"), pd.Series(truth, name="reference")
            totals = groups.value_counts()
            if reference_limit and max(len(totals), n_classes) > reference_limit:
                rows, cols = totals.head(reference_limit), classes.value_counts().head(reference_limit)
                keep = groups.isin(rows.index) & classes.isin(cols.index)
                comparison = pd.crosstab(groups[keep], classes[keep]).reindex(index=rows.index, columns=cols.index, fill_value=0)
                comparison.attrs["row_totals"] = rows.to_dict()
            else:
                comparison = pd.crosstab(groups, classes)
        if 1 < n_classes < len(truth):
            metrics.update(adjusted_rand_index=float(adjusted_rand_score(truth, predicted)),
                           homogeneity=float(homogeneity_score(truth, predicted)),
                           completeness=float(completeness_score(truth, predicted)))
    records, recoveries = [], []
    count = min(len(labels) - 1, int(np.ceil(fraction * len(labels))))
    if fit is not None and repeats and metrics["n_clusters"] > 1 and count >= min_fit_cells:
        rng = np.random.default_rng(seed)
        for index in range(repeats):
            if progress is not None:
                progress(.15 + .8 * index / repeats, f"聚类稳健性 {index + 1}/{repeats}")
            chosen = np.sort(rng.choice(len(labels), count, replace=False))
            fitted = _cluster_labels(fit(matrix[chosen], int(rng.integers(2_147_483_647))))
            if cluster_details:
                recoveries.append(_cluster_recovery(labels[chosen], fitted))
            shared = clustered[chosen] & (fitted != "-1")
            a, b = labels[chosen][shared], fitted[shared]
            ari = np.nan
            if 1 < len(np.unique(a)) < len(a) and 1 < len(np.unique(b)) < len(b):
                ari = adjusted_rand_score(a, b)
            records.append((index + 1, ari, shared.mean()))
    stability = pd.DataFrame(records, columns=["repeat", "ari", "overlap"])
    if records:
        scores = stability.ari.dropna()
        metrics.update(stability_valid=len(scores), stability_overlap=float(stability.overlap.mean()))
        if len(scores):
            metrics.update(stability_mean=float(scores.mean()), stability_sd=float(scores.std(ddof=0)))
    if recoveries:
        per_cluster = pd.concat(recoveries, axis=1)
        counts = counts.join(per_cluster.mean(axis=1).rename("recovery"), on="cluster").join(
            per_cluster.count(axis=1).rename("recovery_repeats"), on="cluster")
    return metrics, counts, silhouettes, comparison, stability


SWEEP_DEFAULTS = {
    "kmeans": {"n_clusters": 8},
    "agglomerative": {"n_clusters": 2},
    "hierarchical": {"n_clusters": 2},
    "dbscan": {"eps": .5, "min_samples": 5},
    "leiden": {"resolution": 1., "n_neighbors": 15},
    "louvain": {"resolution": 1., "n_neighbors": 15},
}


def suggested_values(parameter, current, n_cells):
    if parameter == "n_clusters":
        step = max(1, round(current / 4))
        return sorted({current, *(v for i in (-2, -1, 1, 2)
                                  if 2 <= (v := current + i * step) < n_cells)})
    values = [current * factor for factor in (.5, .75, 1., 1.5, 2.)]
    if parameter in {"min_samples", "n_neighbors"}:
        return sorted({current, *(min(max(1, n_cells - 1), max(1, round(v))) for v in values)})
    return sorted({current, *(float(f"{v:.6g}") for v in values)})


def parse_values(text, parameter, current):
    integral = parameter in {"n_clusters", "n_neighbors", "min_samples"}
    try:
        values = [float(part.strip()) for part in text.replace("，", ",").split(",")]
    except ValueError:
        raise ValueError("候选值请用逗号分隔，每项填写一个数值。") from None
    if any(not np.isfinite(v) or v <= 0 or (integral and not v.is_integer()) for v in values):
        raise ValueError("候选值须为正数，计数参数须为正整数。")
    values = sorted({current, *(int(v) if integral else v for v in values)})
    if not 2 <= len(values) <= 15:
        raise ValueError("含当前值在内，请选择 2 至 15 个不同的候选值。")
    return values


@dataclass
class ParameterScan:
    table: pd.DataFrame
    labels: dict
    positions: np.ndarray


def scan_parameters(matrix, labels, *, positions, parameter, values, parameters, fit,
                    fit_seed, reference=None, repeats=5, fraction=.8, seed=42, progress=None):
    """Refit every setting, including the baseline, on exactly the same eligible cells."""
    valid = pd.notna(labels) & np.isfinite(matrix).all(axis=1)
    matrix = matrix if valid.all() else matrix[valid]
    if len(matrix) < 2:
        raise ValueError("Clustering evaluation requires two or more cells with valid labels and inputs.")
    reference = None if reference is None else np.asarray(reference)[valid]
    rows, assignments = [], {}
    for index, value in enumerate(values):
        settings = {**parameters, parameter: value}
        def report(fraction_done, message):
            if progress is not None:
                progress((index + fraction_done) / len(values), f"{parameter}={value:g} · {message}")

        def refit(x, random_state):
            return fit(x, random_state, settings)

        report(0, "聚类")
        row = {"value": value, "error": ""}
        try:
            fitted = refit(matrix, fit_seed)
            metrics, *_ = evaluate_clustering(
                matrix, fitted, reference=reference, fit=refit, repeats=repeats, fraction=fraction,
                seed=seed, min_fit_cells=settings.get("n_clusters") or 2, progress=report, cluster_details=False)
            row.update(metrics)
            assignments[value] = pd.Categorical(fitted)
        except ValueError as exc:
            row["error"] = str(exc)
        rows.append(row)
    return ParameterScan(pd.DataFrame(rows).set_index("value"), assignments, np.asarray(positions)[valid])


def preferred_value(table, objective, min_coverage, current, repeats):
    """Use a single stated objective with coverage and partition-validity constraints."""
    if objective not in table or "coverage" not in table:
        return None
    eligible = (table.error.eq("") & table.coverage.ge(min_coverage) & table.n_clusters.gt(1)
                & table.n_clusters.lt(table.n_cells - table.n_noise))
    if objective == "stability_mean":
        eligible &= table.stability_valid.eq(repeats) & table.stability_overlap.ge(min_coverage)
    scores = table.loc[eligible, objective].dropna()
    if scores.empty:
        return None
    best = scores.min() if objective == "davies_bouldin" else scores.max()
    return min(scores.index[np.isclose(scores, best, atol=1e-10, rtol=1e-9)], key=lambda v: abs(v - current))
