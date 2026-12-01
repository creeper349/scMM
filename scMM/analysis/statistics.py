"""Focused tests for targeted features and numeric associations."""

import numpy as np
import pandas as pd
from scipy import stats


def differential_summary(result, *, fdr_limit=.05, log2fc_limit=1.):
    """Add fold change and explicit A-versus-B direction/significance columns."""
    summary = result.copy()
    log2fc = summary["log2_fold_change"].to_numpy(dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        fc = np.exp2(log2fc)
    valid = ~np.isnan(log2fc)
    if {"mean_a", "mean_b"} <= set(summary):
        valid &= (summary.mean_a.to_numpy() >= 0) & (summary.mean_b.to_numpy() >= 0)
    summary["FC"] = np.where(valid, fc, np.nan)
    summary["FDR"] = summary["fdr"]
    summary["direction"] = np.select([~valid, log2fc > 0, log2fc < 0], ["无法判定", "上调", "下调"], default="不变")
    tested = valid & np.isfinite(summary["FDR"].to_numpy())
    significant = tested & (summary["FDR"].to_numpy() <= fdr_limit) & (np.abs(log2fc) >= log2fc_limit) & (log2fc != 0)
    summary["regulation"] = np.select([~tested, significant & (log2fc > 0), significant & (log2fc < 0)],
                                      ["无法判定", "上调", "下调"], default="无显著变化")
    return summary


def compare_groups(samples, method):
    samples = [np.asarray(sample, dtype=float) for sample in samples]
    samples = [sample[np.isfinite(sample)] for sample in samples]
    if len(samples) < 2 or any(len(sample) == 0 for sample in samples):
        return np.nan, np.nan
    if method == "ANOVA":
        result = stats.f_oneway(*samples)
    elif method == "Kruskal-Wallis":
        if np.ptp(np.concatenate(samples)) == 0:
            return 0.0, 1.0
        result = stats.kruskal(*samples)
    elif method == "Welch":
        result = stats.ttest_ind(*samples[:2], equal_var=False)
    elif method == "Mann-Whitney":
        result = stats.mannwhitneyu(*samples[:2], alternative="two-sided")
    else:
        raise ValueError(f"Unknown test: {method}")
    return float(result.statistic), float(result.pvalue)


def forest_effects(matrix, groups, control, levels, *, confidence=.95, log_offset=None):
    """Differences of group means with Welch–Satterthwaite intervals."""
    values = matrix.replace([np.inf, -np.inf], np.nan)
    if log_offset is not None:
        if (values + log_offset <= 0).any().any():
            raise ValueError("取对数要求所有有效强度加偏移量后为正。")
        values = np.log2(values + log_offset)
    reference = values.loc[groups.eq(control)]
    rows = []
    for level in levels:
        case = values.loc[groups.eq(level)]
        difference = case.mean() - reference.mean()
        n, m = case.count(), reference.count()
        a, b = case.var() / n, reference.var() / m
        se2 = a + b
        degrees = se2**2 / (a**2 / (n - 1) + b**2 / (m - 1))
        margin = stats.t.ppf((1 + confidence) / 2, degrees) * np.sqrt(se2)
        rows.append(pd.DataFrame({"feature_id": values.columns, "group": level, "control": control,
                                  "effect": difference, "lower": difference - margin, "upper": difference + margin,
                                  "n_group": n, "n_control": m}))
    return pd.concat(rows, ignore_index=True)


def numeric_association(x, y, *, permutations=999, confidence=0.95, seed=42, log_x=False, log_y=False):
    """Fit OLS and test Pearson r on the selected axis scales."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    if log_x:
        keep &= x > 0
    if log_y:
        keep &= y > 0
    x, y = x[keep], y[keep]
    x = np.log10(x) if log_x else x
    y = np.log10(y) if log_y else y
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("相关分析需要至少 3 个有效观测，且两个变量均有变化。")
    fit = stats.linregress(x, y)
    centered_x, centered_y = x - x.mean(), y - y.mean()
    denominator = np.linalg.norm(centered_x) * np.linalg.norm(centered_y)
    observed = abs(np.dot(centered_x, centered_y) / denominator)
    rng = np.random.default_rng(seed)
    exceed = sum(
        abs(np.dot(centered_x, rng.permutation(centered_y)) / denominator)
        >= observed - 1e-12
        for _ in range(int(permutations))
    )
    grid = np.linspace(x.min(), x.max(), 200)
    prediction = fit.intercept + fit.slope * grid
    residual = y - (fit.intercept + fit.slope * x)
    standard_error = np.sqrt(np.sum(residual ** 2) / (len(x) - 2))
    margin = stats.t.ppf((1 + confidence) / 2, len(x) - 2) * standard_error * np.sqrt(
        1 / len(x) + (grid - x.mean()) ** 2 / np.sum(centered_x ** 2)
    )
    return {
        "points": pd.DataFrame({"x": x, "y": y}),
        "line": pd.DataFrame({"x": grid, "fit": prediction, "lower": prediction - margin, "upper": prediction + margin}),
        "n": len(x),
        "pearson_r": float(fit.rvalue),
        "r2": float(fit.rvalue ** 2),
        "permutation_p": (exceed + 1) / (int(permutations) + 1),
        "permutations": int(permutations),
        "confidence": float(confidence),
    }


def feature_correlations(data, target, *, method="pearson", include_zeros=True,
                         exclude_feature=None, progress=None):
    """Correlate one numeric vector with active features in the current X."""
    cells = data.cell_keep_mask()
    positions = np.flatnonzero(data.feature_keep_mask())
    target = np.asarray(target, float)[cells]
    target[~np.isfinite(target)] = np.nan
    if not include_zeros:
        target[target == 0] = np.nan
    series = pd.Series(target)
    parts = []
    for start in range(0, len(positions), 256):
        selected = positions[start:start + 256]
        matrix = data.X[np.ix_(np.flatnonzero(cells), selected)]
        values = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
        frame = pd.DataFrame(values, columns=data.var_names[selected], dtype=float)
        frame = frame.replace([np.inf, -np.inf], np.nan)
        if not include_zeros:
            frame = frame.mask(frame == 0)
        counts = frame.notna().mul(series.notna(), axis=0).sum().to_numpy(int)
        correlations = frame.corrwith(series, method=method).to_numpy()
        correlations[counts < 3] = np.nan
        parts.append(pd.DataFrame({"feature_id": frame.columns, "correlation": correlations, "n": counts}))
        if progress:
            progress(min(start + 256, len(positions)) / len(positions),
                     f"逐特征相关性: {min(start + 256, len(positions))}/{len(positions)} features")
    result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["feature_id", "correlation", "n"])
    if exclude_feature is not None:
        result = result.loc[result.feature_id != str(exclude_feature)]
    return result.sort_values("correlation", kind="stable", na_position="last").reset_index(drop=True)
