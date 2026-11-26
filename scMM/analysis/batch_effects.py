"""Correct the selected expression layer in feature space."""

import numpy as np
import pandas as pd


def _design(obs, batch, covariates):
    frame = obs[covariates].copy()
    for key in frame.select_dtypes("category"):
        frame[key] = frame[key].cat.remove_unused_categories()
    protected = (
        pd.get_dummies(frame, drop_first=True, dtype=float) if covariates else pd.DataFrame(index=obs.index)
    )
    # Integer category codes remain continuous unless the obs column is categorical.
    batches = pd.get_dummies(
        obs[batch].astype("category").cat.remove_unused_categories(), drop_first=True, dtype=float
    )
    design = np.column_stack([np.ones(len(obs)), protected, batches])
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Batch and covariates are confounded. Select independently varying covariates.")
    return design, batches.shape[1]


def correct_batches(data, batch, method, *, layer_name=None, covariates=(), algorithm=None, **params):
    data.ensure_matrix_layers()
    covariates = list(covariates)
    cells = data.cell_keep_mask()
    features = data.feature_keep_mask()
    obs = data.obs.loc[cells].copy()
    if not len(obs) or not features.any() or obs[batch].nunique() < 2:
        raise ValueError("Select at least two batches and one active feature.")
    if obs[[batch, *covariates]].isna().any().any():
        raise ValueError("Batch labels and protected covariates must be present for each active cell.")
    matrix = data.X.toarray() if hasattr(data.X, "toarray") else np.asarray(data.X)
    selected = np.ix_(cells, features)
    x = np.asarray(matrix[selected], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Impute missing intensities before batch correction.")
    groups = obs[batch].astype(str).to_numpy()
    if algorithm is not None:
        corrected = algorithm(x, obs=obs, batch_key=batch, covariates=covariates, **params)
    elif method == "location_scale":
        center = np.median if params.get("center", "median") == "median" else np.mean
        reference = params.get("reference")
        target = x if reference is None else x[groups == str(reference)]
        if not len(target):
            raise ValueError("The reference batch has no active cells.")
        corrected = x.copy()
        for group in pd.unique(groups):
            mask = groups == group
            residual = x[mask] - center(x[mask], axis=0)
            if params.get("scale", False):
                spread = x[mask].std(axis=0)
                residual *= np.divide(target.std(axis=0), spread, out=np.ones_like(spread), where=spread > 0)
            corrected[mask] = residual + center(target, axis=0)
    elif method in {"linear", "combat"}:
        design, count = _design(obs, batch, covariates)
        if method == "linear":
            effects = design[:, -count:] @ np.linalg.lstsq(design, x, rcond=None)[0][-count:]
            corrected = x - effects + effects.mean(axis=0)
        else:
            import anndata as ad
            import scanpy as sc

            if obs[batch].value_counts().loc[lambda n: n > 0].min() < 2:
                raise ValueError("ComBat requires at least two active cells per batch.")
            protected = design[:, 1:-count]
            cov_keys = [f"covariate_{i}" for i in range(protected.shape[1])]
            frame = pd.DataFrame(protected, index=obs.index, columns=cov_keys)
            frame["batch"] = pd.Categorical(groups)
            corrected = x.copy()
            varying = np.any(x != x[0], axis=0)
            if varying.any():
                work = ad.AnnData(X=x[:, varying], obs=frame)
                corrected[:, varying] = sc.pp.combat(
                    work, key="batch", covariates=cov_keys or None, inplace=False
                )
    else:
        raise ValueError(f"Unknown batch correction method: {method}")
    corrected = np.asarray(corrected, dtype=float)
    if corrected.shape != x.shape or not np.isfinite(corrected).all():
        raise ValueError(
            "Correction produced an invalid matrix. Check batch sizes, covariates and within-batch variation."
        )
    result = matrix.astype(np.result_type(matrix.dtype, np.float32), copy=True)
    result[selected] = corrected
    return data._store_processed_layer(
        result,
        layer_name or f"batch_{method}",
        "batch_correction",
        {
            "method": method,
            "batch": batch,
            "covariates": covariates,
            **{k: v for k, v in params.items() if v is not None},
        },
    )
