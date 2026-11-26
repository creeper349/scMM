"""Feature-aligned outputs of fitted linear embeddings."""

import numpy as np
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.preprocessing import StandardScaler


_PREFIXES = {"PCA": "PC", "LDA": "LD", "PLS-DA": "LV"}


def clear_linear_result(data, key):
    record = data.uns.pop(f"{key}_linear", {})
    for saved_key in record.get("matrices", {}).values():
        data.varm.pop(saved_key, None)
    if key == "X_pca":
        data.varm.pop("PCs", None)
        data.uns.pop("pca", None)


def store_linear_result(data, key, features, loadings, *, method, eigenvalues, eigenvalue_ratio,
                        eigenvalue_basis, source_layer, extra_matrices=None, **details):
    """Write fitted directions in var order and index them by the embedding key."""
    default_pca = key == "X_pca" and method == "PCA"
    matrices = {}
    aligned = {}
    for name, values in {"loadings": loadings, **(extra_matrices or {})}.items():
        saved_key = "PCs" if default_pca and name == "loadings" else f"{key}_{name}"
        full = np.full((data.n_vars, values.shape[1]), np.nan)
        full[features] = values
        aligned[saved_key] = full
        matrices[name] = saved_key
    record = dict(details, method=method, matrices=matrices, source_layer=source_layer,
                  components=[f"{_PREFIXES[method]}{i + 1}" for i in range(loadings.shape[1])],
                  eigenvalues=np.asarray(eigenvalues), eigenvalue_ratio=np.asarray(eigenvalue_ratio),
                  eigenvalue_basis=eigenvalue_basis)
    clear_linear_result(data, key)
    data.varm.update(aligned)
    data.uns[f"{key}_linear"] = record
    if default_pca:
        data.uns["pca"] = {
            "variance": record["eigenvalues"], "variance_ratio": record["eigenvalue_ratio"],
            "params": {"zero_center": True, "use_highly_variable": False},
        }
    return record


def linear_result(data, key):
    record = data.uns.get(f"{key}_linear")
    if record is not None:
        return record
    if key == "X_pca" and "pca" in data.uns and "PCs" in data.varm:
        pca = data.uns["pca"]
        width = data.varm["PCs"].shape[1]
        return dict(method="PCA", matrices={"loadings": "PCs"},
                    components=[f"PC{i + 1}" for i in range(width)],
                    eigenvalues=pca.get("variance", np.full(width, np.nan)),
                    eigenvalue_ratio=pca.get("variance_ratio", np.full(width, np.nan)),
                    eigenvalue_basis="covariance", source_layer=str(pca.get("params", {}).get("layer") or "X"))
    ratio = data.uns.get(f"{key}_params", {}).get("explained_variance_ratio")
    if ratio is not None:
        return dict(method="PCA", matrices={}, components=[f"PC{i + 1}" for i in range(len(ratio))],
                    eigenvalues=np.full(len(ratio), np.nan), eigenvalue_ratio=ratio,
                    eigenvalue_basis="covariance", source_layer=data.uns.get(f"{key}_source_layer", "X"))
    return None


def lda_eigenvalues(model, directions, n_samples, X=None):
    """Evaluate the fitted discriminant eigenvalues along the retained axes."""
    if model.solver == "svd":
        # scikit-learn applies an SVD to the weighted class centers in the
        # within-class-whitened space. The squared column norms give S².
        projected = (model.means_ - model.xbar_) @ directions
        return (n_samples * model.priors_) @ (projected ** 2) / (len(model.classes_) - 1)

    # The eigen solver uses the generalized eigensystem of St - Sw and Sw.
    within = np.sum(directions * (model.covariance_ @ directions), axis=0)
    if model.covariance_estimator is not None:
        total = np.sum(directions * (model.covariance_estimator.covariance_ @ directions), axis=0)
    else:
        total = np.var(X @ directions, axis=0)
        if model.shrinkage == "auto":
            scaler = StandardScaler()
            standardized = scaler.fit_transform(X)
            shrinkage = ledoit_wolf_shrinkage(standardized)
            target = standardized.var(axis=0).mean() * np.sum((scaler.scale_[:, None] * directions) ** 2, axis=0)
            total = (1 - shrinkage) * total + shrinkage * target
        elif model.shrinkage not in (None, "empirical"):
            target = X.var(axis=0).mean() * np.sum(directions ** 2, axis=0)
            total = (1 - model.shrinkage) * total + model.shrinkage * target
    return (total - within) / within
