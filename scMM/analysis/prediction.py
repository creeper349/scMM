"""Training partitions and portable fitted classifiers."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split


def validation_folds(y, groups, cv, seed):
    classes, counts = np.unique(y, return_counts=True)
    rows = np.arange(len(y))
    if groups is None:
        folds = min(cv, counts.min())
        if folds >= 2:
            return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(rows, y))
    else:
        max_folds = min(cv, min(len(set(groups[y == c])) for c in classes))
        for folds in range(max_folds, 1, -1):
            for attempt in range(12):
                splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed + attempt)
                splits = list(splitter.split(rows, y, groups))
                if all(len(set(y[a])) == len(set(y[b])) == len(classes) for a, b in splits):
                    return splits
    raise ValueError(
        "Not enough independent observations per class for validation. Check groups, holdout size, and the extra folds needed for grid tuning."
    )


def partitions(y, groups, test_size, cv, seed, heldout_groups=None):
    rows = np.arange(len(y))
    if groups is not None:
        if pd.isna(groups).any():
            raise ValueError("Every labelled cell needs a split group.")
        groups = np.asarray(groups, dtype=str)
    if test_size is None or test_size == 0:
        return rows, rows[:0], validation_folds(y, groups, cv, seed)
    classes, encoded = np.unique(y, return_inverse=True)

    def proportions(indices):
        return np.bincount(encoded[indices], minlength=len(classes)) / len(indices)

    if groups is None:
        train, test = train_test_split(rows, test_size=test_size, stratify=y, random_state=seed)
    else:
        if heldout_groups:
            chosen = np.isin(groups, list(map(str, heldout_groups)))
            candidates = [(rows[~chosen], rows[chosen])]
        else:
            candidates = GroupShuffleSplit(n_splits=128, test_size=test_size, random_state=seed).split(
                rows, y, groups
            )
        best = None
        for a, b in candidates:
            if (
                len(a)
                and len(b)
                and (proportions(b) > 0).all()
                and all(len(set(groups[a][y[a] == c])) >= 2 for c in classes)
            ):
                loss = abs(len(b) / len(y) - test_size) + np.abs(proportions(b) - proportions(rows)).mean()
                if best is None or loss < best[0]:
                    best = (loss, a, b)
        if best is None:
            raise ValueError(
                "The holdout needs every class and training needs at least two independent groups per class. Check the group labels or select other held-out groups."
            )
        train, test = best[1:]
    return train, test, validation_folds(y[train], None if groups is None else groups[train], cv, seed)


def fit_validation_estimator(pipeline, X, y, *, groups, grid, scoring, cv, seed):
    estimator = clone(pipeline)
    if grid:
        folds = validation_folds(y, groups, cv, seed)
        estimator = GridSearchCV(estimator, grid, cv=folds, scoring=scoring, n_jobs=1)
    return estimator.fit(X, y)


def predictor_matrix(data, cells, positions, numeric_obs=(), categorical_obs=(), *, layer=None):
    missing = [name for name in (*numeric_obs, *categorical_obs) if name not in data.obs]
    if missing:
        raise ValueError("Missing training obs columns: " + ", ".join(missing))
    parts = []
    if len(positions):
        matrix = data.layers[layer] if layer else data.X
        matrix = matrix[cells][:, positions]
        parts.append(np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix, dtype=float))
    for name in numeric_obs:
        values = pd.to_numeric(data.obs.loc[cells, name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        parts.append(np.where(np.isfinite(values), values, np.nan)[:, None])
    for name in categorical_obs:
        values = data.obs.loc[cells, name].astype("string").to_numpy(dtype=object, na_value=None)
        parts.append(values[:, None])
    return np.column_stack(parts)


def fitted_bundle(analyzer):
    import sklearn
    from importlib.metadata import version

    features = analyzer.input_feature_names
    metadata = {
        "format": "scmm-classifier-1",
        "model": analyzer.model_name_,
        "classes": list(map(str, analyzer.classes_)),
        "features": features,
        "input_layer": analyzer.input_layer,
        "target": analyzer.label_key,
        "sklearn": sklearn.__version__,
        "skops": version("skops"),
        "training": analyzer.training_config_,
    }
    if analyzer.feature_mz is not None:
        metadata["mz"] = analyzer.feature_mz
    if analyzer.numeric_obs or analyzer.categorical_obs:
        metadata.update(mass_features=analyzer.mass_features, numeric_obs=analyzer.numeric_obs,
                        categorical_obs=analyzer.categorical_obs)
    pipeline = analyzer.model_
    if "smote" in pipeline.named_steps:
        from sklearn.pipeline import Pipeline

        pipeline = Pipeline([(name, step) for name, step in pipeline.steps if name != "smote"])
    return {**metadata, "pipeline": pipeline}


def dump_model(bundle):
    from skops.io import dumps

    return dumps(bundle)


def load_model(content):
    from skops.io import get_untrusted_types, loads

    allowed = {
        "numpy.dtype",
        "scMM.analysis.supervised.PLSDAClassifier",
        "sklearn.tree._tree.Tree",
        "sklearn.neighbors._kd_tree.KDTree",
        "sklearn.neighbors._ball_tree.BallTree",
        "sklearn.metrics._dist_metrics.EuclideanDistance64",
        "sklearn.metrics._dist_metrics.ManhattanDistance64",
        "sklearn.metrics._dist_metrics.MinkowskiDistance64",
    }
    unknown = set(get_untrusted_types(data=content))
    if not unknown <= allowed:
        raise ValueError("Unsupported model components: " + ", ".join(sorted(unknown - allowed)))
    bundle = loads(content, trusted=list(unknown))
    if not isinstance(bundle, dict) or bundle.get("format") != "scmm-classifier-1":
        raise ValueError("Select an SCMM fitted classifier.")
    return bundle


def predict_cells(bundle, data, *, layer=None, ppm=None):
    ids = pd.Index(data.var_names)
    expected = pd.Index(bundle.get("mass_features", bundle["features"]))
    if not ids.is_unique or not expected.is_unique:
        raise ValueError("Prediction requires unique feature IDs.")
    pos = ids.get_indexer(expected)
    if ppm is not None and "mz" in bundle and "mz" in data.var:
        masses = data.var["mz"].to_numpy(dtype=float)
        for i, mass in enumerate(bundle["mz"]):
            if (
                pos[i] >= 0
                and np.isfinite(masses[pos[i]])
                and abs(masses[pos[i]] - mass) <= abs(mass) * ppm * 1e-6
            ):
                continue
            matches = np.flatnonzero(np.abs(masses - mass) <= abs(mass) * ppm * 1e-6)
            if len(matches) != 1:
                raise ValueError(
                    f"{expected[i]}: expected one matching m/z within {ppm} ppm, found {len(matches)}."
                )
            pos[i] = matches[0]
    if (pos < 0).any():
        missing = expected[pos < 0]
        raise ValueError(f"Missing {len(missing)} training features: " + ", ".join(missing[:10]))
    if len(np.unique(pos)) != len(pos) or (
        hasattr(data, "feature_keep_mask") and not data.feature_keep_mask()[pos].all()
    ):
        raise ValueError("Each training feature must match a distinct active feature.")
    cells = data.cell_keep_mask() if hasattr(data, "cell_keep_mask") else np.ones(data.n_obs, bool)
    x = predictor_matrix(data, cells, pos, bundle.get("numeric_obs", ()), bundle.get("categorical_obs", ()),
                         layer=layer)
    model = bundle["pipeline"]
    index = data.obs_names[cells]
    probabilities = pd.DataFrame(
        model.predict_proba(x), index=index, columns=["P(" + str(c) + ")" for c in model.classes_]
    )
    probabilities.insert(0, "prediction", model.predict(x))
    return probabilities
