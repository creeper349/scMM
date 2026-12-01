"""Interpretation and validation diagnostics for fitted classifiers."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score

from .prediction import fit_validation_estimator, validation_folds
from .supervised import PLSDAClassifier


def _fit_fold(analyzer, labels, train, fold):
    groups = analyzer.validation_groups_
    return fit_validation_estimator(
        analyzer.model_, analyzer.X_train_[train], labels[train],
        groups=None if groups is None else groups[train],
        seed=analyzer.random_state + fold, **analyzer.validation_options_,
    )


def _validation_importance(model, X, y, seed):
    # Use the same class-stratified evaluation sample for the baseline and shuffles.
    if len(y) > 128:
        rng = np.random.default_rng(seed)
        rows = [np.flatnonzero(y == label) for label in np.unique(y)]
        sample = np.concatenate([rng.choice(idx, max(1, 128 * len(idx) // len(y)), replace=False) for idx in rows])
        X, y = X[sample], y[sample]
    return permutation_importance(model, X, y, scoring="balanced_accuracy", n_repeats=3,
                                  random_state=seed, n_jobs=1).importances


def fitted_importance(analyzer, progress=None):
    """Return native model effects or permutation drops on validation observations."""
    model = analyzer.model_.named_steps["model"]
    features = pd.Index(analyzer.feature_names, name="feature_id")
    if isinstance(model, PLSDAClassifier):
        values = model.model_.x_loadings_
        return "loadings", pd.DataFrame(values, index=features, columns=[f"LV{i + 1}" for i in range(values.shape[1])])
    if hasattr(model, "feature_importances_"):
        return "impurity", pd.DataFrame({"Importance": model.feature_importances_}, index=features)
    if hasattr(model, "coef_"):
        coef = np.atleast_2d(model.coef_)
        if coef.shape[1] == len(features) and coef.shape[0] in {1, len(analyzer.classes_)}:
            return "coefficients", pd.DataFrame(coef.T, index=features, columns=analyzer.classes_[-len(coef):])

    seed = analyzer.random_state
    if analyzer.has_holdout_:
        if progress:
            progress(0.1, "计算测试集置换重要性")
        drops = _validation_importance(analyzer.model_, analyzer.X_test_, analyzer.y_test_, seed)
        source = "holdout"
    else:
        samples = []
        folds = analyzer.validation_splits_
        for fold, (train, valid) in enumerate(folds, start=1):
            if progress:
                progress((fold - 1) / len(folds), f"验证折特征重要性 {fold}/{len(folds)}")
            model = _fit_fold(analyzer, analyzer.y_train_, train, fold)
            samples.append(_validation_importance(model, analyzer.X_train_[valid], analyzer.y_train_[valid], seed + fold))
        drops = np.concatenate(samples, axis=1)
        source = "cross_validation"
    return source, pd.DataFrame({"Mean decrease": drops.mean(axis=1), "SD": drops.std(axis=1)},
                                index=pd.Index(analyzer.input_feature_names, name="feature_id"))


def _label_permuter(labels, groups):
    if groups is None:
        return lambda rng: rng.permutation(labels), "cells"
    _, member = np.unique(groups, return_inverse=True)
    blocks = [np.flatnonzero(member == i) for i in range(member.max() + 1)]
    group_labels = np.asarray([labels[block[0]] for block in blocks])
    if np.array_equal(group_labels[member], labels):
        return lambda rng: rng.permutation(group_labels)[member], "groups"

    def permute_within_groups(rng):
        shuffled = labels.copy()
        for block in blocks:
            shuffled[block] = rng.permutation(labels[block])
        return shuffled

    return permute_within_groups, "within_groups"


def plsda_permutation_test(analyzer, repetitions, progress=None):
    """Compare the training CV score with scores from refitted label permutations."""
    folds = len(analyzer.validation_splits_)
    groups = analyzer.validation_groups_
    seed = analyzer.random_state
    permute, mode = _label_permuter(analyzer.y_train_, groups)
    rng = np.random.default_rng(seed)
    observed = float(analyzer.fold_scores_["balanced_accuracy"].mean())
    scores = []
    failed = 0
    for _ in range(4 * repetitions):
        shuffled = permute(rng)
        try:
            splits = validation_folds(shuffled, groups, folds, seed)
            if len(splits) != folds:
                failed += 1
                continue
            fold_scores = []
            for fold, (train, valid) in enumerate(splits, start=1):
                model = _fit_fold(analyzer, shuffled, train, fold)
                prediction = model.predict(analyzer.X_train_[valid])
                fold_scores.append(balanced_accuracy_score(shuffled[valid], prediction))
        except ValueError:
            failed += 1
            continue
        scores.append(float(np.mean(fold_scores)))
        if progress:
            progress(len(scores) / repetitions, f"PLS-DA 标签置换 {len(scores)}/{repetitions}")
        if len(scores) == repetitions:
            break
    scores = np.asarray(scores)
    return dict(observed=observed, scores=scores, requested=repetitions, failed=failed, unit=mode,
                folds=folds, seed=seed, scoring="balanced_accuracy",
                p_value=float((1 + np.count_nonzero(scores >= observed)) / (1 + len(scores))) if len(scores) else np.nan)
