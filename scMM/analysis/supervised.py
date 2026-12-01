from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    auc,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    r2_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize


class PLSDAClassifier(ClassifierMixin, BaseEstimator):
    """PLS regression exposed through the sklearn classifier interface."""

    def __init__(self, n_components=2, max_iter=500):
        self.n_components = n_components
        self.max_iter = max_iter

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder().fit(y)
        encoded = self.label_encoder_.transform(y)
        self.classes_ = self.label_encoder_.classes_
        target = np.eye(len(self.classes_), dtype=float)[encoded]
        components = min(
            int(self.n_components), X.shape[1], X.shape[0] - 1
        )
        self.model_ = PLSRegression(
            n_components=max(1, components), max_iter=self.max_iter
        ).fit(X, target)
        return self

    def predict_proba(self, X):
        values = np.asarray(self.model_.predict(X), dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        if values.shape[1] == 1 and len(self.classes_) == 2:
            values = np.column_stack([-values[:, 0], values[:, 0]])
        return softmax(values, axis=1)

    def predict(self, X):
        indices = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[indices]

    def transform(self, X):
        """Return the PLS X scores used for PLS-DA visualisation."""
        return np.asarray(self.model_.transform(X), dtype=float)


class SupervisedAnalyzer:
    """Leakage-aware classification, validation, ROC and SHAP analysis."""

    def __init__(self, data, label_key, *, layer=None, random_state=42, estimators=None,
                 features=None, obs_features=()):
        from .prediction import predictor_matrix

        if label_key not in data.obs:
            raise KeyError(f"{label_key!r} not found in data.obs")
        labels = data.obs[label_key]
        cell_keep = (
            data.cell_keep_mask()
            if hasattr(data, "cell_keep_mask")
            else np.ones(data.n_obs, dtype=bool)
        )
        feature_keep = (
            data.feature_keep_mask()
            if hasattr(data, "feature_keep_mask")
            else np.ones(data.n_vars, dtype=bool)
        )
        valid = labels.notna().to_numpy() & cell_keep
        self.data = data
        self.input_layer = str(layer or data.uns.get("active_layer", "X"))
        self.label_key = str(label_key)
        self.valid_mask = valid
        self.y = labels.astype(str).to_numpy()[valid]
        self.obs_names = data.obs_names[valid]
        active = data.var_names[feature_keep].astype(str)
        self.mass_features = active.tolist() if features is None else list(dict.fromkeys(map(str, features)))
        self.feature_positions = data.var_names.get_indexer(self.mass_features)
        if not set(self.mass_features) <= set(active):
            raise ValueError("Select active spectral features.")
        obs_features = list(dict.fromkeys(obs_features))
        if label_key in obs_features or not set(obs_features) <= set(data.obs):
            raise ValueError("Select existing obs predictors other than the target label.")
        self.numeric_obs = [key for key in obs_features if pd.api.types.is_numeric_dtype(data.obs[key])]
        self.categorical_obs = [key for key in obs_features if key not in self.numeric_obs]
        self.input_feature_names = [*self.mass_features, *(f"obs · {key}" for key in self.numeric_obs + self.categorical_obs)]
        if not self.input_feature_names:
            raise ValueError("Select at least one spectral feature or obs predictor.")
        self.feature_names = self.input_feature_names.copy()
        self.X = predictor_matrix(data, valid, self.feature_positions, self.numeric_obs, self.categorical_obs,
                                  layer=layer)
        self.feature_mz = None
        if len(self.mass_features) and "mz" in data.var:
            mz = pd.to_numeric(data.var["mz"].iloc[self.feature_positions], errors="coerce").to_numpy(dtype=float, copy=True)
            if np.isfinite(mz).all() and (mz > 0).all():
                self.feature_mz = mz
        self.random_state = int(random_state)
        self.estimators = estimators or {}
        if len(np.unique(self.y)) < 2:
            raise ValueError("supervised analysis requires at least two classes")

    def _estimator(self, model, params):
        params = dict(params)
        if model in self.estimators:
            entry = self.estimators[model]
            return entry.run(random_state=self.random_state, **params), entry.scale
        if model == "lda":
            return LinearDiscriminantAnalysis(**params), True
        if model == "knn":
            return KNeighborsClassifier(**params), True
        if model == "gaussian_nb":
            return GaussianNB(**params), True
        if model == "gradient_boosting":
            params.setdefault("random_state", self.random_state)
            return GradientBoostingClassifier(**params), False
        if model in {"logistic", "lr"}:
            params.setdefault("max_iter", 5000)
            params.setdefault("class_weight", "balanced")
            params.setdefault("random_state", self.random_state)
            return LogisticRegression(**params), True
        if model in {"plsda", "pls-da"}:
            return PLSDAClassifier(**params), True
        if model in {"random_forest", "rf", "extra_trees"}:
            params.setdefault("n_estimators", 500)
            params.setdefault("class_weight", "balanced")
            params.setdefault("random_state", self.random_state)
            params.setdefault("n_jobs", -1)
            cls = ExtraTreesClassifier if model == "extra_trees" else RandomForestClassifier
            return cls(**params), False
        raise ValueError(f"Unknown classifier: {model}")

    def build_pipeline(self, model="logistic", *, smote=False, model_params=None):
        estimator, needs_scale = self._estimator(model, model_params or {})
        steps = []
        if self.numeric_obs or self.categorical_obs:
            from sklearn.compose import ColumnTransformer
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import OneHotEncoder

            numeric_count = len(self.mass_features) + len(self.numeric_obs)
            transforms = [
                ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), list(range(numeric_count))),
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                 list(range(numeric_count, len(self.input_feature_names)))),
            ]
            steps.append(("predictors", ColumnTransformer([item for item in transforms if item[2]],
                                                          verbose_feature_names_out=False)))
        if needs_scale:
            steps.append(("scale", StandardScaler()))
        if smote:
            try:
                from imblearn.over_sampling import SMOTE
                from imblearn.pipeline import Pipeline as ImbalancedPipeline
            except ImportError as exc:
                raise ImportError(
                    "SMOTE requires the optional imbalanced-learn dependency"
                ) from exc
            steps.append(("smote", SMOTE(random_state=self.random_state)))
            steps.append(("model", estimator))
            return ImbalancedPipeline(steps)
        steps.append(("model", estimator))
        return Pipeline(steps)

    def evaluate(
        self,
        model="logistic",
        *,
        test_size=0.2,
        cv=5,
        smote=False,
        model_params=None,
        calibration_bins=10,
        group_key=None,
        heldout_groups=None,
        param_grid=None,
        selection_metric="balanced_accuracy",
        progress=None,
    ):
        counts = pd.Series(self.y).value_counts()
        if counts.min() < 2:
            raise ValueError("every class needs at least two observations")
        from .prediction import fit_validation_estimator, partitions
        groups = self.data.obs[group_key].to_numpy()[self.valid_mask] if group_key else None
        train, test, splitter = partitions(self.y, groups, test_size, int(cv), self.random_state, heldout_groups)
        X_train, X_test = self.X[train], self.X[test]
        y_train, y_test = self.y[train], self.y[test]
        names_test = self.obs_names[test]
        pipeline = self.build_pipeline(
            model, smote=smote, model_params=model_params
        )
        best = {}
        grid = {"model__" + name: values for name, values in (param_grid or {}).items()}
        self.search_results_ = pd.DataFrame()
        if grid:
            if len(ParameterGrid(grid)) > 200:
                raise ValueError("Choose 200 or fewer parameter combinations per search.")
            search = GridSearchCV(pipeline, grid, cv=splitter, scoring=selection_metric, refit=False,
                                  n_jobs=1, error_score=np.nan).fit(X_train, y_train)
            best = {key.removeprefix("model__"):value for key,value in search.best_params_.items()}
            pipeline.set_params(**search.best_params_)
            self.search_results_ = pd.DataFrame(search.cv_results_)[["params","mean_test_score","std_test_score","rank_test_score"]]
        self.training_config_ = {"params": {**(model_params or {}), **best}, "grid":param_grid or {},
                                 "metric":selection_metric, "folds":len(splitter), "seed":self.random_state,
                                 "group_key":group_key, "holdout_fraction":len(test)/len(self.y), "smote":bool(smote)}
        self.validation_splits_ = splitter
        self.validation_groups_ = None if groups is None else groups[train].astype(str)
        self.validation_options_ = dict(grid=grid, scoring=selection_metric, cv=int(cv))
        self.partition_ = pd.DataFrame({"partition":"train","fold":-1},index=self.obs_names)
        self.partition_.loc[names_test,"partition"] = "test"
        for fold, (_, validation) in enumerate(splitter, start=1):
            self.partition_.loc[self.obs_names[train[validation]],"fold"] = fold
        if group_key:
            self.partition_["group"] = groups
        classes = np.unique(y_train)
        cv_probabilities = np.empty((len(train), len(classes)))
        cv_prediction = np.empty_like(y_train)
        fold_scores = []
        for fold, (a, b) in enumerate(splitter, start=1):
            if progress:
                progress(.25 + .48*(fold-1)/len(splitter), f"Cross-validation {fold}/{len(splitter)}")
            estimator = fit_validation_estimator(
                pipeline, X_train[a], y_train[a],
                groups=None if self.validation_groups_ is None else self.validation_groups_[a],
                seed=self.random_state + fold, **self.validation_options_,
            )
            proba = estimator.predict_proba(X_train[b])
            cv_probabilities[b] = proba
            pred = estimator.predict(X_train[b])
            cv_prediction[b] = pred
            fold_scores.append({"accuracy":accuracy_score(y_train[b],pred), "balanced_accuracy":balanced_accuracy_score(y_train[b],pred),
                                "f1_macro":f1_score(y_train[b],pred,average="macro"),
                                "roc_auc":roc_auc_score(y_train[b],proba[:,1] if len(classes)==2 else proba, multi_class="ovr",average="weighted")})
        self.fold_scores_ = pd.DataFrame(fold_scores, index=range(1,len(splitter)+1)).rename_axis("fold")
        if progress:
            progress(.78, "Fitting final classifier")
        pipeline.fit(X_train, y_train)
        if "predictors" in pipeline.named_steps:
            self.feature_names = pipeline.named_steps["predictors"].get_feature_names_out(self.input_feature_names).tolist()
        self.has_holdout_ = bool(len(test))
        if self.has_holdout_:
            prediction = pipeline.predict(X_test)
            probabilities = pipeline.predict_proba(X_test)
        else:
            X_test, y_test, names_test = X_train, y_train, self.obs_names[train]
            prediction, probabilities = cv_prediction, cv_probabilities
        classes = np.asarray(pipeline.classes_)
        training_probabilities = pipeline.predict_proba(X_train)
        train_indicator = self._class_indicator(y_train, classes)
        test_indicator = self._class_indicator(y_test, classes)
        average_precision = {
            str(class_name): float(
                average_precision_score(
                    test_indicator[:, index], probabilities[:, index]
                )
            )
            for index, class_name in enumerate(classes)
        }
        calibration = {}
        brier_scores = {}
        for index, class_name in enumerate(classes):
            observed, predicted = calibration_curve(
                test_indicator[:, index],
                probabilities[:, index],
                n_bins=max(2, int(calibration_bins)),
                strategy="quantile",
            )
            calibration[str(class_name)] = {
                "mean_predicted_probability": predicted,
                "fraction_positive": observed,
            }
            brier_scores[str(class_name)] = float(
                brier_score_loss(
                    test_indicator[:, index], probabilities[:, index]
                )
            )
        metrics = {
            "accuracy": float(accuracy_score(y_test, prediction)),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_test, prediction)
            ),
            "f1_macro": float(f1_score(y_test, prediction, average="macro")),
            "pr_auc_macro": float(np.mean(list(average_precision.values()))),
        }
        self.model_ = pipeline
        self.model_name_ = model
        self.classes_ = classes
        self.X_train_ = X_train
        self.X_test_ = X_test
        self.y_train_ = y_train
        self.y_test_ = y_test
        self.test_obs_names_ = names_test
        self.prediction_ = prediction
        self.probabilities_ = probabilities
        self.cv_probabilities_ = cv_probabilities
        self.training_probabilities_ = training_probabilities
        self.average_precision_ = average_precision
        self.calibration_ = calibration
        self.result_ = {
            "model": model,
            "smote": bool(smote),
            "evaluation_source": "holdout" if self.has_holdout_ else "out_of_fold",
            "test_metrics": metrics,
            "cv_metrics": {
                key: {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
                for key, values in self.fold_scores_.items()
            },
            "model_qc": {
                # Classification analogues calculated in one-hot probability
                # space. Q2 uses out-of-fold predictions and therefore measures
                # predictive performance rather than in-sample fit.
                "r2": float(
                    r2_score(
                        train_indicator,
                        training_probabilities,
                        multioutput="variance_weighted",
                    )
                ),
                "q2": float(
                    r2_score(
                        train_indicator,
                        cv_probabilities,
                        multioutput="variance_weighted",
                    )
                ),
                "pr_auc_macro": metrics["pr_auc_macro"],
                "brier_macro": float(np.mean(list(brier_scores.values()))),
                "average_precision_by_class": average_precision,
                "brier_by_class": brier_scores,
                "definition": (
                    "R2/Q2 are computed in one-hot class-probability space; "
                    "Q2 uses out-of-fold training predictions."
                ),
            },
            "confusion_matrix": confusion_matrix(
                y_test, prediction, labels=classes
            ),
            "classification_report": classification_report(
                y_test,
                prediction,
                labels=classes,
                output_dict=True,
                zero_division=0,
            ),
        }
        return self.result_

    @staticmethod
    def _class_indicator(labels, classes):
        binary = label_binarize(labels, classes=classes)
        if len(classes) == 2:
            binary = np.column_stack([1 - binary[:, 0], binary[:, 0]])
        return np.asarray(binary, dtype=float)

    def roc_curves(self):
        self._require_fitted()
        binary = self._class_indicator(self.y_test_, self.classes_)
        curves = {}
        for index, class_name in enumerate(self.classes_):
            fpr, tpr, thresholds = roc_curve(
                binary[:, index], self.probabilities_[:, index]
            )
            curves[str(class_name)] = {
                "fpr": fpr,
                "tpr": tpr,
                "thresholds": thresholds,
                "auc": float(auc(fpr, tpr)),
            }
        return curves

    def precision_recall_curves(self):
        """Return one-vs-rest precision-recall curves for the holdout set."""
        self._require_fitted()
        binary = self._class_indicator(self.y_test_, self.classes_)
        curves = {}
        for index, class_name in enumerate(self.classes_):
            precision, recall, thresholds = precision_recall_curve(
                binary[:, index], self.probabilities_[:, index]
            )
            curves[str(class_name)] = {
                "precision": precision,
                "recall": recall,
                "thresholds": thresholds,
                "average_precision": self.average_precision_[str(class_name)],
            }
        return curves

    def calibration_curves(self):
        """Return one-vs-rest holdout calibration curves."""
        self._require_fitted()
        return self.calibration_

    def _latent_input(self, values):
        for name, step in self.model_.named_steps.items():
            if name not in {"model", "smote"}:
                values = step.transform(values)
        return values

    def latent_scores(self):
        """Calculate LDA or PLS-DA coordinates for all labelled observations."""
        self._require_fitted()
        canonical = str(self.model_name_).lower()
        if canonical not in {"lda", "plsda", "pls-da"}:
            raise ValueError("latent scores are only available for LDA and PLS-DA")
        estimator = self.model_.named_steps["model"]
        scores = np.asarray(estimator.transform(self._latent_input(self.X)), dtype=float)
        return scores[:, None] if scores.ndim == 1 else scores

    def store_latent_scores(self, key=None):
        """Save the fitted latent projection and component statistics to AnnData."""
        from .linear import lda_eigenvalues, store_linear_result

        scores = self.latent_scores()
        width = scores.shape[1]
        if not width:
            return None, []
        prefix = "LDA" if str(self.model_name_).lower() == "lda" else "PLSDA"
        obsm_key = key or f"X_{prefix.lower()}"
        estimator = self.model_.named_steps["model"]
        sampler = self.model_.named_steps.get("smote")
        n_fit = len(self.y_train_) + (sum(sampler.sampling_strategy_.values()) if sampler is not None else 0)
        details = dict(label_key=self.label_key, classes=list(map(str, self.classes_)),
                       n_training_cells=len(self.y_train_), n_fit_cells=int(n_fit),
                       groups=self.training_config_["group_key"] or "", smote=sampler is not None)
        if prefix == "LDA":
            loadings = estimator.scalings_[:, :width]
            fit_values = None
            if estimator.solver == "eigen":
                fit_values = self._latent_input(self.X_train_)
                if sampler is not None:
                    fit_values, _ = clone(sampler).fit_resample(fit_values, self.y_train_)
            eig = lda_eigenvalues(estimator, loadings, n_fit, fit_values)
            ratio = estimator.explained_variance_ratio_[:width]
            basis, method = "discriminant", "LDA"
            details["solver"] = estimator.solver
        else:
            pls = estimator.model_
            loadings = pls.x_loadings_
            # In PLS regression deflation the fitted X score columns are orthogonal.
            eig = np.var(pls.x_scores_, axis=0, ddof=1)
            ratio = eig / eig.sum() if eig.sum() else np.full(width, np.nan)
            basis, method = "x_score_covariance", "PLS-DA"
            details.update(y_loadings=pls.y_loadings_,
                           extra_matrices={"weights": pls.x_weights_, "rotations": pls.x_rotations_})
        n_mass = len(self.mass_features)
        matrices = details.pop("extra_matrices", {})
        if self.numeric_obs or self.categorical_obs:
            details["obs_predictor_names"] = self.feature_names[n_mass:]
            details["obs_predictor_loadings"] = loadings[n_mass:]
            for name, values in matrices.items():
                details[f"obs_predictor_{name}"] = values[n_mass:]
        store_linear_result(self.data, obsm_key, self.feature_positions, loadings[:n_mass], method=method,
                            extra_matrices={name: values[:n_mass] for name, values in matrices.items()},
                            eigenvalues=eig, eigenvalue_ratio=ratio, eigenvalue_basis=basis,
                            source_layer=self.input_layer, **details)
        plot_width = max(2, width)
        stored = np.full((self.data.n_obs, plot_width), np.nan, dtype=float)
        stored[self.valid_mask, :width] = scores
        if width == 1:
            stored[self.valid_mask, 1] = 0.0
        self.data.obsm[obsm_key] = stored
        obs_columns = []
        for index in range(width):
            column = f"{prefix}{index + 1}"
            values = np.full(self.data.n_obs, np.nan, dtype=float)
            values[self.valid_mask] = scores[:, index]
            self.data.obs[column] = values
            obs_columns.append(column)
        self.data.uns[f"{obsm_key}_metadata"] = {
            "method": prefix,
            "label_key": self.label_key,
            "obs_columns": obs_columns,
            "n_components": width,
        }
        self.latent_key_ = obsm_key
        return obsm_key, obs_columns

    def plot_roc(self, output_file):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 5))
        for class_name, values in self.roc_curves().items():
            ax.plot(
                values["fpr"],
                values["tpr"],
                label=f"{class_name} (AUC={values['auc']:.3f})",
            )
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend()
        from scMM.plot.ticks import tidy_numeric_ticks
        tidy_numeric_ticks(fig)
        fig.tight_layout()
        target = Path(output_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, bbox_inches="tight")
        plt.close(fig)
        return target

    def explain_shap(
        self,
        *,
        max_background=100,
        max_samples=100,
        seed=42,
    ):
        self._require_fitted()
        try:
            import shap
        except ImportError as exc:
            raise ImportError("SHAP requires the optional shap dependency") from exc
        rng = np.random.default_rng(seed)
        background_index = rng.choice(
            len(self.X_train_),
            size=min(max_background, len(self.X_train_)),
            replace=False,
        )
        sample_index = rng.choice(
            len(self.X_test_),
            size=min(max_samples, len(self.X_test_)),
            replace=False,
        )
        background = self.X_train_[background_index]
        samples = self.X_test_[sample_index]
        estimator = self.model_.named_steps["model"]
        transformed_background = background
        transformed_samples = samples
        for name, step in self.model_.named_steps.items():
            if name in {"model", "smote"}:
                continue
            transformed_background = step.transform(transformed_background)
            transformed_samples = step.transform(transformed_samples)

        if isinstance(estimator, (RandomForestClassifier, ExtraTreesClassifier)):
            explainer = shap.TreeExplainer(
                estimator,
                transformed_background,
                feature_names=self.feature_names,
            )
            explanation = explainer(transformed_samples)
        elif isinstance(estimator, LogisticRegression):
            explainer = shap.LinearExplainer(
                estimator,
                transformed_background,
                feature_names=self.feature_names,
            )
            explanation = explainer(transformed_samples)
        else:
            use_transformed = "predictors" in self.model_.named_steps
            explainer_input = transformed_background if use_transformed else background
            sample_input = transformed_samples if use_transformed else samples
            explainer = shap.Explainer(
                estimator.predict_proba if use_transformed else self.model_.predict_proba,
                explainer_input,
                feature_names=self.feature_names,
                output_names=self.classes_.astype(str).tolist(),
                seed=seed,
            )
            p = sample_input.shape[1]
            explanation = explainer(sample_input, max_evals=2**p if p <= 10 else max(500, 2*p+1))
        self.shap_explanation_ = explanation
        self.shap_obs_names_ = self.test_obs_names_[sample_index]
        return explanation

    def shap_output_names(self):
        explanation = getattr(self, "shap_explanation_", None)
        if explanation is None:
            raise RuntimeError("请先计算 SHAP。")
        if np.asarray(explanation.values).ndim == 3:
            count = explanation.values.shape[2]
            return self.classes_.astype(str).tolist() if count == len(self.classes_) else [f"output {i}" for i in range(count)]
        estimator = self.model_.named_steps["model"]
        if isinstance(estimator, LogisticRegression) and len(self.classes_) == 2:
            return [f"{self.classes_[1]} (log-odds)"]
        return ["model output"]

    def shap_figure(self, *, plot_type="beeswarm", class_index=None, max_display=20,
                    feature=None, color_feature=None, width=9, height=6,
                    point_size=16, alpha=.8, cmap="coolwarm", font_size=10, sample=0):
        """Draw a native SHAP bar, beeswarm or dependence plot from cached values."""
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        import shap

        self.shap_output_names()
        explanation = self.shap_explanation_
        if np.asarray(explanation.values).ndim == 3:
            if class_index is None:
                class_index = 1 if explanation.values.shape[2] == 2 else 0
            explanation = explanation[..., int(class_index)]
        max_display = min(int(max_display), len(self.feature_names))
        with mpl.rc_context({"font.size": font_size, "svg.fonttype": "none"}):
            fig, ax = plt.subplots(figsize=(width, height))
            try:
                if plot_type == "bar":
                    top = np.argsort(np.abs(explanation.values).mean(axis=0))[::-1][:max_display]
                    shap.plots.bar(explanation[:, top], max_display=max_display, ax=ax, show=False, show_data=False)
                elif plot_type == "beeswarm":
                    shap.plots.beeswarm(explanation, max_display=max_display, ax=ax, plot_size=None,
                                       s=point_size, alpha=alpha, color=mpl.colormaps[cmap], group_remaining_features=False, show=False)
                elif plot_type == "dependence":
                    feature_index = self.feature_names.index(str(feature)) if feature is not None else int(np.argmax(np.mean(np.abs(explanation.values), axis=0)))
                    color_index = self.feature_names.index(str(color_feature)) if color_feature is not None else feature_index
                    image = ax.scatter(explanation.data[:, feature_index], explanation.values[:, feature_index],
                                       c=explanation.data[:, color_index], s=point_size, alpha=alpha, cmap=cmap)
                    fig.colorbar(image, ax=ax, label=self.feature_names[color_index])
                    ax.set(xlabel=self.feature_names[feature_index], ylabel="SHAP")
                elif plot_type == "waterfall":
                    shap.plots.waterfall(explanation[int(sample)], max_display=max_display, show=False)
                    fig.set_size_inches(width, height)
                    ax.set_title(str(self.shap_obs_names_[sample]))
                elif plot_type == "heatmap":
                    ranked = np.argsort(np.abs(explanation.values).mean(axis=0))[::-1][:max_display]
                    values = explanation.values[:, ranked].T
                    limit = float(np.abs(values).max()) or 1.
                    image = ax.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
                    ax.set_yticks(np.arange(len(ranked)), np.asarray(self.feature_names)[ranked])
                    ticks = np.unique(np.linspace(0, values.shape[1]-1, min(10, values.shape[1]), dtype=int))
                    ax.set_xticks(ticks, self.shap_obs_names_[ticks], rotation=60, ha="right")
                    ax.set_xlabel("Cell")
                    fig.colorbar(image, ax=ax, label="SHAP")
                else:
                    raise ValueError("plot_type must be bar, beeswarm or dependence")
                from scMM.plot.ticks import tidy_numeric_ticks
                tidy_numeric_ticks(fig)
                fig.tight_layout()
                return fig
            except Exception:
                plt.close(fig)
                raise

    def plot_shap(self, output_file, *, class_index=None, max_display=20, plot_type="beeswarm", **kwargs):
        import matplotlib as mpl
        import matplotlib.pyplot as plt

        if not hasattr(self, "shap_explanation_"):
            self.explain_shap()
        fig = self.shap_figure(class_index=class_index, max_display=max_display, plot_type=plot_type, **kwargs)
        target = Path(output_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with mpl.rc_context({"svg.fonttype": "none"}):
                fig.savefig(target, bbox_inches="tight")
        finally:
            plt.close(fig)
        return target

    def _require_fitted(self):
        if not hasattr(self, "model_"):
            raise RuntimeError("call evaluate before using fitted-model outputs")
