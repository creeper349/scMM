import numpy as np
import pandas as pd

from scMM.analysis import SupervisedAnalyzer
from scMM.file.data import CyESIData


def _classification_data():
    rng = np.random.default_rng(13)
    X = np.vstack(
        [rng.normal(0, 0.4, (30, 6)), rng.normal(2, 0.4, (30, 6))]
    ).astype(np.float32)
    return CyESIData(
        X=X,
        obs=pd.DataFrame(
            {"group": ["control"] * 30 + ["treated"] * 30},
            index=[f"cell_{i}" for i in range(60)],
        ),
        var=pd.DataFrame(
            {"mz": np.arange(100, 106, dtype=float)},
            index=[str(value) for value in range(100, 106)],
        ),
    )


def test_model_uses_selected_spectra_and_obs_and_roundtrips():
    import pytest

    from scMM.analysis.model_diagnostics import fitted_importance
    from scMM.analysis.prediction import dump_model, fitted_bundle, load_model, predict_cells

    data = _classification_data()
    data.obs["ratio"] = np.asarray(data.X[:, 0] - data.X[:, 1], dtype=float)
    data.obs.iloc[2, data.obs.columns.get_loc("ratio")] = np.nan
    data.obs["batch"] = np.tile(["a", "b", "c"], 20)
    analyzer = SupervisedAnalyzer(data, "group", features=["102", "101"], obs_features=["ratio", "batch"])
    analyzer.evaluate("plsda", cv=3, test_size=.25)
    assert analyzer.feature_names[:3] == ["102", "101", "obs · ratio"]
    assert len(fitted_importance(analyzer)[1]) == 6
    key, _ = analyzer.store_latent_scores()
    record = data.uns[key + "_linear"]
    assert record["obs_predictor_names"] == analyzer.feature_names[2:]
    assert np.isnan(data.varm[record["matrices"]["loadings"]][0]).all()
    bundle = load_model(dump_model(fitted_bundle(analyzer)))
    external = data[:, ["101", "102"]].copy()
    external.obs["batch"] = "unseen"
    assert len(predict_cells(bundle, external, ppm=5)) == data.n_obs
    external.obs.drop(columns="ratio", inplace=True)
    with pytest.raises(ValueError, match="Missing training obs columns: ratio"):
        predict_cells(bundle, external)


def test_logistic_evaluation_and_roc():
    analyzer = SupervisedAnalyzer(_classification_data(), "group")
    result = analyzer.evaluate("logistic", cv=3, test_size=0.25)
    assert result["test_metrics"]["balanced_accuracy"] > 0.9
    assert result["confusion_matrix"].shape == (2, 2)
    curves = analyzer.roc_curves()
    assert set(curves) == {"control", "treated"}
    assert set(analyzer.precision_recall_curves()) == {"control", "treated"}
    assert set(analyzer.calibration_curves()) == {"control", "treated"}
    assert {"r2", "q2", "pr_auc_macro", "brier_macro"} <= set(
        result["model_qc"]
    )


def test_cv_only_uses_out_of_fold_predictions_and_trains_on_all_cells():
    data = _classification_data()
    data.obs["donor"] = np.tile(np.repeat(list("abcde"), 6), 2)
    analyzer = SupervisedAnalyzer(data, "group")
    result = analyzer.evaluate("logistic", cv=3, test_size=None, group_key="donor", param_grid={"C":[.1, 1.]})
    assert result["evaluation_source"] == "out_of_fold"
    assert analyzer.partition_.partition.eq("train").all()
    assert analyzer.partition_.groupby("group").fold.nunique().eq(1).all()
    np.testing.assert_array_equal(analyzer.probabilities_, analyzer.cv_probabilities_)
    assert not np.allclose(analyzer.probabilities_, analyzer.model_.predict_proba(analyzer.X))
    assert result["confusion_matrix"].sum() == data.n_obs


def test_plsda_uses_classifier_interface():
    data = _classification_data()
    analyzer = SupervisedAnalyzer(data, "group")
    result = analyzer.evaluate(
        "plsda", cv=3, model_params={"n_components": 2}
    )
    assert result["test_metrics"]["accuracy"] > 0.9
    key, columns = analyzer.store_latent_scores()
    assert key == "X_plsda"
    assert data.obsm[key].shape == (data.n_obs, 2)
    assert columns == ["PLSDA1", "PLSDA2"]
    assert columns[0] in data.obs
    pls = analyzer.model_.named_steps["model"].model_
    record = data.uns["X_plsda_linear"]
    np.testing.assert_allclose(data.varm["X_plsda_loadings"], pls.x_loadings_)
    np.testing.assert_allclose(record["eigenvalues"], np.var(pls.x_scores_, axis=0, ddof=1))
    np.testing.assert_allclose(record["eigenvalue_ratio"].sum(), 1.0)


def test_lda_binary_scores_are_plot_ready():
    data = _classification_data()
    analyzer = SupervisedAnalyzer(data, "group")
    analyzer.evaluate("lda", cv=3)
    key, columns = analyzer.store_latent_scores()
    assert key == "X_lda"
    assert columns == ["LDA1"]
    assert data.obsm[key].shape == (data.n_obs, 2)
    assert np.allclose(data.obsm[key][:, 1], 0)
    record = data.uns["X_lda_linear"]
    assert record["components"] == ["LD1"]
    np.testing.assert_allclose(record["eigenvalue_ratio"], [1.0])
    assert record["eigenvalues"][0] > 0
    assert data.varm["X_lda_loadings"].shape == (data.n_vars, 1)


def test_pca_statistics_and_loadings_follow_var_order_after_h5ad_roundtrip(tmp_path):
    from sklearn.preprocessing import StandardScaler
    from scMM.analysis.linear import linear_result
    from scMM.plot.engine import PlotEngine

    data = _classification_data()
    keep = np.array([True, False, True, True, False, True])
    data.ensure_matrix_layers()
    data.set_feature_filter("test", keep)
    scores = PlotEngine(data, copy=False).pca(n_components=3)
    restored = CyESIData.read(data.save(tmp_path / "linear.h5ad"))
    record = linear_result(restored, "X_pca")
    assert record["source_layer"] == "raw"
    np.testing.assert_allclose(restored.uns["pca"]["variance"], record["eigenvalues"])
    np.testing.assert_allclose(np.var(scores, axis=0, ddof=1), record["eigenvalues"])
    np.testing.assert_allclose(StandardScaler().fit_transform(data.X[:, keep].astype(float)) @ restored.varm["PCs"][keep], scores)
    assert np.isnan(restored.varm["PCs"][~keep]).all()
    sliced = restored[:, ["102", "100"]]
    np.testing.assert_allclose(sliced.varm["PCs"], restored.varm["PCs"][[2, 0]])


def test_lda_eigen_shrinkage_preserves_fitted_eigensystem():
    from scipy.linalg import eigh
    from sklearn.covariance import ledoit_wolf
    from sklearn.preprocessing import StandardScaler

    data = _classification_data()
    data.obs["group"] = np.repeat(["A", "B", "C"], 20)
    analyzer = SupervisedAnalyzer(data, "group")
    analyzer.evaluate("lda", cv=3, model_params={"solver": "eigen", "shrinkage": "auto"})
    analyzer.store_latent_scores()
    model = analyzer.model_.named_steps["model"]
    fit_X = analyzer.model_.named_steps["scale"].transform(analyzer.X_train_)
    scaler = StandardScaler()
    covariance, _ = ledoit_wolf(scaler.fit_transform(fit_X))
    covariance *= np.outer(scaler.scale_, scaler.scale_)
    eig = eigh(covariance - model.covariance_, model.covariance_, eigvals_only=True)[::-1][:2]
    np.testing.assert_allclose(data.uns["X_lda_linear"]["eigenvalues"], eig)
    np.testing.assert_allclose(data.varm["X_lda_loadings"], model.scalings_[:, :2])


def test_grouped_plsda_permutation_uses_training_groups_and_refits(tmp_path):
    from scMM.analysis.model_diagnostics import _label_permuter, plsda_permutation_test

    data = _classification_data()
    data.obs["donor"] = np.repeat([f"group_{i}" for i in range(10)], 6)
    analyzer = SupervisedAnalyzer(data, "group")
    analyzer.evaluate("plsda", cv=2, group_key="donor", heldout_groups=["group_0", "group_5"],
                      param_grid={"n_components": [1, 2]})
    assert set(analyzer.validation_groups_).isdisjoint({"group_0", "group_5"})
    permute, mode = _label_permuter(analyzer.y_train_, analyzer.validation_groups_)
    shuffled = pd.DataFrame({"donor": analyzer.validation_groups_, "label": permute(np.random.default_rng(1))})
    assert mode == "groups" and shuffled.groupby("donor").label.nunique().eq(1).all()
    result = plsda_permutation_test(analyzer, 7)
    assert result["unit"] == mode and result["scores"].size == 7
    assert result["observed"] == analyzer.fold_scores_.balanced_accuracy.mean()
    assert result["p_value"] == (1 + (result["scores"] >= result["observed"]).sum()) / 8
    key, _ = analyzer.store_latent_scores()
    data.uns[f"{key}_linear"]["permutation_test"] = result
    restored = CyESIData.read(data.save(tmp_path / "pls.h5ad"))
    np.testing.assert_array_equal(restored.uns[f"{key}_linear"]["permutation_test"]["scores"], result["scores"])


def test_feature_importance_uses_validation_folds_without_a_holdout():
    from scMM.analysis.model_diagnostics import fitted_importance

    analyzer = SupervisedAnalyzer(_classification_data(), "group")
    analyzer.evaluate("gaussian_nb", cv=3, test_size=None)
    source, importance = fitted_importance(analyzer)
    assert source == "cross_validation"
    assert importance.index.tolist() == analyzer.feature_names
    assert np.isfinite(importance).to_numpy().all()


def test_shap_native_plots_and_svg_export(tmp_path):
    import matplotlib.pyplot as plt

    analyzer = SupervisedAnalyzer(_classification_data(), "group")
    analyzer.evaluate("logistic", cv=2, test_size=.25)
    analyzer.explain_shap(max_background=10, max_samples=8)
    assert analyzer.shap_output_names() == ["treated (log-odds)"]
    for kind in ["bar", "beeswarm", "dependence"]:
        fig = analyzer.shap_figure(plot_type=kind, max_display=4, feature="100", color_feature="101")
        assert fig.axes
        plt.close(fig)
        path = analyzer.plot_shap(tmp_path / f"shap_{kind}.svg", plot_type=kind, max_display=4)
        svg = path.read_text(encoding="utf-8")
        assert "<svg" in svg and "<text" in svg


def test_shap_multiclass_output_selection():
    import matplotlib.pyplot as plt

    data = _classification_data()
    data.obs["group"] = ["a"] * 20 + ["b"] * 20 + ["c"] * 20
    analyzer = SupervisedAnalyzer(data, "group")
    analyzer.evaluate("random_forest", cv=2, model_params={"n_estimators": 10})
    explanation = analyzer.explain_shap(max_background=10, max_samples=5)
    assert explanation.values.shape == (5, 6, 3)
    assert analyzer.shap_output_names() == ["a", "b", "c"]
    fig = analyzer.shap_figure(plot_type="bar", class_index=2, max_display=3)
    plt.close(fig)


def test_interactive_shap_waterfall_top_one_preserves_contributions_and_endpoints():
    from shap import Explanation

    from scMM.plot.shap_view import interactive_shap

    explanation = Explanation(
        values=np.array([[.75, -.5, .25], [1.5, .6, -.2]]),
        base_values=np.array([.4, -.2]),
        feature_names=["Baseline", "760.58508", "Output"],
    )
    trace = interactive_shap(explanation, ["4100", "4158"], "waterfall", 1, sample=1).data[0]
    assert trace.orientation == "h"
    assert len(set(trace.y)) == 4 and "Other features" in trace.y[-2]
    assert trace.y[1].startswith("Baseline")
    np.testing.assert_allclose(trace.x, [-.2, 1.5, .4, 0])
    assert float(trace.text[-1]) == 1.7


def test_interactive_shap_bar_and_heatmap_keep_the_same_rank_and_values():
    from shap import Explanation

    from scMM.plot.shap_view import interactive_shap

    values = np.array([[0., 2., -3.], [2., 0., -1.]])
    explanation = Explanation(values=values, feature_names=["101.01", "760.58", "1000.40"])
    cells = ["1", "10815"]
    bar = interactive_shap(explanation, cells, "bar", 3)
    heatmap = interactive_shap(explanation, cells, "heatmap", 3)
    assert list(bar.data[0].y) == list(heatmap.data[0].y) == ["1000.40", "101.01", "760.58"]
    np.testing.assert_array_equal(bar.data[0].x, [2., 1., 1.])
    np.testing.assert_array_equal(heatmap.data[0].z, values[:, [2, 0, 1]].T)
    assert list(heatmap.data[0].x) == cells
