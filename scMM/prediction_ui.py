"""Training diagnostics, model exchange and prediction on unlabelled cells."""

import io
import json

import numpy as np
import pandas as pd

from .analysis.prediction import dump_model, fitted_bundle, load_model, predict_cells
from .i18n import tr


GRIDS = {
    "logistic": {"C": [0.1, 1, 10]},
    "random_forest": {"max_depth": [None, 6, 12]},
    "extra_trees": {"max_features": ["sqrt", 0.8]},
    "gradient_boosting": {"learning_rate": [0.03, 0.1], "n_estimators": [50, 100]},
    "gaussian_nb": {"var_smoothing": [1e-9, 1e-7]},
    "knn": {"n_neighbors": [3, 5, 9], "weights": ["distance", "uniform"]},
    "lda": {"tol": [1e-5, 1e-4]},
    "plsda": {"n_components": [1, 2]},
}


def model_controls(st, model):
    a, b = st.columns(2)
    if model == "logistic":
        return {"C": a.number_input("C", 0.000001, 1e5, 1.0, format="%.6g", key="ml_c")}
    if model == "knn":
        return {
            "n_neighbors": a.number_input("KNN neighbors", 1, 500, 5, key="ml_knn"),
            "weights": b.selectbox("KNN weights", ["uniform", "distance"], key="ml_knn_weights"),
        }
    if model == "gradient_boosting":
        return {
            "learning_rate": a.number_input("Learning rate", 0.001, 1.0, 0.1, key="ml_lr"),
            "n_estimators": b.number_input("Boosting stages", 1, 5000, 100, key="ml_stages"),
        }
    if model == "gaussian_nb":
        return {
            "var_smoothing": a.number_input(
                "Variance smoothing", min_value=1e-15, value=1e-9, format="%.2e", key="ml_nb"
            )
        }
    if model in {"random_forest", "extra_trees"}:
        depth = a.number_input("Max depth (0 = unlimited)", 0, 300, 0, key="ml_depth")
        return {
            "max_depth": depth or None,
            "min_samples_leaf": b.number_input("Min samples per leaf", 1, 500, 1, key="ml_leaf"),
        }
    return {}


def validation_controls(st, data, label, model, *, use_holdout=True):
    from .webapp import _choice, _parameter

    a, b = st.columns(2)
    units = ["细胞", "obs 分组"]
    index, help_text = _choice("supervised.split_unit", units)
    mode = a.radio("训练与测试拆分单位", units, index=index, help=help_text, horizontal=True, key="ml_split")
    keys = [key for key in data.obs if key != label]
    group = (
        b.selectbox(
            "拆分分组字段",
            keys,
            index=keys.index("source_file") if "source_file" in keys else 0,
            key="ml_group",
            disabled=mode == "细胞",
        )
        if keys
        else None
    )
    group = group if mode == "obs 分组" else None
    if mode == "obs 分组" and group is None:
        st.info("请先在 obs 添加来源文件或供体等分组字段。")
    heldout = (
        st.multiselect(
            "指定独立测试组（留空自动划分）",
            data.obs.loc[data.cell_keep_mask(), group].dropna().astype(str).unique(),
            key=f"ml_holdout_{group}",
        )
        if group and use_holdout
        else []
    )
    value, help_text = _parameter("supervised.tune_grid", False)
    tune = a.checkbox("训练集内网格调参", value=bool(value), help=help_text, key="ml_tune")
    objective = b.selectbox(
        "调参评分", ["balanced_accuracy", "f1_macro", "accuracy"], disabled=not tune, key="ml_score"
    )
    grid = (
        st.text_area("参数网格（JSON）", value=json.dumps(GRIDS.get(model, {})), key=f"ml_grid_{model}")
        if tune
        else "{}"
    )
    return group, heldout, objective, grid, mode == "细胞" or group is not None


def _feature_importance_view(st, analyzer):
    from .plot.linear import feature_bars
    from .webapp import _plotly_with_export, _var_labels

    kind, table = analyzer.feature_importance_
    titles = {
        "loadings": ("PLS-DA 特征载荷", "X 载荷"),
        "coefficients": ("分类系数", "分类系数"),
        "impurity": ("树模型特征重要性", "不纯度下降"),
        "holdout": ("测试集置换重要性", "平衡准确率下降"),
        "cross_validation": ("交叉验证置换重要性", "平衡准确率下降"),
    }
    title, axis_title = titles[kind]
    left, middle, right = st.columns(3)
    columns = [column for column in table if column != "SD"] if kind in {"holdout", "cross_validation"} else table.columns.tolist()
    column = left.selectbox("解释成分或类别", columns, key=f"ml_importance_term_{kind}") if len(columns) > 1 else columns[0]
    var_keys = list(dict.fromkeys(["feature_id", *analyzer.data.var.columns.astype(str)]))
    label_key = middle.selectbox("重要性标注使用的 var", var_keys, key="ml_importance_names")
    top = right.number_input("展示的特征数", 1, min(len(table), 100), min(len(table), 20), key="ml_importance_top")
    values = table[column].to_numpy()
    labels = _var_labels(analyzer.data, table.index, label_key)
    error = table["SD"].to_numpy() if kind in {"holdout", "cross_validation"} else None
    if error is not None:
        st.caption("每次验证使用最多约 128 个按类别抽样的细胞。误差线显示各次置换的标准差。")
    elif kind in {"loadings", "coefficients"}:
        st.caption(f"当前成分或类别：{column}")
    figure = feature_bars(values, labels, title=title, axis_title=axis_title, top=top, error=error)
    _plotly_with_export(st, figure, "ml_feature_importance")
    with st.expander("完整特征重要性表"):
        ordered = table.iloc[np.argsort(-np.abs(values), kind="stable")]
        st.dataframe(ordered)
        st.download_button("下载特征重要性 CSV", ordered.to_csv().encode("utf-8-sig"), "feature_importance.csv",
                           key="ml_importance_csv")


def _plsda_permutation_view(st, result):
    from .plot.linear import permutation_figure
    from .webapp import _plotly_with_export

    with st.expander("PLS-DA 置换检验", expanded=True):
        modes = {
            "cells": "在训练细胞之间置换标签。",
            "groups": "以训练组为单位交换标签，每组内的细胞使用同一标签。",
            "within_groups": "在各训练组内部置换细胞标签。",
        }
        st.caption(modes[result["unit"]])
        count = len(result["scores"])
        st.caption(f"有效置换 {count}/{result['requested']} 次，交叉验证 {result['folds']} 折。")
        if count:
            _plotly_with_export(st, permutation_figure(result), "plsda_permutation")
        else:
            st.info("当前训练划分下未得到可用的置换分数。")


def training_report(st, analyzer, terminal):
    from sklearn.inspection import permutation_importance
    from .webapp import _execute
    from sklearn.metrics import classification_report

    with st.expander(
        "交叉验证与独立测试集" if analyzer.has_holdout_ else "交叉验证与折外预测", expanded=True
    ):
        st.dataframe(
            pd.DataFrame(analyzer.result_["cv_metrics"]).T.rename_axis("CV").reset_index(), hide_index=True
        )
        st.dataframe(analyzer.fold_scores_)
        evaluation = analyzer.result_["evaluation_source"]
        st.dataframe(pd.DataFrame([analyzer.result_["test_metrics"]], index=[evaluation]))
        st.dataframe(
            pd.DataFrame(
                classification_report(
                    analyzer.y_test_, analyzer.prediction_, output_dict=True, zero_division=0
                )
            ).T
        )
        heldout = pd.DataFrame(
            analyzer.probabilities_,
            index=analyzer.test_obs_names_,
            columns=[f"P({label})" for label in analyzer.classes_],
        )
        heldout.insert(0, "prediction", analyzer.prediction_)
        heldout.insert(0, "observed", analyzer.y_test_)
        if "group" in analyzer.partition_:
            heldout.insert(0, "group", analyzer.partition_.loc[heldout.index, "group"])
        st.download_button(
            "下载独立测试集逐细胞预测" if analyzer.has_holdout_ else "下载折外预测",
            heldout.to_csv(index_label="cell").encode("utf-8-sig"),
            f"{evaluation}_predictions.csv",
        )
        if not analyzer.search_results_.empty:
            if analyzer.has_holdout_:
                st.caption("网格评分和交叉验证指标来自训练集。独立测试指标只使用预留细胞或预留组。")
            st.dataframe(
                analyzer.search_results_.assign(params=lambda df: df.params.map(str)), hide_index=True
            )
        st.json(analyzer.training_config_, expanded=False)
        st.download_button(
            "下载细胞划分与验证折",
            analyzer.partition_.to_csv(index_label="cell").encode("utf-8-sig"),
            "partitions.csv",
        )
    if hasattr(analyzer, "feature_importance_"):
        st.subheader("特征重要性解释")
        _feature_importance_view(st, analyzer)
    if hasattr(analyzer, "plsda_permutation_"):
        _plsda_permutation_view(st, analyzer.plsda_permutation_)
    with st.expander("模型解释与保存"):
        repeats = st.number_input("置换重要性重复次数", 1, 30, 5, key="ml_perm_repeats")
        if st.button(
            "计算测试集置换重要性",
            key="ml_perm",
            disabled=not analyzer.has_holdout_,
            help="启用独立测试集后可计算测试集置换重要性。",
        ):

            def compute(progress):
                progress(0.2, "计算测试集置换重要性")
                scores = permutation_importance(
                    analyzer.model_,
                    analyzer.X_test_,
                    analyzer.y_test_,
                    scoring="balanced_accuracy",
                    n_repeats=repeats,
                    random_state=analyzer.random_state,
                )
                return pd.DataFrame(
                    {
                        "feature": analyzer.feature_names,
                        "mean": scores.importances_mean,
                        "sd": scores.importances_std,
                    }
                ).sort_values("mean", ascending=False)

            _execute(
                st,
                terminal,
                "计算测试集置换重要性",
                compute,
                on_success=lambda frame: setattr(analyzer, "permutation_", frame),
            )
        if hasattr(analyzer, "permutation_"):
            st.dataframe(analyzer.permutation_, hide_index=True)
        st.download_button(
            "保存已训练模型",
            lambda: dump_model(fitted_bundle(analyzer)),
            file_name=analyzer.model_name_ + ".skops",
            mime="application/octet-stream",
            on_click="ignore",
            key="ml_save",
        )


def prediction_panel(st, data, analyzer, terminal):
    from .file.data import CyESIData
    from .webapp import _execute

    with st.expander("加载模型与预测"):
        source = st.radio(
            "预测模型来源",
            ["已训练模型", "导入模型"],
            index=1 if analyzer is None else 0,
            horizontal=True,
            key="ml_source",
        )
        if source == "导入模型":
            upload = st.file_uploader("模型文件", type=["skops"], key="ml_file")
            if upload is None:
                return
            if st.button("加载模型", key="ml_load"):
                _execute(
                    st,
                    terminal,
                    "加载模型",
                    lambda progress: load_model(upload.getvalue()),
                    on_success=lambda bundle: st.session_state.update(ml_loaded=(upload.file_id, bundle)),
                )
            loaded = st.session_state.get("ml_loaded")
            if not loaded or loaded[0] != upload.file_id:
                return
            bundle = loaded[1]
        elif analyzer is not None:
            bundle = fitted_bundle(analyzer)
        else:
            return
        st.caption(
            tr("训练目标 {0}，输入层 {1}，模型使用 {2} 个特征。请选择采用相同预处理的数据层。").format(
                bundle["target"], bundle["input_layer"], len(bundle["features"])
            )
        )
        predictor_keys = [*bundle.get("numeric_obs", []), *bundle.get("categorical_obs", [])]
        if predictor_keys:
            st.caption(f"预测所需的 obs 字段：{'、'.join(predictor_keys)}")
        target = st.radio("预测数据来源", ["当前数据", "外部 H5AD"], horizontal=True, key="ml_target")
        if target == "外部 H5AD":
            new = st.file_uploader("待预测 H5AD", type=["h5ad"], key="ml_external")
            if new is None:
                return
            cached = st.session_state.get("ml_external_data")
            if not cached or cached[0] != new.file_id:
                try:
                    cached = (new.file_id, CyESIData.read(io.BytesIO(new.getvalue())))
                except Exception as exc:
                    st.error(str(exc))
                    return
                st.session_state.ml_external_data = cached
            target_data = cached[1]
        else:
            target_data = data
        layers = [None, *target_data.layers.keys()]
        layer = st.selectbox(
            "预测输入层",
            layers,
            index=layers.index(bundle["input_layer"]) if bundle["input_layer"] in layers else 0,
            format_func=lambda x: x or "X",
            key="ml_layer",
        )
        has_mz = "mz" in bundle and "mz" in target_data.var
        by_mz = st.checkbox("允许按 m/z 对齐特征", value=has_mz, disabled=not has_mz, key="ml_match_mz")
        ppm = st.number_input("预测特征匹配 ppm", 0.01, 500.0, 5.0, key="ml_ppm") if by_mz else None
        model_identity = analyzer.model_ if source == "已训练模型" else bundle["pipeline"]
        obs_values = target_data.obs.reindex(columns=predictor_keys)
        signature = (
            id(model_identity),
            id(target_data),
            id(target_data.X if layer is None else target_data.layers[layer]),
            layer,
            ppm,
            np.packbits(target_data.cell_keep_mask()).tobytes(),
            np.packbits(target_data.feature_keep_mask()).tobytes(),
            pd.util.hash_pandas_object(obs_values, index=False).to_numpy().tobytes() if predictor_keys else b"",
        )
        if st.button("预测细胞类别", key="ml_predict"):
            _execute(
                st,
                terminal,
                "预测细胞类别",
                lambda progress: predict_cells(bundle, target_data, layer=layer, ppm=ppm),
                on_success=lambda frame: st.session_state.update(ml_predictions=(signature, frame)),
            )
        saved = st.session_state.get("ml_predictions")
        if saved and saved[0] == signature:
            frame = saved[1]
            st.dataframe(frame)
            st.download_button(
                "下载预测与类别概率", frame.to_csv(index_label="cell").encode("utf-8-sig"), "predictions.csv"
            )
            if target == "当前数据":
                dest = st.text_input(
                    "预测类别 obs 列", value="predicted_" + bundle["target"], key="ml_pred_dest"
                ).strip()
                if st.button("保存预测类别", disabled=not dest or dest in data.obs, key="ml_store"):
                    data.obs[dest] = pd.Categorical(frame.prediction.reindex(data.obs_names))
                    st.success("已保存预测类别。")
