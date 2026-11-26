from .analysis.batch_effects import correct_batches


def render_batch(st, data, terminal, extensions):
    from .webapp import _choice, _execute

    st.subheader("批次效应校正")
    a, b = st.columns(2)
    options = ["location_scale", "linear", "combat", *extensions]
    index, method_help = _choice("preprocess.batch_method", options)
    method = a.selectbox(
        "批次校正方法",
        options,
        index=index,
        key="batch_method",
        help=method_help,
    )
    keys = list(data.obs)
    batch = b.selectbox(
        "批次标签（obs）",
        keys,
        index=keys.index("source_file") if "source_file" in keys else 0,
        key="batch_key",
    )
    params = {}
    covariates = []
    extension = extensions.get(method)
    if method == "location_scale":
        params["center"] = a.selectbox("中心统计量", ["median", "mean"], key="batch_center")
        groups = data.obs.loc[data.cell_keep_mask(), batch].dropna().astype(str).unique().tolist()
        params["reference"] = b.selectbox(
            "参考批次", [None, *groups], format_func=lambda x: x or "所有批次", key="batch_reference"
        )
        params["scale"] = a.checkbox("同时校正批次内标准差", key="batch_scale")
    else:
        covariates = st.multiselect(
            "保留的生物协变量",
            [key for key in keys if key != batch],
            key="batch_covariates",
            help="可保留实验条件或连续协变量。协变量须能与批次效应独立估计。",
        )
        if extension and extension.parameters:
            params = extension.parameters(st, data, f"batch_{method}")
    name = st.text_input("校正结果 layer 名称", f"batch_{method}", key=f"batch_layer_{method}")
    if st.button("运行批次校正", key="batch_apply"):

        def compute(progress):
            progress(0.1, "运行批次校正")
            dest = correct_batches(
                data,
                batch,
                method,
                layer_name=name,
                covariates=covariates,
                algorithm=extension.run if extension else None,
                **params,
            )
            progress(0.95, "保存校正数据层")
            return dest

        if _execute(st, terminal, "批次效应校正", compute, "preprocess") is not None:
            st.rerun()
