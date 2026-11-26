"""Streamlit controls for Palantir pseudotime."""

from importlib.util import find_spec

import numpy as np

from .trajectory import calculate, store_result
from .fates import render_fates


def render(context):
    st, data, key = context.st, context.data, context.key
    if data is None:
        st.info("请先加载数据。")
        return
    if find_spec("palantir") is None:
        import subprocess
        import sys

        st.info("首次使用需要在 SCMM 的 Python 环境中安装 Palantir。")
        if not st.button("安装 Palantir 依赖", key=f"{key}_install"):
            return

        def install(progress):
            progress(0.1, "安装 Palantir 依赖")
            completed = subprocess.run(
                [sys.executable, "-m", "pip", "install", "palantir>=1.4.4,<2"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=600,
            )
            if completed.returncode:
                raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
            return True

        if context.execute("安装 Palantir 依赖", install):
            import importlib

            importlib.invalidate_caches()
            st.rerun()
        return
    roots = data.obs_names[data.cell_keep_mask()].tolist()
    if len(roots) < 5:
        st.info("Palantir 至少需要五个有效细胞。")
        return
    representations = [None, *data.obsm]
    rep = st.selectbox(
        "轨迹输入",
        representations,
        format_func=lambda x: x or "当前 X（所选 layer）",
        index=representations.index("X_pca") if "X_pca" in data.obsm else 0,
        key=f"{key}_rep",
    )
    if rep is not None:
        finite = np.isfinite(np.asarray(data.obsm[rep])).all(axis=1)
        roots = [cell for cell in roots if finite[data.obs_names.get_loc(cell)]]
        if len(roots) < 5:
            st.info("Palantir 至少需要五个有效细胞。")
            return
    root = st.selectbox("Root cell", roots, key=f"{key}_root")
    terminals = st.multiselect(
        "终末细胞（留空自动推断）", [cell for cell in roots if cell != root], key=f"{key}_terminals"
    )
    a, b, c = st.columns(3)
    neighbors = a.number_input(
        "轨迹图邻居数", 2, len(roots) - 1, min(30, len(roots) - 1), key=f"{key}_neighbors"
    )
    components = b.number_input(
        "Diffusion components", 2, len(roots) - 2, min(10, len(roots) - 2), key=f"{key}_components"
    )
    waypoints = c.number_input(
        "Palantir 路标数", 2, len(roots), min(1200, len(roots)), key=f"{key}_waypoints"
    )
    with st.expander("Palantir 高级参数"):
        a, b, c = st.columns(3)
        alpha = a.number_input("扩散核归一化 α", 0.0, 1.0, 0.0, 0.1, key=key + "_alpha")
        seed = b.number_input("随机种子", 0, 2147483647, 42, key=key + "_seed")
        iterations = c.number_input("伪时间最大迭代次数", 1, 200, 25, key=key + "_iterations")
        exact = st.checkbox("使用所选细胞作为精确起点", True, key=key + "_exact")
    if st.button("运行 Palantir", key=f"{key}_run"):
        answer = context.execute(
            "Palantir",
            lambda progress: calculate(
                data,
                rep,
                root,
                neighbors,
                components,
                waypoints,
                seed,
                progress,
                terminals=terminals,
                alpha=alpha,
                exact_root=exact,
                max_iterations=iterations,
            ),
            on_success=lambda answer: store_result(data, answer),
        )
        if answer is not None:
            st.success("已保存 Palantir 伪时间和扩散分量。")
            if answer[0].branch_probs.shape[1] == 0:
                st.info("本次未推断出终末细胞。可指定终末细胞以计算命运概率。")
    if "palantir_pseudotime" in data.obs and "X_palantir_diffusion" in data.obsm:
        from scMM.webapp import _plot_embedding

        _plot_embedding(
            st,
            data,
            "X_palantir_diffusion",
            "obs",
            "palantir_pseudotime",
            None,
            "Viridis",
            "Plotly",
            chart_key=f"{key}_diffusion",
        )
        render_fates(context)
