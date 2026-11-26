import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from scMM.analysis.statistics import forest_effects
from scMM.analysis.trajectory import infer_branches, store_branches
from scMM.analysis.trends import trend_data
from scMM.file.data import CyESIData
from scMM.plot.group_comparison import bubble_figure, forest_figure
from scMM.trajectory_ui import trajectory_figure
from scMM.webapp import _matplotlib_plotly_bytes


def branched_data():
    clusters = np.repeat(["root", "join", "upper", "lower", "distant"], 5)
    centers = np.array([[0, 0], [1, 0], [2, .9], [2, -.9], [30, 30]])
    position = np.repeat(centers, 5, axis=0)
    position[:, 0] += np.tile(np.linspace(-.08, .08, 5), 5)
    obs = pd.DataFrame({"clusters": clusters, "dose": np.arange(25), "group": np.repeat(["A", "B", "C", "C", "C"], 5)},
                       index=[f"cell{i}" for i in range(25)])
    data = CyESIData(X=np.column_stack((obs.dose + 5., (obs.dose + 1.) ** 2)), obs=obs, obsm={"X_umap": position})
    return data


def test_rooted_branches_reopen_and_filter_trends(tmp_path):
    data = branched_data()
    result = infer_branches(data, "X_umap", "clusters", "root", max_edge=2.)
    assert set(result["paths"]) == {"Trunk", "Branch 1", "Branch 2"}
    assert len(result["junctions"]) == 1
    assert result["cells"].branch.iloc[-5:].isna().all()
    assert result["cells"].pseudotime.dropna().between(0, 1).all()
    store_branches(data, result, "lineage")
    restored = CyESIData.read(data.save(tmp_path / "graph.h5ad"))
    selected = restored.obs.lineage.eq("Branch 1").to_numpy()
    _, frame = trend_data(restored, "dose", ["0"], cell_mask=selected)
    assert frame.index.equals(restored.obs_names[selected])
    chart = trajectory_figure(restored.obsm["X_umap"], np.arange(25), restored.obs_names,
                              restored.uns["trajectory_inference"], [0, 5, 10])
    svg = _matplotlib_plotly_bytes(chart)
    assert b"Manual trajectory" in svg and b"Branch points" in svg and b"<text" in svg


def test_welch_effects_and_group_figures_export():
    matrix = pd.DataFrame({"f1": [1., 3, 5, 5, 8, 10, 12, 15, 16], "f2": [2., 3, 4, 4, 5, 6, 2, 6, 7]})
    groups = pd.Series(np.repeat(["control", "drug 1", "drug 2"], 3))
    effects = forest_effects(matrix, groups, "control", ["drug 1", "drug 2"])
    ci = ttest_ind([5., 8, 10], [1., 3, 5], equal_var=False).confidence_interval()
    np.testing.assert_allclose(effects.iloc[0][["lower", "upper"]].astype(float), [ci.low, ci.high])
    matrix_plot = forest_figure(effects, ["f1", "f2"], ["Feature A", "Feature B"],
                                control="control", title="Forest plot matrix", axis="Mean difference")
    assert all(trace.error_x.array is not None for trace in matrix_plot.data)
    assert b"drug 2" in _matplotlib_plotly_bytes(matrix_plot)
    means = matrix.groupby(groups).mean()
    rates = (matrix > 3).groupby(groups).mean()
    plot = bubble_figure(means, rates, ["Feature A", "Feature B"], "Viridis")
    assert np.ptp(plot.data[0].marker.size) > 0
    assert b"Mean intensity" in _matplotlib_plotly_bytes(plot)


def test_trajectory_and_multi_group_controls(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    chart = st.plotly_chart

    def select(figure, *args, **kwargs):
        result = chart(figure, *args, **kwargs)
        if kwargs.get("key", "").startswith("manual_trajectory_") and "test_pick" in st.session_state:
            return {"selection": {"points": [{"customdata": st.session_state.test_pick}]}}
        return result

    monkeypatch.setattr(st, "plotly_chart", select)
    code = """
import streamlit as st
from scMM.webapp import _state, {page}
from test_trajectory_group_comparison import branched_data
_state(st)
if st.session_state.data is None:
    st.session_state.data = branched_data()
{page}()
"""
    viewer = AppTest.from_string(code.format(page="page_discovery"), default_timeout=35).run()
    viewer.toggle(key="trajectory_inference_open").set_value(True).run()
    viewer.selectbox(key="branch_root").set_value("root")
    viewer.number_input(key="branch_distance").set_value(2.)
    viewer.button(key="branch_infer").click().run()
    assert not viewer.exception and not viewer.error
    assert viewer.session_state.data.obs.trajectory_branch.nunique() == 3
    for cell in (0, 10):
        viewer.session_state["test_pick"] = cell
        viewer.run()
        viewer.button(key="branch_anchor_add").click().run()
        assert not viewer.exception
    assert viewer.session_state.data.uns["trajectory_manual_paths"]["X_umap"].tolist() == ["cell0", "cell10"]

    stats = AppTest.from_string(code.format(page="page_analysis"), default_timeout=35)
    stats.session_state["data"] = viewer.session_state.data
    stats.run()
    assert {"相关性分析", "WGCNA"} <= {tab.label for tab in stats.tabs}
    assert not stats.exception
    stats.multiselect(key="differential_features").set_value(["0", "1"])
    stats.radio(key="differential_compare_kind").set_value("分组气泡图").run()
    stats.selectbox(key="group_comparison_group").set_value("group").run()
    stats.button(key="group_comparison_run").click().run()
    assert not stats.exception and not stats.error
    assert stats.button(key="differential_bubbles_export_open")
    stats.radio(key="differential_compare_kind").set_value("森林图矩阵").run()
    stats.button(key="group_comparison_run").click().run()
    assert not stats.exception and not stats.error
    assert stats.button(key="differential_forest_export_open")
    stats.selectbox(key="trend_branch_key").set_value("trajectory_branch").run()
    stats.multiselect(key="trend_branches_trajectory_branch").set_value(["Branch 1"]).run()
    stats.selectbox(key="trend_axis").set_value("dose").run()
    stats.button(key="trend_draw").click().run()
    assert not stats.exception and not stats.error
    used = stats.session_state.trend_plot[1][1].index
    assert len(used) >= 2 and stats.session_state.data.obs.loc[used, "trajectory_branch"].eq("Branch 1").all()
