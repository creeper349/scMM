import numpy as np
import pandas as pd
import plotly.express as px

from scMM.analysis.statistics import compare_groups, differential_summary, numeric_association
from scMM.plot.export import render_figure
from scMM.webapp import _match_distribution_colors


def test_group_tests_and_permutation_association():
    rng = np.random.default_rng(12)
    a, b, c = [rng.normal(mean, .2, 30) for mean in [0, 2, 4]]
    for method in ["ANOVA", "Kruskal-Wallis"]:
        assert compare_groups([a, b, c], method)[1] < .001
    for method in ["Welch", "Mann-Whitney"]:
        assert compare_groups([a, c], method)[1] < .001
    x = np.arange(40.)
    result = numeric_association(x, -2 * x + rng.normal(0, .1, 40), permutations=199)
    assert result["pearson_r"] < -.99
    assert result["r2"] > .99
    assert result["permutation_p"] <= .01
    assert (result["line"].upper >= result["line"].lower).all()


def test_association_switches_density_style_without_recomputing_and_exports_svg():
    import json

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import numpy as np
import streamlit as st
from scMM.file.data import CyESIData
from scMM.i18n import localize
from scMM.webapp import _association_ui, _state
_state(st)
if st.session_state.data is None:
    rng = np.random.default_rng(9)
    x = rng.normal(size=110)
    st.session_state.data = CyESIData(np.column_stack([x, x + rng.normal(size=len(x))]))
_association_ui(localize(st), st.session_state.data)
""", default_timeout=30).run()
    next(button for button in app.button if button.label == "计算相关性与置换检验").click().run()
    result = app.session_state.association_result[2]
    for style in ("Hexbin", "Contour"):
        app.selectbox(key="association_style").set_value(style).run()
        assert not app.exception and not app.error
        assert app.session_state.association_result[2] is result
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        assert spec["layout"]["meta"]["scmm_density_style"] == style
        assert "Pearson r = " in spec["layout"]["title"]["text"] and "R²" not in spec["layout"]["title"]["text"]
        assert any(trace.get("name") == "线性拟合" for trace in spec["data"])
        assert any(trace.get("fill") == "tonexty" for trace in spec["data"])
        if style == "Hexbin":
            app.slider(key="association_density_grid_Hexbin").set_value(12).run()
            updated = json.loads(app.get("plotly_chart")[0].proto.spec)
            assert updated["data"][0]["x"] != spec["data"][0]["x"]
    app.number_input(key="association_contour_bandwidth").set_value(2.4)
    app.number_input(key="association_contour_bands").set_value(5)
    app.slider(key="association_contour_cutoff").set_value(15).run()
    tuned = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert len(tuned["layout"]["shapes"]) == 5
    assert tuned["layout"]["shapes"][0]["path"] != spec["layout"]["shapes"][0]["path"]
    assert app.session_state.association_result[2] is result
    app.checkbox(key="association_contour_fill").uncheck()
    app.checkbox(key="association_contour_points").uncheck().run()
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert spec["layout"]["shapes"] and not spec["layout"]["meta"]["scmm_overlay_points"]
    assert all(shape["fillcolor"] == "rgba(0,0,0,0)" for shape in spec["layout"]["shapes"])
    app.button(key="numeric_association_export_open").click().run()
    assert app.selectbox(key="numeric_association_cmap").value == "Lavender to gold"
    app.button(key="numeric_association_export_open").click()
    app.button(key="numeric_association_preview").click().run()
    assert not app.exception and not app.error
    svg = app.session_state["numeric_association_matplotlib_preview"]["payload"]
    assert b"<text" in svg and b"OLS fit" in svg and b"95% CI" in svg and b"Permutation p" in svg
    assert b"Pearson r = " in svg and "R²".encode("utf-8") not in svg


def test_association_uses_independent_log_scales():
    x = np.array([-1., 0., 1., 10., 100., 1000., 10000.])
    y = np.array([3., 1., 2., 4., 8., 16., 32.])
    x_only = numeric_association(x, y, log_x=True, permutations=99)
    assert x_only["n"] == 5
    np.testing.assert_array_equal(x_only["points"].x, [0., 1., 2., 3., 4.])
    np.testing.assert_array_equal(x_only["points"].y, y[2:])
    both = numeric_association(x, y, log_x=True, log_y=True, permutations=99)
    assert np.isclose(both["r2"], 1.)
    np.testing.assert_allclose(both["points"].y, np.log10(y[2:]))


def test_association_overlay_and_margins_preserved_in_preview_and_svg():
    import json

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import numpy as np
import streamlit as st
from scMM.file.data import CyESIData
from scMM.i18n import localize
from scMM.webapp import _association_ui, _state

_state(st)
if st.session_state.data is None:
    x = np.r_[0., np.geomspace(.1, 100, 19)]
    st.session_state.data = CyESIData(
        np.column_stack([np.tile(x, 2), np.r_[x**2, 2*x**2], np.r_[x + 1, x + 3]]))
    st.session_state.data.obs["condition"] = ["Day"] * 20 + ["Night"] * 20
_association_ui(localize(st), st.session_state.data)
""", default_timeout=30).run()
    app.selectbox(key="association_mode").set_value("按 obs 分组比较").run()
    app.selectbox(key="association_x_distribution").set_value("KDE")
    app.selectbox(key="association_y_distribution").set_value("Histogram")
    app.checkbox(key="association_log_x").check()
    app.checkbox(key="association_log_y").check()
    app.number_input(key="association_permutations").set_value(99).run()
    next(button for button in app.button if button.label == "计算相关性与置换检验").click().run()
    assert not app.exception and not app.error
    result, skipped = app.session_state.association_result[2]
    assert not skipped
    assert {name: group["n"] for name, group in result.items()} == {"Day": 19, "Night": 19}
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert spec["layout"]["xaxis2"]["type"] == spec["layout"]["yaxis2"]["type"] == "log"
    assert spec["layout"]["xaxis"]["matches"] == "x2"
    assert spec["layout"]["yaxis3"]["matches"] == "y2"
    colors = {trace["meta"]: trace["marker"]["color"] for trace in spec["data"] if trace["type"] == "scattergl"}
    assert len(set(colors.values())) == 2
    assert all("Pearson r = " in trace["name"] and "R²" not in trace["name"]
               for trace in spec["data"] if trace["type"] == "scattergl")
    for fill in ("tozerox", "tozeroy"):
        margins = [trace for trace in spec["data"] if trace.get("fill") == fill]
        assert {trace["name"]: trace["line"]["color"] for trace in margins} == colors
    app.number_input(key="association_x_bandwidth").set_value(2.).run()
    tuned = json.loads(app.get("plotly_chart")[0].proto.spec)
    for fill in ("tozeroy", "tozerox"):
        before = [trace["y"] for trace in spec["data"] if trace.get("fill") == fill]
        after = [trace["y"] for trace in tuned["data"] if trace.get("fill") == fill]
        assert (after != before) == (fill == "tozeroy")

    app.checkbox(key="association_show_fit").uncheck().run()
    assert app.session_state.association_result[2][0] is result
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert not any(trace.get("name") == "线性拟合" or trace.get("fill") == "tonexty" for trace in spec["data"])
    app.button(key="numeric_association_export_open").click().run()
    assert app.text_input(key="numeric_association_xlabel").value == "feature · 0"
    app.button(key="numeric_association_export_open").click()
    app.button(key="numeric_association_preview").click().run()
    assert not app.exception and not app.error
    svg = app.session_state["numeric_association_matplotlib_preview"]["payload"]
    assert b"<text" in svg and b"axes_3" in svg and b"Day" in svg and b"Night" in svg
    assert b"OLS fit" not in svg and b"95% CI" not in svg
    assert b"Pearson r = " in svg and "R²".encode("utf-8") not in svg

    app.selectbox(key="association_mode").set_value("叠加多个变量对").run()
    app.selectbox(key="association_x_1").set_value("feature · 1").run()
    next(button for button in app.button if button.label == "计算相关性与置换检验").click().run()
    assert not app.exception and not app.error
    result, skipped = app.session_state.association_result[2]
    assert not skipped and list(result) == ["feature · 1 vs feature · 0", "feature · 2 vs feature · 1"]
    assert app.session_state.association_result[:2] == ("X variable", "Y variable")


def test_differential_summary_fc_direction_and_thresholds():
    result = pd.DataFrame({"feature_id": ["up", "down", "weak", "equal", "untested"],
                           "log2_fold_change": [2., -2., .5, 0., 3.],
                           "fdr": [.01, .02, .01, .01, np.nan]})
    summary = differential_summary(result, fdr_limit=.05, log2fc_limit=1.)
    np.testing.assert_allclose(summary.FC, [4., .25, np.sqrt(2), 1., 8.])
    assert summary.direction.tolist() == ["上调", "下调", "上调", "不变", "上调"]
    assert summary.regulation.tolist() == ["上调", "下调", "无显著变化", "无显著变化", "无法判定"]
    assert "FC" not in result


def test_grouped_facets_preserve_positions_and_pvalue_in_svg():
    frame = pd.DataFrame({
        "feature": np.repeat(["f1", "f2"], 24),
        "group": np.tile(np.repeat(["control", "treated", "other"], 8), 2),
        "intensity": np.arange(48.) + 1,
    })
    figure = px.violin(frame, x="group", y="intensity", color="group", facet_col="feature", box=True, points="all")
    _match_distribution_colors(figure)
    for trace in figure.data:
        assert trace.marker.color == trace.fillcolor == trace.line.color
    figure.add_annotation(x=.5, y=1.02, xref="x domain", yref="y domain", text="p=0.001", showarrow=False)
    svg = render_figure(figure, file_format="svg").decode()
    assert "control" in svg and "treated" in svg and "other" in svg
    assert "f1" in svg and "f2" in svg
    assert "p=0.001" in svg
    assert "axes_2" in svg
    assert "<text" in svg
