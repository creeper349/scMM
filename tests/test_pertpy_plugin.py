"""Regressions for replicate counting and the SCMM/worker boundary."""

import numpy as np
import pandas as pd
import pytest

from plugins.scmm_pertpy import analysis
from plugins.scmm_pertpy.composition import analyze_composition
from scMM.file.data import CyESIData


def test_latent_write_aligns_by_cell_and_round_trips(monkeypatch, tmp_path):
    data = CyESIData(
        X=np.array([[0, 1, 9], [1, 2, 9], [1, 3, 9], [2, 4, 9], [3, 5, 9], [6, 9, 9]], dtype=float),
        obs=pd.DataFrame(
            {
                "condition": ["ctrl", "dose", "ctrl", "dose", "other", "dose"],
                "batch": ["one", "one", "two", "two", "two", "two"],
                "cell_keep_scope": [1, 1, 1, 1, 1, 0],
            },
            index=list("abcdef"),
        ),
        var=pd.DataFrame({"feature_keep_scope": [1, 0, 1]}, index=["m1", "m2", "m3"]),
    )

    def worker(task, arrays, progress, **options):
        assert task == "latent" and options["control"] == "ctrl"
        assert arrays["strata"].tolist() == ["one", "one", "two", "two"]
        assert arrays["groups"].tolist() == ["ctrl", "dose", "ctrl", "dose"]
        np.testing.assert_array_equal(arrays["matrix"], data.X[:4, [0, 2]])
        return {"coordinates": np.arange(4, dtype=float).reshape(4, 1)}

    monkeypatch.setattr(analysis, "run_analysis", worker)
    coordinates = analysis.cell_space(
        data,
        "condition",
        ["ctrl", "dose"],
        "ctrl",
        None,
        lambda *_: None,
        batch="batch",
        method="LDA",
        dimensions=2,
        scale=False,
        umap_neighbors=15,
        min_dist=0.3,
        seed=42,
    )
    assert coordinates.columns.tolist() == ["LD1", "constant"]
    key = analysis.store_cell_space(
        data, coordinates.iloc[::-1], "perturbation", {"method": "LDA", "source_layer": None}
    )
    assert key == "X_perturbation"
    assert analysis.store_cell_space(data, coordinates, key, {}) == "X_perturbation_2"
    restored = CyESIData.read(data.save(tmp_path / "latent.h5ad"))
    np.testing.assert_array_equal(restored.obsm[key][:4, 0], np.arange(4))
    assert np.isnan(restored.obsm[key][4:]).all()
    assert restored.uns["pertpy_cell_spaces"][key]["method"] == "LDA"


def test_distance_similarity_has_explicit_zero_and_nonzero_profiles():
    matrix = pd.DataFrame([[0, 2, 4], [2, 0, 4], [4, 4, 0]], index=["C", "A", "B"], columns=["C", "A", "B"])
    profiles = pd.DataFrame([[0.0, 0], [2, 1], [-2, -1]], index=matrix.index)
    kernel, width = analysis.similarity_matrix(matrix, profiles, "distance")
    assert width == 4
    np.testing.assert_allclose(np.diag(kernel), 1)
    assert kernel.loc["C", "A"] > kernel.loc["C", "B"]
    signed, _ = analysis.similarity_matrix(matrix, profiles, "cosine")
    assert signed.index.tolist() == ["A", "B"]
    assert signed.loc["A", "B"] == pytest.approx(-1.0)


def test_composition_uses_replicate_proportions_and_only_shared_pairs():
    rows = []
    # The first control replicate is larger, but both controls receive equal weight.
    for condition, sizes in {
        "ctrl": {"A": (80, 20), "B": (0, 10)},
        "dose": {"A": (9, 1), "B": (5, 5), "C": (20, 0)},
    }.items():
        for sample, (x, y) in sizes.items():
            rows.extend([(condition, sample, "x")] * x + [(condition, sample, "y")] * y)
    obs = pd.DataFrame(
        rows, columns=["condition", "donor", "subgroup"], index=list(map(str, range(len(rows))))
    )
    obs["independent"] = obs["condition"] + ":" + obs["donor"]
    data = CyESIData(X=np.ones((len(obs), 1)), obs=obs)
    options = dict(min_cells=1, permutations=99, seed=5, reference=None, warmup=100, draws=100, fdr=0.05)

    def run(method, unit):
        return analyze_composition(
            data,
            "condition",
            ["ctrl", "dose"],
            "ctrl",
            "subgroup",
            unit,
            lambda *_: None,
            method=method,
            **options,
        )

    pair = run("paired", "donor")
    assert pair["counts"].loc[("ctrl", "B"), "x"] == 0
    result = pair["changes"].set_index("subgroup").loc["x"]
    assert result["n_treatment"] == result["n_control"] == 2
    assert result["delta_pp"] == pytest.approx(30)
    assert np.isfinite(result["fdr"])
    independent = run("permutation", "independent")["changes"].set_index("subgroup").loc["x"]
    assert independent["n_treatment"] == 3 and independent["n_control"] == 2
    with pytest.raises(ValueError, match="Replicates are shared"):
        run("permutation", "donor")
