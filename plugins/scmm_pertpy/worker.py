"""Run Pertpy in its own Python environment."""

import json
import sys
from pathlib import Path


def _distances(data, pt, options):
    import numpy as np

    conditions = options["conditions"]
    settings = dict(groupby="condition", groups=conditions, show_progressbar=False, n_jobs=1)
    distance = pt.tl.Distance(
        metric=options["metric"], obsm_key="input", cell_wise_metric=options["cell_metric"]
    )
    matrix = distance.pairwise(data, **settings)
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError(
            "This distance is undefined for the selected conditions. Check for constant profiles or choose another metric."
        )
    profiles = data.to_df().groupby(data.obs["condition"], observed=True).mean().loc[conditions]
    result = {
        "distances": matrix.loc[conditions, conditions],
        "signatures": profiles.sub(profiles.loc[options["control"]], axis=1),
    }
    if options["bootstrap"]:
        _, variance = distance.pairwise(
            data,
            bootstrap=True,
            n_bootstrap=options["bootstrap"],
            random_state=options["seed"],
            **settings,
        )
        result["bootstrap_sd"] = np.sqrt(variance.loc[conditions, conditions].clip(lower=0))
    if options["permutations"]:
        test = pt.tl.DistanceTest(
            options["metric"],
            n_perms=options["permutations"],
            obsm_key="input",
            correction="fdr_bh",
            cell_wise_metric=options["cell_metric"],
        )
        np.random.seed(options["seed"])
        result["tests"] = test(data, groupby="condition", contrast=options["control"], show_progressbar=False)
    return result


def run(directory):
    import anndata as ad
    import numpy as np
    import pandas as pd
    import pertpy as pt

    options = json.loads((directory / "options.json").read_text(encoding="utf-8"))
    with np.load(directory / "input.npz", allow_pickle=False) as inputs:
        groups, matrix = inputs["groups"], inputs["matrix"]
        task = options["task"]
        if task == "composition":
            from .composition import fit_sccoda

            result = fit_sccoda(pt, matrix, groups, options)
        else:
            obs = pd.DataFrame(
                {"condition": pd.Categorical(groups, categories=options["conditions"])},
                index=[str(i) for i in range(len(groups))],
            )
            data = ad.AnnData(X=matrix, obs=obs)
            data.obsm["input"] = matrix
            if task == "latent":
                from .spaces import latent_space

                data.obs["stratum"] = inputs["strata"]
                np.save(directory / "coordinates.npy", latent_space(data, pt, options), allow_pickle=False)
                return
            if task == "space":
                from .spaces import condition_space

                result = condition_space(data, pt, options)
            else:
                result = _distances(data, pt, options)
    for name, frame in result.items():
        frame.to_json(directory / f"{name}.json", orient="split", double_precision=15)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
