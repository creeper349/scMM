"""Subgroup composition with samples or donors as the inference units."""

import numpy as np
import pandas as pd


def composition_counts(data, condition, subgroup, conditions, unit=None, min_cells=1):
    cells = data.obs[[condition, subgroup, *([unit] if unit else [])]].loc[data.cell_keep_mask()]
    cells = cells.dropna()
    group = cells[condition].astype(str)
    cells = cells.loc[group.isin(conditions)]
    group = group.loc[cells.index].rename("condition")
    label = cells[subgroup].astype(str).rename("subgroup")
    if unit is None:
        counts = pd.crosstab(group, label).rename_axis("condition")
    else:
        sample = cells[unit].astype(str).rename("replicate")
        counts = pd.crosstab([group, sample], label)
    counts = counts.loc[counts.sum(axis=1) >= min_cells]
    counts = counts.loc[:, counts.sum(axis=0) > 0]
    observed = set(counts.index.get_level_values("condition"))
    if observed != set(conditions):
        missing = ", ".join(name for name in conditions if name not in observed)
        raise ValueError("No usable subgroup observations for: " + missing)
    return counts.loc[list(conditions)]


def proportion_changes(fractions, conditions, control, permutations, paired, seed):
    from scipy.stats import false_discovery_control, permutation_test

    def mean_diff(a, b, axis):
        return a.mean(axis=axis) - b.mean(axis=axis)

    reference = fractions.xs(control, level="condition")
    rng = np.random.default_rng(seed)
    frames = []
    for condition in conditions:
        if condition == control:
            continue
        treated = fractions.xs(condition, level="condition")
        shared = treated.index.intersection(reference.index)
        if paired:
            treated = treated.loc[shared]
            compare = reference.loc[shared]
        elif len(shared):
            raise ValueError(
                f"Replicates are shared between {control!r} and {condition!r}. Choose paired permutation or independent IDs."
            )
        else:
            compare = reference
        contrast = pd.DataFrame(
            {
                "condition": condition,
                "subgroup": fractions.columns,
                "n_treatment": len(treated),
                "n_control": len(compare),
                "treatment_fraction": treated.mean(),
                "control_fraction": compare.mean(),
            }
        ).reset_index(drop=True)
        contrast["delta_pp"] = (contrast["treatment_fraction"] - contrast["control_fraction"]) * 100
        if min(len(treated), len(compare)) >= 2:
            result = permutation_test(
                (treated.to_numpy(), compare.to_numpy()),
                mean_diff,
                vectorized=True,
                axis=0,
                permutation_type="samples" if paired else "independent",
                n_resamples=permutations,
                batch=128,
                random_state=rng,
            )
            contrast["p_value"] = result.pvalue
        else:
            contrast["p_value"] = np.nan
        frames.append(contrast)
    table = pd.concat(frames, ignore_index=True)
    valid = table["p_value"].notna()
    table["fdr"] = np.nan
    table.loc[valid, "fdr"] = false_discovery_control(table.loc[valid, "p_value"].to_numpy())
    return table


def analyze_composition(
    data,
    group,
    selected,
    control,
    subgroup,
    unit,
    progress,
    *,
    method,
    min_cells,
    permutations,
    seed,
    reference,
    warmup,
    draws,
    fdr,
):
    counts = composition_counts(data, group, subgroup, selected, unit, min_cells)
    fractions = counts.div(counts.sum(axis=1), axis=0)
    result = {"counts": counts, "fractions": fractions}
    progress(0.15, "汇总细胞亚群")
    if method in {"permutation", "paired"}:
        result["changes"] = proportion_changes(
            fractions, selected, control, permutations, method == "paired", seed
        )
    elif method == "scCODA":
        from .runtime import run_analysis

        values = counts.index.get_level_values("condition").to_numpy(dtype=str)
        if len(counts.columns) < 2:
            raise ValueError("scCODA requires at least two observed subgroups.")
        if counts.index.get_level_values("replicate").duplicated().any():
            raise ValueError(
                "For shared replicate IDs use paired permutation. This scCODA model uses independent samples."
            )
        if pd.Series(values).value_counts().min() < 2:
            raise ValueError("scCODA requires at least two replicate observations per condition.")
        output = run_analysis(
            "composition",
            {"matrix": counts.to_numpy(), "groups": values},
            progress,
            jax=True,
            conditions=[control, *(g for g in selected if g != control)],
            subgroups=counts.columns.tolist(),
            reference=reference,
            warmup=warmup,
            draws=draws,
            fdr=fdr,
            seed=seed,
        )
        result["changes"] = output["composition_effects"]
        result["fit"] = output["composition_fit"]
    return result


def fit_sccoda(pertpy, matrix, groups, options):
    from anndata import AnnData

    condition_codes = {name: f"condition_{i}" for i, name in enumerate(options["conditions"])}
    names = options["subgroups"]
    subgroup_codes = {name: f"subgroup_{i}" for i, name in enumerate(names)}
    labels = [condition_codes[name] for name in groups]
    obs = pd.DataFrame(
        {"condition": pd.Categorical(labels, categories=list(condition_codes.values()))},
        index=[str(i) for i in range(len(labels))],
    )
    work = AnnData(X=matrix.astype(float), obs=obs, var=pd.DataFrame(index=list(subgroup_codes.values())))
    ref = options["reference"]
    if ref is not None and ref not in subgroup_codes:
        raise ValueError("Select an observed subgroup for the reference or use automatic selection.")
    model = pertpy.tl.Sccoda()
    model.prepare(work, formula="condition", reference_cell_type=subgroup_codes.get(ref, "automatic"))
    model.run_nuts(work, num_warmup=options["warmup"], num_samples=options["draws"], rng_key=options["seed"])
    model.set_fdr(work, est_fdr=options["fdr"])
    effects = model.get_effect_df(work).copy()
    effects["credible"] = model.credible_effects(work).reindex(effects.index)
    effects = effects.reset_index()
    condition_names = {f"condition[T.{code}]": name for name, code in condition_codes.items()}
    subgroup_names = {code: name for name, code in subgroup_codes.items()}
    effects.iloc[:, 0] = effects.iloc[:, 0].map(condition_names)
    effects.iloc[:, 1] = effects.iloc[:, 1].map(subgroup_names)
    effects = effects.rename(columns={effects.columns[0]: "condition", effects.columns[1]: "subgroup"})
    metadata = work.uns["scCODA_params"]
    summary = pd.DataFrame(
        {
            "reference_subgroup": [subgroup_names[metadata["reference_cell_type"]]],
            "expected_fdr": [options["fdr"]],
            "posterior_draws": [options["draws"]],
        }
    )
    return {"composition_effects": effects, "composition_fit": summary}
