"""Summarise paired ranges and estimate total-order indices and numerical errors."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run_fig8 import OUT, STAGES, YEARS, PARAMS, RANGES, make_design

ORDER = ["A", "B", *PARAMS]


def total_effect(cube):
    """Jansen total-order estimator. Axes: scramble, base row, A/B/hybrids."""
    variance = np.var(cube[:, :, :2], ddof=0)
    if not variance > 0:
        raise ValueError("A constant response does not identify sensitivity indices.")
    differences = cube[:, :, 2:] - cube[:, :, :1]
    return np.mean(differences**2, axis=(0, 1)) / (2 * variance)


def estimate(cube):
    full = total_effect(cube)
    leave_one_out = np.stack([total_effect(np.delete(cube, i, axis=0))
                              for i in range(len(cube))])
    return full, leave_one_out


def half_width(replicates):
    count = len(replicates)
    centred = replicates - replicates.mean(axis=0)
    se = np.sqrt((count - 1) / count * (centred**2).sum(axis=0))
    return student.ppf(.975, count - 1) * se


def read_group(stage, year, scenario):
    raw = pd.read_csv(OUT / "raw" / f"{stage}_{year}_{scenario}.csv.gz",
                      float_precision="round_trip")
    design = make_design(scenario)
    pd.testing.assert_frame_equal(raw[design.columns], design, check_exact=True)
    assert (raw.eligible_export_seeds.nunique() == 1 and
            raw.baseline_annual_imports_usd.nunique() == 1)
    reference = raw.loc[raw.block == "default"].iloc[0]
    # The original distribution used the first 128 rows of A and B in each net.
    marginal = raw.loc[raw.block.isin(["A", "B"]) & (raw.base_row < 128)]
    assert len(marginal) == 2048
    q05, median, q95 = marginal.fulfilment.quantile([.05, .5, .95]) * 100
    design_rows = raw[raw.scramble >= 0]
    paired = design_rows.pivot(index=["scramble", "base_row"], columns="block",
                               values="unmet_usd").sort_index()[ORDER]
    cube = paired.to_numpy().reshape(8, 512, len(ORDER))
    assert np.isfinite(cube).all()
    summary = dict(stage=stage, year=year, scenario=scenario,
                   exporters=int(reference.eligible_export_seeds),
                   baseline_usd=reference.baseline_annual_imports_usd,
                   paired_rows=len(design_rows), distribution_n=len(marginal),
                   reference_pct=100 * reference.fulfilment, reference_usd=reference.unmet_usd,
                   q05_pct=q05, median_pct=median, q95_pct=q95,
                   mean_unmet_usd=marginal.unmet_usd.mean(),
                   full_pct=100 * (marginal.unmet_usd < 1e-6).mean())
    sample = marginal[["scramble", "block", "base_row", "unmet_usd", "fulfilment"]].copy()
    sample.insert(0, "scenario", scenario)
    sample.insert(0, "stage", stage)
    sample.insert(0, "year", year)
    return summary, sample, estimate(cube)


def summarise():
    summaries, effects, changes, samples = [], [], [], []
    for year in YEARS:
        for stage in STAGES:
            group, indices, omitted = {}, {}, {}
            for scenario in RANGES:
                stats, sample, (st, jack) = read_group(stage, year, scenario)
                group[scenario] = stats
                indices[scenario], omitted[scenario] = st, jack
                summaries.append(stats)
                samples.append(sample)
                widths = half_width(jack)
                for j, param in enumerate(PARAMS):
                    effects.append(dict(year=year, stage=stage, scenario=scenario,
                                        parameter=param, ST=st[j], halfwidth=widths[j],
                                        lower=st[j]-widths[j], upper=st[j]+widths[j]))
            old, new = group["original"], group["narrow"]
            assert old["reference_usd"] == new["reference_usd"]
            diff = indices["narrow"] - indices["original"]
            widths = half_width(omitted["narrow"] - omitted["original"])
            change = dict(year=year, stage=stage, exporters=old["exporters"],
                          original_mean_usd=old["mean_unmet_usd"],
                          narrow_mean_usd=new["mean_unmet_usd"],
                          reduction_pct=100 * (1 - new["mean_unmet_usd"]/old["mean_unmet_usd"]))
            for j, name in enumerate(PARAMS):
                change[name + "_original_ST"] = indices["original"][j]
                change[name + "_narrow_ST"] = indices["narrow"][j]
                change[name + "_change_ST"] = diff[j]
                change[name + "_paired_halfwidth"] = widths[j]
            changes.append(change)
    pd.DataFrame(summaries).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(effects).to_csv(OUT / "sobol.csv", index=False)
    pd.DataFrame(changes).to_csv(OUT / "comparison.csv", index=False)
    pd.concat(samples, ignore_index=True).to_csv(OUT / "distribution.csv.gz", index=False)


if __name__ == "__main__":
    summarise()
