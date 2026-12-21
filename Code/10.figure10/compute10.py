"""Pair each positive-export origin with its own unbuffered annual loss."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "tables"
STAGES = ("upstream", "midstream", "downstream")
YEARS = (2015, 2018, 2021, 2025)
ALPHA, BETA = .007, .001


def activation(w, origin, threshold):
    active = np.zeros(len(w), dtype=bool)
    active[origin] = True
    while True:
        loss = ALPHA * w[active].sum(axis=0)
        new = ~active & (loss >= threshold)
        if not new.any():
            return active, loss
        active |= new


def top_membership(values, k=10):
    # Split the remaining positions equally among ties at the boundary.
    cutoff = values.nlargest(k).iloc[-1]
    higher = (values > cutoff).astype(float)
    tied = values == cutoff
    higher.loc[tied] = (k - higher.sum()) / tied.sum()
    return higher


def rank_stats(frame):
    ordered = frame.sort_values(["reach","iso","code"], ascending=[False,True,True])
    weighted = frame.sort_values(["global_fraction","iso","code"], ascending=[False,True,True])
    common = set(ordered.head(10).code) & set(weighted.head(10).code)
    reach_weight = top_membership(frame.reach)
    loss_weight = top_membership(frame.global_fraction)
    rho = frame.reach.rank().corr(frame.global_fraction.rank())
    nonzero = frame[frame.reach > 0]
    return dict(exporters=len(frame), positive_reach=len(nonzero), spearman=rho,
                spearman_positive=nonzero.reach.rank().corr(nonzero.global_fraction.rank()),
                common_top10=len(common), share_top10=len(common)/10,
                tie_adjusted_top10=reach_weight.dot(loss_weight)/10,
                common_iso=" ".join(sorted(frame.loc[frame.code.isin(common),"iso"])),
                reach_leader=ordered.iloc[0].iso, reach_max=ordered.iloc[0].reach,
                max_reach_ties=(frame.reach == frame.reach.max()).sum(),
                loss_leader=weighted.iloc[0].iso, loss_max_pct=100*weighted.iloc[0].global_fraction,
                same_first=ordered.iloc[0].iso==weighted.iloc[0].iso,
                theoretical_max_error=frame.identity_residual.abs().max())


def compute_group(group, reference, stage, year):
    with np.load(INPUT / f"{stage}_{year}.npz") as obj:
        w, codes = obj["weights"], obj["codes"]
    people = group.set_index("code").loc[codes]
    iso = people.iso.to_numpy()
    imports, exports = w.sum(axis=0), w.sum(axis=1)
    assert np.all(imports+exports > 0) and not w.diagonal().any()
    denominator = imports.sum()
    threshold = BETA * (imports+exports)
    eligible = imports > 0
    p10, p25 = np.quantile(imports[eligible], [.10,.25])
    rows = []
    for seed in np.flatnonzero(exports>0):
        active, loss = activation(w, seed, threshold)
        reach = int(active.sum())-1
        assert reach == people.iloc[seed].affected_others
        share = exports[active].sum()/exports.sum()
        fraction = loss.sum()/denominator
        np.testing.assert_allclose(fraction, ALPHA*share, atol=1e-14, rtol=0)
        local = np.divide(loss,imports,out=np.zeros_like(loss),where=eligible)
        assert fraction <= local.max()+1e-14 and local.max() <= ALPHA+1e-14
        row = dict(year=year,stage=stage,code=codes[seed],iso=iso[seed],name=people.iloc[seed]["name"],
                   network_size=len(w), reach=reach, activated_count=int(active.sum()),
                   activated_iso=" ".join(iso[active]), activated_export_fraction=share,
                   global_unmet_usd=loss.sum(), baseline_imports_usd=denominator,
                   global_fraction=fraction, identity_residual=fraction-ALPHA*share)
        for prefix, limit in [("all",0),("p10",p10),("p25",p25)]:
            keep = eligible & (imports >= limit)
            maximum = local[keep].max()
            tied = np.flatnonzero(keep & np.isclose(local, maximum, rtol=1e-12, atol=0))
            # Report the largest baseline among tied buyers, and retain every ID.
            buyer = tied[np.argmax(imports[tied])]
            row.update({prefix+"_cutoff_usd":limit, prefix+"_n":keep.sum(),
                        prefix+"_buyer":iso[buyer],prefix+"_tied_buyers":" ".join(iso[tied]),
                        prefix+"_imports_usd":imports[buyer],prefix+"_unmet_usd":loss[buyer],
                        prefix+"_max_fraction":maximum})
        rows.append(row)
    values = pd.DataFrame(rows)
    check = reference[(reference.stage==stage)&(reference.year==year)].iloc[0]
    assert len(values)==check.exporters
    np.testing.assert_allclose(values.global_unmet_usd.mean(),check.reference_usd,rtol=1e-11)
    np.testing.assert_allclose(100*(1-values.global_fraction.mean()),check.reference_pct,rtol=1e-12)
    return values


def main():
    OUT.mkdir(exist_ok=True)
    nodes = pd.read_csv(INPUT/"country_results.csv",keep_default_na=False)
    baseline = pd.read_csv(INPUT/"summary.csv").query("scenario=='original'")
    observations, ranks = [], []
    for year in YEARS:
        for stage in STAGES:
            group = nodes[(nodes.stage==stage)&(nodes.year==year)]
            frame = compute_group(group,baseline,stage,year)
            observations.append(frame)
            ranks.append(dict(year=year,stage=stage,**rank_stats(frame)))
    all_runs = pd.concat(observations, ignore_index=True)
    assert not all_runs.duplicated(["year","stage","code"]).any()
    all_runs.to_csv(OUT/"origins.csv",encoding="utf-8-sig",index=False)
    pd.DataFrame(ranks).to_csv(OUT/"rankings.csv",index=False)
    print(len(all_runs), "paired runs. Maximum absolute accounting error:",
          all_runs.identity_residual.abs().max())


if __name__=="__main__":
    main()
