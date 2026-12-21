"""Independent checks on monthly flows, the reference limit and Sobol estimates."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"


def reference_loss(w, origin, trade):
    active = np.zeros(len(w), dtype=bool)
    active[origin] = True
    while True:
        loss = .007 * w[active].sum(axis=0)
        new = (loss >= .001 * trade) & ~active
        if not new.any():
            return loss
        active |= new


def simulate(w, origin, reference, p):
    imports, exports = w.sum(axis=0), w.sum(axis=1)
    stock = reference * p.inventory_months
    active = np.zeros(len(w), dtype=bool)
    active[origin] = True
    totals = np.zeros(6)
    for _ in range(int(p.duration_months)):
        while True:
            gross = .007 * w[active].sum(axis=0)
            added = p.substitution * np.minimum(gross, w[~active].sum(axis=0))
            recycled = p.recycling * (gross - added)
            remaining = (1 - p.recycling) * (gross - added)
            local = np.minimum(stock, remaining)
            need = remaining - local
            offer = np.minimum.reduce([stock - local, np.maximum(imports - gross, 0), exports])
            shipped = min(p.diversion * need.sum(), offer.sum())
            incoming = need * (shipped / need.sum()) if need.sum() else np.zeros_like(need)
            outgoing = offer * (shipped / offer.sum()) if offer.sum() else np.zeros_like(offer)
            unmet = need - incoming
            new = (unmet >= p.threshold * (imports + exports)) & ~active
            if not new.any():
                break
            active |= new
        stock = stock - local - outgoing
        if stock.min() < -1e-6 or abs(incoming.sum()-outgoing.sum()) > 1e-6:
            raise ArithmeticError("Monthly stock or diversion balance failed")
        stock = np.maximum(stock, 0)
        totals += [unmet.sum(), gross.sum(), added.sum(), recycled.sum(),
                   local.sum()+outgoing.sum(), incoming.sum()]
    return totals


def verify():
    summary = pd.read_csv(TABLES / "summary.csv")
    indices = pd.read_csv(TABLES / "sobol.csv")
    checks = []
    columns = ["unmet_usd", "gross_loss_usd", "new_supply_usd", "recycled_usd",
               "stock_used_usd", "rerouted_usd"]
    for (year, stage), group in summary.groupby(["year", "stage"]):
        with np.load(ROOT / "inputs" / f"{stage}_{year}.npz") as data:
            w = data["weights"] / 12
        seeds = np.flatnonzero(w.sum(axis=1) > 0)
        trade = w.sum(axis=0) + w.sum(axis=1)
        reference = {i: reference_loss(w, i, trade) for i in seeds}
        for rec in group.itertuples():
            assert rec.exporters == len(seeds)
            rows = pd.read_csv(TABLES / "raw" / f"{stage}_{year}_{rec.scenario}.csv.gz",
                               float_precision="round_trip")
            # Recompute Sobol indices on the fulfilment scale instead of USD.
            design = rows.loc[rows.scramble >= 0]
            np.testing.assert_allclose(rows.gross_loss_usd,
                rows.unmet_usd + rows.new_supply_usd + rows.recycled_usd + rows.stock_used_usd,
                rtol=1e-10, atol=1e-4)
            np.testing.assert_allclose(rows.fulfilment, 1-rows.unmet_usd/(w.sum()*12), atol=1e-13, rtol=0)
            paired = design.pivot(index=["scramble","base_row"], columns="block", values="fulfilment")
            variance = paired[["A","B"]].to_numpy().var()
            target = indices.query("year==@year and stage==@stage and scenario==@rec.scenario")
            assert len(target) == 6
            for item in target.itertuples():
                total = ((paired["A"] - paired[item.parameter])**2).mean() / (2 * variance)
                np.testing.assert_allclose(total, item.ST, rtol=1e-8, atol=1e-10)
            # Independently simulate a high-diversion case for each range, and
            # the common benchmark once per network, without the C acceleration.
            selected = [design.loc[design.rerouted_usd.idxmax()]]
            if rec.scenario == "original":
                selected.append(rows.loc[rows.block == "default"].iloc[0])
            for p in selected:
                check = np.mean([simulate(w, i, reference[i], p) for i in seeds], axis=0)
                expected = p[columns].to_numpy(dtype=float)
                np.testing.assert_allclose(check, expected, rtol=2e-10, atol=.0001)
                checks.append(dict(year=year, stage=stage, scenario=rec.scenario,
                                   block=p.block, scramble=p.scramble, base_row=p.base_row,
                                   exporters=len(seeds), max_abs_difference_usd=max(abs(check-expected))))
    # Equation (14) has a separate limiting case: constant g, no new exposure,
    # no transfers, no alternative supply and no recycling.
    for h in range(1, 13):
        for inventory in [0, .5, 1, 2.75, 6]:
            gap = 100.
            stock = inventory * gap
            unmet = 0.
            for _ in range(h):
                used = min(stock, gap)
                stock -= used
                unmet += gap-used
            assert unmet == gap * max(0, h-inventory)
    assert len(checks) == 36 and len(indices) == 144
    pd.DataFrame(checks).to_csv(TABLES/"verification.csv", index=False)
    print("Verified 36 monthly scenarios, 60 limiting cases, all balances and 144 total effects.")


if __name__ == "__main__":
    verify()
