"""Model losses and evaluate both models for the nine paired scenarios."""
import calendar
from datetime import date, timedelta
import numpy as np
import pandas as pd
from figure_9d_scenario import BUYERS, ARGENTINA, pre_event_network, read_imports, estimate_losses

START = date(2020, 3, 20)
ENDS = {"20 days": date(2020,4,9), "1 month": date(2020,4,20), "2 months": date(2020,5,20)}
COVERS = [0, 0.5, 1]
MONTHS = [3,4,5,6]
SHOCK, BETA, PASS = .15, .001, .5

def history(records):
    nets = {}
    observations = []
    for month in MONTHS:
        local = records[records.month.eq(month)]
        nodes, matrix, imports = pre_event_network(local)
        seed = nodes.index(ARGENTINA)
        direct, reference = estimate_losses(matrix, imports, seed, SHOCK, BETA, PASS)
        nets[month] = nodes, matrix, imports, direct, reference
        for buyer, country in BUYERS.items():
            sales = local[local.reporterCode.eq(buyer)]
            totals = sales.groupby("year").tonnes.sum(min_count=1).reindex([2018,2019,2020])
            if totals.isna().any():
                raise ValueError(f"Missing {country}, month {month}")
            baseline = totals.iloc[:2].mean()
            observations.append((country,month,baseline,totals.loc[2020],baseline-totals.loc[2020],
                                 sales.tonnes.isna().any()))
    obs = pd.DataFrame(observations,columns=["country","month","baseline_t","actual_t","observed_gap_t","partial_weight"])
    return nets, obs

def daily_loss(shares, exports, threshold, seed, opening):
    """Each partner spends stock before passing an uncovered deficit downstream.
    The loss at the customs border is gross. Debit inventory once after convergence.
    """
    cut = np.zeros_like(exports)
    cut[seed] = SHOCK * exports[seed]
    for _ in range(500):
        imports_lost = shares.T @ cut
        uncovered = np.maximum(imports_lost-opening,0)
        updated = np.where(uncovered>=threshold,np.minimum(exports,PASS*uncovered),0)
        updated[seed] = SHOCK * exports[seed]
        if np.max(np.abs(updated-cut)) < 1e-10:
            gross = shares.T @ updated
            spent = np.minimum(gross,opening)
            spent[seed] = 0
            return gross,spent
        cut = updated
    raise RuntimeError("Daily cascade failed to converge")

def calculate(nets,obs):
    nodes = sorted(set().union(*(net[0] for net in nets.values())))
    idx = {code:i for i, code in enumerate(nodes)}
    # Scenario inventory in tonnes, scaled to average full-month unbuffered exposure.
    ref = np.zeros(len(nodes))
    for ids,_,_,_,loss in nets.values():
        ref[[idx[n] for n in ids]] += loss / len(MONTHS)
    ref[idx[ARGENTINA]] = 0
    rows = []
    for h, end in ENDS.items():
        for cover in COVERS:
            stock = ref * cover
            for month in MONTHS:
                ids,w,imports,direct,full_loss = nets[month]
                days = calendar.monthrange(2020,month)[1]
                day_one = date(2020,month,1)
                active_days = max(0,(min(end,day_one+timedelta(days=days))-max(START,day_one)).days)
                positions = np.array([idx[n] for n in ids])
                exports = w.sum(axis=1)
                shares = np.divide(w,exports[:,None],out=np.zeros_like(w),where=exports[:,None]>0)
                threshold = BETA*(exports+imports)/days
                accumulated = np.zeros(len(ids))
                for _ in range(active_days):
                    gross,spent = daily_loss(shares,exports/days,threshold,ids.index(ARGENTINA),stock[positions])
                    accumulated += gross
                    stock[positions] -= spent
                direct_total = direct * active_days/days
                if cover == 0:
                    np.testing.assert_allclose(accumulated,full_loss*active_days/days,atol=1e-7)
                assert (stock>=-1e-10).all()
                assert (accumulated >= direct_total-1e-7).all()
                assert (accumulated <= full_loss*active_days/days+1e-7).all()
                for buyer, country in BUYERS.items():
                    j = ids.index(buyer)
                    rows.append((h,cover,country,month,active_days,direct_total[j],accumulated[j],ref[idx[buyer]]*cover))
    predictions = pd.DataFrame(rows,columns=["duration","cover","country","month","shock_days","direct_t",
                                            "cascade_t","opening_inventory_at_start_t"])
    frame = predictions.merge(obs,on=["country","month"],validate="many_to_one")
    for model in ["direct","cascade"]:
        frame[model+"_abs_error_t"] = (frame[model+"_t"]-frame.observed_gap_t).abs()
    means = frame.groupby(["duration","cover","country"],as_index=False)[
        ["direct_abs_error_t","cascade_abs_error_t","baseline_t"]].mean()
    for model in ["direct","cascade"]:
        means[model+"_nmae_pct"] = 100*means[model+"_abs_error_t"]/means.baseline_t
    means["difference_pp"] = means.direct_nmae_pct-means.cascade_nmae_pct
    summary = means.groupby(["duration","cover"],as_index=False)[["direct_nmae_pct","cascade_nmae_pct","difference_pp"]].mean()
    assert len(summary)==9 and len(means)==36 and len(frame)==144
    return summary,means,frame
