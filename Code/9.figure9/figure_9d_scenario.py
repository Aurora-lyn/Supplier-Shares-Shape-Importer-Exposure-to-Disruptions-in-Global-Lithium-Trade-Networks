"""Build pre-event trade matrices and reference import losses."""
import numpy as np
import pandas as pd


BUYERS = {156: "China", 392: "Japan", 410: "South Korea", 842: "United States"}
ARGENTINA = 32
MONTHS = {3: "Mar", 4: "Apr", 5: "May", 6: "Jun"}
REFERENCE_YEARS = [2018, 2019]
EVENT_YEAR = 2020

def read_imports(workbook):
    data = pd.read_excel(
        workbook, sheet_name="月度双边贸易记录",
        usecols=["period", "reporterCode", "partnerCode", "partnerISO3_lookup",
                 "flowCode", "cmdCode", "netWgt"],
    )
    data["year"], data["month"] = data["period"] // 100, data["period"] % 100
    records = data.loc[
        data["flowCode"].eq("M")
        & pd.to_numeric(data["cmdCode"]).eq(283691)
        & data["partnerCode"].ne(0)
        & data["reporterCode"].ne(data["partnerCode"])
        & data["year"].isin([*REFERENCE_YEARS, EVENT_YEAR])
        & data["month"].isin(MONTHS)
    ].copy()
    records["tonnes"] = records["netWgt"].where(records["netWgt"].gt(0)) / 1000
    return records


def pre_event_network(monthly):
    # Require both baseline years of import reports for a destination in this month.
    # Unlisted origins contribute zero recorded weight; missing net weights are skipped.
    history = monthly.loc[monthly["year"].isin(REFERENCE_YEARS)]
    reporting_years = history.groupby("reporterCode")["year"].nunique()
    reporters = reporting_years[reporting_years.eq(len(REFERENCE_YEARS))].index
    history = history.loc[history["reporterCode"].isin(reporters)]

    # Unallocated source categories stay in historical import totals but cannot propagate.
    valid_origin = history["partnerISO3_lookup"].fillna("").str.fullmatch(r"[A-Z]{3}|S19")
    edges = history.loc[valid_origin].groupby(["partnerCode", "reporterCode"])["tonnes"].sum()
    edges = edges.div(len(REFERENCE_YEARS)).unstack(fill_value=0)
    nodes = sorted(set(edges.index) | set(reporters) | {ARGENTINA})
    matrix = edges.reindex(index=nodes, columns=nodes, fill_value=0).to_numpy()
    imports = history.groupby("reporterCode")["tonnes"].sum().div(len(REFERENCE_YEARS))
    return nodes, matrix, imports.reindex(nodes, fill_value=0).to_numpy()


def estimate_losses(matrix, imports, seed, shock, threshold, pass_through):
    """Return importer losses (tonnes) for direct and multiround supply cuts."""
    exports = matrix.sum(axis=1)
    shares = np.divide(matrix, exports[:, None], out=np.zeros_like(matrix), where=exports[:, None] > 0)
    initial_cut = shock * exports[seed]
    cutoff = threshold * (imports + exports)
    cut = np.zeros_like(exports)
    cut[seed] = initial_cut
    direct = shares.T @ cut

    # Recompute the allowed cumulative cut in each round rather than applying the
    # same cut again. Keep the Argentinian supply cut fixed. No replacement supplies
    # or shipping lags are modelled. Pass-through below 100% bounds the recursions.
    for _ in range(500):
        loss = shares.T @ cut
        new_cut = np.where(loss >= cutoff, np.minimum(exports, pass_through * loss), 0.0)
        new_cut[seed] = initial_cut
        if np.max(np.abs(new_cut - cut)) < 1e-8:
            return direct, shares.T @ new_cut
        cut = new_cut
    raise RuntimeError("Model did not converge within 500 rounds.")
