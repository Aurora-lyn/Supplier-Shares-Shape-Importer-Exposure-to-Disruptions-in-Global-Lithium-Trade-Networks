"""Importer-reported net weights in tonnes. Missing values remain missing."""
import pandas as pd
from figure_9d_scenario import BUYERS
YEARS = [2018,2019,2020]
MONTHS = list(range(1,7))
SOURCES = ["Argentina","Other sources"]

def read_argentina_imports(workbook):
    """Return importer-reported net weight in tonnes for HS 283691 from Argentina."""
    data = pd.read_excel(
        workbook,
        sheet_name="月度双边贸易记录",
        usecols=["period", "reporterCode", "partnerCode", "flowCode", "cmdCode", "netWgt"],
    )
    data["year"] = data["period"] // 100
    data["month"] = data["period"] % 100
    selected = data.loc[
        data["reporterCode"].isin(BUYERS)
        & data["partnerCode"].eq(32)
        & data["flowCode"].eq("M")
        & pd.to_numeric(data["cmdCode"]).eq(283691)
        & data["year"].isin(YEARS)
        & data["month"].isin(MONTHS)
    ].copy()
    selected["tonnes"] = selected["netWgt"].where(selected["netWgt"].gt(0)) / 1000
    expected = pd.MultiIndex.from_product([BUYERS, MONTHS], names=["reporterCode", "month"])
    weights = selected.pivot(index=["reporterCode", "month"], columns="year", values="tonnes")
    weights = weights.reindex(index=expected, columns=YEARS)
    if weights.isna().any().any():
        raise ValueError("An Argentina import record or its positive net weight is missing.")
    return pd.DataFrame({
        "observed": weights[2020],
        "reference": weights[[2018, 2019]].mean(axis=1),
    })


def import_changes(workbook):
    """Compare March–June 2020 to the average of March–June 2018 and 2019."""
    records = pd.read_excel(
        workbook,
        sheet_name="月度双边贸易记录",
        usecols=["period", "reporterCode", "partnerCode", "flowCode", "cmdCode", "netWgt"],
    )
    year, month = records["period"] // 100, records["period"] % 100
    subset = records.loc[
        records["reporterCode"].isin(BUYERS)
        & records["flowCode"].eq("M")
        & pd.to_numeric(records["cmdCode"]).eq(283691)
        & records["partnerCode"].ne(0)
        & records["partnerCode"].ne(records["reporterCode"])
        & year.isin(YEARS)
        & month.between(3, 6)
    ].copy()
    subset["year"] = subset["period"] // 100
    subset["source"] = subset["partnerCode"].eq(32).map({True: "Argentina", False: "Other sources"})
    subset["tonnes"] = subset["netWgt"].where(subset["netWgt"].gt(0)) / 1000
    expected_years = pd.MultiIndex.from_product([BUYERS, YEARS], names=["reporterCode", "year"])
    month_count = subset.groupby(["reporterCode", "year"])["period"].nunique().reindex(expected_years)
    if not month_count.eq(4).all():
        raise ValueError("The workbook must contain March–June import records for each buyer and year.")

    weights = (
        subset.groupby(["reporterCode", "source", "year"])["tonnes"].sum(min_count=1)
        .unstack("year")
    )
    changes = (weights[2020] - weights[[2018, 2019]].mean(axis=1, skipna=False)).unstack("source")
    changes = changes.reindex(index=BUYERS, columns=SOURCES)
    if changes.isna().any().any():
        raise ValueError("At least one buyer and source group is missing a comparable weight total.")
    return changes


