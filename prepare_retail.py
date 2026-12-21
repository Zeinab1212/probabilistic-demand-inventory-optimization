"""Rebuild the daily panel from UCI Online Retail. Requires openpyxl."""
import hashlib
from pathlib import Path
import sys
import zipfile

import pandas as pd

DIGEST = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"


def build(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI archive. Check the source and version.")
    with zipfile.ZipFile(archive) as z:
        with z.open("Online Retail.xlsx") as f:
            sales = pd.read_excel(f, usecols="A,B,D,E,F", dtype={"StockCode": str})
    # Restrict to paid sales of numeric product codes and complete days.
    sales = sales.loc[
        sales.InvoiceNo.astype(str).str.fullmatch(r"\d{6}")
        & sales.StockCode.str.fullmatch(r"\d{5}", na=False)
        & (sales.UnitPrice > 0) & (sales.Quantity > 0)
        & (sales.InvoiceDate < "2011-12-09")
    ].copy()
    sales["date"] = sales.InvoiceDate.dt.normalize()
    days = pd.date_range("2010-12-01", "2011-12-08")
    daily = sales.groupby(["date", "StockCode"]).Quantity.sum().unstack(fill_value=0)
    daily = daily.reindex(days, fill_value=0)
    # Stable ties use ascending StockCode. Neither validation nor test selects SKUs.
    activity = daily.iloc[:-112].gt(0).sum()
    codes = activity.sort_values(ascending=False, kind="stable").head(20).index
    return daily[codes].rename_axis("date").reset_index().melt(
        id_vars="date", var_name="sku", value_name="demand"
    )


if __name__ == "__main__":
    build(Path(sys.argv[1])).to_csv("retail_daily.csv", index=False)
