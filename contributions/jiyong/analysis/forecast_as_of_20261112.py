"""Reproduce the 2026-11-12 live forecast from its frozen EIA observations."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from forecast_margin_followup import ROOT, predict_ar_errors, read_series, weekly_price


ORIGIN = pd.Timestamp("2026-11-09")
TARGET = ORIGIN + pd.Timedelta(weeks=1)
AS_OF = "2026-11-12 09:31 KST (data availability check)"
RETAIL_SOURCE = "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=EMM_EPMR_PTE_NUS_DPG"
WHOLESALE_SOURCE = "https://www.eia.gov/dnav/pet/hist/eer_epmru_pf4_y35ny_dpgD.htm"
RETAIL_UPDATE = {
    "2026-10-19": 4.284,
    "2026-10-26": 4.269,
    "2026-11-02": 4.153,
    "2026-11-09": 3.995,
}
# Friday closes from the public EIA history. Nov 3 was the latest daily
# observation visible at the cutoff. The week ending Nov 6 was incomplete.
WHOLESALE_UPDATE = {
    "2026-10-09": 3.020,
    "2026-10-16": 2.968,
    "2026-10-23": 2.962,
    "2026-10-30": 2.968,
}


def extend(series, values):
    update = pd.Series(values, dtype=float)
    update.index = pd.to_datetime(update.index)
    assert series.index.max() < update.index.min()
    return pd.concat([series, update])


def build_panel():
    with ZipFile(ROOT / "inputs/additional_materials/data_2.zip") as archive:
        retail = read_series(archive, "GASREGW", "GASREGW")
        spot = read_series(archive, "DGASNYH", "DGASNYH")
    retail = extend(retail, RETAIL_UPDATE).asfreq("W-MON")
    spot = extend(spot, WHOLESALE_UPDATE)
    lagged_spot = weekly_price(spot, "last").shift(freq="7D").reindex(retail.index)
    lagged_spread = retail - lagged_spot
    panel = pd.DataFrame({
        "constant": 1.0,
        "change": retail.shift(-1) - retail,
        "wholesale_change": lagged_spot.diff(),
        "spread_52": lagged_spread - lagged_spread.shift(1).rolling(52).mean(),
    }).dropna(subset=["wholesale_change", "spread_52"])
    assert panel.index[-1] == ORIGIN and pd.isna(panel["change"].iloc[-1])
    assert panel["change"].iloc[:-1].notna().all()
    assert np.isclose(lagged_spot.at[ORIGIN], 2.968)
    return retail, panel


def main():
    retail, panel = build_panel()
    y = panel["change"].to_numpy()
    adjacent = panel.index.to_series().diff().eq(pd.Timedelta(weeks=1)).to_numpy()
    specs = {
        "ARIMA(1,1,0)": [],
        "Wholesale weekly change, one extra week of lag": ["wholesale_change"],
        "52-week centered spread, wholesale one extra week of lag": ["spread_52"],
    }
    current = retail.at[ORIGIN]
    forecast_index = len(panel) - 1
    rows = [f"| No change | {current:.3f} | +0.0¢ |"]
    for label, columns in specs.items():
        x = panel[["constant", *columns]].to_numpy()
        change = predict_ar_errors(y, x, adjacent, forecast_index)
        rows.append(f"| {label} | {current + change:.3f} | {100 * change:+.1f}¢ |")

    record = "\n".join([
        "# Weekly U.S. regular gasoline forecast",
        "",
        f"- Data snapshot checked: {AS_OF}.",
        f"- The latest retail price, observed on {ORIGIN.date()}, was ${current:.3f}/gal, released November 10.",
        f"- The retail price for the target date, {TARGET.date()}, was scheduled for release on November 17.",
        "- The latest available wholesale release was dated November 4 and covered observations through November 3.",
        "- The models with an extra week of lag use the last available complete weekly close: $2.968/gal on October 30.",
        "- The original wholesale models require the prior week's close, November 6, which was not available in this snapshot.",
        "- All three fitted models use the same expanding training sample, including the latest observed retail price change.",
        "",
        "| Model | Forecast ($/gal) | Change vs November 9 |",
        "|---|---:|---:|",
        *rows,
        "",
        f"[EIA retail series]({RETAIL_SOURCE}) · [EIA wholesale series]({WHOLESALE_SOURCE})",
        "",
    ])
    output = ROOT / "outputs/intermediate_feedback/live_forecast_2026-11-12.md"
    output.write_text(record, encoding="utf-8")
    print(record)


if __name__ == "__main__":
    main()
