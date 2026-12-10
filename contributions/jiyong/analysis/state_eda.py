"""Compare simple and partial correlations for the nine state retail series."""

from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retail_release_forecast import PERIODS, RECENT, ROOT, STATES, read_series, state_series


def correlations(retail, national, start, end):
    change = retail.diff()
    sample = pd.DataFrame({"national": national.diff(), "target": change.shift(-1)})
    for lag in range(4):
        sample[f"state_lag_{lag}"] = change.shift(lag)
    target_date = sample.index + pd.Timedelta(weeks=1)
    sample = sample.loc[(target_date >= start) & (target_date <= end)].dropna()
    prices = sample[["national", "target"]].to_numpy()
    controls = np.column_stack((np.ones(len(sample)), sample.iloc[:, 2:]))
    coefficients = np.linalg.lstsq(controls, prices, rcond=None)[0]
    residuals = prices - controls @ coefficients
    return len(sample), np.corrcoef(prices.T)[0, 1], np.corrcoef(residuals.T)[0, 1]


def main():
    records = []
    with ZipFile(ROOT / "inputs/additional_materials/data_2.zip") as archive:
        national = read_series(archive, "GASREGW", "GASREGW").asfreq("W-MON")
        for state_code in STATES.values():
            retail = state_series(archive, state_code)
            for period, start, end in (*PERIODS, RECENT):
                weeks, simple, partial = correlations(retail, national, start, end)
                records.append((state_code[1:], period, weeks, simple, partial))
    scores = pd.DataFrame(records, columns=["state", "period", "weeks", "simple", "partial"])
    output = ROOT / "outputs/eda"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "state_correlations.csv", index=False)
    sample = scores.loc[scores["period"].eq("2020–2024")].sort_values("partial")

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.hlines(sample["state"], sample["partial"], sample["simple"], color="#c7d2db", linewidth=2)
    ax.scatter(sample["simple"], sample["state"], color="#a64b29", label="Simple correlation")
    ax.scatter(sample["partial"], sample["state"], color="#1f4e79", label="Partial correlation")
    ax.set(xlim=(0, 0.72), xlabel="Pearson correlation", title="National change and next-week state gasoline change, 2020–2024")
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(figures / "06_state_correlations.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
