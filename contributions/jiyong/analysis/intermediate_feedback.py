"""Re-score matched forecasts and run expanding-window sensitivity checks."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/intermediate_feedback"
SYMMETRIC = "ARIMAX_symmetric"
ASYMMETRIC = "ARIMAX_asymmetric"
MODELS = ["Naive", "ARIMA", "ARIMA_month", SYMMETRIC, ASYMMETRIC]
MAIN = "main_2020_2024"


def paired_scores(rows, block_sizes):
    errors = 100 * rows[MODELS].sub(rows["actual"], axis=0)
    rmse = errors.pow(2).mean().pow(0.5)
    result = {
        "weeks": len(rows),
        **{f"{name}_mae_cents": value for name, value in errors.abs().mean().items()},
        **{f"{name}_rmse_cents": value for name, value in rmse.items()},
        "split_rmse_gain_pct": 100 * (1 - rmse[ASYMMETRIC] / rmse[SYMMETRIC]),
    }
    if block_sizes:
        rng = np.random.default_rng(20261111)
        squared = errors[[SYMMETRIC, ASYMMETRIC]].pow(2).to_numpy()
        n = len(squared)
        for length in block_sizes:
            starts = rng.integers(0, n - length + 1, (10000, int(np.ceil(n / length))))
            indexes = (starts[:, :, None] + np.arange(length)).reshape(10000, -1)[:, :n]
            bootstrap_rmse = np.sqrt(squared[indexes].mean(axis=1))
            gain = 100 * (1 - bootstrap_rmse[:, 1] / bootstrap_rmse[:, 0])
            low, high = np.quantile(gain, [0.025, 0.975])
            result[f"gain_ci_low_{length}w"] = low
            result[f"gain_ci_high_{length}w"] = high
    return result


def summarize_existing(weekly):
    calibration = weekly.loc["2015":"2019", "brent_pct_change"].abs()
    threshold = calibration.quantile(0.75)
    results = []
    for dataset in ("matched_brent", "matched_brent_1990"):
        forecasts = pd.read_csv(
            ROOT / "outputs" / dataset / "weekly_forecasts.csv",
            parse_dates=["origin_date", "target_date"],
        ).sort_values("target_date")
        assert forecasts["target_date"].is_unique
        assert (forecasts["target_date"] - forecasts["origin_date"]).eq(pd.Timedelta(days=7)).all()
        assert forecasts[MODELS + ["actual"]].notna().all().all()
        for period, rows in forecasts.groupby("period", sort=False):
            contiguous = rows["target_date"].diff().iloc[1:].eq(pd.Timedelta(days=7)).all()
            blocks = (4, 8, 13) if contiguous else ()
            results.append({"training": dataset, "sample": period, **paired_scores(rows, blocks)})

        main = forecasts.loc[forecasts["period"].eq(MAIN)].copy()
        main["brent_pct_change"] = main["origin_date"].map(weekly["brent_pct_change"])
        assert main["brent_pct_change"].notna().all()
        change = main["brent_pct_change"]
        covid = main["target_date"].between("2020-03-16", "2020-06-29")
        invasion = main["target_date"].between("2022-02-28", "2022-06-27")
        samples = {
            "large_brent_rise": change.gt(threshold),
            "large_brent_fall": change.lt(-threshold),
            "smaller_brent_move": change.abs().le(threshold),
            "covid_early": covid,
            "invasion_early": invasion,
            "outside_two_events": ~(covid | invasion),
            "large_rise_outside_events": change.gt(threshold) & ~(covid | invasion),
            "large_rise_70th_percentile": change.gt(calibration.quantile(0.70)),
            "large_rise_80th_percentile": change.gt(calibration.quantile(0.80)),
        }
        assert sum(int(samples[name].sum()) for name in list(samples)[:3]) == len(main)
        for name, selected in samples.items():
            results.append({"training": dataset, "sample": name, **paired_scores(main.loc[selected], ())})
    return pd.DataFrame(results), threshold


def archive_series(archive, filename, value_column):
    with archive.open(f"data/raw/{filename}") as source:
        table = pd.read_csv(source, parse_dates=["date"])
    return table.set_index("date")[value_column].sort_index()


def expanding_ols(table, columns, evaluation):
    y = table["target_change"].to_numpy()
    x = table[columns].to_numpy()
    predictions = []
    for index in evaluation:
        # Target change for the previous row is already observed at this origin.
        beta, _, rank, _ = np.linalg.lstsq(x[:index], y[:index], rcond=None)
        assert rank == len(columns)
        predictions.append(x[index] @ beta)
    return np.asarray(predictions)


def sensitivity_checks(weekly):
    archive_path = ROOT / "inputs/additional_materials/data_2.zip"
    with ZipFile(archive_path) as archive:
        stocks = archive_series(archive, "WGTSTUS1.csv", "WGTSTUS1").asfreq("W-FRI")
        prices = {"US": weekly["gas_price"]}
        for region, code in [("California", "SCA"), ("Texas", "STX")]:
            prices[region] = archive_series(archive, f"state_prices/EMM_EPMR_PTE_{code}_DPG.csv", "price")

    # Friday observation is normally published the following Wednesday.
    # A 10-day offset makes it available only from the Monday after that release.
    stocks_change = (100 * stocks.pct_change(fill_method=None)).shift(freq="10D")
    panel = pd.DataFrame(index=weekly.index)
    panel["stock_change"] = stocks_change
    panel["constant"] = 1.0
    monthly = [f"month_{month}" for month in range(2, 13)]
    for month, name in enumerate(monthly, start=2):
        panel[name] = (panel.index.month == month).astype(float)
    symmetric, asymmetric = [], []
    for lag in range(3):
        name = f"brent_{lag}"
        panel[name] = weekly["brent_change"].shift(lag)
        panel[f"{name}_up"] = panel[name].clip(lower=0)
        panel[f"{name}_down"] = panel[name].clip(upper=0)
        symmetric.append(name)
        asymmetric.extend([f"{name}_up", f"{name}_down"])

    samples = {}
    gas_lags = [f"gas_change_{lag}" for lag in range(3)]
    for region, price in prices.items():
        table = panel.assign(price=price)
        for lag, name in enumerate(gas_lags):
            table[name] = table["price"].diff().shift(lag)
        table["target_change"] = table["price"].shift(-1) - table["price"]
        samples[region] = table.dropna()
    common_origins = samples["US"].index.intersection(samples["California"].index).intersection(samples["Texas"].index)
    target_dates = common_origins + pd.Timedelta(days=7)
    evaluation_dates = common_origins[(target_dates >= "2020-01-01") & (target_dates <= "2024-12-31")]

    results = []
    controls = ["constant", *monthly, *gas_lags]
    specifications = {
        "gas_only": controls,
        "symmetric": [*controls, *symmetric],
        "asymmetric": [*controls, *asymmetric],
        "symmetric_inventory": [*controls, *symmetric, "stock_change"],
        "asymmetric_inventory": [*controls, *asymmetric, "stock_change"],
    }
    for region, table in samples.items():
        table = table.loc[common_origins]
        evaluation = table.index.get_indexer(evaluation_dates)
        assert (evaluation >= 0).all()
        results_for_region = {}
        for name, columns in specifications.items():
            if region != "US" and name.endswith("_inventory"):
                continue
            prediction = expanding_ols(table, columns, evaluation)
            errors = 100 * (table.iloc[evaluation]["target_change"].to_numpy() - prediction)
            results_for_region[name] = {
                "region": region, "model": name, "weeks": len(evaluation),
                "mae_cents": np.abs(errors).mean(), "rmse_cents": np.sqrt(np.mean(errors**2)),
            }
        results.extend(results_for_region.values())
    return pd.DataFrame(results)


def plot_scores(scores):
    primary = scores.loc[scores["training"].eq("matched_brent")].set_index("sample")
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 4.7), layout="constrained")
    names = ["No change", "ARIMA", "ARIMA + month", "Symmetric Brent", "Asymmetric Brent"]
    values = primary.loc[MAIN, [f"{model}_rmse_cents" for model in MODELS]].to_numpy(dtype=float)
    left.barh(names, values, color=["#aaaeb6"] * 3 + ["#5679a6", "#087d72"])
    left.invert_yaxis()
    left.set(xlim=(0, 7.7), xlabel="RMSE (cents per gallon)", title="2020–2024 · 261 forecast weeks")
    for index, value in enumerate(values):
        left.text(value + 0.10, index, f"{value:.2f}", va="center")

    labels = [
        "Large Brent rise", "Large rise outside both events", "Large Brent fall",
        "Smaller Brent move", "Early COVID-19", "Early 2022 invasion",
    ]
    samples = [
        "large_brent_rise", "large_rise_outside_events", "large_brent_fall",
        "smaller_brent_move", "covid_early", "invasion_early",
    ]
    gains = primary.loc[samples, "split_rmse_gain_pct"]
    right.barh(labels, gains, color=np.where(gains > 0, "#087d72", "#a34c42"))
    right.axvline(0, color="#2a323a", linewidth=0.8)
    right.invert_yaxis()
    right.set(xlim=(min(-1, gains.min()) - 2, max(1, gains.max()) + 2),
              xlabel="RMSE gain from splitting Brent (%)", title="Performance by market condition")
    for index, (sample, gain) in enumerate(gains.items()):
        right.text(max(gain, 0) + 0.15, index, f"{gain:+.1f}% · {int(primary.loc[sample, 'weeks'])} wk",
                   va="center", fontsize=8)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=0.20)
    fig.savefig(OUTPUT / "forecast_comparison.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    weekly = pd.read_csv(
        ROOT / "data/processed/gas_brent_weekly_preprocessed.csv", parse_dates=["date"],
    ).set_index("date").asfreq("W-MON")
    scores, threshold = summarize_existing(weekly)
    sensitivity = sensitivity_checks(weekly)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT / "forecast_scores.csv", index=False)
    sensitivity.to_csv(OUTPUT / "sensitivity_scores.csv", index=False)
    plot_scores(scores)
    print(f"Brent absolute weekly change threshold: {threshold:.4f}%")
    columns = [
        "training", "sample", "weeks", f"{SYMMETRIC}_rmse_cents", f"{ASYMMETRIC}_rmse_cents",
        "split_rmse_gain_pct", "gain_ci_low_8w", "gain_ci_high_8w",
    ]
    print(scores[columns].round(4).to_string(index=False))
    print(sensitivity.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
