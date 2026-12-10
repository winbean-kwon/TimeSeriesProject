"""Check forecast gains across spread windows, wholesale inputs, and market conditions."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from forecast_margin_followup import OUTPUT, ROOT, forecast, read_series, rmse, weekly_price


def build_panel():
    with ZipFile(ROOT / "inputs/additional_materials/data_2.zip") as archive:
        retail = read_series(archive, "GASREGW", "GASREGW").asfreq("W-MON")
        wholesale = weekly_price(read_series(archive, "DGASNYH", "DGASNYH"), "last")
    wholesale = wholesale.reindex(retail.index)
    spread = retail - wholesale
    panel = pd.DataFrame({
        "target_date": retail.index + pd.Timedelta(weeks=1),
        "actual_change": retail.shift(-1) - retail,
        "constant": 1.0,
        "wholesale_change": wholesale.diff(),
    })
    specs = {"ARIMA": [], "wholesale_change": ["wholesale_change"]}
    for window in (13, 26, 52, 104):
        name = f"spread_{window}"
        panel[name] = spread - spread.shift(1).rolling(window).mean()
        specs[name] = [name]
    specs["spread_52_with_wholesale_change"] = ["spread_52", "wholesale_change"]
    return panel.dropna(), specs


def scores(rows, model):
    error = rows["actual_change"] - rows[model]
    return {
        "weeks": len(rows),
        "rmse_cents": 100 * rmse(error),
        "mae_cents": 100 * error.abs().mean(),
        "bias_cents_forecast_minus_actual": -100 * error.mean(),
        "direction_accuracy_pct": 100 * np.sign(rows[model]).eq(np.sign(rows["actual_change"])).mean(),
    }


def paired_comparisons(rows):
    count = len(rows)
    block = 8
    rng = np.random.default_rng(20261111)
    starts = rng.integers(0, count - block + 1, (10000, int(np.ceil(count / block))))
    indexes = (starts[:, :, None] + np.arange(block)).reshape(10000, -1)[:, :count]
    pairs = [
        ("ARIMA", "spread_52"),
        ("ARIMA", "wholesale_change"),
        ("wholesale_change", "spread_52"),
        ("spread_52", "spread_52_with_wholesale_change"),
    ]
    results = []
    for baseline, candidate in pairs:
        errors = rows[[baseline, candidate]].rsub(rows["actual_change"], axis=0).to_numpy()
        base, change = rmse(errors)
        sampled = np.sqrt(np.mean(errors[indexes] ** 2, axis=1))
        low, high = np.quantile(100 * (1 - sampled[:, 1] / sampled[:, 0]), [0.025, 0.975])
        results.append({
            "baseline": baseline, "candidate": candidate,
            "rmse_gain_pct": 100 * (1 - change / base), "ci_low_pct": low, "ci_high_pct": high,
        })
    return pd.DataFrame(results)


def main():
    panel, specs = build_panel()
    predictions = forecast(panel, specs)
    years = predictions["target_date"].dt.year
    assert (predictions["target_date"].diff().iloc[1:] == pd.Timedelta(weeks=1)).all()
    periods = {
        "2015–2019 validation": predictions.loc[years.between(2015, 2019)],
        "2020–2024": predictions.loc[years.between(2020, 2024)],
        "2025–2026": predictions.loc[years.ge(2025)],
        "2020–2026": predictions.loc[years.ge(2020)],
    }
    metric_rows = []
    for period, rows in periods.items():
        base = scores(rows, "ARIMA")["rmse_cents"]
        for name in specs:
            metrics = scores(rows, name)
            metric_rows.append({
                "sample": period, "model": name, **metrics,
                "rmse_gain_pct": 100 * (1 - metrics["rmse_cents"] / base),
            })
    metrics = pd.DataFrame(metric_rows)

    evaluation = periods["2020–2026"]
    magnitude = evaluation["actual_change"].abs()
    dates = evaluation["target_date"]
    stress_samples = {
        "all": evaluation,
        "excluding 5 largest observed moves": evaluation.drop(index=magnitude.nlargest(5).index),
        "excluding 10 largest observed moves": evaluation.drop(index=magnitude.nlargest(10).index),
        "excluding two event windows": evaluation.loc[~(
            dates.between("2020-03-16", "2020-06-29") | dates.between("2022-02-28", "2022-06-27")
        )],
        **{str(year): rows for year, rows in evaluation.groupby(dates.dt.year)},
    }
    stress_rows = []
    for sample, rows in stress_samples.items():
        base, margin = [scores(rows, name) for name in ("ARIMA", "spread_52")]
        loss_gap = (rows["actual_change"] - rows["ARIMA"])**2 - (
            rows["actual_change"] - rows["spread_52"]
        )**2
        stress_rows.append({
            "sample": sample, "weeks": len(rows),
            "arima_rmse_cents": base["rmse_cents"], "spread_rmse_cents": margin["rmse_cents"],
            "arima_mae_cents": base["mae_cents"], "spread_mae_cents": margin["mae_cents"],
            "rmse_gain_pct": 100 * (1 - margin["rmse_cents"] / base["rmse_cents"]),
            "sse_improvement_cents_squared": 10000 * loss_gap.sum(),
        })
    stress = pd.DataFrame(stress_rows)
    comparisons = paired_comparisons(evaluation)
    metrics.to_csv(OUTPUT / "margin_robustness_scores.csv", index=False)
    stress.to_csv(OUTPUT / "margin_robustness_stress.csv", index=False)
    comparisons.to_csv(OUTPUT / "margin_robustness_comparisons.csv", index=False)
    print(metrics.pivot(index="model", columns="sample", values="rmse_cents").round(3).to_string())
    print(stress.round(3).to_string(index=False))
    print(comparisons.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
