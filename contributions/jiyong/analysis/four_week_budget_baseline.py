"""Test a directly forecast four-week fuel budget against today's price."""

import numpy as np
import pandas as pd

from final_state_forecast import OUTPUT, SPECS, WEEK, WINDOWS, load_inputs
from fuel_budget_backtest import WEEKLY_GALLONS
from multihorizon_brent import gains_interval


HORIZON = 4
RESERVE_DOLLARS = 4_000
BLOCK_WEEKS = 13
BASELINE = "unchanged_price"
HISTORY = ["constant", *(f"retail_change_{lag}" for lag in range(3)),
           *(f"month_{month}" for month in range(2, 13))]


def budget_forecasts(retail, national, futures):
    features = pd.DataFrame({"constant": 1.0}, index=retail.index)
    for lag in range(3):
        features[f"retail_change_{lag}"] = retail.diff().shift(lag)
    for month in range(2, 13):
        features[f"month_{month}"] = (retail.index.month == month).astype(float)
    features["national_change"] = national.diff()
    spread = retail - futures["futures_close"].reindex(retail.index)
    features["spread_deviation"] = spread - spread.shift(1).rolling(52).mean()

    future_prices = pd.concat([retail.shift(-week) for week in range(1, HORIZON + 1)], axis=1)
    target = future_prices.mean(axis=1, skipna=False)
    observed = features.assign(
        origin_price=retail,
        actual_change=target - retail,
        final_purchase_date=retail.index + HORIZON * WEEK,
    ).dropna()
    dates = pd.DatetimeIndex(observed["final_purchase_date"])
    keep = np.flatnonzero(dates >= "2015-01-01")
    origins = observed.index[keep]
    # A training outcome is usable only after the fourth purchase week has been observed.
    stops = dates.searchsorted(origins, side="right")
    if not (dates[stops - 1] <= origins).all() or not (stops <= keep).all():
        raise ValueError("Training targets must finish by the forecast origin")
    target_change = observed["actual_change"].to_numpy()
    gallons = HORIZON * WEEKLY_GALLONS
    current_budget = observed["origin_price"].to_numpy()[keep] * gallons
    result = pd.DataFrame({
        "origin_date": origins,
        "final_purchase_date": dates[keep],
        "actual_budget": current_budget + target_change[keep] * gallons,
        BASELINE: current_budget,
    })
    for model, columns in SPECS.items():
        x = observed[[*HISTORY, *columns]].to_numpy()
        forecast_changes = []
        for pos, stop in zip(keep, stops):
            coefficients, _, rank, _ = np.linalg.lstsq(x[:stop], target_change[:stop], rcond=None)
            if rank != x.shape[1]:
                raise ValueError(f"Rank-deficient budget forecast for {model} at {observed.index[pos]}")
            forecast_changes.append(x[pos] @ coefficients)
        result[model] = current_budget + np.asarray(forecast_changes) * gallons
    return result


def summarize(rows, state, period):
    expected = pd.date_range(*WINDOWS[period], freq="W-MON")
    if rows["final_purchase_date"].tolist() != expected.tolist():
        raise ValueError(f"Missing forecast windows for {state}, {period}")
    errors = rows[[BASELINE, *SPECS]].rsub(rows["actual_budget"], axis=0)
    rmse = errors.pow(2).mean().pow(0.5)
    metrics = []
    for model in errors:
        limits = (np.nan, np.nan)
        if model != BASELINE and len(rows) >= 2 * BLOCK_WEEKS:
            limits = gains_interval(errors[[BASELINE, model]].to_numpy(), block=BLOCK_WEEKS)
        exceeded = int(errors[model].round(2).gt(RESERVE_DOLLARS).sum())
        metrics.append({
            "state": state, "period": period, "model": model, "windows": len(rows),
            "total_gallons": HORIZON * WEEKLY_GALLONS, "reserve_dollars": RESERVE_DOLLARS,
            "rmse_dollars": rmse[model], "mae_dollars": errors[model].abs().mean(),
            "rmse_reduction_vs_unchanged_pct": 100 * (1 - rmse[model] / rmse[BASELINE]),
            "ci_low_pct": limits[0], "ci_high_pct": limits[1],
            "windows_over_budget_and_reserve": exceeded,
        })
    return metrics


def main():
    retail, futures, _ = load_inputs()
    national = retail.pop("US")
    metrics, forecasts = [], []
    for state, prices in retail.items():
        predicted = budget_forecasts(prices, national, futures).assign(state=state)
        forecasts.append(predicted)
        for period, (start, end) in WINDOWS.items():
            rows = predicted.loc[predicted["final_purchase_date"].between(start, end)]
            metrics.extend(summarize(rows, state, period))
    scores = pd.DataFrame(metrics)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT / "four_week_budget_baseline_scores.csv", index=False)
    pd.concat(forecasts, ignore_index=True).to_csv(OUTPUT / "four_week_budget_baseline_forecasts.csv", index=False)
    print(scores.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
