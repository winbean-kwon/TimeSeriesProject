"""Score weekly fuel budgets under the same fixed fuel-use and reserve assumptions."""

import pandas as pd

from final_state_forecast import OUTPUT, STATES, WINDOWS


WEEKLY_GALLONS = 10_000
RESERVES = (500, 1_000)
FORECASTS = {"unchanged": "origin_price", "A": "A", "B": "B", "C": "C", "D": "D"}


def main():
    forecasts = pd.read_csv(OUTPUT / "regional_weekly_forecasts.csv", parse_dates=["target_date"])
    forecasts = forecasts.loc[forecasts["region"].isin(STATES)]
    results = []
    for state, series in forecasts.groupby("region"):
        for period, (start, end) in list(WINDOWS.items())[1:]:
            sample = series.loc[series["target_date"].between(start, end)].sort_values("target_date")
            expected = pd.date_range(start, end, freq="W-MON")
            if not sample["target_date"].tolist() == expected.tolist():
                raise ValueError(f"Unexpected forecast weeks in {state}, {period}")
            for model, price_column in FORECASTS.items():
                # Round to cents so a shortage equal to the reserve counts as covered.
                budget_error = ((sample["actual_price"] - sample[price_column]) * WEEKLY_GALLONS).round(2)
                for reserve in RESERVES:
                    excess = budget_error.sub(reserve).clip(lower=0)
                    results.append({
                        "state": state, "period": period, "model": model,
                        "weeks": len(sample), "weekly_gallons": WEEKLY_GALLONS, "reserve_dollars": reserve,
                        "mean_absolute_budget_error_dollars": budget_error.abs().mean(),
                        "weeks_spending_exceeds_budget_plus_reserve": int(excess.gt(0).sum()),
                        "overshoot_rate_pct": 100 * excess.gt(0).mean(),
                        "mean_unfunded_dollars_per_week": excess.mean(),
                    })

    scores = pd.DataFrame(results)
    scores.to_csv(OUTPUT / "fuel_budget_backtest.csv", index=False)
    overall = scores.loc[scores["period"].eq("2020–Oct 5, 2026") & scores["reserve_dollars"].eq(1_000)]
    print(overall.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
