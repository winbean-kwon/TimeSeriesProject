"""Extend the four matched gasoline forecasts to the nine states and two EIA regions."""

import pandas as pd

from final_state_forecast import MODELS, OUTPUT, STATES, evaluate, load_inputs, matched_forecasts


GEOGRAPHIES = {
    **STATES,
    "California": "SCA",
    "Colorado": "SCO",
    "Massachusetts": "SMA",
    "Minnesota": "SMN",
    "New York": "SNY",
    "Ohio": "SOH",
    "Washington": "SWA",
    "Lower Atlantic": "R1Z",
    "Gulf Coast": "R30",
}
OVERALL = "2020–Oct 5, 2026"


def summarize(metrics, comparisons):
    key = ["region", "period", "weeks"]
    summary = metrics.pivot(index=key, columns="model", values=["rmse_cents", "mae_cents"])
    summary.columns = [f"{model}_{metric}" for metric, model in summary.columns]
    summary["lowest_rmse_model"] = summary[[f"{model}_rmse_cents" for model in MODELS]].idxmin(axis=1).str[0]
    summary["lowest_mae_model"] = summary[[f"{model}_mae_cents" for model in MODELS]].idxmin(axis=1).str[0]
    for baseline, candidate in (("A", "C"), ("A", "D"), ("B", "D"), ("C", "D")):
        values = comparisons.loc[comparisons["baseline"].eq(baseline) & comparisons["candidate"].eq(candidate)]
        columns = ["rmse_gain_pct", "ci_low_pct", "ci_high_pct"]
        summary = summary.join(values.set_index(key)[columns].add_prefix(f"{baseline}_to_{candidate}_"))
    return summary.reset_index()


def main():
    retail, futures, _ = load_inputs(GEOGRAPHIES)
    weekly, metrics, comparisons = [], [], []
    for name in GEOGRAPHIES:
        predictions = matched_forecasts(retail[name], retail["US"], futures)
        scores, pairs, _ = evaluate(predictions, name, "Prior 52 weeks")
        weekly.append(predictions.reset_index().assign(region=name))
        metrics.append(scores.loc[scores["subset"].eq("All weeks")].rename(columns={"state": "region"}))
        comparisons.append(pairs.loc[pairs["subset"].eq("All weeks")].rename(columns={"state": "region"}))
        print(f"Finished {name}", flush=True)

    summary = summarize(pd.concat(metrics), pd.concat(comparisons))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT / "regional_forecast_summary.csv", index=False)
    pd.concat(weekly, ignore_index=True).to_csv(OUTPUT / "regional_weekly_forecasts.csv", index=False)
    print(summary.loc[summary["period"].eq(OVERALL), [
        "region", "weeks", "A_rmse_cents", "B_rmse_cents", "C_rmse_cents", "D_rmse_cents",
        "lowest_rmse_model", "lowest_mae_model", "C_to_D_rmse_gain_pct", "C_to_D_ci_low_pct", "C_to_D_ci_high_pct",
    ]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
