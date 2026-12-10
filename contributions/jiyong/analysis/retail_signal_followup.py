"""Check whether other states' price changes improve Florida and Texas forecasts."""

import numpy as np
import pandas as pd

from exogenous_hypotheses import target_frame
from final_regional_forecast import GEOGRAPHIES
from final_state_forecast import OUTPUT, STATES, WINDOWS, load_inputs
from forecast_margin_followup import forecast
from multihorizon_brent import gains_interval


STATE_NAMES = [name for name, code in GEOGRAPHIES.items() if code.startswith("S")]
SIGNALS = {"national": "national_change", "other_states": "other_states_change"}
PARTNER_REGION = {"Florida": "Gulf Coast", "Texas": "Lower Atlantic"}
CONTROLS = [f"state_change_lag_{lag}" for lag in range(4)]
OVERALL = "2020–Oct 5, 2026"


def price_changes(retail):
    monday = pd.DataFrame(retail).asfreq("W-MON")
    return monday.diff()


def make_panel(name, retail, changes):
    panel = target_frame(retail[name]).assign(national_change=changes["US"])
    # Use the same peer states for FL and TX by excluding both.
    # For other targets, exclude only the target state.
    excluded = set(STATES) if name in STATES else {name}
    peers = [peer for peer in STATE_NAMES if peer not in excluded]
    panel["other_states_change"] = changes[peers].mean(axis=1, skipna=False)
    for lag, column in enumerate(CONTROLS):
        panel[column] = changes[name].shift(lag)
    if name in PARTNER_REGION:
        panel["partner_region_change"] = changes[PARTNER_REGION[name]]
    return panel.dropna()


def partial_correlation(frame, signal):
    x = frame[["constant", *CONTROLS]].to_numpy()
    y = frame[["actual_change", signal]].to_numpy()
    coefficient = np.linalg.lstsq(x, y, rcond=None)[0]
    return np.corrcoef((y - x @ coefficient).T)[0, 1]


def compare(name, dates, predictions, pairs, sensitivity="none"):
    sample = predictions.loc[dates]
    # With the same starting price, errors in changes equal errors in price levels.
    errors = sample.drop(columns=["target_date", "actual_change"]).rsub(sample["actual_change"], axis=0) * 100
    if sensitivity == "exclude_five_largest_moves":
        errors = errors.drop(index=sample["actual_change"].abs().nlargest(5).index)
    rows = []
    for baseline, candidate in pairs:
        base, fitted = errors[[baseline, candidate]].to_numpy().T
        base_rmse, fitted_rmse = np.sqrt(np.mean([base**2, fitted**2], axis=1))
        low, high = (np.nan, np.nan)
        if sensitivity == "none":
            low, high = gains_interval(np.column_stack([base, fitted]), block=13)
        rows.append({
            "state": name, "baseline": baseline, "candidate": candidate, "sensitivity": sensitivity,
            "weeks": len(base), "baseline_rmse_cents": base_rmse, "candidate_rmse_cents": fitted_rmse,
            "rmse_gain_pct": 100 * (1 - fitted_rmse / base_rmse), "ci_low_pct": low, "ci_high_pct": high,
        })
    return rows


def main():
    retail, _, _ = load_inputs(GEOGRAPHIES)
    changes = price_changes(retail)
    metrics, correlations = [], []
    for name in STATE_NAMES:
        panel = make_panel(name, retail, changes)
        specs = {"history": [], **{model: [column] for model, column in SIGNALS.items()}}
        pairs = [("history", model) for model in SIGNALS]
        if name in STATES:
            specs.update({
                "other_region": ["partner_region_change"], "history_4": CONTROLS,
                "national_with_history_4": [*CONTROLS, "national_change"],
                "other_states_with_history_4": [*CONTROLS, "other_states_change"],
            })
            pairs.extend([
                ("history", "other_region"), ("history_4", "national_with_history_4"),
                ("history_4", "other_states_with_history_4"),
            ])
        predictions = forecast(panel, specs)
        for period, (start, end) in list(WINDOWS.items())[:4]:
            dates = predictions.index[predictions["target_date"].between(start, end)]
            expected = pd.date_range(start, end, freq="W-MON")
            if not np.array_equal(predictions.loc[dates, "target_date"].to_numpy(), expected.to_numpy()):
                raise ValueError(f"Unmatched target weeks in {name}, {period}")

            rows = compare(name, dates, predictions, pairs)
            for model, column in SIGNALS.items():
                data = panel.loc[dates]
                correlations.append({
                    "state": name, "period": period, "signal": model, "weeks": len(dates),
                    "simple_correlation": data["actual_change"].corr(data[column]),
                    "partial_correlation": partial_correlation(data, column),
                })
            if name in STATES and period == OVERALL:
                pairs_to_check = [("history", model) for model in SIGNALS]
                event = predictions.loc[dates, "target_date"].between("2022-09-26", "2022-11-14")
                rows.extend(compare(name, dates[~event], predictions, pairs_to_check, "exclude_florida_event"))
                rows.extend(compare(name, dates, predictions, pairs_to_check, "exclude_five_largest_moves"))
            metrics.extend({"period": period, **row} for row in rows)
        print(f"Finished {name}", flush=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metrics)
    correlations = pd.DataFrame(correlations)
    metrics.to_csv(OUTPUT / "retail_signal_followup_metrics.csv", index=False)
    correlations.to_csv(OUTPUT / "retail_signal_followup_correlations.csv", index=False)
    print(metrics.loc[metrics["period"].eq(OVERALL)].round(3).to_string(index=False))
    print(correlations.loc[correlations["period"].eq("2020–2024")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
