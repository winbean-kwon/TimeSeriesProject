"""Compare OLS, Ridge, and gradient boosting using the same price predictors."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from final_regional_forecast import GEOGRAPHIES, OVERALL
from final_state_forecast import CONTRASTS, OUTPUT, SPECS, WINDOWS, load_inputs, price_panel
from multihorizon_brent import gains_interval


REFIT_WEEKS = 4
BLOCK_WEEKS = 13
HISTORY = [f"retail_change_{lag}" for lag in range(4)]
LEARNERS = ("ols", "ridge", "hist_gradient_boosting")


def estimators():
    return {
        "ols": LinearRegression(),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=25)),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            learning_rate=0.06, max_iter=60, max_leaf_nodes=4, min_samples_leaf=32,
            max_bins=32, l2_regularization=0.1, early_stopping=False, random_state=20261130,
        ),
    }


def forecast_region(retail, national, futures, specs):
    panel, _ = price_panel(retail, national, futures)
    changes = retail.diff()
    for lag, name in enumerate(HISTORY):
        panel[name] = changes.shift(lag).reindex(panel.index)
    panel = panel.dropna(subset=HISTORY)
    positions = np.flatnonzero(panel["target_date"].ge(WINDOWS["2015–2019"][0]))
    sample = panel.iloc[positions]
    output = sample[["target_date", "origin_price", "actual_price"]].copy()
    output.index.name = "origin_date"
    y = panel["actual_change"].to_numpy() * 100
    target_dates = pd.DatetimeIndex(panel["target_date"])
    origins = panel.index[positions]
    blocks = list(range(0, len(positions), REFIT_WEEKS))
    train_stops = target_dates.searchsorted(origins[blocks], side="right")
    if not (target_dates[train_stops - 1] <= origins[blocks]).all():
        raise ValueError("A fit would use an outcome later than its first forecast origin")
    output["training_targets_through"] = target_dates[
        (train_stops - 1).repeat(REFIT_WEEKS)[:len(output)]
    ]
    for spec, signals in specs.items():
        x = panel[[*HISTORY, *signals]].to_numpy() * 100
        for learner, model in estimators().items():
            predictions = np.empty(len(positions))
            for first, stop in zip(blocks, train_stops):
                batch = slice(first, first + REFIT_WEEKS)
                model.fit(x[:stop], y[:stop])
                predictions[batch] = model.predict(x[positions[batch]])
            output[f"{learner}_{spec}"] = output["origin_price"] + predictions / 100
    return output


def evaluate(forecasts, region, specs):
    metrics, comparisons = [], []
    for period, limits in WINDOWS.items():
        rows = forecasts.loc[forecasts["target_date"].between(*limits)]
        if rows["target_date"].tolist() != pd.date_range(*limits, freq="W-MON").tolist():
            raise ValueError(f"Unmatched evaluation weeks in {region}, {period}")
        for learner in LEARNERS:
            cols = {f"{learner}_{name}": name for name in specs}
            errors = rows[list(cols)].rename(columns=cols).rsub(rows["actual_price"], axis=0) * 100
            rmse = errors.pow(2).mean().pow(0.5)
            mae = errors.abs().mean()
            description = {"region": region, "period": period, "learner": learner, "weeks": len(rows)}
            metrics.extend({"spec": name, "rmse_cents": rmse[name], "mae_cents": mae[name], **description}
                           for name in specs)
            for baseline, candidate in CONTRASTS:
                if baseline not in specs or candidate not in specs:
                    continue
                confidence = (np.nan, np.nan)
                if len(rows) >= 2 * BLOCK_WEEKS:
                    confidence = gains_interval(errors[[baseline, candidate]].to_numpy(), block=BLOCK_WEEKS)
                comparisons.append({
                    "baseline": baseline, "candidate": candidate,
                    "rmse_gain_pct": 100 * (1 - rmse[candidate] / rmse[baseline]),
                    "ci_low_pct": confidence[0], "ci_high_pct": confidence[1], **description,
                })
    return metrics, comparisons


def main():
    retail, futures, _ = load_inputs(GEOGRAPHIES)
    national = retail["US"]
    per_region, metrics, comparisons = [], [], []
    with threadpool_limits(limits=1):
        for region, prices in retail.items():
            specs = {name: SPECS[name] for name in ("A", "C")} if region == "US" else SPECS
            predictions = forecast_region(prices, national, futures, specs)
            per_region.append(predictions.reset_index().assign(region=region))
            region_scores, region_pairs = evaluate(predictions, region, specs)
            metrics.extend(region_scores)
            comparisons.extend(region_pairs)
            print(f"Finished {region}", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores, pairs = pd.DataFrame(metrics), pd.DataFrame(comparisons)
    scores.to_csv(OUTPUT / "ml_signal_scores.csv", index=False)
    pairs.to_csv(OUTPUT / "ml_signal_comparisons.csv", index=False)
    pd.concat(per_region, ignore_index=True).to_csv(OUTPUT / "ml_signal_weekly_forecasts.csv", index=False)

    key = pairs["period"].eq(OVERALL) & pairs["region"].isin(["US", "Florida", "Texas"])
    print(pairs.loc[key & pairs["baseline"].isin(["A", "C"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
