"""Compare Brent and RBOB predictors on the same target weeks.

Evaluation periods: 2023-07-10 to 2024-12-30 and 2025-01-06 to 2026-10-05.
"""

from warnings import catch_warnings, simplefilter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

from final_state_forecast import INPUT, OUTPUT, load_inputs, price_panel
from multihorizon_brent import gains_interval


TRAIN_TARGET_START = "2020-01-13"
PERIODS = {
    "Sam test weeks": ("2023-07-10", "2024-12-30"),
    "Later weeks": ("2025-01-06", "2026-10-05"),
}
SPECS = {
    "history": [],
    "brent": ["brent_futures_change"],
    "rbob": ["spread_deviation"],
    "both": ["brent_futures_change", "spread_deviation"],
}
COMPARISONS = (
    ("history", "brent"), ("history", "rbob"), ("history", "both"), ("brent", "both"), ("rbob", "both"),
)


def load_panel():
    retail, rbob, _ = load_inputs({})
    national = retail["US"]
    with ZipFile(INPUT / "team_data_20261113.zip") as archive:
        with archive.open("data/raw/yahoo_2026-11-12/BRENT_front_yahoo.csv") as source:
            daily = pd.read_csv(source, parse_dates=["date"]).dropna(subset=["close"]).sort_values("date")
    daily["origin_date"] = daily["date"] + pd.offsets.Week(weekday=0)
    brent = daily.groupby("origin_date").last().rename(columns={"date": "brent_futures_date"})
    brent["brent_futures_change"] = np.log(brent["close"].where(brent["close"].gt(0))).diff() * 100
    panel, _ = price_panel(national, national, rbob)
    panel = panel.join(brent[["brent_futures_date", "brent_futures_change"]])
    panel = panel.loc[panel["target_date"].ge(TRAIN_TARGET_START)].dropna(subset=["brent_futures_change"])
    if not (panel["brent_futures_date"] < panel.index).all():
        raise ValueError("Brent closing dates must precede retail-price origins")
    return panel


def fit_and_forecast(y, x, position):
    future_x = None if x is None else x[position:position + 1]
    training_x = None if x is None else x[:position]
    model = SARIMAX(y[:position], exog=training_x, order=(1, 0, 1), trend="c")
    with catch_warnings():
        simplefilter("ignore", ConvergenceWarning)
        result = model.fit(disp=False, maxiter=200)
        if not result.mle_retvals["converged"]:
            result = model.fit(start_params=result.params, method="powell", disp=False, maxiter=250)
    if not result.mle_retvals["converged"]:
        raise RuntimeError(f"Model failed to converge at training size {position}")
    return result.forecast(steps=1, exog=future_x)[0]


def forecast(panel):
    target = panel["target_date"]
    use = target.between(PERIODS["Sam test weeks"][0], PERIODS["Later weeks"][1])
    positions = np.flatnonzero(use)
    rows = panel.loc[use, ["target_date", "origin_price", "actual_price", "futures_date", "brent_futures_date"]].copy()
    rows.index.name = "origin_date"
    y = panel["actual_change"].to_numpy() * 100
    rows["training_weeks"] = positions
    if not (target.iloc[positions-1].to_numpy() <= rows.index.to_numpy()).all():
        raise ValueError("Future retail outcome in a training window")
    with threadpool_limits(limits=1):
        for name, features in SPECS.items():
            x = panel[features].to_numpy() if features else None
            predictions = [fit_and_forecast(y, x, position) for position in positions]
            rows[name] = rows["origin_price"] + np.asarray(predictions) / 100
            print(f"Finished {name}", flush=True)
    return rows


def score(forecasts):
    scores, comparisons = [], []
    for period, limits in PERIODS.items():
        rows = forecasts.loc[forecasts["target_date"].between(*limits)]
        if rows["target_date"].tolist() != pd.date_range(*limits, freq="W-MON").tolist():
            raise ValueError(f"Unmatched evaluation weeks in {period}")
        errors = rows[list(SPECS)].rsub(rows["actual_price"], axis=0) * 100
        rmse = errors.pow(2).mean().pow(0.5)
        meta = {"period": period, "weeks": len(rows)}
        scores.extend({"model": model, "rmse_cents": value, "mae_cents": errors[model].abs().mean(), **meta}
                      for model, value in rmse.items())
        for baseline, candidate in COMPARISONS:
            low, high = gains_interval(errors[[baseline, candidate]].to_numpy(), block=13)
            comparisons.append({
                "baseline": baseline, "candidate": candidate,
                "rmse_gain_pct": 100 * (1 - rmse[candidate] / rmse[baseline]),
                "ci_low_pct": low, "ci_high_pct": high, **meta,
            })
    return pd.DataFrame(scores), pd.DataFrame(comparisons)


def main():
    predicted = forecast(load_panel())
    scores, comparisons = score(predicted)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    predicted.to_csv(OUTPUT / "brent_rbob_matched_forecasts.csv")
    scores.to_csv(OUTPUT / "brent_rbob_matched_scores.csv", index=False)
    comparisons.to_csv(OUTPUT / "brent_rbob_matched_comparisons.csv", index=False)
    print(scores.round(3).to_string(index=False))
    print(comparisons.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
