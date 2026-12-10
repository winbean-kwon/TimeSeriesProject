"""Compare training windows and regression methods using the same price predictors."""

import numpy as np
import pandas as pd
from statsmodels.robust.norms import HuberT
from statsmodels.robust.robust_linear_model import RLM

from final_state_forecast import OUTPUT, WEEK, WINDOWS, load_inputs, price_panel
from forecast_margin_followup import predict_ar_errors
from multihorizon_brent import gains_interval


VALIDATION = "2015–2019"
ROLLING_WINDOWS = {"rolling_3y": 156, "rolling_5y": 260}
EXPANDING = "expanding_arimax"
COMPARISONS = {
    "rolling_3y": EXPANDING,
    "rolling_5y": EXPANDING,
    "rolling_selected": EXPANDING,
    "direct_ols": EXPANDING,
    "direct_huber": EXPANDING,
    "direct_huber_vs_ols": "direct_ols",
}


def forecasts(retail, national, futures, columns):
    panel, _ = price_panel(retail, national, futures)
    y = panel["actual_change"].to_numpy()
    arimax_features = panel[["constant", *columns]].to_numpy()
    panel["last_retail_change"] = retail.diff().reindex(panel.index)
    direct_features = panel[["constant", "last_retail_change", *columns]].to_numpy()
    if not np.isfinite(direct_features).all():
        raise ValueError("Missing most recent retail change")
    adjacent = panel.index.to_series().diff().eq(WEEK).to_numpy()
    positions = np.flatnonzero(panel["target_date"].ge(WINDOWS[VALIDATION][0]))
    result = panel.iloc[positions][["target_date", "origin_price", "actual_price"]].copy()
    result.index.name = "origin_date"
    result[EXPANDING] = [predict_ar_errors(y, arimax_features, adjacent, i) for i in positions]
    for name, weeks in ROLLING_WINDOWS.items():
        starts = panel.index.searchsorted(panel.index[positions] - weeks * WEEK)
        result[name] = [
            predict_ar_errors(y[start:i+1], arimax_features[start:i+1], adjacent[start:i+1], i - start)
            for start, i in zip(starts, positions)
        ]

    ordinary, robust = [], []
    for i in positions:
        x = direct_features[:i]
        coefficients, _, rank, _ = np.linalg.lstsq(x, y[:i], rcond=None)
        fitted = RLM(y[:i], x, M=HuberT()).fit(maxiter=200)
        if rank != x.shape[1] or fitted.fit_history["iteration"] >= 200:
            raise ValueError(f"Direct model fit failed at {panel.index[i]}")
        ordinary.append(direct_features[i] @ coefficients)
        robust.append(direct_features[i] @ fitted.params)
    result["direct_ols"] = ordinary
    result["direct_huber"] = robust
    for name in [EXPANDING, *ROLLING_WINDOWS, "direct_ols", "direct_huber"]:
        result[name] += result["origin_price"]

    validation = result["target_date"].between(*WINDOWS[VALIDATION])
    errors = result.loc[validation, list(ROLLING_WINDOWS)].sub(result.loc[validation, "actual_price"], axis=0)
    selected = errors.pow(2).mean().idxmin()
    result["rolling_selected"] = result[selected]
    return result, selected


def score(rows, region, period, selected):
    expected = pd.date_range(*WINDOWS[period], freq="W-MON")
    if rows["target_date"].tolist() != expected.tolist():
        raise ValueError(f"Unmatched target weeks in {region}, {period}")
    names = [EXPANDING, *ROLLING_WINDOWS, "rolling_selected", "direct_ols", "direct_huber"]
    errors = rows[names].rsub(rows["actual_price"], axis=0) * 100
    rmse = errors.pow(2).mean().pow(0.5)
    mae = errors.abs().mean()
    scores = []
    for label, baseline in {EXPANDING: EXPANDING, **COMPARISONS}.items():
        model = "direct_huber" if label == "direct_huber_vs_ols" else label
        low, high = (np.nan, np.nan)
        if model != baseline and len(rows) >= 26:
            low, high = gains_interval(errors[[baseline, model]].to_numpy(), block=13)
        scores.append({
            "region": region, "period": period, "comparison": label, "baseline": baseline,
            "weeks": len(rows), "selected_rolling_model": selected, "rmse_cents": rmse[model],
            "mae_cents": mae[model], "rmse_gain_pct": 100 * (1 - rmse[model] / rmse[baseline]),
            "ci_low_pct": low, "ci_high_pct": high,
        })
    return scores


def main():
    retail, futures, _ = load_inputs()
    national = retail["US"]
    metrics, weekly = [], []
    for region, prices in retail.items():
        columns = ["spread_deviation"]
        if region != "US":
            columns.append("national_change")
        predictions, selected = forecasts(prices, national, futures, columns)
        weekly.append(predictions.reset_index().assign(region=region))
        for period, limits in WINDOWS.items():
            rows = predictions.loc[predictions["target_date"].between(*limits)]
            metrics.extend(score(rows, region, period, selected))
        print(f"{region}: selected {selected} using 2015–2019", flush=True)
    results = pd.DataFrame(metrics)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "alternative_retail_model_scores.csv", index=False)
    pd.concat(weekly, ignore_index=True).to_csv(OUTPUT / "alternative_retail_weekly_forecasts.csv", index=False)
    print(results.loc[results["period"].eq("2020–Oct 5, 2026")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
