"""Matched expanding-window comparisons for Brent closes and retail margins."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/intermediate_feedback"


def read_series(archive, filename, column):
    with archive.open(f"data/raw/{filename}_2000_2026.csv") as source:
        data = pd.read_csv(source, parse_dates=["observation_date"], na_values=".")
    return data.set_index("observation_date")[column].sort_index()


def weekly_price(daily, method):
    return daily.groupby(daily.index + pd.offsets.Week(weekday=0)).agg(method)


def build_panel():
    with ZipFile(ROOT / "inputs/additional_materials/data_2.zip") as archive:
        retail = read_series(archive, "GASREGW", "GASREGW").asfreq("W-MON")
        brent = read_series(archive, "DCOILBRENTEU", "DCOILBRENTEU") / 42
        wholesale = read_series(archive, "DGASNYH", "DGASNYH")

    panel = pd.DataFrame(index=retail.index)
    panel["actual_change"] = retail.shift(-1) - retail
    panel["target_date"] = panel.index + pd.Timedelta(weeks=1)
    panel["constant"] = 1.0
    sources = {
        "mean": weekly_price(brent, "mean"),
        "close": weekly_price(brent, "last"),
        "wholesale": weekly_price(wholesale, "last"),
        "stale_close": weekly_price(brent, "last").shift(freq="7D"),
    }
    families = {}
    for name, series in sources.items():
        change = series.reindex(panel.index).diff()
        symmetric, asymmetric = [], []
        for lag in range(2 if name == "wholesale" else 4):
            column = f"{name}_{lag}"
            panel[column] = change.shift(lag)
            panel[f"{column}_up"] = panel[column].clip(lower=0)
            panel[f"{column}_down"] = panel[column].clip(upper=0)
            symmetric.append(column)
            asymmetric.extend([f"{column}_up", f"{column}_down"])
        families[f"sym_{name}"] = symmetric
        families[f"asym_{name}"] = asymmetric

    wholesale_close = sources["wholesale"].reindex(panel.index)
    for name, level in [("margin", wholesale_close), ("stale_margin", wholesale_close.shift(1))]:
        margin = retail - level
        # The reference level uses the preceding 52 calendar weeks only.
        gap = margin - margin.shift(1).rolling(52).mean()
        panel[f"{name}_linear"] = margin
        panel[f"{name}_centered"] = gap
        panel[f"{name}_high"] = gap.clip(lower=0)
        panel[f"{name}_low"] = gap.clip(upper=0)

    specifications = {"ARIMA": []}
    specifications.update({name: families[name] for name in ("sym_mean", "asym_mean")})
    for name, columns in [
        ("margin_only", []), ("sym_close", families["sym_close"]), ("asym_close", families["asym_close"]),
    ]:
        if columns:
            specifications[name] = columns
        specifications[f"{name}_linear"] = [*columns, "margin_linear"]
        specifications[f"{name}_centered"] = [*columns, "margin_centered"]
        specifications[f"{name}_split"] = [*columns, "margin_high", "margin_low"]
    specifications["wholesale_split"] = [*families["asym_wholesale"], "margin_high", "margin_low"]
    specifications["stale_close_split"] = [*families["sym_stale_close"], "stale_margin_high", "stale_margin_low"]
    specifications["stale_margin_centered"] = ["stale_margin_centered"]
    used = list(dict.fromkeys(column for columns in specifications.values() for column in columns))
    return panel.dropna(subset=["actual_change", *used]), specifications


def predict_ar_errors(y, x, adjacent, index):
    """Conditional least squares for a regression with AR(1) residuals."""
    pairs = np.flatnonzero(adjacent[1:index]) + 1
    previous = pairs - 1

    def fit(rho):
        adjusted_x = x[pairs] - rho * x[previous]
        adjusted_y = y[pairs] - rho * y[previous]
        beta, _, rank, _ = np.linalg.lstsq(adjusted_x, adjusted_y, rcond=None)
        assert rank == x.shape[1]
        residual = adjusted_y - adjusted_x @ beta
        return residual @ residual, beta

    optimum = minimize_scalar(lambda rho: fit(rho)[0], bounds=(-0.98, 0.98), method="bounded")
    assert optimum.success
    rho = optimum.x
    _, beta = fit(rho)
    correction = rho * (y[index - 1] - x[index - 1] @ beta) if adjacent[index] else 0
    return x[index] @ beta + correction


def forecast(panel, specifications):
    y = panel["actual_change"].to_numpy()
    adjacent = panel.index.to_series().diff().eq(pd.Timedelta(weeks=1)).to_numpy()
    positions = np.flatnonzero(panel["target_date"].ge("2015-01-01"))
    result = panel.iloc[positions][["target_date", "actual_change"]].copy()
    result.index.name = "origin_date"
    for model, columns in specifications.items():
        x = panel[["constant", *columns]].to_numpy()
        result[model] = [predict_ar_errors(y, x, adjacent, index) for index in positions]
    return result


def rmse(values):
    return np.mean(values**2, axis=0)**0.5


def score(forecasts, models):
    periods = {
        "2015_2019": ("2015-01-01", "2019-12-31"),
        "2020_2024": ("2020-01-01", "2024-12-31"),
        "2025_2026": ("2025-01-01", "2026-10-12"),
        "2020_2026": ("2020-01-01", "2026-10-12"),
    }
    comparisons = [
        ("ARIMA", "margin_only_linear"), ("ARIMA", "margin_only_split"),
        ("ARIMA", "margin_only_centered"), ("margin_only_linear", "margin_only_centered"),
        ("margin_only_centered", "margin_only_split"),
        ("margin_only_centered", "sym_close_centered"), ("margin_only_centered", "stale_margin_centered"),
        ("sym_mean", "sym_close"), ("sym_close", "sym_close_linear"),
        ("sym_close", "sym_close_split"), ("sym_close_linear", "sym_close_split"),
        ("sym_close_linear", "sym_close_centered"), ("sym_close_centered", "sym_close_split"),
        ("asym_close_centered", "asym_close_split"),
        ("margin_only_split", "sym_close_split"), ("sym_close_split", "asym_close_split"),
        ("ARIMA", "sym_close_split"), ("ARIMA", "wholesale_split"),
        ("sym_close_split", "wholesale_split"), ("sym_close_split", "stale_close_split"),
    ]
    metrics, contrasts = [], []
    for period, (start, end) in periods.items():
        rows = forecasts.loc[forecasts["target_date"].between(start, end)]
        assert rows["target_date"].diff().iloc[1:].eq(pd.Timedelta(weeks=1)).all()
        errors = rows[models].rsub(rows["actual_change"], axis=0)
        loss = np.expm1(10 * errors) - 10 * errors
        for name in models:
            metrics.append({
                "period": period, "model": name, "weeks": len(rows),
                "rmse_cents": 100 * rmse(errors[name]),
                "mae_cents": 100 * errors[name].abs().mean(),
                "direction_pct": 100 * np.sign(rows[name]).eq(np.sign(rows["actual_change"])).mean(),
                "linex_vs_arima_pct": 100 * (loss[name].mean() / loss["ARIMA"].mean() - 1),
            })
        n = len(rows)
        block = 8
        rng = np.random.default_rng(20261111)
        starts = rng.integers(0, n - block + 1, (10000, int(np.ceil(n / block))))
        indexes = (starts[:, :, None] + np.arange(block)).reshape(10000, -1)[:, :n]
        for baseline, candidate in comparisons:
            pair = errors[[baseline, candidate]].to_numpy()
            base_rmse, candidate_rmse = rmse(pair)
            sampled = np.sqrt(np.mean(pair[indexes]**2, axis=1))
            low, high = np.quantile(100 * (1 - sampled[:, 1] / sampled[:, 0]), [0.025, 0.975])
            contrasts.append({
                "period": period, "baseline": baseline, "candidate": candidate,
                "rmse_gain_pct": 100 * (1 - candidate_rmse / base_rmse),
                "ci_low_pct": low, "ci_high_pct": high,
            })
    return pd.DataFrame(metrics), pd.DataFrame(contrasts)


def main():
    panel, specifications = build_panel()
    forecasts = forecast(panel, specifications)
    metrics, contrasts = score(forecasts, list(specifications))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(OUTPUT / "margin_weekly_forecasts.csv")
    metrics.to_csv(OUTPUT / "margin_forecast_scores.csv", index=False)
    contrasts.to_csv(OUTPUT / "margin_forecast_contrasts.csv", index=False)
    print(f"Complete origins: {len(panel)} from {panel.index.min().date()} through {panel.index.max().date()}")
    print(metrics.pivot(index="model", columns="period", values="rmse_cents").round(3).to_string())
    print(contrasts.loc[contrasts["period"].eq("2020_2026")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
