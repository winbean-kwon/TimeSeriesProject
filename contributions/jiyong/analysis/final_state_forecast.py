"""Four matched one-week retail gasoline forecasts for Florida and Texas."""

from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecast_margin_followup import ROOT, forecast, read_series
from retail_release_forecast import state_series


INPUT = ROOT / "inputs/final_analysis"
OUTPUT = ROOT / "outputs/final_analysis"
STATES = {"Florida": "SFL", "Texas": "STX"}
SPECS = {
    "A": [],
    "B": ["national_change"],
    "C": ["spread_deviation"],
    "D": ["national_change", "spread_deviation"],
}
MODELS = list(SPECS)
CONTRASTS = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "D")]
WEEK = pd.Timedelta(weeks=1)
WINDOWS = {
    "2015–2019": ("2015-01-01", "2019-12-31"),
    "2020–2024": ("2020-01-01", "2024-12-31"),
    "2025–Oct 5, 2026": ("2025-01-01", "2026-10-05"),
    "2020–Oct 5, 2026": ("2020-01-01", "2026-10-05"),
    "Oct 12–Nov 16, 2026": ("2026-10-12", "2026-11-16"),
}
TAX_EVENT_WINDOW = ("2022-09-26", "2022-11-14")


def load_inputs(geographies=STATES):
    updates = pd.read_csv(INPUT / "eia_retail_20261117.csv", parse_dates=["date"]).set_index("date")
    with ZipFile(INPUT / "team_data_20261113.zip") as archive:
        retail = {"US": read_series(archive, "GASREGW", "GASREGW")}
        retail.update({name: state_series(archive, code) for name, code in geographies.items()})
        with archive.open("data/raw/yahoo_2026-11-12/RBOB_front_yahoo.csv") as source:
            daily = pd.read_csv(source, parse_dates=["date"]).dropna(subset=["close"]).sort_values("date")
    for name, series in retail.items():
        overlap = series.index.intersection(updates.index)
        if not np.allclose(series.loc[overlap], updates.loc[overlap, name]):
            raise ValueError(f"EIA snapshot does not agree on overlapping dates for {name}")
        retail[name] = pd.concat([series.loc[series.index < updates.index.min()], updates[name]]).asfreq("W-MON")

    daily["origin_date"] = daily["date"] + pd.offsets.Week(weekday=0)
    futures = daily.groupby("origin_date").last().rename(columns={"date": "futures_date", "close": "futures_close"})
    if not (futures["futures_date"] < futures.index).all():
        raise ValueError("Each futures close must precede the forecast origin")
    return retail, futures, updates


def price_panel(retail, national, futures, include_origin=False, tax_amount=0.0, futures_start=None):
    if futures_start is not None:
        futures = futures.loc[futures["futures_date"].ge(futures_start)]
    panel = futures.reindex(retail.index)
    panel["futures_move"] = panel["futures_close"].diff().abs()
    panel["national_change"] = national.diff()
    panel["origin_price"] = retail
    panel["actual_price"] = retail.shift(-1)
    panel["target_date"] = retail.index + WEEK
    panel["constant"] = 1.0

    # Assume full tax pass-through for this sensitivity check.
    holiday = retail.index.to_series().between("2022-10-01", "2022-10-31")
    relief = tax_amount * holiday.astype(float)
    adjusted_retail = retail + relief
    panel["actual_change"] = adjusted_retail.shift(-1) - adjusted_retail
    spread = adjusted_retail - panel["futures_close"]
    prior_mean = spread.shift(1).rolling(52).mean()
    reference = spread.rolling(52).mean() if include_origin else prior_mean
    panel["spread_deviation"] = (spread - reference).where(prior_mean.notna())
    return panel.dropna(subset=["actual_change", "national_change", "spread_deviation"]), relief


def matched_forecasts(retail, national, futures, include_origin=False, tax_amount=0.0, futures_start=None):
    panel, relief = price_panel(retail, national, futures, include_origin, tax_amount, futures_start)
    predictions = forecast(panel, SPECS).join(
        panel[["origin_price", "actual_price", "futures_date", "futures_close",
               "futures_move", "national_change", "spread_deviation"]]
    )
    for model in MODELS:
        predictions[model] += (retail + relief - relief.shift(-1)).reindex(predictions.index)
    return predictions.drop(columns="actual_change")


def score(errors):
    rmse = errors.pow(2).mean().pow(0.5)
    return pd.DataFrame({
        "weeks": len(errors),
        "rmse_cents": rmse,
        "mae_cents": errors.abs().mean(),
        "rmse_gain_vs_A_pct": 100 * (1 - rmse / rmse["A"]),
    }).rename_axis("model").reset_index()


def paired_gains(errors, selected, block_size):
    squared = errors.to_numpy() ** 2
    mask = np.asarray(selected, dtype=bool)
    base_rmse = np.sqrt(squared[mask].mean(axis=0))
    sampled = None
    if block_size:
        count = len(errors)
        rng = np.random.default_rng(20261124)
        starts = rng.integers(0, count, (10000, int(np.ceil(count / block_size))))
        indexes = ((starts[..., None] + np.arange(block_size)) % count).reshape(10000, -1)[:, :count]
        included = mask[indexes]
        # Resample consecutive weeks, then apply the subset mask.
        sampled = (squared[indexes] * included[..., None]).sum(axis=1)[included.any(axis=1)] ** 0.5
    rows = []
    for baseline, candidate in CONTRASTS:
        i, j = MODELS.index(baseline), MODELS.index(candidate)
        low, high = (np.nan, np.nan)
        if sampled is not None:
            low, high = np.quantile(100 * (1 - sampled[:, j] / sampled[:, i]), [0.025, 0.975])
        rows.append({
            "baseline": baseline,
            "candidate": candidate,
            "weeks": int(mask.sum()),
            "rmse_gain_pct": 100 * (1 - base_rmse[j] / base_rmse[i]),
            "ci_low_pct": low,
            "ci_high_pct": high,
        })
    return pd.DataFrame(rows)


def evaluate(predictions, state, variant):
    errors = predictions[MODELS].sub(predictions["actual_price"], axis=0) * 100
    target = predictions["target_date"]
    validation = target.between(*WINDOWS["2015–2019"])
    shock_cutoff = predictions.loc[validation, "futures_move"].quantile(0.90)
    if pd.isna(shock_cutoff):
        raise ValueError("Expected prior-week futures changes in the validation period")
    metrics = []
    contrasts = []
    for window, (start, end) in WINDOWS.items():
        in_window = target.between(start, end)
        expected = pd.date_range(start, end, freq="W-MON")
        if not np.array_equal(target.loc[in_window].to_numpy(), expected.to_numpy()):
            raise ValueError(f"Unmatched calendar weeks in {state}, {variant}, {window}")
        sample = predictions.loc[in_window]
        groups = {"All weeks": pd.Series(True, index=sample.index)}
        if window == "2020–Oct 5, 2026":
            shocks = sample["futures_move"].ge(shock_cutoff)
            event = sample["target_date"].between(*TAX_EVENT_WINDOW)
            groups.update({"Large RBOB moves": shocks, "Other weeks": ~shocks,
                           "Florida tax event window": event, "Excluding Florida tax event window": ~event})
        for group, use in groups.items():
            block_size = 8 if use.sum() >= 24 else None
            metadata = {"state": state, "variant": variant, "period": window, "subset": group}
            metrics.append(score(errors.loc[use.index[use]]).assign(**metadata))
            contrasts.append(paired_gains(errors.loc[use.index], use, block_size).assign(**metadata))
    return pd.concat(metrics, ignore_index=True), pd.concat(contrasts, ignore_index=True), shock_cutoff


def plot_gains(metrics):
    periods = list(WINDOWS)[1:]
    period_labels = [*periods[:-1], "Oct 12–Nov 16, 2026\n(6-week retrospective)"]
    labels = {"B": "National retail change", "C": "RBOB spread deviation", "D": "Both predictors"}
    colors = {"B": "#3974AE", "C": "#AD671C", "D": "#108379"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharex=True, sharey=True)
    for axis, state in zip(axes, STATES):
        view = metrics.loc[
            metrics["state"].eq(state) & metrics["variant"].eq("Prior 52 weeks")
            & metrics["subset"].eq("All weeks") & metrics["period"].isin(periods)
        ]
        axis.axvline(0, color="#B1BAC3", linewidth=1)
        axis.axhline(2.5, color="#C8D0D8", linewidth=0.8, linestyle="--")
        for offset, model in zip((-0.23, 0, 0.23), labels):
            gains = view.loc[view["model"].eq(model)].set_index("period").loc[periods, "rmse_gain_vs_A_pct"]
            positions = np.arange(len(periods)) + offset
            axis.barh(positions, gains, height=0.19, color=colors[model], label=labels[model])
            for position, value in zip(positions, gains):
                axis.annotate(f"{value:.1f}%", (value, position), xytext=(4 if value >= 0 else -4, 0),
                              textcoords="offset points", ha="left" if value >= 0 else "right",
                              va="center", fontsize=8, color="#25364B")
        axis.set_title(state, loc="left", fontsize=13, fontweight="bold", color="#18314F")
        axis.set_yticks(range(len(periods)), period_labels)
        axis.tick_params(axis="both", length=0)
        axis.grid(axis="x", linewidth=0.7, color="#E4EAF0")
        axis.set_axisbelow(True)
        axis.margins(x=0.20, y=0.16)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.52, 0.015))
    fig.suptitle("One-week gasoline forecasts: does combining predictors help?", fontweight="bold", x=0.53, y=0.96)
    fig.text(0.53, 0.895, "RMSE reduction versus state price history on the same target weeks",
             ha="center", color="#49627D", fontsize=10)
    fig.subplots_adjust(left=0.20, right=0.98, top=0.80, bottom=0.15, wspace=0.12)
    fig.savefig(OUTPUT / "state_rmse_comparison.png", dpi=200, facecolor="white")
    plt.close(fig)


def score_live(updates):
    log = pd.read_csv(INPUT / "team_live_forecasts.csv", parse_dates=["origin_date", "target_date"])
    texas = pd.DataFrame({
        "series": "Texas",
        "model": ["Price history", "Price history + national change"],
        "origin_date": pd.Timestamp("2026-11-09"),
        "target_date": pd.Timestamp("2026-11-16"),
        "forecast_dollars": [3.344, 3.320],
        "recorded_at": "2026-11-12",
        "source": "Jiyong intermediate notes",
    })
    log = pd.concat([log, texas], ignore_index=True)
    if not (pd.to_datetime(log["recorded_at"], format="mixed").dt.normalize() < log["target_date"]).all():
        raise ValueError("Live evaluation requires a record dated before the target week")
    actual = updates.rename_axis("target_date").reset_index().melt(
        id_vars="target_date", var_name="series", value_name="actual_dollars"
    )
    live = log.merge(actual, on=["series", "target_date"], how="left", validate="many_to_one")
    live["absolute_error_cents"] = (live["forecast_dollars"] - live["actual_dollars"]).abs() * 100
    return live


def main():
    retail, futures, updates = load_inputs()
    variants = {
        "Prior 52 weeks": {},
        "52 weeks including origin": {"include_origin": True},
        "Futures history from 2007": {"futures_start": "2007-01-01"},
    }
    results, metrics, contrasts = [], [], []
    for state in STATES:
        state_variants = dict(variants)
        if state == "Florida":
            state_variants["Florida tax-adjusted"] = {"tax_amount": 0.253}
        reference_dates = None
        for variant, options in state_variants.items():
            rows = matched_forecasts(retail[state], retail["US"], futures, **options)
            if reference_dates is None:
                reference_dates = rows.index
            elif not rows.index.equals(reference_dates):
                raise ValueError(f"Unmatched forecast origins in {state}, {variant}")
            scores, pairs, cutoff = evaluate(rows, state, variant)
            results.append(rows.reset_index().assign(state=state, variant=variant))
            metrics.append(scores)
            contrasts.append(pairs)
        print(f"{state}: 2015–2019 large-move cutoff = {100 * cutoff:.3f} cents per gallon")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores = pd.concat(metrics, ignore_index=True)
    pd.concat(results, ignore_index=True).to_csv(OUTPUT / "weekly_state_forecasts.csv", index=False)
    scores.to_csv(OUTPUT / "state_forecast_metrics.csv", index=False)
    pd.concat(contrasts, ignore_index=True).to_csv(OUTPUT / "paired_state_comparisons.csv", index=False)
    score_live(updates).to_csv(OUTPUT / "live_forecast_scores.csv", index=False)
    plot_gains(scores)
    print(scores.loc[scores["variant"].eq("Prior 52 weeks") & scores["subset"].eq("All weeks")]
          .pivot(index=["state", "period"], columns="model", values=["rmse_cents", "mae_cents"])
          .round(3).to_string())


if __name__ == "__main__":
    main()
