"""Evaluate next-week gasoline price increases from the existing backtest forecasts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from alternative_retail_models import EXPANDING, ROLLING_WINDOWS
from brent_rbob_matched_test import PERIODS as BRENT_PERIODS, SPECS as BRENT_SPECS
from final_regional_forecast import GEOGRAPHIES, OVERALL
from final_state_forecast import MODELS, OUTPUT, WEEK, WINDOWS, load_inputs, matched_forecasts
from ml_signal_comparison import LEARNERS


LABELS = {
    "A": ("A  Price history", "#596578", ":"),
    "B": ("B  + National retail change", "#3069B7", "--"),
    "C": ("C  + RBOB spread deviation", "#A45B12", "-."),
    "D": ("D  + Both signals", "#087A6F", "-"),
}


def read_forecasts(filename):
    return pd.read_csv(OUTPUT / filename, parse_dates=["origin_date", "target_date"])


def matched_weeks(forecasts, models, limits):
    sample = forecasts.loc[forecasts["target_date"].between(*limits)].sort_values("target_date")
    if sample["target_date"].tolist() != pd.date_range(*limits, freq="W-MON").tolist():
        raise ValueError(f"Missing or duplicate forecast weeks for {limits}")
    if not sample["target_date"].sub(sample["origin_date"]).eq(WEEK).all():
        raise ValueError(f"Forecast origin must precede target by one week for {limits}")
    if not np.isfinite(sample[["origin_price", "actual_price", *models]].to_numpy()).all():
        raise ValueError(f"Non-finite price or model score for {limits}")
    return sample


def rise_scores(sample, models):
    rose = sample["actual_price"].gt(sample["origin_price"])
    scores = sample[models].sub(sample["origin_price"], axis=0)
    return rose, scores


def evaluate(forecasts, models, windows, **description):
    for period, limits in windows.items():
        sample = matched_weeks(forecasts, models, limits)
        rose, scores = rise_scores(sample, models)
        weeks = len(rose)
        rises = int(rose.sum())
        for model, score in scores.items():
            auc, ap = (np.nan, np.nan)
            if 0 < rises < weeks:
                auc = roc_auc_score(rose, score)
                ap = average_precision_score(rose, score)
            yield {
                **description, "period": period, "model": model, "weeks": weeks,
                "rise_weeks": rises, "rise_rate": rises / weeks,
                "roc_auc": auc, "average_precision": ap,
            }


def plot_curves(core):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.6), sharex=True, sharey=True)
    for col, (region, forecasts) in enumerate(core.items()):
        models = ["A", "C"] if region == "US" else MODELS
        sample = matched_weeks(forecasts, models, WINDOWS[OVERALL])
        rose, scores = rise_scores(sample, models)
        roc, pr = axes[:, col]

        roc.plot([0, 1], [0, 1], linewidth=1, color="#9CA6B4", linestyle="--")
        pr.axhline(rose.mean(), linewidth=1, color="#9CA6B4", linestyle="--")
        for model, score in scores.items():
            label, color, linestyle = LABELS[model]
            fpr, tpr, _ = roc_curve(rose, score)
            precision, recall, _ = precision_recall_curve(rose, score)
            roc.plot(fpr, tpr, label=label, color=color, linestyle=linestyle, linewidth=2)
            pr.step(recall[::-1], precision[::-1], where="pre", color=color, linestyle=linestyle, linewidth=2)

        roc.set_title(f"{region}  |  {rose.sum()}/{len(rose)} weeks rose", loc="left", fontsize=12, pad=8)
        roc.set_xlabel("False positive rate")
        pr.set_xlabel("Recall")
        for axis in (roc, pr):
            axis.set(xlim=(0, 1), ylim=(0, 1.025), xticks=[0, .25, .5, .75, 1], yticks=[0, .25, .5, .75, 1])
            axis.grid(color="#E5EAF0", linewidth=0.7)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#9CA6B4")
            axis.tick_params(color="#9CA6B4", labelcolor="#334155", labelsize=9)
        roc.tick_params(labelbottom=True)

    axes[0, 0].set_ylabel("ROC · True positive rate", fontweight="bold")
    axes[1, 0].set_ylabel("PR · Precision", fontweight="bold")
    fig.suptitle("Identifying weeks with a rise in gasoline prices", x=0.08, ha="left",
                 y=0.975, fontsize=18, fontweight="bold", color="#18314F")
    fig.text(0.08, 0.922, "One-week-ahead backtest · Jan 2020–Oct 5, 2026 · Dashed gray lines show no-skill baselines",
             fontsize=10, color="#49627D")
    handles, names = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.53, 0.02), fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.845, bottom=0.15, hspace=0.46, wspace=0.20)
    fig.savefig(OUTPUT / "price_direction_roc_pr.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    regional = read_forecasts("regional_weekly_forecasts.csv")
    alternatives = read_forecasts("alternative_retail_weekly_forecasts.csv")
    machine_learning = read_forecasts("ml_signal_weekly_forecasts.csv")
    brent = read_forecasts("brent_rbob_matched_forecasts.csv")

    # Reproduce the national A/C comparison with the same fit as the regional A–D forecasts.
    retail, futures, _ = load_inputs({})
    national = matched_forecasts(retail["US"], retail["US"], futures).reset_index()
    national_alternative = alternatives.loc[alternatives["region"].eq("US")]
    if national["target_date"].tolist() != national_alternative["target_date"].tolist():
        raise ValueError("Unmatched national ARIMAX forecast weeks")
    np.testing.assert_allclose(national["C"], national_alternative[EXPANDING], rtol=0, atol=1e-10)

    test_windows = {period: limits for period, limits in WINDOWS.items() if period != "2015–2019"}
    results = list(evaluate(national, ["A", "C"], test_windows, experiment="main", region="US"))
    for region in GEOGRAPHIES:
        forecasts = regional.loc[regional["region"].eq(region)]
        results.extend(evaluate(forecasts, MODELS, test_windows, experiment="main", region=region))
    for region, forecasts in machine_learning.groupby("region"):
        specs = ["A", "C"] if region == "US" else MODELS
        models = [f"{learner}_{spec}" for learner in LEARNERS for spec in specs]
        results.extend(evaluate(forecasts, models, test_windows, experiment="ml_signal", region=region))
    for region, forecasts in alternatives.groupby("region"):
        models = [EXPANDING, *ROLLING_WINDOWS, "rolling_selected", "direct_ols", "direct_huber"]
        results.extend(evaluate(forecasts, models, test_windows, experiment="alternative_retail", region=region))
    results.extend(evaluate(brent, list(BRENT_SPECS), BRENT_PERIODS, experiment="brent_rbob", region="US"))

    metrics = pd.DataFrame(results)
    plot_curves({"US": national, **{name: regional.loc[regional["region"].eq(name)] for name in ("Florida", "Texas")}})
    metrics.to_csv(OUTPUT / "price_direction_metrics.csv", index=False)
    focus = metrics["experiment"].eq("main") & metrics["period"].eq(OVERALL)
    print(metrics.loc[focus, ["region", "model", "rise_weeks", "roc_auc", "average_precision"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
