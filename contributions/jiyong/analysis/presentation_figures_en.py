"""Render English presentation figures from the team's saved analysis results."""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "seungbin"
DATA = SOURCE / "outputs/final"
OUTPUT = ROOT / "outputs/presentation_en"
COLORS = {"Florida": "#d9480f", "Texas": "#1c7ed6", "Ohio": "#ae3ec9",
          "California": "#868e96", "Massachusetts": "#2f9e44", "New York": "#f59f00"}
CHECKS = {}


def read(name, **kwargs):
    return pd.read_csv(DATA / name, **kwargs)


def save(fig, name):
    fig.canvas.draw()
    labels = [x.get_text() for x in fig.findobj(match=Text)]
    if any(re.search(r"[\uac00-\ud7a3]", x) for x in labels):
        raise ValueError(f"Untranslated text in {name}")
    fig.savefig(OUTPUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def horizons_and_regions():
    scores = read("state_scores.csv")
    scores = scores[scores["period"].eq("all 2015-26")]
    states = scores[~scores["series"].isin(["US", "Florida", "Texas"])
                    & ~scores["series"].str.contains("PADD")]
    assert states["series"].nunique() == 7
    CHECKS["other_seven_states"] = sorted(states["series"].unique())
    medians = states.groupby("h")["chg% (3) vs (1)"].median()
    CHECKS["spread_median_RMSE_change_pct"] = medians.to_dict()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    panels = [("chg% (2) vs (1)", "(2) National change vs (1) baseline"),
              ("chg% (3) vs (1)", "(3) Spread deviation vs (1) baseline"),
              ("chg% (4) vs (3)", "(4) Both vs (3) spread only")]
    for ax, (column, title) in zip(axes, panels):
        for state in ("Florida", "Texas"):
            q = scores[scores["series"].eq(state)]
            ax.plot(q["h"], q[column], "o-", color=COLORS[state], label=state, lw=2)
        m = states.groupby("h")[column].median()
        ax.plot(m.index, m, "s--", color="#868e96", label="Other seven states: median", lw=2)
        ax.axhline(0, color="#333333", lw=.7)
        ax.set(xticks=[1, 2, 3, 4], xlabel="Forecast horizon (weeks)", title=title)
    axes[0].set_ylabel("RMSE change (%; negative = improvement)")
    fig.suptitle("Out-of-sample direct OLS forecasts, Jan 2015–Nov 2026", fontsize=13)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .07, 1, .94))
    save(fig, "F1_horizons_en")

    diagnostics = read("why_fl_tx_diagnostics.csv", index_col=0)
    h1 = scores[scores["h"].eq(1)].set_index("series")
    x = diagnostics["c state-specific (own-national)"]
    y = h1.loc[x.index, "chg% (2) vs (1)"]
    corr = float(np.corrcoef(x, y)[0, 1])
    CHECKS["reversion_gain_correlation"] = corr
    fig, ax = plt.subplots(figsize=(8.4, 5.7))
    offsets = {"New York": (-35, 9), "Massachusetts": (0, 7),
               "Minnesota": (6, -13), "Colorado": (9, 1), "Washington": (6, -5)}
    for state in x.index:
        ax.scatter(x[state], y[state], s=65,
                   color=COLORS["Florida"] if state in ("Florida", "Texas") else "#495057", zorder=3)
        label = state.replace(" (PADD 3)", "").replace(" (PADD 1C)", "")
        ax.annotate(label, (x[state], y[state]), xytext=offsets.get(state, (6, 5)),
                    textcoords="offset points", fontsize=9)
    ax.axvline(0, color="#333333", lw=.7)
    ax.axhline(0, color="#333333", lw=.7)
    ax.margins(x=.17, y=.12)
    ax.set_xlabel("State-specific persistence coefficient c\nNegative: reversal; positive: persistence (OLS, 2004–2024)")
    ax.set_ylabel("RMSE change from adding national change (%)\nOne-week forecasts, 2015–2026")
    ax.set_title(f"National change helps where local moves reverse (r = {corr:.2f})")
    fig.tight_layout()
    save(fig, "F2_why_fl_tx_en")


def interval_coverage():
    years = read("coverage_by_year_M4.csv")
    regime = read("coverage_by_regime.csv")
    regime = regime[regime["model"].eq("M4 Fut devECM only")].set_index("regime").loc[["calm", "normal", "volatile"]]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1))
    intervals = [("model", "SARIMAX model intervals", "#d9480f"),
                 ("empirical", "Past 104-week error quantiles", "#1c7ed6"),
                 ("EWMA", "EWMA volatility adjustment", "#2f9e44")]
    for k, (tag, label, color) in enumerate(intervals):
        axes[0].plot(years["year"], years[f"cover {tag}"], "o-", lw=2, color=color, label=label)
        positions = np.arange(3) + (k - 1) * .26
        axes[1].bar(positions, regime[f"cover {tag}"], .26, color=color)
        for xx, cover, width in zip(positions, regime[f"cover {tag}"], regime[f"width {tag} (¢)"]):
            axes[1].text(xx, cover + 1.1, f"{cover:.0f}%\n{width:.0f}¢", ha="center", fontsize=8)
    for ax in axes:
        ax.axhline(80, color="#333333", ls="--", lw=1)
        ax.set_ylim(40, 105)
    axes[0].set(title="M4 spread model: 12 series, by year", ylabel="Coverage of 80% prediction intervals (%)", xlabel="Target year")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].set(xticks=np.arange(3), xticklabels=["Calm\n(bottom third)", "Normal", "Volatile\n(top third)"],
                title="Volatility at the forecast origin\nLabels: coverage / mean interval width", xlabel="Past 8-week national volatility")
    fig.tight_layout()
    save(fig, "F3_interval_coverage_en")


def break_profiles(refresh):
    path = OUTPUT / "structural_break_profiles.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    # Only the break-search curves need reconstruction; the published rolling estimates are read directly.
    sys.path.insert(0, str(SOURCE / "analysis"))
    import structural_break as sb
    profiles = {}
    expected = read("structural_break_tests.csv", index_col=0)
    for state in ("Florida", "Texas", "California", "Massachusetts"):
        maximum, date, profile = sb.sup_wald(sb.data(state), ["gap"])
        assert np.isclose(maximum, expected.loc[state, "supW (c)"], rtol=1e-7)
        assert date.strftime("%Y-%m-%d") == expected.loc[state, "break date (c)"]
        profiles[state] = profile
    result = pd.DataFrame(profiles)
    result.to_csv(path)
    return result


def structural_breaks(refresh):
    profiles = break_profiles(refresh)
    plt.rcParams["font.family"] = "DejaVu Sans"
    rolling = read("structural_break_rolling.csv", header=[0, 1], index_col=0, parse_dates=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for state in COLORS:
        axes[0].plot(rolling.index, rolling[(state, "c")], color=COLORS[state],
                     lw=2.1 if state in ("Florida", "Texas") else 1.2, label=state)
    axes[0].axhline(0, color="#333333", lw=.7)
    axes[0].set(title="Rolling estimates over the previous 156 weeks", xlabel="Window end date",
                ylabel="State-specific persistence coefficient c\nNegative values indicate reversal")
    axes[0].legend(fontsize=8, ncol=2)
    for state in profiles:
        axes[1].plot(profiles.index, profiles[state], color=COLORS[state],
                     lw=2 if state in ("Florida", "Texas") else 1.2, label=state)
    axes[1].axhline(8.68, color="#333333", ls="--", lw=1)
    axes[1].text(profiles.index[2], 9.18, "5% critical value (Andrews)", fontsize=8)
    axes[1].set(title="Break-date search (maximum = sup-Wald)", xlabel="Candidate break date", ylabel="Wald statistic for a change in c")
    axes[1].legend(fontsize=8)
    CHECKS["break_profile_maxima"] = profiles.max().to_dict()
    fig.tight_layout()
    save(fig, "F4_structural_break_en")


def combinations_and_budgets():
    forecasts = read("exp1_combination_forecasts.csv", parse_dates=["target"])
    budget = read("exp2_budget_scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    combos = [("M2", "M2 spot model", "#868e96"),
              ("(c) M0,M3,M4 inv-EWMA-MSE", "M0/M3/M4 inverse-EWMA-MSE", "#1c7ed6"),
              ("(a) M2+M4 mean", "Mean of M2 and M4", "#d9480f")]
    base = ((forecasts["actual"] - forecasts["M4"]) ** 2).groupby(forecasts["target"]).mean().rolling(52).mean()
    for column, label, color in combos:
        loss = ((forecasts["actual"] - forecasts[column]) ** 2).groupby(forecasts["target"]).mean().rolling(52).mean()
        ratio = (np.sqrt(loss / base) - 1) * 100
        axes[0].plot(ratio.index, ratio, color=color, lw=1.6, label=label)
    axes[0].axhline(0, color="#333333", lw=.7)
    axes[0].set(title="E1. Forecast combinations vs M4 (12 series)", xlabel="Target date",
                ylabel="RMSE change relative to M4 (%)\nPrevious 52 weeks; negative = improvement")
    axes[0].legend(fontsize=8)
    q = budget[budget["period"].eq("2020-26.11 (평가)") & ~budget["model"].eq("(1) base")
               & ~budget["series"].eq("전체 (12개 계열)")]
    values = q.pivot(index="series", columns="model", values="vs base %").sort_values("(3) +deviation")
    for j, (column, label, color) in enumerate([("(3) +deviation", "Spread deviation", "#2f9e44"),
                                               ("(4) +both", "Spread + national change", "#ae3ec9"),
                                               ("(H) per-horizon pick", "Per-horizon selection", "#f59f00")]):
        axes[1].barh(np.arange(len(values)) + (j - 1) * .27, values[column], height=.27, color=color, label=label)
    axes[1].axvline(0, color="#333333", lw=.7)
    axes[1].set(yticks=np.arange(len(values)), yticklabels=values.index,
                title="E2. Four-week budget: 10,000 gallons/week",
                xlabel="Budget RMSE change vs price-history baseline (%)\n2020–Nov 2026; negative = improvement")
    axes[1].tick_params(axis="y", labelsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "F6_experiments_en")


def large_rises(ax, results):
    rows = ["비대칭 분리 (Brent만)", "비대칭 분리 (편차 포함)", "마진 편차 vs ARIMA", "Brent 비대칭+편차 vs ARIMA"]
    periods = ["1주 급등 (상위 10%)", "1주 급등, 충격 구간 제외", "그 외 주"]
    labels = ["Large rises (top 10%)", "Large rises, excluding shocks", "Other weeks"]
    q = results[results["범위"].eq("12개 계열") & results["구간"].isin(periods)]
    values = q.pivot(index="비교", columns="구간", values="RMSE 변화(%)").loc[rows, periods]
    for j, color in enumerate(["#c0392b", "#e6a19a", "#95a5a6"]):
        ax.barh(np.arange(4) + (j - 1) * .25, values.iloc[:, j], height=.25, color=color, label=labels[j])
    ax.set(yticks=np.arange(4), yticklabels=["Rise/fall split\n(Brent only)", "Rise/fall split\n(with spread deviation)",
                                           "Spread deviation\nvs ARIMA", "Asymmetric Brent + spread\nvs ARIMA"],
           xlabel="RMSE change (%; negative = improvement)", title="Large Brent rises: 12 series, 2020–2026")
    ax.invert_yaxis()
    ax.axvline(0, color="#333333", lw=.8)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False)


def shock_exclusion(ax, results):
    q = results[results["모형"].eq("M4 vs M0") & ~results["구간"].str.endswith("만")]
    periods = list(dict.fromkeys(q["구간"]))
    labels = ["All weeks", "Exclude COVID\n(Mar–Jun 2020)", "Exclude war onset\n(Feb–Jul 2022)",
              "Exclude 2026 shock\n(Mar–Jun)", "Exclude all three\nshock windows"]
    assert len(periods) == len(labels)
    for j, (scope, label, color) in enumerate([("12개 계열", "All 12 series", "#2c7fb8"), ("전국", "U.S. only", "#9ecae1")]):
        s = q[q["범위"].eq(scope)].set_index("구간").loc[periods]
        y = np.arange(len(periods)) + (j - .5) * .38
        ax.barh(y, s["RMSE 변화(%)"], height=.38, color=color, label=label)
        for yy, value, p in zip(y, s["RMSE 변화(%)"], s["p"]):
            ptext = "p<0.001" if p < .001 else f"p={p:.3f}"
            ax.text(.2, yy, f"{value:.1f}% ({ptext})", va="center", fontsize=8)
    ax.set(yticks=np.arange(len(periods)), yticklabels=labels, xlim=(-11.5, 8.5),
           xlabel="M4 vs ARIMA: RMSE change (%)\nNegative = improvement", title="Does M4 retain gains without shock periods?")
    ax.invert_yaxis()
    ax.axvline(0, color="#333333", lw=.8)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, frameon=False)


def feedback_figures():
    rises, shocks = read("feedback_large_rise.csv"), read("feedback_shock_exclusion.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    large_rises(axes[0], rises)
    shock_exclusion(axes[1], shocks)
    fig.tight_layout()
    save(fig, "F7_large_rise_shocks_en")
    for name, draw, data in [("F7a_large_rise_en", large_rises, rises), ("F7b_shock_exclusion_en", shock_exclusion, shocks)]:
        fig, ax = plt.subplots(figsize=(7.6, 5.6))
        draw(ax, data)
        fig.tight_layout()
        save(fig, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-break-profiles", action="store_true", help="recompute the four break-search curves; requires xlrd")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.unicode_minus": True, "svg.fonttype": "none"})
    horizons_and_regions()
    interval_coverage()
    structural_breaks(args.refresh_break_profiles)
    combinations_and_budgets()
    feedback_figures()
    (OUTPUT / "figure_checks.json").write_text(json.dumps(CHECKS, indent=2), encoding="utf-8")
    print(f"Saved eight English figures as PNG and SVG in {OUTPUT}")


if __name__ == "__main__":
    main()
