"""Structural-break check for the Florida/Texas mechanism (exploratory, 2026-11-26).
Regression (weekly, 2004-06 .. 2026-11):  ds[t+1] = a + b*dnat[t] + c*(ds[t] - dnat[t]) + e
  c < 0: the state-specific part of this week's move reverses next week (why the national change helps FL/TX).
1. Chow test at 2015-01-05 (the split used in the report; chosen AFTER seeing results -> descriptive only).
2. Andrews sup-Wald test with unknown break date (15% trimming), HAC (Newey-West, 4 lags); critical values Andrews (1993/2003).
   Tested: shift in c alone (1 restriction) and in (a, b, c) jointly (3 restrictions).
3. Estimated break dates for all 11 series: a common date across regions points to a data/methodology change,
   region-specific dates point to market changes.
4. Rolling 3-year estimates of b and c (figure).
5. Out-of-sample check before 2015: does adding the national change help in 2008-14 targets? (OLS backtest, final_analysis)."""
import warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import final_analysis as fa

warnings.filterwarnings("ignore")
OUT = fa.OUT
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
# Andrews (1993) Table 1 / Andrews (2003) corrigendum, sup-Wald, pi0 = 0.15: {restrictions: (10%, 5%, 1%)}
CV = {1: (7.12, 8.68, 12.16), 3: (12.28, 14.13, 18.07)}
START, END = "2004-06-01", "2026-11-30"


def data(name):
    x = fa.frame(name, fa.SERIES[name])
    x = x[(x["date"] >= START) & (x["date"] <= END)].copy()
    x["ds_next"] = x["ds"].shift(-1); x["gap"] = x["ds"] - x["dnat"]
    return x.dropna(subset=["ds_next", "ds", "dnat"]).reset_index(drop=True)


def wald(x, k, which):
    """Wald statistic (HAC) for a shift at row k in the coefficients listed in `which`."""
    D = (np.arange(len(x)) >= k).astype(float)
    X = pd.DataFrame({"const": 1.0, "dnat": x["dnat"], "gap": x["gap"]})
    for v in which:
        X[f"D_{v}"] = D * X[v]
    r = sm.OLS(x["ds_next"].to_numpy(), X.to_numpy()).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    idx = [list(X.columns).index(f"D_{v}") for v in which]
    bb = r.params[idx]; V = r.cov_params()[np.ix_(idx, idx)]
    return float(bb @ np.linalg.solve(V, bb)), r.params, list(X.columns)


def sup_wald(x, which):
    n = len(x); ks = range(int(.15 * n), int(.85 * n))
    W = np.array([wald(x, k, which)[0] for k in ks])
    j = int(W.argmax()); return W.max(), x.at[list(ks)[j], "date"], pd.Series(W, index=x.loc[list(ks), "date"])


def stars(stat, q):
    c = CV[q]; return "***" if stat > c[2] else "**" if stat > c[1] else "*" if stat > c[0] else ""


def coefs(x, a, b):
    q = x[(x["date"] >= a) & (x["date"] < b)]
    r = sm.OLS(q["ds_next"], sm.add_constant(q[["dnat", "gap"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return r.params["dnat"], r.params["gap"], r.bse["gap"]


def main():
    rows, paths = [], {}
    for name in [s for s in fa.SERIES if s != "US"]:
        x = data(name)
        k15 = int(np.flatnonzero(x["date"] >= "2015-01-01")[0])
        chow_c = wald(x, k15, ["gap"])[0]; chow_all = wald(x, k15, ["const", "dnat", "gap"])[0]
        sw_c, dt_c, path = sup_wald(x, ["gap"]); sw_all, dt_all, _ = sup_wald(x, ["const", "dnat", "gap"])
        paths[name] = path
        b0, c0, s0 = coefs(x, START, dt_c.strftime("%Y-%m-%d")); b1, c1, s1 = coefs(x, dt_c.strftime("%Y-%m-%d"), END)
        rows.append({"series": name, "Chow 2015 (c)": chow_c, "p Chow 2015 (c)": 1 - __import__("scipy").stats.chi2.cdf(chow_c, 1),
                     "Chow 2015 (a,b,c)": chow_all, "supW (c)": sw_c, "sig supW (c)": stars(sw_c, 1), "break date (c)": dt_c.date(),
                     "supW (a,b,c)": sw_all, "sig supW (a,b,c)": stars(sw_all, 3), "break date (a,b,c)": dt_all.date(),
                     "c before": c0, "se before": s0, "c after": c1, "se after": s1, "b before": b0, "b after": b1})
    T = pd.DataFrame(rows).set_index("series"); T.to_csv(OUT / "structural_break_tests.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("sup-Wald 5% critical values: 1 restriction", CV[1][1], "| 3 restrictions", CV[3][1])
    print(T.round(3).to_string())

    # rolling 156-week estimates
    roll = {}
    for name in ["Florida", "Texas", "Ohio", "California", "Massachusetts", "New York"]:
        x = data(name); est = []
        for k in range(156, len(x) + 1, 4):
            q = x.iloc[k - 156:k]
            p = sm.OLS(q["ds_next"], sm.add_constant(q[["dnat", "gap"]])).fit().params
            est.append((q["date"].iloc[-1], p["dnat"], p["gap"]))
        roll[name] = pd.DataFrame(est, columns=["date", "b", "c"]).set_index("date")
    pd.concat(roll, axis=1).to_csv(OUT / "structural_break_rolling.csv")

    # out-of-sample before 2015: national change added, targets 2008-2014
    fa.START_EVAL = "2008-01-01"
    oos = []
    for name in fa.STATES9 + ["Gulf Coast (PADD 3)", "Lower Atlantic (PADD 1C)"]:
        F = fa.backtest(name, fa.frame(name, fa.SERIES[name]), 1)
        for per, (a, b) in {"2008-14": ("2008-01-01", "2014-12-31"), "2015-19": ("2015-01-01", "2019-12-31"),
                            "2020-24": ("2020-01-01", "2024-12-31"), "2025-26.11": ("2025-01-01", "2026-12-31")}.items():
            q = F[(F["target"] >= a) & (F["target"] <= b)]
            e1, e2 = q["actual"] - q["(1) base"], q["actual"] - q["(2) +national"]
            oos.append({"series": name, "period": per, "weeks": len(q),
                        "chg% (2) vs (1)": (np.sqrt((e2 ** 2).mean()) / np.sqrt((e1 ** 2).mean()) - 1) * 100, "p DM": fa.dm(e1.to_numpy(), e2.to_numpy(), 1)})
    O = pd.DataFrame(oos); O.to_csv(OUT / "structural_break_oos_by_period.csv", index=False)
    print("\n=== adding the national change, h=1, RMSE change % (p DM) ===")
    print(O.pivot(index="series", columns="period", values="chg% (2) vs (1)").round(1).to_string())
    print(O.pivot(index="series", columns="period", values="p DM").round(3).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.4))
    col = {"Florida": "#d9480f", "Texas": "#1c7ed6", "Ohio": "#ae3ec9", "California": "#868e96", "Massachusetts": "#2f9e44", "New York": "#f59f00"}
    for name, r in roll.items():
        ax[0].plot(r.index, r["c"], color=col[name], lw=2.2 if name in ("Florida", "Texas") else 1.2, label=name)
    ax[0].axhline(0, color="k", lw=.7); ax[0].set_ylabel("c (주 고유 움직임의 다음 주 지속, 음수 = 되돌림)")
    ax[0].set_title("직전 3년(156주) 이동 추정", fontsize=11); ax[0].legend(fontsize=8, ncol=2)
    for name in ["Florida", "Texas", "California", "Massachusetts"]:
        ax[1].plot(paths[name].index, paths[name].values, color=col[name], lw=2 if name in ("Florida", "Texas") else 1.2, label=name)
    ax[1].axhline(CV[1][1], color="k", ls="--", lw=1); ax[1].text(paths["Florida"].index[2], CV[1][1] + .5, "5% 임계값 (Andrews)", fontsize=8)
    ax[1].set_ylabel("Wald 통계량 (c의 변화)"); ax[1].set_title("변화 시점 후보별 Wald 통계량 (최댓값 = sup-Wald)", fontsize=11)
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "F4_structural_break.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
