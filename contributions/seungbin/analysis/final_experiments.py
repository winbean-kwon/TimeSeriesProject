"""Additional experiments before the final presentation (exploratory, plan recorded in PREREGISTRATION.md section 10
on 2026-11-27 BEFORE running). Selection only on 2015-19; 2020-01 .. 2026-11-23 is evaluation only.

E1. Point-forecast combination that adapts to the volatility regime (12 series, realtime-pipeline SARIMAX forecasts).
E2. 2-4 week budget planning: 4-week purchase cost forecast (OLS direct forecasts h = 1..4).
E3. Rule for using this week's national change: rolling 156-week reversal coefficient c < 0 -> add it (h = 1, OLS)."""
import warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import final_analysis as fa

warnings.filterwarnings("ignore")
OUT = fa.OUT
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
LAM, MIN_ERR = 0.94, 26
VAL, EVAL = ("2015-01-01", "2019-12-31"), ("2020-01-01", "2026-12-31")
RECENT = ("2026-10-19", "2026-11-23")
GAL = 10_000


def dm_p(d, lags=4):
    """two-sided DM on a loss differential series d (positive = candidate better)."""
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    r = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(2 * (1 - norm.cdf(abs(r.params[0] / r.bse[0]))))


def rmse(e): return float(np.sqrt(np.nanmean(np.square(e))))


def between(s, per): return (s >= per[0]) & (s <= per[1])


# ---------------------------------------------------------------- E1
def e1():
    F = pd.read_csv(OUT / "coverage_backtest_forecasts.csv", parse_dates=["origin", "target"])
    base = ["M0 ARIMA", "M1 Asym-close+asymECM", "M2 Asym-close+devECM", "M3 Fut Brent+devECM", "M4 Fut devECM only"]
    F = F[F["model"].isin(base)]
    rows = []
    for s, g in F.groupby("series"):
        P = g.pivot(index="origin", columns="model", values="forecast").sort_index()
        A = g.groupby("origin")["actual"].first().reindex(P.index)
        T = g.groupby("origin")["target"].first().reindex(P.index)
        assert (P.index.to_series().diff().dropna() == pd.Timedelta(7, "D")).all()
        E = P.rsub(A, axis=0)                                      # actual - forecast
        # information at origin i: errors of rows 0..i-1 (their targets <= origin i)
        msq = (E ** 2).ewm(alpha=1 - LAM, adjust=True).mean().shift(1)
        bias = E.ewm(alpha=1 - LAM, adjust=True).mean().shift(1)
        n_known = pd.Series(np.arange(len(P)), index=P.index)
        early = n_known < MIN_ERR

        def invw(cols):
            w = 1 / msq[cols]; w = w.div(w.sum(axis=1), axis=0)
            w[early] = 1 / len(cols)
            return (P[cols] * w).sum(axis=1)

        C = pd.DataFrame({
            "M0 ARIMA": P["M0 ARIMA"], "M2": P["M2 Asym-close+devECM"], "M4": P["M4 Fut devECM only"],
            "(a) M2+M4 mean": P[["M2 Asym-close+devECM", "M4 Fut devECM only"]].mean(axis=1),
            "(b) M0-M4 inv-EWMA-MSE": invw(base),
            "(c) M0,M3,M4 inv-EWMA-MSE": invw(["M0 ARIMA", "M3 Fut Brent+devECM", "M4 Fut devECM only"]),
            "(d) M4 + EWMA bias": P["M4 Fut devECM only"] + bias["M4 Fut devECM only"].where(~early, 0.0),
        })
        C["series"] = s; C["target"] = T; C["actual"] = A
        rows.append(C.reset_index())
    C = pd.concat(rows, ignore_index=True)
    C.to_csv(OUT / "exp1_combination_forecasts.csv", index=False)
    cands = [c for c in C.columns if c not in ("origin", "series", "target", "actual")]
    # normaliser: M0 RMSE per series in validation period
    sig = C[between(C["target"], VAL)].groupby("series").apply(lambda q: rmse(q["actual"] - q["M0 ARIMA"]))

    out = []
    for per_name, per in {"2015-19 (선택)": VAL, "2020-26.11 (평가)": EVAL, "2022": ("2022-01-01", "2022-12-31"),
                          "최근 6주": RECENT}.items():
        q = C[between(C["target"], per)]
        for c in cands:
            e_c, e_4 = q["actual"] - q[c], q["actual"] - q["M4"]
            ratio = q.assign(ec=e_c, e4=e_4).groupby("series").apply(lambda z: rmse(z["ec"]) / rmse(z["e4"]))
            d = ((e_4 ** 2 - e_c ** 2) / q["series"].map(sig) ** 2).groupby(q["target"]).mean()
            out.append({"period": per_name, "model": c, "pooled RMSE ¢": rmse(e_c) * 100,
                        "vs M4 % (series geo-mean)": (np.exp(np.log(ratio).mean()) - 1) * 100,
                        "series better than M4": int((ratio < 1).sum()), "mean bias ¢": float((e_c).mean() * 100),
                        "p DM vs M4": dm_p(d) if c != "M4" and len(d) >= 8 else np.nan})
    R = pd.DataFrame(out); R.to_csv(OUT / "exp1_combination_scores.csv", index=False)
    return C, R


# ---------------------------------------------------------------- E2
def e2():
    F = pd.read_csv(OUT / "state_forecasts_h1-4.csv", parse_dates=["origin", "target"])
    models = ["(1) base", "(3) +deviation", "(4) +both"]
    # per-horizon choice on 2015-19 (by series; RMSE)
    val = F[between(F["target"], VAL)]
    pick = {}
    for (s, h), q in val.groupby(["series", "h"]):
        pick[(s, h)] = min(models, key=lambda m: rmse(q["actual"] - q[m]))
    F["(H) per-horizon pick"] = [r[pick[(r["series"], r["h"])]] for _, r in F.iterrows()]
    cands = models + ["(H) per-horizon pick"]
    # 4-week budget: origins with all four horizons
    g = F.groupby(["series", "origin"])
    full = g["h"].transform("nunique") == 4
    B = F[full].groupby(["series", "origin"]).agg(**{m: (m, "sum") for m in cands}, actual=("actual", "sum"),
                                                  last=("target", "max")).reset_index()
    for m in cands + ["actual"]: B[m] *= GAL
    B.to_csv(OUT / "exp2_budget_forecasts.csv", index=False)
    out = []
    for per_name, per in {"2015-19 (선택)": VAL, "2020-26.11 (평가)": EVAL, "2022": ("2022-01-01", "2022-12-31")}.items():
        q = B[between(B["last"], per)]
        for s, z in list(q.groupby("series")) + [("전체 (12개 계열)", q)]:
            e1_ = z["actual"] - z["(1) base"]
            for m in cands:
                e = z["actual"] - z[m]
                d = (e1_ ** 2 - e ** 2).groupby(z["origin"]).mean()
                out.append({"period": per_name, "series": s, "model": m, "RMSE $": rmse(e), "MAE $": float(e.abs().mean()),
                            "vs base %": (rmse(e) / rmse(e1_) - 1) * 100,
                            "p DM vs base": dm_p(d, 6) if m != "(1) base" else np.nan})
    R = pd.DataFrame(out); R.to_csv(OUT / "exp2_budget_scores.csv", index=False)
    P = pd.Series(pick).rename("pick").reset_index().rename(columns={"level_0": "series", "level_1": "h"})
    P.to_csv(OUT / "exp2_horizon_picks.csv", index=False)
    return B, R, P


# ---------------------------------------------------------------- E3
def e3():
    F = pd.read_csv(OUT / "state_forecasts_h1-4.csv", parse_dates=["origin", "target"])
    F = F[(F["h"] == 1) & (F["series"] != "US")]
    rows = []
    for s, q in F.groupby("series"):
        x = fa.frame(s, fa.SERIES[s]); x["gap"] = x["ds"] - x["dnat"]; x["ds_next"] = x["ds"].shift(-1)
        x = x.dropna(subset=["ds", "dnat"]).reset_index(drop=True)
        c = {}
        for o in q["origin"]:
            k = int(np.flatnonzero(x["date"] == o)[0])
            w = x.iloc[max(0, k - 156):k]                    # pairs (t, t+1) with t+1 <= origin
            w = w.dropna(subset=["ds_next"])
            b = np.linalg.lstsq(np.column_stack([np.ones(len(w)), w["dnat"], w["gap"]]), w["ds_next"], rcond=None)[0]
            c[o] = b[2]
        q = q.assign(c_roll=q["origin"].map(c))
        q["rule"] = np.where(q["c_roll"] < 0, q["(4) +both"], q["(3) +deviation"])
        rows.append(q[["series", "origin", "target", "actual", "(3) +deviation", "(4) +both", "rule", "c_roll"]])
    G = pd.concat(rows, ignore_index=True); G.to_csv(OUT / "exp3_rule_forecasts.csv", index=False)
    out = []
    for per_name, per in {"2015-19": VAL, "2020-26.11 (평가)": EVAL}.items():
        q = G[between(G["target"], per)]
        for s, z in q.groupby("series"):
            e3_ = z["actual"] - z["(3) +deviation"]
            r = {"period": per_name, "series": s, "share c<0": float((z["c_roll"] < 0).mean()), "RMSE (3) ¢": rmse(e3_) * 100}
            for m in ["(4) +both", "rule"]:
                e = z["actual"] - z[m]
                r[f"{m} vs (3) %"] = (rmse(e) / rmse(e3_) - 1) * 100
                r[f"p {m}"] = dm_p(e3_ ** 2 - e ** 2)
            out.append(r)
    R = pd.DataFrame(out)
    for per_name, g in R.groupby("period"):
        for m in ["(4) +both", "rule"]:
            R.loc[g.index, f"pHolm {m}"] = fa.holm(g[f"p {m}"].to_numpy())
    R.to_csv(OUT / "exp3_rule_scores.csv", index=False)
    return G, R


def figure(C1, R2):
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.4))
    # left: rolling 26-week RMSE ratio vs M4 (pooled), M2 and chosen combination
    C = C1.copy(); C["t"] = C["target"]
    for m, col in [("M2", "#868e96"), ("(c) M0,M3,M4 inv-EWMA-MSE", "#1c7ed6"), ("(a) M2+M4 mean", "#d9480f")]:
        e2c = (C["actual"] - C[m]) ** 2; e24 = (C["actual"] - C["M4"]) ** 2
        r = np.sqrt(e2c.groupby(C["t"]).mean().rolling(52).mean() / e24.groupby(C["t"]).mean().rolling(52).mean())
        ax[0].plot(r.index, (r - 1) * 100, color=col, lw=1.6, label=m)
    ax[0].axhline(0, color="k", lw=.7); ax[0].set_ylabel("M4 대비 RMSE 변화 % (직전 52주)")
    ax[0].set_title("E1. 결합 예측 vs M4 (12개 계열 통합)", fontsize=11); ax[0].legend(fontsize=8)
    q = R2[(R2["period"] == "2020-26.11 (평가)") & (R2["model"] != "(1) base") & (R2["series"] != "전체 (12개 계열)")]
    P = q.pivot(index="series", columns="model", values="vs base %").sort_values("(3) +deviation")
    y = np.arange(len(P)); hgt = .27
    for j, (m, col) in enumerate([("(3) +deviation", "#2f9e44"), ("(4) +both", "#ae3ec9"), ("(H) per-horizon pick", "#f59f00")]):
        ax[1].barh(y + (j - 1) * hgt, P[m], height=hgt, color=col, label=m)
    ax[1].set_yticks(y); ax[1].set_yticklabels(P.index, fontsize=8); ax[1].axvline(0, color="k", lw=.7)
    ax[1].set_xlabel("4주 예산 오차 RMSE, 기준 모형 대비 % (2020-26)"); ax[1].legend(fontsize=8)
    ax[1].set_title("E2. 4주 구매 예산 예측 (주 1만 갤런)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "F6_experiments.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    C1, R1 = e1(); print("=== E1 ===\n", R1.round(3).to_string())
    B2, R2, P2 = e2()
    print("=== E2 (전체) ===\n", R2[R2["series"] == "전체 (12개 계열)"].round(3).to_string())
    print(R2[R2["period"] == "2020-26.11 (평가)"].pivot(index="series", columns="model", values="vs base %").round(1).to_string())
    print(P2.pivot(index="series", columns="h", values="pick").to_string())
    G3, R3 = e3(); print("=== E3 ===\n", R3.round(3).to_string())
    figure(C1, R2)
