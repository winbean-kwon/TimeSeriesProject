"""Final-presentation extras (exploratory, 2026-11-26). Input: outputs/final/coverage_backtest_forecasts.csv
(real-time pipeline = realtime_forecast.job, snapshot 2026-11-25, targets 2015-01 .. 2026-11-23).
A. Headline table on ONE pipeline (SARIMAX, same as the live log): RMSE by series/model/period + DM tests.
B. Interval (Winkler) score of 80% intervals: model vs EWMA vs empirical. Lower is better;
   score = width + 10*(lo - y) if y < lo + 10*(y - hi) if y > hi   (2/alpha, alpha = 0.2).
C. Why the futures models were weak in the last weeks: gains by the spot-futures basis known at the origin
   (Brent spot - Brent front futures, $/bbl; NY Harbor spot - RBOB front futures, c/gal)."""
import warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import realtime_forecast as rf
import coverage_check as cc

warnings.filterwarnings("ignore")
OUT = cc.OUT; SNAP = cc.SNAP
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
PER = {"2015-19 (선택)": ("2015-01-01", "2019-12-31"), "2020-24 (평가)": ("2020-01-01", "2024-12-31"),
       "2025-26.11": ("2025-01-01", "2026-12-31"), "2020-26.11": ("2020-01-01", "2026-12-31")}


def dm(e0, e1, lags=4):
    d = e0 ** 2 - e1 ** 2
    r = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(2 * (1 - norm.cdf(abs(r.params[0] / r.bse[0]))))


def headline(F):
    W = F.pivot_table(index=["series", "target"], columns="model", values="err")
    rows = []
    for per, (a, b) in PER.items():
        t = W.index.get_level_values("target")
        w = W[(t >= a) & (t <= b)]
        for s in list(rf.SERIES):
            q = w.loc[s]
            r = {"period": per, "series": s, "weeks": len(q)}
            for m in q.columns:
                if q[m].notna().all():
                    r[f"RMSE {m.split()[0]}"] = np.sqrt((q[m] ** 2).mean()) * 100
            for m in ["M1 Asym-close+asymECM", "M2 Asym-close+devECM", "M3 Fut Brent+devECM", "M4 Fut devECM only",
                      "M5 Fut dev+national", "M6 National only"]:
                if m in q and q[m].notna().all():
                    r[f"{m.split()[0]} vs M0 %"] = (r[f"RMSE {m.split()[0]}"] / r["RMSE M0"] - 1) * 100
                    r[f"p {m.split()[0]} vs M0"] = dm(q["M0 ARIMA"].to_numpy(), q[m].to_numpy())
            if "M5 Fut dev+national" in q and q["M5 Fut dev+national"].notna().all():
                for base in ["M4 Fut devECM only", "M6 National only"]:
                    k = base.split()[0]
                    r[f"M5 vs {k} %"] = (r["RMSE M5"] / r[f"RMSE {k}"] - 1) * 100
                    r[f"p M5 vs {k}"] = dm(q[base].to_numpy(), q["M5 Fut dev+national"].to_numpy())
            rows.append(r)
    H = pd.DataFrame(rows); H.to_csv(OUT / "headline_sarimax.csv", index=False)
    # median over the 11 regional series and count improved
    reg = H[H["series"] != "US"]
    M = reg.groupby("period")[["M4 vs M0 %", "M3 vs M0 %", "M2 vs M0 %", "M1 vs M0 %"]].agg(["median", lambda v: int((v < 0).sum())])
    return H, M


def winkler(F):
    a = 0.2
    def ws(y, lo, hi):
        return (hi - lo) + 2 / a * (lo - y) * (y < lo) + 2 / a * (y - hi) * (y > hi)
    G = F[F["target"] >= "2017-01-01"].copy()
    for tag, lo, hi in [("model", "lo80", "hi80"), ("empirical", "lo_emp", "hi_emp"), ("EWMA", "lo_ewma", "hi_ewma")]:
        G[f"WS {tag}"] = ws(G["actual"], G[lo], G[hi]) * 100
    G["period"] = pd.cut(G["target"], pd.to_datetime(["2016-12-31", "2019-12-31", "2024-12-31", "2026-12-31"]), labels=["2017-19", "2020-24", "2025-26.11"])
    nat = rf.read_xls(SNAP, "EMM_EPMR_PTE_NUS_DPGw", "g").set_index("obs")["g"].diff()
    G["regime"] = pd.qcut(G["origin"].map(np.sqrt((nat ** 2).rolling(8).mean())), 3, labels=["평온", "보통", "변동 큼"])
    cols = ["WS model", "WS empirical", "WS EWMA"]
    T = pd.concat({"전체": G.groupby("model")[cols].mean(),
                   **{str(p): G[G["period"] == p].groupby("model")[cols].mean() for p in ["2017-19", "2020-24", "2025-26.11"]},
                   **{str(r): G[G["regime"] == r].groupby("model")[cols].mean() for r in ["평온", "보통", "변동 큼"]}})
    # paired test EWMA vs model, pooled per week across series (M4)
    m4 = G[G["model"] == "M4 Fut devECM only"]
    d = (m4["WS model"] - m4["WS EWMA"]).groupby(m4["target"]).mean()
    r = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    T.to_csv(OUT / "winkler_scores.csv")
    return T, float(r.params[0]), float(2 * (1 - norm.cdf(abs(r.params[0] / r.bse[0]))))


def basis(F):
    """basis at each origin: latest closes before the Monday origin (same rule as the models)."""
    sp = rf.to_monday(rf.read_xls(SNAP, rf.FILES["brent"], "bs"), "bs").set_index("date")["bs"]
    fu = rf.to_monday(rf.read_fut(SNAP, "bz", "bfu"), "bfu").set_index("date")["bfu"]
    ny = rf.to_monday(rf.read_xls(SNAP, rf.FILES["nyh"], "ny"), "ny").set_index("date")["ny"]
    rb = rf.to_monday(rf.read_fut(SNAP, "rb", "rb"), "rb").set_index("date")["rb"]
    B = pd.DataFrame({"brent_basis": sp - fu, "gas_basis": (ny - rb) * 100}).dropna()
    W = F.pivot_table(index=["series", "target"], columns="model", values="err").reset_index()
    o = F.drop_duplicates(["series", "target"]).set_index(["series", "target"])["origin"]
    W["origin"] = [o[(s, t)] for s, t in zip(W["series"], W["target"])]
    W = W.merge(B, left_on="origin", right_index=True, how="left").dropna(subset=["brent_basis", "gas_basis", "M4 Fut devECM only"])
    W["|Brent basis| $"] = W["brent_basis"].abs(); W["|gas basis| ¢"] = W["gas_basis"].abs()
    out = []
    for col, bins, labels in [("|Brent basis| $", [-1, 2, 5, 10, 1e9], ["< $2", "$2–5", "$5–10", "≥ $10"]),
                              ("|gas basis| ¢", [-1, 5, 10, 20, 1e9], ["< 5¢", "5–10¢", "10–20¢", "≥ 20¢"])]:
        W["bin"] = pd.cut(W[col], bins, labels=labels)
        for b, g in W.groupby("bin", observed=True):
            r0 = np.sqrt((g["M0 ARIMA"] ** 2).mean())
            out.append({"basis": col, "bin": b, "weeks": g["target"].nunique(), "rows": len(g),
                        "M4 vs M0 %": (np.sqrt((g["M4 Fut devECM only"] ** 2).mean()) / r0 - 1) * 100,
                        "M3 vs M0 %": (np.sqrt((g["M3 Fut Brent+devECM"] ** 2).mean()) / r0 - 1) * 100,
                        "M2 vs M0 %": (np.sqrt((g["M2 Asym-close+devECM"] ** 2).mean()) / r0 - 1) * 100,
                        "M4 vs M2 %": (np.sqrt((g["M4 Fut devECM only"] ** 2).mean()) / np.sqrt((g["M2 Asym-close+devECM"] ** 2).mean()) - 1) * 100})
    T = pd.DataFrame(out); T.to_csv(OUT / "basis_gains.csv", index=False)
    # regression: normalized loss gain of M4 over M0 on |gas basis|, weekly pooled
    W["gain"] = W["M0 ARIMA"] ** 2 - W["M4 Fut devECM only"] ** 2
    W["gain_n"] = W["gain"] / (W["M0 ARIMA"] ** 2).groupby(W["series"]).transform("mean")
    wk = W.groupby("target").agg(g=("gain_n", "mean"), gb=("|gas basis| ¢", "first"), bb=("|Brent basis| $", "first"))
    reg = sm.OLS(wk["g"], sm.add_constant(wk[["gb", "bb"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    recent = B.loc["2026-09-01":]
    share = {c: (B[c].abs() >= recent[c].abs().loc["2026-10-12":].min()).mean() * 100 for c in B}
    return T, reg, recent, share, B


def figure(T, B):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].plot(B.index, B["gas_basis"], color="#1c7ed6", lw=1)
    ax[0].axhline(0, color="k", lw=.7); ax[0].set_ylabel("뉴욕항 현물 - RBOB 선물 (¢/gal)")
    ax[0].set_title("예측 시점의 휘발유 현물–선물 차이", fontsize=11)
    ax[0].axvspan(pd.Timestamp("2026-10-12"), B.index.max(), color="#d9480f", alpha=.2)
    g = T[T["basis"] == "|gas basis| ¢"]
    x = np.arange(len(g)); w = .38
    ax[1].bar(x - w / 2, g["M4 vs M0 %"], w, color="#1c7ed6", label="M4 선물 편차 vs ARIMA")
    ax[1].bar(x + w / 2, g["M2 vs M0 %"], w, color="#868e96", label="M2 현물 편차 vs ARIMA")
    for xi, v in zip(x, g["M4 vs M0 %"]):
        ax[1].text(xi - w / 2, v / 2, f"{v:.1f}", ha="center", fontsize=9, color="white")
    ax[1].axhline(0, color="k", lw=.7); ax[1].set_xticks(x); ax[1].set_xticklabels([f"{b}\n({n}주)" for b, n in zip(g["bin"], g["weeks"])])
    ax[1].set_xlabel("|현물 - 선물| (예측 시점)"); ax[1].set_ylabel("RMSE 변화 (%)"); ax[1].legend(fontsize=9)
    ax[1].set_title("2015–2026 백테스트 · 12개 계열", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "F5_basis.png", dpi=160); plt.close(fig)


def main():
    F = pd.read_csv(cc.FC, parse_dates=["origin", "target"]); F = cc.recalibrate(F)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    H, M = headline(F)
    print("=== A. headline (SARIMAX pipeline) — US, Florida, Texas ===")
    show = ["period", "series", "weeks", "RMSE M0", "RMSE M2", "RMSE M4", "M2 vs M0 %", "p M2 vs M0", "M3 vs M0 %", "M4 vs M0 %", "p M4 vs M0",
            "RMSE M5", "M5 vs M0 %", "M5 vs M4 %", "p M5 vs M4", "M5 vs M6 %", "p M5 vs M6"]
    print(H[H["series"].isin(["US", "Florida", "Texas"])][show].round(3).to_string(index=False))
    print("\nregional (11 series): median % vs M0 and # improved"); print(M.round(1).to_string())
    T, d, p = winkler(F)
    print("\n=== B. Winkler score (¢, lower better) ==="); print(T.round(2).to_string())
    print(f"M4: model - EWMA mean weekly diff {d:.2f}¢, p = {p:.4f}")
    Bt, reg, recent, share, B = basis(F)
    print("\n=== C. gains by basis ==="); print(Bt.round(2).to_string(index=False))
    print(reg.summary().tables[1]); print("recent basis:\n", recent.round(2).tail(10)); print("share of weeks since 2001 with basis >= recent min:", share)
    figure(Bt, B)


if __name__ == "__main__":
    main()
