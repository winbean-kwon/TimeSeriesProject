"""Follow-up to the intermediate feedback (exploratory, 2026-12-10). Same pipeline as coverage_check (realtime_forecast.job,
snapshot 2026-11-25, expanding window, targets 2015-01 .. 2026-11-23). Thresholds and windows fixed before looking at results.

A. Large Brent rises (feedback 1). Origin week is a "large rise" when last week's Brent futures change is at or above the
   90th percentile of 2015-19 weekly changes (2-week change as a check). Inside those weeks we compare
     S1 sym Brent (lags 0-3) vs S2 asym Brent           -> does the rise/fall split help when it should matter most?
     S3 sym Brent + margin dev vs M3 asym Brent + dev   -> same question once the margin deviation is in
     M0 ARIMA vs M4 margin dev only                      -> does the main model hold up in these weeks?
   Budget view: under-forecast (actual above forecast) in $ for a 10,000 gal/week buyer.
B. Shock windows (feedback 2). COVID crash/rebound, Russia-Ukraine spike, 2026 spring oil shock. Shocks stay in the training
   data (no dummies: a dummy is not known at the forecast origin). We re-score with each window removed from evaluation."""
import sys, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from joblib import Parallel, delayed
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import realtime_forecast as rf

warnings.filterwarnings("ignore")
SNAP = rf.SNAP_DIR / "2026-11-25"
OUT = rf.ROOT / "outputs" / "final"
FC_NEW = OUT / "feedback_brent_forecasts.csv"
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
GAL = 10_000
EVAL = (pd.Timestamp("2020-01-01"), pd.Timestamp("2026-11-23"))
SHOCKS = {"코로나 (2020-03~06)": ("2020-03-02", "2020-06-29"),
          "러-우 전쟁 (2022-02~07)": ("2022-02-21", "2022-07-25"),
          "2026 유가 충격 (03~06)": ("2026-03-02", "2026-06-29")}
BS = [f"bf_s{k}" for k in range(rf.L_ASY + 1)]
NEW = {"S1 Fut Brent sym": BS, "S2 Fut Brent asym": rf.BF, "S3 Fut Brent sym+dev": BS + ["m_dev_f"]}
rf.MODELS.update(NEW); rf.FUT_MODELS = rf.FUT_MODELS | set(NEW)


def frame(code):
    x = rf.clean(rf.build_frame(SNAP, code), code); x = x[x["y"].notna()].reset_index(drop=True)
    for k in range(rf.L_ASY + 1):
        x[f"bf_s{k}"] = x[f"bf_p{k}"] + x[f"bf_n{k}"]
    x["brent_1w"] = x["bf_s0"]; x["brent_2w"] = x["bf_s0"] + x["bf_s1"]   # $/gal, known at the origin
    return x


def run():
    def one(name, code, model, x, i):
        warnings.filterwarnings("ignore")
        rf.MODELS.update(NEW); rf.FUT_MODELS = rf.FUT_MODELS | set(NEW)   # worker processes import rf fresh
        r = rf.job(name, code, model, x, i)
        return None if r is None else {**r, "actual": x.at[i, "g"] + x.at[i, "y"]}
    frames = {n: frame(c) for n, c in rf.SERIES.items()}
    tasks = [(n, c, m, i) for n, c in rf.SERIES.items() for i in np.flatnonzero(frames[n]["target_date"] >= "2015-01-01") for m in NEW]
    print(len(tasks), "fits", flush=True)
    out = Parallel(n_jobs=8, batch_size=32, verbose=5)(delayed(one)(n, c, m, frames[n], i) for n, c, m, i in tasks)
    pd.DataFrame([r for r in out if r]).to_csv(FC_NEW, index=False)


def dm(d, lags=4):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    r = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(2 * (1 - norm.cdf(abs(r.params[0] / r.bse[0]))))


def load():
    old = pd.read_csv(OUT / "coverage_backtest_forecasts.csv", parse_dates=["origin", "target"])
    new = pd.read_csv(FC_NEW, parse_dates=["origin", "target"])
    F = pd.concat([old, new])[["series", "model", "origin", "target", "forecast", "actual"]]
    F["model"] = F["model"].str.split().str[0]
    F["err"] = F["actual"] - F["forecast"]
    W = F.pivot_table(index=["series", "origin", "target"], columns="model", values="err").reset_index()
    us = frame("NUS")[["date", "brent_1w", "brent_2w"]].rename(columns={"date": "origin"})
    W = W.merge(us, on="origin", how="left")
    base = W[(W["origin"] >= "2015-01-01") & (W["origin"] <= "2019-12-31") & (W["series"] == "US")]
    q1, q2 = base["brent_1w"].quantile(0.9), base["brent_2w"].quantile(0.9)
    W["rise_1w"] = W["brent_1w"] >= q1; W["rise_2w"] = W["brent_2w"] >= q2
    W["shock"] = ""
    for k, (a, b) in SHOCKS.items():
        W.loc[W["target"].between(a, b), "shock"] = k
    W = W[W["target"].between(*EVAL)]
    return W, q1, q2


PAIRS = [("S2", "S1", "비대칭 분리 (Brent만)"), ("M3", "S3", "비대칭 분리 (편차 포함)"), ("M4", "M0", "마진 편차 vs ARIMA"),
         ("M3", "M0", "Brent 비대칭+편차 vs ARIMA")]


def compare(W, mask, label):
    """pooled over series: RMSE change and DM test on the cross-series mean loss difference per week."""
    rows = []
    for scope, g in [("12개 계열", W[mask]), ("전국", W[mask & (W["series"] == "US")])]:
        for new, ref, what in PAIRS:
            g2 = g.dropna(subset=[new, ref])
            d = (g2[ref] ** 2 - g2[new] ** 2).groupby(g2["target"]).mean()
            r_new, r_ref = np.sqrt((g2[new] ** 2).mean()), np.sqrt((g2[ref] ** 2).mean())
            under = lambda e: np.clip(e, 0, None).mean() * GAL      # $ the buyer under-budgeted per week, on average
            rows.append({"구간": label, "범위": scope, "비교": what, "모형": f"{new} vs {ref}", "주": g2["target"].nunique(),
                         "기준 RMSE(¢)": r_ref * 100, "비교 RMSE(¢)": r_new * 100, "RMSE 변화(%)": (r_new / r_ref - 1) * 100,
                         "p": dm(d.values) if len(d) > 8 else np.nan,
                         "기준 과소예측($/주)": under(g2[ref]), "비교 과소예측($/주)": under(g2[new])})
    return rows


def large_rise(W):
    rows = []
    rows += compare(W, W["rise_1w"], "1주 급등 (상위 10%)")
    rows += compare(W, ~W["rise_1w"], "그 외 주")
    rows += compare(W, W["rise_2w"], "2주 누적 급등 (상위 10%)")
    rows += compare(W, W["rise_1w"] & (W["shock"] == ""), "1주 급등, 충격 구간 제외")
    return pd.DataFrame(rows)


def shocks(W):
    rows = []
    rows += compare(W, W["target"].notna(), "전체 2020–26")
    for k in SHOCKS:
        rows += compare(W, W["shock"] != k, f"{k} 제외")
    rows += compare(W, W["shock"] == "", "세 구간 모두 제외")
    for k in SHOCKS:
        rows += compare(W, W["shock"] == k, f"{k}만")
    R = pd.DataFrame(rows)
    # Florida / Texas combined model on the same windows
    st = []
    for s in ["Florida", "Texas"]:
        g = W[W["series"] == s]
        for label, m in [("전체 2020–26", g["target"].notna()), ("세 구간 모두 제외", g["shock"] == "")]:
            h = g[m]
            for new in ["M4", "M5"]:
                st.append({"지역": s, "구간": label, "모형": f"{new} vs M0", "주": len(h),
                           "RMSE 변화(%)": (np.sqrt((h[new] ** 2).mean()) / np.sqrt((h["M0"] ** 2).mean()) - 1) * 100,
                           "p": dm(h["M0"] ** 2 - h[new] ** 2)})
    share = []
    for m in ["M0", "M4"]:
        e2 = W[m] ** 2
        share.append({"모형": m, "충격 주 비율(%)": (W["shock"] != "").mean() * 100,
                      "제곱오차 중 충격 주 몫(%)": e2[W["shock"] != ""].sum() / e2.sum() * 100})
    return R, pd.DataFrame(st), pd.DataFrame(share)


def figure(L, R):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    a = L[(L["범위"] == "12개 계열") & L["구간"].isin(["1주 급등 (상위 10%)", "그 외 주", "1주 급등, 충격 구간 제외"])]
    piv = a.pivot(index="비교", columns="구간", values="RMSE 변화(%)").loc[[p[2] for p in PAIRS]]
    piv = piv[["1주 급등 (상위 10%)", "1주 급등, 충격 구간 제외", "그 외 주"]]
    piv.plot.barh(ax=ax[0], color=["#c0392b", "#e6a19a", "#95a5a6"], width=0.75)
    ax[0].axvline(0, color="k", lw=0.8); ax[0].invert_yaxis(); ax[0].set_xlabel("RMSE 변화 (%, 음수 = 개선)")
    ax[0].set_ylabel(""); ax[0].set_title("Brent 급등 주에서의 성능 (12개 계열, 2020–26)"); ax[0].legend(fontsize=8)
    b = R[(R["모형"] == "M4 vs M0") & ~R["구간"].str.endswith("만")]
    labels = list(dict.fromkeys(b["구간"])); y = np.arange(len(labels))
    for k, (scope, col) in enumerate([("12개 계열", "#2c7fb8"), ("전국", "#9ecae1")]):
        s = b[b["범위"] == scope].set_index("구간").loc[labels]
        ax[1].barh(y + (k - 0.5) * 0.38, s["RMSE 변화(%)"], height=0.38, color=col, label=scope)
        for yy, v, p in zip(y + (k - 0.5) * 0.38, s["RMSE 변화(%)"], s["p"]):
            ax[1].text(0.15, yy, f"{v:.1f}% (p={p:.3f})", va="center", ha="left", fontsize=7.5)
    ax[1].set_yticks(y, labels); ax[1].invert_yaxis(); ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_xlim(right=5); ax[1].set_xlabel("M4 vs ARIMA RMSE 변화 (%)"); ax[1].legend(fontsize=8, loc="lower left")
    ax[1].set_title("충격 구간을 빼도 M4 개선은 유지되는가")
    fig.tight_layout(); fig.savefig(OUT / "F7_large_rise_shocks.png", dpi=160); plt.close(fig)


def main():
    if "--run" in sys.argv or not FC_NEW.exists():
        run()
    W, q1, q2 = load()
    print(f"large-rise thresholds (2015-19 p90): 1w {q1 * 100:.1f}¢/gal, 2w {q2 * 100:.1f}¢/gal; "
          f"1w weeks in 2020-26: {W.loc[W.series == 'US', 'rise_1w'].sum()}")
    L = large_rise(W); R, S, share = shocks(W)
    L.to_csv(OUT / "feedback_large_rise.csv", index=False, encoding="utf-8-sig")
    R.to_csv(OUT / "feedback_shock_exclusion.csv", index=False, encoding="utf-8-sig")
    S.to_csv(OUT / "feedback_shock_states.csv", index=False, encoding="utf-8-sig")
    share.to_csv(OUT / "feedback_shock_share.csv", index=False, encoding="utf-8-sig")
    figure(L, R)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print(L.round(3).to_string(index=False)); print(R.round(3).to_string(index=False))
    print(S.round(3).to_string(index=False)); print(share.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
