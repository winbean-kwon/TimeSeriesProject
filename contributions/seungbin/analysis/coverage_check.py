"""80% prediction-interval coverage check (exploratory, 2026-11-25).
Step 1 (--run): backtest every pre-registered model with the real-time pipeline (realtime_forecast.job), keeping lo80/hi80.
        12 series x M0-M4, Florida/Texas x M5-M6, targets 2015-01-05 .. 2026-11-23, snapshot 2026-11-25.
Step 2: coverage of the model (SARIMAX Gaussian) intervals overall / by period / by volatility regime / by year,
        clustering of misses (Christoffersen independence), interval width in $ for a 10,000 gal/week buyer.
Step 3: two recalibrations that use only errors already observed at the forecast origin
        (a) empirical: point forecast + 10%/90% quantiles of the same model's last 104 out-of-sample errors
        (b) EWMA-scaled: point forecast +/- 1.2816 * EWMA(lambda=0.94) RMS of past out-of-sample errors
Live log (outputs/realtime/forecast_log.csv) is scored separately."""
import sys, warnings
import numpy as np, pandas as pd
from scipy.stats import chi2
from joblib import Parallel, delayed
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import realtime_forecast as rf

warnings.filterwarnings("ignore")
SNAP = rf.SNAP_DIR / "2026-11-25"
OUT = rf.ROOT / "outputs" / "final"; OUT.mkdir(parents=True, exist_ok=True)
FC = OUT / "coverage_backtest_forecasts.csv"
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
NOMINAL, Z80, WIN, LAM = 0.80, 1.2815516, 104, 0.94
SHORT = {"M0 ARIMA": "M0 ARIMA", "M1 Asym-close+asymECM": "M1 비대칭+ECM", "M2 Asym-close+devECM": "M2 현물 편차",
         "M3 Fut Brent+devECM": "M3 선물 Brent+편차", "M4 Fut devECM only": "M4 선물 편차",
         "M5 Fut dev+national": "M5 편차+전국(FL·TX)", "M6 National only": "M6 전국(FL·TX)"}


def run():
    def one(name, code, model, x, i):
        warnings.filterwarnings("ignore")
        r = rf.job(name, code, model, x, i)
        return None if r is None else {**r, "actual": x.at[i, "g"] + x.at[i, "y"]}
    tasks, frames = [], {}
    for name, code in rf.SERIES.items():
        x = rf.clean(rf.build_frame(SNAP, code), code); x = x[x["y"].notna()].reset_index(drop=True); frames[name] = x
        for i in np.flatnonzero(x["target_date"] >= "2015-01-01"):
            tasks += [(name, code, m, i) for m in rf.MODELS if name in rf.STATE_MODELS.get(m, {name})]
    print(len(tasks), "fits", flush=True)
    out = Parallel(n_jobs=8, batch_size=32, verbose=5)(delayed(one)(n, c, m, frames[n], i) for n, c, m, i in tasks)
    pd.DataFrame([r for r in out if r]).to_csv(FC, index=False)


def christoffersen(hit):
    """LR test of independence of interval misses (1 = miss). Small p = misses cluster."""
    h = np.asarray(hit, int); a, b = h[:-1], h[1:]
    n00, n01 = ((a == 0) & (b == 0)).sum(), ((a == 0) & (b == 1)).sum()
    n10, n11 = ((a == 1) & (b == 0)).sum(), ((a == 1) & (b == 1)).sum()
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(len(a), 1)
    ll = lambda q, k, n: k * np.log(q) + n * np.log(1 - q) if 0 < q < 1 else 0.0
    lr = -2 * (ll(p, n01 + n11, n00 + n10) - ll(p01, n01, n00) - ll(p11, n11, n10))
    return float(1 - chi2.cdf(lr, 1)), p11, p01


def recalibrate(F):
    """add empirical and EWMA intervals using only errors whose target is <= the origin."""
    F = F.sort_values(["series", "model", "target"]).copy()
    F["err"] = F["actual"] - F["forecast"]
    parts = []
    for _, g in F.groupby(["series", "model"]):
        g = g.copy(); e = g["err"].to_numpy(); o = g["origin"].to_numpy(); t = g["target"].to_numpy()
        lo_e, hi_e, sd_w = np.full(len(g), np.nan), np.full(len(g), np.nan), np.full(len(g), np.nan)
        for k in range(len(g)):
            past = e[t <= o[k]][-WIN:]                    # errors already observed at the origin (h=1: all earlier rows)
            if len(past) >= 52:
                lo_e[k], hi_e[k] = np.quantile(past, [0.10, 0.90])
                w = LAM ** np.arange(len(past))[::-1]; sd_w[k] = np.sqrt((w * past ** 2).sum() / w.sum())
        g["lo_emp"], g["hi_emp"] = g["forecast"] + lo_e, g["forecast"] + hi_e
        g["lo_ewma"], g["hi_ewma"] = g["forecast"] - Z80 * sd_w, g["forecast"] + Z80 * sd_w
        parts.append(g)
    return pd.concat(parts)


def score(F, by):
    rows = []
    for key, g in F.groupby(by, observed=True):
        r = dict(zip(by, key if isinstance(key, tuple) else (key,))); r["n"] = len(g)
        for tag, lo, hi in [("model", "lo80", "hi80"), ("empirical", "lo_emp", "hi_emp"), ("EWMA", "lo_ewma", "hi_ewma")]:
            q = g.dropna(subset=[lo, hi]); hit = (q["actual"] >= q[lo]) & (q["actual"] <= q[hi])
            r[f"cover {tag}"] = hit.mean() * 100
            r[f"width {tag} (¢)"] = (q[hi] - q[lo]).mean() * 100
            r[f"below {tag}"] = (q["actual"] < q[lo]).mean() * 100     # actual under the band (price fell more)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    if "--run" in sys.argv or not FC.exists():
        run()
    F = pd.read_csv(FC, parse_dates=["origin", "target"])
    F = recalibrate(F)
    F = F[F["target"] >= "2017-01-01"].copy()              # first two years only seed the recalibration windows
    F["period"] = pd.cut(F["target"], pd.to_datetime(["2016-12-31", "2019-12-31", "2024-12-31", "2026-12-31"]),
                         labels=["2017-19", "2020-24", "2025-26.11"])
    F["year"] = F["target"].dt.year
    # volatility regime known at the origin: national |weekly change| 8-week RMS, terciles over the sample
    us = F[(F["series"] == "US") & (F["model"] == "M0 ARIMA")].set_index("origin")["err"]
    nat = rf.read_xls(SNAP, "EMM_EPMR_PTE_NUS_DPGw", "g").set_index("obs")["g"].diff()
    vol = np.sqrt((nat ** 2).rolling(8).mean())
    F["vol8"] = F["origin"].map(vol)
    F["regime"] = pd.qcut(F["vol8"], 3, labels=["calm", "normal", "volatile"])

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    A = score(F, ["model"]); A["model"] = A["model"].map(SHORT)
    P = score(F, ["model", "period"]); R = score(F[F["model"].isin(["M0 ARIMA", "M4 Fut devECM only"])], ["model", "regime"])
    S = score(F[F["model"] == "M4 Fut devECM only"], ["series"])
    Y = score(F[F["model"] == "M4 Fut devECM only"], ["year"])
    ind = []
    for (s, m), g in F.groupby(["series", "model"]):
        for tag, lo, hi in [("model", "lo80", "hi80"), ("empirical", "lo_emp", "hi_emp")]:
            q = g.dropna(subset=[lo, hi]); miss = ~((q["actual"] >= q[lo]) & (q["actual"] <= q[hi]))
            p, p11, p01 = christoffersen(miss)
            ind.append({"series": s, "model": m, "interval": tag, "P(miss | missed last week)": p11, "P(miss | covered last week)": p01, "p independence": p})
    I = pd.DataFrame(ind)
    for name, T in [("coverage_by_model", A), ("coverage_by_period", P), ("coverage_by_regime", R), ("coverage_by_series_M4", S),
                    ("coverage_by_year_M4", Y), ("coverage_miss_clustering", I)]:
        T.to_csv(OUT / f"{name}.csv", index=False)
    print("=== all series, targets 2017-01 .. 2026-11-23 ==="); print(A.round(1).to_string(index=False))
    print("\n=== by period ==="); print(P.round(1).to_string(index=False))
    print("\n=== by volatility regime (known at origin) ==="); print(R.round(1).to_string(index=False))
    print("\n=== M4 by series ==="); print(S.round(1).to_string(index=False))
    print("\n=== M4 by year ==="); print(Y.round(1).to_string(index=False))
    print("\n=== miss clustering (median over series) ===")
    print(I.groupby(["model", "interval"])[["P(miss | missed last week)", "P(miss | covered last week)", "p independence"]].median().round(3).to_string())
    print("share of series x model with p<0.05:", I.groupby("interval")["p independence"].apply(lambda p: (p < .05).mean()).round(2).to_dict())
    live()
    figure(F)


def live():
    L = pd.read_csv(rf.OUT / "forecast_log.csv"); L["target"] = pd.to_datetime(L["target"], format="mixed")
    act = []
    for name, code in rf.SERIES.items():
        g = rf.read_xls(SNAP, f"EMM_EPMR_PTE_{code}_DPGw", "actual").rename(columns={"obs": "target"}); g["series"] = name; act.append(g)
    E = L.merge(pd.concat(act), on=["series", "target"])
    E["hit"] = (E["actual"] >= E["lo80"]) & (E["actual"] <= E["hi80"])
    T = E.groupby("model").agg(n=("hit", "size"), cover=("hit", "mean"), below=("actual", lambda a: np.nan))
    T["below"] = E.assign(b=E["actual"] < E["lo80"]).groupby("model")["b"].mean()
    T[["cover", "below"]] *= 100
    print("\n=== real-time log (holdout + live, targets 2026-10-19 .. 11-23) ==="); print(T.round(1).to_string())
    T.to_csv(OUT / "coverage_live_log.csv")


def figure(F):
    m = F[F["model"] == "M4 Fut devECM only"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    Y = score(m, ["year"])
    for tag, c in [("model", "#d9480f"), ("empirical", "#1c7ed6"), ("EWMA", "#2f9e44")]:
        ax[0].plot(Y["year"], Y[f"cover {tag}"], "o-", color=c, lw=2,
                   label={"model": "모형 구간 (SARIMAX)", "empirical": "과거 104주 오차 분위수", "EWMA": "EWMA 변동성 조정"}[tag])
    ax[0].axhline(80, color="k", ls="--", lw=1); ax[0].set_ylim(40, 100); ax[0].set_ylabel("80% 구간 실제 포함률 (%)")
    ax[0].set_title("M4 선물 편차 모형 · 12개 계열 · 연도별", fontsize=11); ax[0].legend(fontsize=9, loc="lower left")
    R = score(m, ["regime"])
    xs = np.arange(3); wd = .26
    for k, (tag, c) in enumerate([("model", "#d9480f"), ("empirical", "#1c7ed6"), ("EWMA", "#2f9e44")]):
        ax[1].bar(xs + (k - 1) * wd, R[f"cover {tag}"], wd, color=c)
        for x0, v, w in zip(xs + (k - 1) * wd, R[f"cover {tag}"], R[f"width {tag} (¢)"]):
            ax[1].text(x0, v + 1, f"{v:.0f}%\n{w:.0f}¢", ha="center", fontsize=8)
    ax[1].axhline(80, color="k", ls="--", lw=1); ax[1].set_ylim(40, 105); ax[1].set_xticks(xs)
    ax[1].set_xticklabels(["평온 (하위 1/3)", "보통", "변동 큼 (상위 1/3)"])
    ax[1].set_title("예측 시점의 최근 8주 전국 변동성별 · 막대 위: 포함률 / 평균 폭", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "F3_interval_coverage.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
