"""Final-presentation analyses (exploratory, 2026-11-25). Data: snapshot data/realtime/2026-11-25 (EIA weekly retail
through 2026-11-23, Yahoo RBOB front-month futures through 2026-11-25).

A. Combined test planned at the midterm (team doc section 5): for every state/PADD series
     (1) base        : const + own weekly change                         (ARIMA(1,1,0)-type, direct OLS)
     (2) + national  : (1) + this week's national retail change
     (3) + deviation : (1) + retail-RBOB margin minus mean of the PREVIOUS 52 weeks (current week excluded)
     (4) + both      : (1) + national change + deviation
B. Horizons h = 1..4 weeks (direct forecasts of g[t+h] - g[t]); answers "why only one week?".
C. Why Florida and Texas?  per-series diagnostics: lead-lag vs national, RBOB pass-through timing, margin half-life,
   leave-own-state-out national change, external (RBOB) change instead of national change.
All forecasts: expanding window, re-estimated every week, only pairs whose target is known at the origin.
Uncertainty: Diebold-Mariano with Newey-West (lags = max(4, h)), Holm correction across series within a period."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "realtime" / "2026-11-25"
OUT = ROOT / "outputs" / "final"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False

SERIES = {"US": "NUS", "Florida": "SFL", "Texas": "STX", "Ohio": "SOH", "Colorado": "SCO", "Minnesota": "SMN", "Washington": "SWA",
          "California": "SCA", "New York": "SNY", "Massachusetts": "SMA", "Gulf Coast (PADD 3)": "R30",
          "Lower Atlantic (PADD 1C)": "R1Z"}
STATES9 = [s for s in SERIES if s != "US" and "PADD" not in s]   # the 9 states only (2026-12-12 fix: US was included)
# approximate share of US gasoline volume (EIA SEDS, recent years) for the leave-own-out national change
W_OWN = {"Florida": .068, "Texas": .105, "Ohio": .037, "Colorado": .017, "Minnesota": .019, "Washington": .021,
         "California": .105, "New York": .040, "Massachusetts": .018, "Gulf Coast (PADD 3)": .135, "Lower Atlantic (PADD 1C)": .17}
PERIODS = {"2015-19": ("2015-01-01", "2019-12-31"), "2020-24": ("2020-01-01", "2024-12-31"),
           "2025-26.11": ("2025-01-01", "2026-12-31")}
START_EVAL = "2015-01-01"
H_LIST = [1, 2, 3, 4]


def retail(code):
    x = pd.read_excel(SNAP / f"EMM_EPMR_PTE_{code}_DPGw.xls", sheet_name="Data 1", skiprows=2)
    x.columns = ["date", "g"]; x["date"] = pd.to_datetime(x["date"]); return x.dropna()


def rbob_monday():
    d = pd.read_csv(SNAP / "yahoo_rb.csv", parse_dates=["date"]).dropna().sort_values("date")
    d["monday"] = d["date"] + pd.offsets.Week(weekday=0)        # closes dated t-7..t-1 -> Monday t (latest close)
    return d.groupby("monday")["close"].last().rename("rb")


NAT = retail("NUS").set_index("date")["g"].rename("nat")
RB = rbob_monday()


def frame(name, code):
    x = retail(code).set_index("date").join(NAT, how="left").join(RB, how="left").reset_index()
    x = x[x["date"] >= "2000-01-01"].reset_index(drop=True)
    x["ds"] = x["g"].diff(); x["ds4"] = x["g"].diff(4)
    x["dnat"] = x["nat"].diff()
    w = W_OWN.get(name, 0.0); x["dnat_ex"] = (x["dnat"] - w * x["ds"]) / (1 - w)
    x["drb"] = x["rb"].diff()
    m = x["g"] - x["rb"]; x["margin"] = m
    x["dev"] = m - m.shift(1).rolling(52).mean()                 # previous 52 weeks, current week excluded (main spec)
    x["dev_inc"] = m - m.rolling(52).mean()                       # Seungbin's original (current week included)
    for h in H_LIST:
        x[f"y{h}"] = x["g"].shift(-h) - x["g"]; x[f"t{h}"] = x["date"].shift(-h)
    return x


MODELS = {"(1) base": ["ds"], "(2) +national": ["ds", "dnat"], "(3) +deviation": ["ds", "dev"],
          "(4) +both": ["ds", "dnat", "dev"],
          # robustness / mechanism variants
          "(2x) +national ex-own": ["ds", "dnat_ex"], "(2r) +RBOB change": ["ds", "drb"],
          "(4i) +both, dev incl. current": ["ds", "dnat", "dev_inc"],
          "(1b) base + own 4-wk change": ["ds", "ds4"], "(2b) +national, base + 4-wk": ["ds", "ds4", "dnat"]}
NEED = ["ds", "ds4", "dnat", "dnat_ex", "drb", "dev", "dev_inc"]


def backtest(name, x, h):
    """Direct h-step OLS, expanding window. Training pairs: origins s with target date <= origin date t."""
    x = x.dropna(subset=NEED).reset_index(drop=True)
    y = x[f"y{h}"].to_numpy(); tgt = x[f"t{h}"]
    rows = []
    for i in np.flatnonzero((tgt >= START_EVAL).to_numpy() & ~np.isnan(y)):
        train = np.flatnonzero((x[f"t{h}"] <= x.at[i, "date"]).to_numpy() & ~np.isnan(y))
        if len(train) < 150: continue
        rec = {"series": name, "h": h, "origin": x.at[i, "date"], "target": tgt[i], "actual": x.at[i, "g"] + y[i]}
        for mname, cols in MODELS.items():
            X = np.column_stack([np.ones(len(x)), x[cols].to_numpy(float)])
            b = np.linalg.lstsq(X[train], y[train], rcond=None)[0]
            rec[mname] = x.at[i, "g"] + X[i] @ b
        rows.append(rec)
    return pd.DataFrame(rows)


def dm(e_base, e_new, h):
    """two-sided DM on squared-error differential, Newey-West lags max(4,h). positive mean = new is better."""
    d = e_base ** 2 - e_new ** 2
    r = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": max(4, h)})
    return float(2 * (1 - norm.cdf(abs(r.params[0] / r.bse[0]))))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for k, idx in enumerate(o):
        run = max(run, min(1, (len(p) - k) * p[idx])); adj[idx] = run
    return adj


def score(F):
    out = []
    for (s, h), g in F.groupby(["series", "h"]):
        for per, (a, b) in {**PERIODS, "all 2015-26": ("2015-01-01", "2026-12-31")}.items():
            q = g[(g["target"] >= a) & (g["target"] <= b)]
            e = {m: (q["actual"] - q[m]).to_numpy() for m in MODELS}
            r = {"series": s, "h": h, "period": per, "weeks": len(q)}
            for m in MODELS: r[f"RMSE {m}"] = np.sqrt(np.mean(e[m] ** 2)) * 100
            for new, base in [("(2) +national", "(1) base"), ("(3) +deviation", "(1) base"), ("(4) +both", "(2) +national"),
                              ("(4) +both", "(3) +deviation"), ("(2x) +national ex-own", "(1) base"),
                              ("(2r) +RBOB change", "(1) base"), ("(2b) +national, base + 4-wk", "(1b) base + own 4-wk change"),
                              ("(4i) +both, dev incl. current", "(2) +national")]:
                tag = f"{new.split()[0]} vs {base.split()[0]}"
                r[f"chg% {tag}"] = (np.sqrt(np.mean(e[new] ** 2)) / np.sqrt(np.mean(e[base] ** 2)) - 1) * 100
                r[f"p {tag}"] = dm(e[base], e[new], h)
            out.append(r)
    S = pd.DataFrame(out)
    for col in [c for c in S.columns if c.startswith("p ")]:      # Holm across the 9 states within (h, period)
        S[col.replace("p ", "pHolm ")] = np.nan
        for (h, per), g in S[S["series"].isin(STATES9)].groupby(["h", "period"]):
            S.loc[g.index, col.replace("p ", "pHolm ")] = holm(g[col].to_numpy())
    return S


def diagnostics(frames):
    """In-sample 2004-2024 per series: why does this week's national change help next week's state price?"""
    rows = []
    for name, x in frames.items():
        if name == "US": continue
        x = x[(x["date"] >= "2004-06-01") & (x["date"] <= "2024-12-31")].dropna(subset=["ds", "dnat", "drb", "dev"]).copy()
        x["ds_next"] = x["ds"].shift(-1); x = x.dropna(subset=["ds_next"])
        # partial effect of national change on next-week own change, controlling own change
        r = sm.OLS(x["ds_next"], sm.add_constant(x[["ds", "dnat"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        e1 = sm.OLS(x["ds_next"], sm.add_constant(x[["ds"]])).fit().resid
        e2 = sm.OLS(x["dnat"], sm.add_constant(x[["ds"]])).fit().resid
        # RBOB pass-through: own weekly change on RBOB change lags 0..4  (lag 0 is already in Monday t's price)
        L = pd.concat({f"rb{k}": x["drb"].shift(k) for k in range(5)}, axis=1).join(x["ds"]).dropna()
        pt = sm.OLS(L["ds"], sm.add_constant(L[[f"rb{k}" for k in range(5)]])).fit().params
        cum = pt[[f"rb{k}" for k in range(5)]].sum()
        # margin-deviation half-life and own momentum
        ar = sm.OLS(x["dev"].iloc[1:].to_numpy(), sm.add_constant(x["dev"].shift(1).iloc[1:].to_numpy())).fit().params[1]
        # same regression re-parameterised: next change = b*national + c*(own - national); c<0 -> state-specific move reverses
        x["gap"] = x["ds"] - x["dnat"]; per = {}
        for lab, (a, b) in {"": ("2004", "2025"), " 2004-14": ("2004", "2015"), " 2015-24": ("2015", "2025")}.items():
            q = x[(x["date"] >= a) & (x["date"] < b)]
            rr = sm.OLS(q["ds_next"], sm.add_constant(q[["dnat", "gap"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            per[f"b common (national){lab}"] = rr.params["dnat"]; per[f"c state-specific (own-national){lab}"] = rr.params["gap"]
            if not lab: per["p(c)"] = rr.pvalues["gap"]
        rows.append({"series": name, **per, "beta next-week on national": r.params["dnat"], "p (HAC)": r.pvalues["dnat"],
                     "partial corr": np.corrcoef(e1, e2)[0, 1], "own AR(1) of change": r.params["ds"],
                     "corr same week (own, national)": x[["ds", "dnat"]].corr().iloc[0, 1],
                     "RBOB pass-through wk0": pt["rb0"], "RBOB pass-through wk1": pt["rb1"],
                     "RBOB pass-through 0-4": cum, "share passed by Monday (wk0/total)": pt["rb0"] / cum,
                     "margin-dev half-life (wks)": np.log(.5) / np.log(ar) if 0 < ar < 1 else np.nan,
                     "sd weekly change (¢)": x["ds"].std() * 100})
    return pd.DataFrame(rows).set_index("series")


def figures(S, D):
    a = S[S["period"] == "all 2015-26"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    others = [s for s in STATES9 if s not in ("Florida", "Texas")]
    for k, (col, title) in enumerate([("chg% (2) vs (1)", "(2) 전국 변화 추가 vs (1)"), ("chg% (3) vs (1)", "(3) 선물 마진 편차 추가 vs (1)"),
                                       ("chg% (4) vs (3)", "(4) 둘 다 vs (3) 편차만")]):
        for s, c in [("Florida", "#d9480f"), ("Texas", "#1c7ed6")]:
            q = a[a["series"] == s]; ax[k].plot(q["h"], q[col], "o-", color=c, label=s, lw=2)
        med = a[a["series"].isin(others)].groupby("h")[col].median()
        ax[k].plot(med.index, med.values, "s--", color="#868e96", label="나머지 7개 주 중앙값", lw=2)
        ax[k].axhline(0, color="k", lw=.7); ax[k].set_xticks(H_LIST); ax[k].set_xlabel("예측 지평선 (주)"); ax[k].set_title(title, fontsize=11)
    ax[0].set_ylabel("RMSE 변화 (%) · 음수 = 개선"); ax[0].legend(fontsize=9)
    fig.suptitle("2015-01 ~ 2026-11 표본 밖, 주별 소매가 h주 후 예측", fontsize=12); fig.tight_layout()
    fig.savefig(OUT / "F1_horizons.png", dpi=160); plt.close(fig)

    h1 = a[(a["h"] == 1) & (a["series"] != "US")].set_index("series")
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    xs = D["c state-specific (own-national)"]; ys = h1.loc[D.index, "chg% (2) vs (1)"]
    for s in D.index:
        hl = s in ("Florida", "Texas")
        ax.scatter(xs[s], ys[s], s=70, color="#d9480f" if hl else "#495057", zorder=3)
        ax.annotate(s.replace(" (PADD 3)", "").replace(" (PADD 1C)", ""), (xs[s], ys[s]), xytext=(5, 4), textcoords="offset points", fontsize=9)
    ax.axvline(0, color="k", lw=.7); ax.axhline(0, color="k", lw=.7)
    ax.set_xlabel("c: 이번 주 (자기 주 - 전국) 변화가 다음 주에 이어지는 정도\n(음수 = 되돌림, 양수 = 지속) · 2004-2024 추정")
    ax.set_ylabel("전국 변화 추가 시 RMSE 변화 (%), h=1, 2015-26")
    ax.set_title(f"주 고유 움직임이 되돌려지는 곳에서 전국 변화가 도움 (상관 {np.corrcoef(xs, ys)[0, 1]:.2f})", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "F2_why_fl_tx.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    frames = {n: frame(n, c) for n, c in SERIES.items()}
    F = pd.concat([backtest(n, frames[n], h) for n in SERIES for h in H_LIST], ignore_index=True)
    F.to_csv(OUT / "state_forecasts_h1-4.csv", index=False)
    S = score(F); S.to_csv(OUT / "state_scores.csv", index=False)
    D = diagnostics(frames); D.to_csv(OUT / "why_fl_tx_diagnostics.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(F.groupby("h")["target"].agg(["min", "max", "count"]))
    keep = ["series", "period", "weeks", "chg% (2) vs (1)", "pHolm (2) vs (1)", "chg% (3) vs (1)", "pHolm (3) vs (1)",
            "chg% (4) vs (2)", "p (4) vs (2)", "chg% (4) vs (3)", "p (4) vs (3)"]
    for h in H_LIST:
        print(f"\n===== h = {h} ====="); print(S[S.h == h][keep].round(3).to_string(index=False))
    print("\n===== mechanism variants, h=1 ====="); print(S[S.h == 1][["series", "period", "chg% (2) vs (1)", "chg% (2x) vs (1)",
          "chg% (2r) vs (1)", "chg% (2b) vs (1b)", "chg% (4i) vs (2)", "chg% (4) vs (2)"]].round(2).to_string(index=False))
    print("\n===== diagnostics ====="); print(D.round(3).to_string())
    figures(S, D)
