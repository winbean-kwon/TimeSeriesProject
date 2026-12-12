"""Real-time one-week-ahead forecast log for the pre-registered models (see PREREGISTRATION.md).

Run once a week, after EIA publishes Monday's retail price (Monday evening or Tuesday):
    python analysis/realtime_forecast.py            # download, forecast, evaluate
    python analysis/realtime_forecast.py --offline  # reuse the newest snapshot
    python analysis/realtime_forecast.py --check    # reproduce the last backtest week first

What it does
1. Downloads the EIA source files (the same series FRED mirrors) into data/realtime/<today>/.
2. Rebuilds the features exactly as improved_forecast.ipynb does. Model specs are frozen below.
3. Forecasts every target week after the freeze boundary that is not yet in the log, for 12 series x 3 models.
   Rows already in outputs/realtime/forecast_log.csv are never recomputed or overwritten (append-only).
4. Evaluates all forecasts whose actual value is now known (outputs/realtime/evaluation_*.csv). Live (published
   before the target) and holdout rows are scored separately; p-values only for live, from 8 scored live weeks.
"""
import sys, json, warnings, urllib.request
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SNAP_DIR = ROOT / "data" / "realtime"
OUT = ROOT / "outputs" / "realtime"; OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "forecast_log.csv"

# ---- frozen on 2026-11-11 (PREREGISTRATION.md); do not edit ----------------------------------------
DATA_START = pd.Timestamp("2000-01-01")    # same data window as the notebook (raw files *_2000_2026)
FIRST_TARGET = pd.Timestamp("2026-10-19")   # first retail week never used in any analysis (local data ended 2026-10-12)
L_ASY = 3                                   # Brent latest-close rise/fall lags 0..3 (selected on 2015-2019 validation)
ORDER = (1, 0, 0)                           # ARMA(1,0) on weekly change with constant = ARIMA(1,1,0) on level
BC = [f"bc_{t}{k}" for k in range(L_ASY + 1) for t in ["p", "n"]]
MODELS = {"M0 ARIMA": [],                                   # benchmark
          "M1 Asym-close+asymECM": BC + ["m_hi", "m_lo"],   # stage-2 improved model (pre-specified)
          "M2 Asym-close+devECM": BC + ["m_dev"]}           # post-hoc candidate from section 4-4
SERIES = {"US": "NUS", "Lower Atlantic (PADD 1C)": "R1Z", "Gulf Coast (PADD 3)": "R30", "California": "SCA", "Colorado": "SCO",
          "Florida": "SFL", "Massachusetts": "SMA", "Minnesota": "SMN", "New York": "SNY", "Ohio": "SOH", "Texas": "STX", "Washington": "SWA"}
# -----------------------------------------------------------------------------------------------------

# ---- amendment 2026-11-12 (PREREGISTRATION.md, change log): real-time futures inputs --------------------
# EIA daily spot data are published about a week late, so on a Monday M1/M2 actually see week-old Brent and
# wholesale prices (backtest: the M2 gain disappears with a one-week lag). M3/M4 use the same structure with
# inputs that exist at the Monday forecast time: Brent front-month futures (ICE, spot before 2007-08) and RBOB
# front-month futures (NYMEX) closes from Yahoo Finance, latest close before Monday (same rule as the backtest).
BF = [f"bf_{t}{k}" for k in range(L_ASY + 1) for t in ["p", "n"]]
MODELS.update({"M3 Fut Brent+devECM": BF + ["m_dev_f"],     # M2 with real-time futures inputs
               "M4 Fut devECM only": ["m_dev_f"]})           # margin deviation only (teammate's best backtest spec)
FUT_MODELS = {"M3 Fut Brent+devECM", "M4 Fut devECM only"}
# ---- amendment 2026-11-25 (PREREGISTRATION.md section 8): state models with this week's national change ------------
MODELS.update({"M5 Fut dev+national": ["m_dev_f", "dnat"],     # (4) both: M4 + this week's national retail change
               "M6 National only": ["dnat"]})                 # (2) national change only
FUT_MODELS = FUT_MODELS | {"M5 Fut dev+national"}
STATE_LIVE_FROM = pd.Timestamp("2026-11-30")                  # first target forecast before its release (documentation only;
                                                              # since 2026-12-12 live/holdout comes from the log, see is_live)
STATE_MODELS = {"M5 Fut dev+national": {"Florida", "Texas"}, "M6 National only": {"Florida", "Texas"}}
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{}?period1=946684800&period2={}&interval=1d"
FUT = {"bz": "BZ=F", "rb": "RB=F"}
# -----------------------------------------------------------------------------------------------------

EIA = "https://www.eia.gov/dnav/pet/hist_xls/{}.xls"
FILES = {"brent": "RBRTEd", "nyh": "EER_EPMRU_PF4_Y35NY_DPGd", **{c: f"EMM_EPMR_PTE_{c}_DPGw" for c in SERIES.values()}}


def download():
    snap = SNAP_DIR / date.today().isoformat(); snap.mkdir(parents=True, exist_ok=True)
    for key, code in FILES.items():
        req = urllib.request.Request(EIA.format(code), headers={"User-Agent": "Mozilla/5.0 (course project)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            (snap / f"{code}.xls").write_bytes(r.read())
    for key, sym in FUT.items():
        req = urllib.request.Request(YAHOO.format(sym, int(pd.Timestamp.now().timestamp())), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            j = json.loads(r.read())["chart"]["result"][0]
        t = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
        d = pd.DataFrame({"date": t.date, "close": j["indicators"]["quote"][0]["close"]}).dropna()
        d.groupby("date", as_index=False).last().to_csv(snap / f"yahoo_{key}.csv", index=False)
    return snap


def read_fut(snap, key, name):
    p = snap / f"yahoo_{key}.csv"
    if not p.exists():                                  # snapshots taken before the amendment
        p = ROOT / "data" / "raw" / "yahoo_2026-11-12" / {"bz": "BRENT_front_yahoo.csv", "rb": "RBOB_front_yahoo.csv"}[key]
    x = pd.read_csv(p, parse_dates=["date"]).rename(columns={"date": "obs", "close": name})
    return x[x["obs"] >= DATA_START].dropna()


def latest_snapshot():
    snaps = sorted(p for p in SNAP_DIR.glob("*") if p.is_dir())
    if not snaps:
        sys.exit("no snapshot in data/realtime/ - run without --offline first")
    return snaps[-1]


def read_xls(snap, code, name):
    x = pd.read_excel(snap / f"{code}.xls", sheet_name="Data 1", skiprows=2)
    x.columns = ["obs", name]; x["obs"] = pd.to_datetime(x["obs"])
    return x[x["obs"] >= DATA_START].dropna()   # the notebook's raw files start in 2000


def to_monday(daily, name):
    """Daily obs dated t-7..t-1 -> Monday t, latest close (same rule as the notebook)."""
    x = daily.sort_values("obs").copy(); x["date"] = x["obs"] + pd.offsets.Week(weekday=0)
    g = x.groupby("date")
    return pd.DataFrame({name: g[name].last(), f"{name}_obs": g["obs"].max()}).reset_index()


def build_frame(snap, code):
    """Same features as improved_forecast.ipynb (region_frame / national frame)."""
    brent = to_monday(read_xls(snap, FILES["brent"], "b_close"), "b_close")
    nyh = to_monday(read_xls(snap, FILES["nyh"], "w_close"), "w_close")
    g = read_xls(snap, f"EMM_EPMR_PTE_{code}_DPGw", "g").rename(columns={"obs": "date"})
    x = g.merge(brent, on="date", how="left").merge(nyh, on="date", how="left").sort_values("date").reset_index(drop=True)
    x["b_close"] = x["b_close"] / 42
    ch = x["b_close"].diff()
    for k in range(4):
        x[f"bc_p{k}"] = ch.clip(lower=0).shift(k); x[f"bc_n{k}"] = ch.clip(upper=0).shift(k)
    x["d_g"] = x["g"].diff(); x["y"] = x["d_g"].shift(-1); x["target_date"] = x["date"].shift(-1)
    x["target_date"] = x["target_date"].fillna(x["date"] + pd.Timedelta(days=7))
    m = x["g"] - x["w_close"]
    dev = m - m.rolling(52).mean()
    x["m_hi"] = dev.clip(lower=0); x["m_lo"] = dev.clip(upper=0); x["m_dev"] = dev
    # amendment 2026-11-12: real-time futures inputs (do not affect M0-M2 or the clean() sample)
    bz = read_fut(snap, "bz", "bf_close"); sp = read_xls(snap, FILES["brent"], "bf_close")
    bf = to_monday(bz, "bf_close").set_index("date")                 # futures close; weeks without futures -> spot close
    bf = bf.combine_first(to_monday(sp, "bf_close").set_index("date")).reset_index()
    rb = to_monday(read_fut(snap, "rb", "rb_close"), "rb_close")
    x = x.merge(bf, on="date", how="left").merge(rb, on="date", how="left")
    chf = (x["bf_close"] / 42).diff()
    for k in range(4):
        x[f"bf_p{k}"] = chf.clip(lower=0).shift(k); x[f"bf_n{k}"] = chf.clip(upper=0).shift(k)
    mf = x["g"] - x["rb_close"]; x["m_dev_f"] = mf - mf.rolling(52).mean()
    nat = read_xls(snap, "EMM_EPMR_PTE_NUS_DPGw", "nat").rename(columns={"obs": "date"})   # amendment 2026-11-25
    x = x.merge(nat, on="date", how="left"); x["dnat"] = x["nat"].diff()
    if code == "NUS":   # inputs of the other notebook candidates, needed only to reproduce its estimation sample
        bd = read_xls(snap, FILES["brent"], "b_mean"); bd["date"] = bd["obs"] + pd.offsets.Week(weekday=0)
        x = x.merge(bd.groupby("date", as_index=False)["b_mean"].mean(), on="date", how="left")
        x["b_mean"] = x["b_mean"] / 42
        for pre, col in [("bm", "b_mean"), ("wc", "w_close")]:
            c2 = x[col].diff()
            for k in range(4):
                x[f"{pre}_s{k}"] = c2.shift(k); x[f"{pre}_p{k}"] = c2.clip(lower=0).shift(k); x[f"{pre}_n{k}"] = c2.clip(upper=0).shift(k)
        x["ecm_rw"] = m; x["ecm_rc"] = x["g"] - x["b_close"]
        for e in ["rw", "rc"]:
            d2 = x[f"ecm_{e}"] - x[f"ecm_{e}"].rolling(52).mean()
            x[f"ecm_{e}_hi"] = d2.clip(lower=0); x[f"ecm_{e}_lo"] = d2.clip(upper=0)
    return x


def clean(x, code):
    """Drop rows exactly as the notebook did (dropna over the model inputs), keeping the newest row as a live origin."""
    need = ["d_g", "m_hi"] + BC
    if code == "NUS":   # the national notebook frame required every candidate input (weekly mean, wholesale, crude spread)
        need = need + [c for c in x.columns if c[:3] in ("bm_", "wc_") or c.startswith("ecm_")]
    last = pd.Series(False, index=x.index); last.iloc[-1] = True
    keep = x[need].notna().all(axis=1) & (x["y"].notna() | last)
    return x[keep].reset_index(drop=True)


def fit_one(yv, X, i):
    ex = np.column_stack([np.ones((i, 1)), X[:i]]) if X is not None else np.ones((i, 1))
    res = SARIMAX(yv[:i], exog=ex, order=ORDER, trend="n").fit(disp=False)
    xi = np.column_stack([np.ones((1, 1)), X[i:i + 1]]) if X is not None else np.ones((1, 1))
    f = res.get_forecast(1, exog=xi); lo, hi = np.asarray(f.conf_int(alpha=0.2))[0]
    return float(np.asarray(f.predicted_mean)[0]), float(lo), float(hi)


def job(name, code, model, xs, j):
    warnings.filterwarnings("ignore")
    cols = MODELS[model]
    if model in FUT_MODELS:                             # estimate on the weeks where futures inputs exist
        start = int(np.flatnonzero(xs[cols].notna().all(axis=1).to_numpy())[0])
        xs = xs.iloc[start:].reset_index(drop=True); j = j - start
    X = xs[cols].to_numpy(float) if cols else None
    if X is not None and np.isnan(X[j]).any():
        return None                                     # predictor for this origin not published yet
    if X is not None and np.isnan(X[:j]).any():
        raise ValueError(f"gap in {model} inputs for {name}")
    mu, lo, hi = fit_one(xs["y"].to_numpy(float), X, j)
    g0 = xs.at[j, "g"]
    return {"series": name, "model": model, "origin": xs.at[j, "date"].date(), "target": xs.at[j, "target_date"].date(),
            "forecast": g0 + mu, "lo80": g0 + lo, "hi80": g0 + hi, "last_price": g0,
            "brent_last_obs": None if pd.isna(xs.at[j, "b_close_obs"]) else xs.at[j, "b_close_obs"].date(),
            "nyh_last_obs": None if pd.isna(xs.at[j, "w_close_obs"]) else xs.at[j, "w_close_obs"].date(),
            "fut_last_obs": xs.at[j, "rb_close_obs"].date() if "rb_close_obs" in xs and pd.notna(xs.at[j, "rb_close_obs"]) else None}


def check(snap):
    """Reproduce the last backtest week (origin 2026-10-05 -> target 2026-10-12) against the notebook cache."""
    nb_fc = pd.read_csv(ROOT / "outputs" / "improved_forecast" / "oos_forecasts.csv", index_col=0)
    x = clean(build_frame(snap, "NUS"), "NUS")
    i = int(np.flatnonzero(x["date"] == pd.Timestamp("2026-10-05"))[0])
    for model, nbname in [("M0 ARIMA", "ARIMA"), ("M1 Asym-close+asymECM", "Asym-close+ECM")]:
        r = job("US", "NUS", model, x, i)
        print(f"check {model}: script {r['forecast']:.5f} | notebook {nb_fc[f'{nbname}|mean'].iloc[-1]:.5f}")


def main():
    offline = "--offline" in sys.argv
    snap = latest_snapshot() if offline else download()
    print("data snapshot:", snap.relative_to(ROOT))
    if "--check" in sys.argv:
        check(snap)
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    for c in ["origin", "target"]:   # 2026-11-25 fix: log mixes "YYYY-MM-DD" and "YYYY-MM-DD 00:00:00" (parsing only)
        if c in log:
            log[c] = pd.to_datetime(log[c], format="mixed")
    done = set() if log.empty else set(zip(log["series"], log["model"], log["target"].dt.date))
    frames, tasks = {}, []
    for name, code in SERIES.items():
        x = clean(build_frame(snap, code), code); frames[name] = x
        for i in np.flatnonzero(x["target_date"] >= FIRST_TARGET):
            for model in MODELS:
                if name not in STATE_MODELS.get(model, {name}):
                    continue
                if (name, model, x.at[i, "target_date"].date()) not in done:
                    tasks.append((name, code, model, i))
    run_at = pd.Timestamp.now().floor("s")
    rows = [r for r in Parallel(n_jobs=-1)(delayed(job)(n, c, m, frames[n], i) for n, c, m, i in tasks) if r]
    for r in rows:
        published = frames[r["series"]]["date"].max().date()
        r["run_at"] = run_at
        r["mode"] = "live" if pd.Timestamp(r["target"]) > pd.Timestamp(published) else "holdout (computed after target published)"
    if rows:
        new = pd.DataFrame(rows)
        log = pd.concat([log, new], ignore_index=True) if not log.empty else new
        log.to_csv(LOG, index=False)
    print(f"new forecasts: {len(rows)} | log rows: {len(log)}")
    live = pd.DataFrame(rows)
    if len(live) and (live["mode"] == "live").any():
        L = live[live["mode"] == "live"].pivot_table(index="series", columns="model", values="forecast")
        print("\nlive forecasts for", live.loc[live["mode"] == "live", "target"].iloc[0], "($/gal):"); print(L.round(3).to_string())
        print("Brent data through", live["brent_last_obs"].dropna().max(), "| NYH data through", live["nyh_last_obs"].dropna().max())
    evaluate(log, frames)
    ewma_intervals(log, frames, run_at)
    evaluate_coverage(log, frames)


# ---- amendment 2026-11-26 (PREREGISTRATION.md section 9): EWMA-scaled 80% intervals, separate append-only log ----
EWMA_LOG = OUT / "ewma_interval_log.csv"
EWMA_SEED = ROOT / "outputs" / "final" / "coverage_backtest_forecasts.csv"   # real-time-pipeline backtest errors
EWMA_LAM, EWMA_WIN, EWMA_MIN, Z80 = 0.94, 104, 52, 1.2815516


def ewma_intervals(log, frames, run_at):
    """Append EWMA intervals for log rows not yet in EWMA_LOG, using only errors published by each row's origin."""
    act = pd.concat([f[["date", "g"]].assign(series=n) for n, f in frames.items()]).rename(columns={"date": "target", "g": "actual"})
    act["target"] = pd.to_datetime(act["target"])
    seed = pd.read_csv(EWMA_SEED, parse_dates=["target"])
    seed = seed[seed["target"] < FIRST_TARGET][["series", "model", "target", "forecast", "actual"]]
    L = log.copy(); L["target"] = pd.to_datetime(L["target"]); L["origin"] = pd.to_datetime(L["origin"])
    live_err = L.drop(columns=[c for c in ["actual"] if c in L]).merge(act, on=["series", "target"])[["series", "model", "target", "forecast", "actual"]]
    E = pd.concat([seed, live_err]); E["err"] = E["actual"] - E["forecast"]
    done = pd.read_csv(EWMA_LOG) if EWMA_LOG.exists() else pd.DataFrame(columns=["series", "model", "target"])
    have = set(zip(done["series"], done["model"], pd.to_datetime(done["target"]).dt.date))
    published = {n: f["date"].max() for n, f in frames.items()}
    rows = []
    for _, r in L.iterrows():
        if (r["series"], r["model"], r["target"].date()) in have:
            continue
        past = E[(E["series"] == r["series"]) & (E["model"] == r["model"]) & (E["target"] <= r["origin"])].sort_values("target")["err"].to_numpy()[-EWMA_WIN:]
        if len(past) < EWMA_MIN:
            continue
        w = EWMA_LAM ** np.arange(len(past))[::-1]; sd = float(np.sqrt((w * past ** 2).sum() / w.sum()))
        rows.append({"series": r["series"], "model": r["model"], "origin": r["origin"].date(), "target": r["target"].date(),
                     "forecast": r["forecast"], "lo80_ewma": r["forecast"] - Z80 * sd, "hi80_ewma": r["forecast"] + Z80 * sd,
                     "ewma_sd": sd, "n_past_errors": len(past), "run_at": run_at,
                     "mode": "live" if r["target"] > published[r["series"]] else "retro (computed after target published)"})
    if rows:
        new = pd.DataFrame(rows)
        (pd.concat([done, new], ignore_index=True) if len(done) else new).to_csv(EWMA_LOG, index=False)
    print(f"\nEWMA intervals appended: {len(rows)}")


def evaluate_coverage(log, frames):
    if not EWMA_LOG.exists():
        return
    act = pd.concat([f[["date", "g"]].assign(series=n) for n, f in frames.items()]).rename(columns={"date": "target", "g": "actual"})
    act["target"] = pd.to_datetime(act["target"])
    G = pd.read_csv(EWMA_LOG, parse_dates=["target"])
    L = log[["series", "model", "target", "lo80", "hi80"]].copy(); L["target"] = pd.to_datetime(L["target"])
    G = G.merge(L, on=["series", "model", "target"]).merge(act, on=["series", "target"])
    if G.empty:
        print("no EWMA interval with a known actual yet"); return
    out = []
    for mode, g in [("live", G[G["mode"] == "live"]), ("retro", G[G["mode"] != "live"])]:
        for m, q in g.groupby("model"):
            out.append({"rows": mode, "model": m, "n": len(q), "weeks": q["target"].nunique(),
                        "cover model %": ((q["actual"] >= q["lo80"]) & (q["actual"] <= q["hi80"])).mean() * 100,
                        "cover EWMA %": ((q["actual"] >= q["lo80_ewma"]) & (q["actual"] <= q["hi80_ewma"])).mean() * 100,
                        "width model ¢": (q["hi80"] - q["lo80"]).mean() * 100, "width EWMA ¢": (q["hi80_ewma"] - q["lo80_ewma"]).mean() * 100})
    C = pd.DataFrame(out); C.to_csv(OUT / "evaluation_coverage.csv", index=False)
    print("\n=== amendment 11-26: 80% interval coverage (live = computed before the target was published) ===")
    print(C.round(1).to_string(index=False))


def is_live(log):
    """2026-12-12 fix: a row is live only if it was logged as live AND its run_at precedes the target Monday
    (EIA publishes the target week's price that Monday evening or later). Everything else is holdout."""
    run = pd.to_datetime(log["run_at"], format="mixed"); tgt = pd.to_datetime(log["target"], format="mixed")
    live = (log["mode"] == "live") & (run < tgt)
    if ((log["mode"] == "live") != live).any():
        print("warning: rows marked live but run on/after the target date are treated as holdout")
    return live


def split_samples(E, cols):
    """Errors for the models in `cols` on the (series, target) rows where all of them exist.
    live    = every compared model's forecast was published before the target (common live observations);
    holdout = at least one compared model was computed after the target was published (descriptive only)."""
    E = E[E["model"].isin(cols)]
    err = E.pivot_table(index=["series", "target"], columns="model", values="err")[cols].dropna()
    live = E.pivot_table(index=["series", "target"], columns="model", values="live", aggfunc="all")[cols]
    all_live = live.reindex(err.index).fillna(False).astype(bool).all(axis=1)
    return {"live": err[all_live], "holdout": err[~all_live]}


def hac_p(dl):
    r = sm.OLS(dl.to_numpy(), np.ones(len(dl))).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return float(1 - norm.cdf(r.params[0] / r.bse[0]))


def evaluate(log, frames):
    act = pd.concat([f[["date", "g"]].assign(series=n) for n, f in frames.items()]).rename(columns={"date": "target", "g": "actual"})
    act["target"] = pd.to_datetime(act["target"]).dt.date
    L = log.copy(); L["live"] = is_live(L).to_numpy(); L["target"] = pd.to_datetime(L["target"], format="mixed").dt.date
    E = L.merge(act, on=["series", "target"], how="inner")   # scored rows only (actual published)
    if E.empty:
        print("\nno actual values yet"); return
    E["err"] = E["actual"] - E["forecast"]
    BASE = [m for m in MODELS if m not in STATE_MODELS]
    S = split_samples(E, BASE)     # H1-H5: the original 12 series x M0-M4 (unchanged by the 11-25 amendment)
    n_live = S["live"].index.get_level_values("target").nunique()
    comps = [("H1: M1 better than ARIMA", "M0 ARIMA", "M1 Asym-close+asymECM"),
             ("H2: M2 better than M1", "M1 Asym-close+asymECM", "M2 Asym-close+devECM"),
             ("H3: M2 better than ARIMA", "M0 ARIMA", "M2 Asym-close+devECM"),
             ("H4 (amended 11-12): M3 better than ARIMA", "M0 ARIMA", "M3 Fut Brent+devECM"),
             ("H5 (amended 11-12): M4 better than ARIMA", "M0 ARIMA", "M4 Fut devECM only")]
    rows, crow = [], []
    for sample, W in S.items():
        if W.empty:
            continue
        for name in ["ALL (pooled)"] + list(SERIES):
            w = W if name.startswith("ALL") else W[W.index.get_level_values("series") == name]
            rows.append({"sample": sample, "series": name, "weeks": w.index.get_level_values("target").nunique(), "n": len(w),
                         **{f"RMSE {m.split()[0]} (¢)": np.sqrt((w[m] ** 2).mean()) * 100 for m in BASE}})
        # pre-registered comparisons: per-week mean of normalized loss differentials across the 12 series
        scale = (W["M0 ARIMA"] ** 2).groupby(level="series").transform("mean").clip(lower=1e-8)
        for lab, base, new in comps:
            dl = ((W[base] ** 2 - W[new] ** 2) / scale).groupby(level="target").mean()
            per = (W[base] ** 2 - W[new] ** 2).groupby(level="series").sum()
            # p-values only for the live sample with >= 8 scored live target weeks; never for holdout rows
            p = hac_p(dl) if sample == "live" and len(dl) >= 8 else np.nan
            crow.append({"sample": sample, "hypothesis": lab, "weeks": len(dl), "n": len(W),
                         "obs improved": int((W[new] ** 2 < W[base] ** 2).sum()), "mean normalized gain": dl.mean(),
                         "series improved (of 12)": int((per > 0).sum()), "one-sided HAC p": p})
    T = pd.DataFrame(rows); C = pd.DataFrame(crow)
    T.to_csv(OUT / "evaluation_by_series.csv", index=False); C.to_csv(OUT / "evaluation_tests.csv", index=False)
    print(f"\n=== evaluation (M0-M4): {n_live} scored live target weeks; holdout reported separately, descriptive only ===")
    print(T.round(2).to_string(index=False)); print(); print(C.round(3).to_string(index=False))
    if n_live < 8:
        print("\n(live p-values need at least 8 scored live weeks; until then report only the descriptive counts)")
    evaluate_state(E)


def evaluate_state(E):
    """amendment 2026-11-25: H6-H8 on Florida + Texas. 2026-12-12 fix: live = (series, target) rows where M0, M4, M5
    and M6 were all published before the target (from the log's mode/run_at, not by target date); holdout = the rest."""
    cols = ["M0 ARIMA", "M4 Fut devECM only", "M5 Fut dev+national", "M6 National only"]
    if not set(cols) <= set(E["model"]):
        return
    S = split_samples(E[E["series"].isin(["Florida", "Texas"])], cols)
    comps = [("H6: M5 better than M4 (national adds to deviation)", "M4 Fut devECM only"),
             ("H7: M5 better than M6 (deviation adds to national)", "M6 National only"),
             ("H8: M5 better than ARIMA", "M0 ARIMA")]
    out = []
    for sample, w in S.items():
        if w.empty:
            out.append({"sample": sample, "hypothesis": "-", "weeks": 0, "n": 0}); continue
        tg = sorted(w.index.get_level_values("target").unique())
        scale = (w["M0 ARIMA"] ** 2).groupby(level="series").transform("mean").clip(lower=1e-8)
        for lab, base in comps:
            dl = ((w[base] ** 2 - w["M5 Fut dev+national"] ** 2) / scale).groupby(level="target").mean()
            per = (w[base] ** 2 - w["M5 Fut dev+national"] ** 2).groupby(level="series").sum()
            p = hac_p(dl) if sample == "live" and len(dl) >= 8 else np.nan
            out.append({"sample": sample, "hypothesis": lab, "weeks": len(dl), "n": len(w),
                        "targets": f"{tg[0]} .. {tg[-1]}", "mean normalized gain": dl.mean(),
                        "series improved (of 2)": int((per > 0).sum()), "one-sided HAC p": p,
                        **{f"RMSE {m.split()[0]} (¢)": np.sqrt((w[m] ** 2).mean()) * 100 for m in cols}})
    C = pd.DataFrame(out); C.to_csv(OUT / "evaluation_tests_state.csv", index=False)
    print("\n=== amendment 11-25: Florida + Texas (H6-H8), common observations of M0/M4/M5/M6 ==="); print(C.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
