"""Does the stage-2 gain survive real-time data availability?  (exploratory, 2026-11-12)
S0 backtest assumption : EIA spot, latest close before Monday (Fri)          -- as in improved_forecast.ipynb
S1 EIA publication lag : EIA spot, one week older (EIA daily spot is released ~weekly; observed lag on 2026-11-11 was 8 days)
S2 real-time futures   : RBOB front-month futures close (margin) + Brent futures close (spot close in weeks without futures, incl. before 2007-08), latest close before Monday
Models: ARIMA | M2 (Brent rise/fall lags 0-3 + margin deviation, preregistered) | DEV (margin deviation only, teammate's best)."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import realtime_forecast as rf

ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "data" / "raw"; YH = RAW / "yahoo_2026-11-12"
OUT = ROOT / "outputs" / "improved_forecast"

def fred(p, n):
    d = pd.read_csv(p, na_values=["."]); d.columns = ["obs", n]; d["obs"] = pd.to_datetime(d["obs"]); return d.dropna()
def yahoo(p, n):
    d = pd.read_csv(p, parse_dates=["date"]).rename(columns={"date": "obs", "close": n}); return d.dropna()
def monday_last(d, n, lag_weeks=0):
    x = d.sort_values("obs").copy(); x["date"] = x["obs"] + pd.offsets.Week(weekday=0) + pd.Timedelta(weeks=lag_weeks)
    return x.groupby("date", as_index=False)[n].last()

def frame(scn):
    gas = fred(RAW / "GASREGW_2000_2026.csv", "g").rename(columns={"obs": "date"})
    if scn in ("S0", "S1"):
        lag = 1 if scn == "S1" else 0
        b = monday_last(fred(RAW / "DCOILBRENTEU_2000_2026.csv", "b"), "b", lag)
        w = monday_last(fred(RAW / "DGASNYH_2000_2026.csv", "w"), "w", lag)
    else:
        bz = yahoo(YH / "BRENT_front_yahoo.csv", "b"); sp = fred(RAW / "DCOILBRENTEU_2000_2026.csv", "b")
        b = monday_last(bz, "b").set_index("date").combine_first(monday_last(sp, "b").set_index("date")).reset_index()
        w = monday_last(yahoo(YH / "RBOB_front_yahoo.csv", "w"), "w")
    x = gas.merge(b, on="date", how="left").merge(w, on="date", how="left").sort_values("date").reset_index(drop=True)
    x["b"] = x["b"] / 42; ch = x["b"].diff()
    for k in range(4):
        x[f"bc_p{k}"] = ch.clip(lower=0).shift(k); x[f"bc_n{k}"] = ch.clip(upper=0).shift(k)
    x["d_g"] = x["g"].diff(); x["y"] = x["d_g"].shift(-1); x["target_date"] = x["date"].shift(-1)
    m = x["g"] - x["w"]; x["m_dev"] = m - m.rolling(52).mean()
    return x.dropna(subset=["d_g", "y", "m_dev"] + rf.BC).reset_index(drop=True)

MODELS = {"ARIMA": [], "M2 Brent+dev": rf.BC + ["m_dev"], "DEV only": ["m_dev"]}
def one(x, mdl, i):
    warnings.filterwarnings("ignore"); c = MODELS[mdl]
    mu, _, _ = rf.fit_one(x["y"].to_numpy(float), x[c].to_numpy(float) if c else None, i)
    return x.at[i, "g"] + mu

if __name__ == "__main__":
    rows = []
    for scn in ["S0", "S1", "S2"]:
        x = frame(scn); idx = x.index[x["target_date"] >= "2015-01-01"].to_numpy()
        for mdl in MODELS:
            p = Parallel(n_jobs=8)(delayed(one)(x, mdl, i) for i in idx)
            rows.append(pd.DataFrame({"scenario": scn, "model": mdl, "target": x.loc[idx, "target_date"].values,
                                      "actual": x.loc[idx, "g"].values + x.loc[idx, "y"].values, "forecast": p}))
        print(scn, x["date"].iloc[0].date(), "~", x["date"].iloc[-1].date(), len(idx), flush=True)
    pd.concat(rows).to_csv(OUT / "realtime_availability_forecasts.csv", index=False)
