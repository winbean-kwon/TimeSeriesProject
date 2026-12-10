"""Backtest of the 2026-11-25 amendment (M5, M6) vs M0, M4 for Florida and Texas, using realtime_forecast.py features and
fitting exactly (snapshot 2026-11-25), targets 2015-01 .. 2026-10-12 (before the freeze boundary). Exploratory."""
import warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import realtime_forecast as rf
warnings.filterwarnings("ignore")
SNAP = rf.SNAP_DIR / "2026-11-25"
MOD = ["M0 ARIMA", "M4 Fut devECM only", "M5 Fut dev+national", "M6 National only"]
def run(name, code, model, x, i):
    r = rf.job(name, code, model, x, i)
    return {"series": name, "model": model, "target": x.at[i, "target_date"], "actual": x.at[i, "g"] + x.at[i, "y"], "forecast": r["forecast"]}
tasks, frames = [], {}
for name in ["Florida", "Texas"]:
    code = rf.SERIES[name]; x = rf.clean(rf.build_frame(SNAP, code), code); x = x[x["y"].notna()].reset_index(drop=True); frames[name] = x
    for i in np.flatnonzero((x["target_date"] >= "2015-01-01") & (x["target_date"] <= "2026-10-12")):
        tasks += [(name, code, m, i) for m in MOD]
out = pd.DataFrame(Parallel(n_jobs=8, batch_size=16)(delayed(run)(n, c, m, frames[n], i) for n, c, m, i in tasks))
out.to_csv(rf.ROOT / "outputs" / "final" / "state_combo_sarimax_forecasts.csv", index=False)
out["e2"] = (out["actual"] - out["forecast"]) ** 2
out["period"] = pd.cut(pd.to_datetime(out["target"]), pd.to_datetime(["2014-12-31", "2019-12-31", "2024-12-31", "2026-12-31"]),
                       labels=["2015-19 (validation)", "2020-24", "2025-26.10"])
R = np.sqrt(out.groupby(["series", "period", "model"], observed=True)["e2"].mean()).unstack() * 100
for m in MOD[1:]: R[f"{m.split()[0]} vs M0 %"] = (R[m] / R["M0 ARIMA"] - 1) * 100
R["M5 vs M4 %"] = (R["M5 Fut dev+national"] / R["M4 Fut devECM only"] - 1) * 100
R["M5 vs M6 %"] = (R["M5 Fut dev+national"] / R["M6 National only"] - 1) * 100
R.to_csv(rf.ROOT / "outputs" / "final" / "state_combo_sarimax_comparison.csv")
pd.set_option("display.width", 250); print(R.round(2).to_string())
