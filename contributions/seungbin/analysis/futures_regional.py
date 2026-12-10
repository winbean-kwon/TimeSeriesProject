"""Regional backtest of the amended futures models (M3, M4) vs ARIMA, targets 2015-01 .. 2026-10 (exploratory, 2026-11-12).
Uses realtime_forecast.py features and fitting exactly (snapshot 2026-11-11 + Yahoo futures of 2026-11-12)."""
import warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import realtime_forecast as rf
warnings.filterwarnings("ignore")
SNAP = rf.SNAP_DIR / "2026-11-11"
def run(name, code, model, x, i):
    return {"series": name, "model": model, "target": x.at[i, "target_date"], "actual": x.at[i, "g"] + x.at[i, "y"],
            "forecast": rf.job(name, code, model, x, i)["forecast"]}
tasks, frames = [], {}
for name, code in rf.SERIES.items():
    x = rf.clean(rf.build_frame(SNAP, code), code); x = x[x["y"].notna()].reset_index(drop=True); frames[name] = x
    for i in np.flatnonzero((x["target_date"] >= "2015-01-01") & (x["target_date"] <= "2026-10-12")):
        for m in ["M0 ARIMA", "M2 Asym-close+devECM", "M3 Fut Brent+devECM", "M4 Fut devECM only"]:
            tasks.append((name, code, m, i))
print(len(tasks), "fits", flush=True)
out = Parallel(n_jobs=8, batch_size=16)(delayed(run)(n, c, m, frames[n], i) for n, c, m, i in tasks)
pd.DataFrame(out).to_csv(rf.ROOT / "outputs" / "improved_forecast" / "futures_regional_forecasts.csv", index=False)
print("done")
