"""Proposal baselines on the common evaluation weeks (2026-11-12): moving average, Holt trend, ARIMA + 52-week Fourier.
Tuning (MA window, Fourier K) uses 2015-2019 validation only. Same Monday information rule and targets as improved_forecast."""
import warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tsa.statespace.sarimax import SARIMAX
import realtime_forecast as rf
warnings.filterwarnings("ignore")
x = rf.clean(rf.build_frame(rf.SNAP_DIR / "2026-11-11", "NUS"), "NUS")
x = x[x["y"].notna()].reset_index(drop=True)
idx = np.flatnonzero((x["target_date"] >= "2015-01-01") & (x["target_date"] <= "2026-10-12"))
g = x["g"].to_numpy(float); y = x["y"].to_numpy(float)
woy = x["target_date"].dt.isocalendar().week.to_numpy(float)

def holt(i, damped):
    r = Holt(g[: i + 1], damped_trend=damped, initialization_method="estimated").fit()
    return float(r.forecast(1)[0])
def fourier(i, K):
    F = np.column_stack([f(2 * np.pi * k * woy / 52.18) for k in range(1, K + 1) for f in (np.sin, np.cos)])
    ex = np.column_stack([np.ones(len(F)), F])
    r = SARIMAX(y[:i], exog=ex[:i], order=rf.ORDER, trend="n").fit(disp=False)
    return g[i] + float(np.asarray(r.forecast(1, exog=ex[i:i + 1]))[0])

out = pd.DataFrame({"target": x.loc[idx, "target_date"].values, "actual": g[idx] + y[idx], "Naive": g[idx]})
for k in [2, 4, 8, 13]:
    out[f"MA{k}"] = [g[i - k + 1: i + 1].mean() for i in idx]
for dmp in [False, True]:
    out["Holt damped" if dmp else "Holt"] = Parallel(n_jobs=8)(delayed(holt)(i, dmp) for i in idx)
for K in [1, 2, 3]:
    out[f"ARIMA+Fourier K{K}"] = Parallel(n_jobs=8)(delayed(fourier)(i, K) for i in idx)
out.to_csv(rf.ROOT / "outputs" / "improved_forecast" / "proposal_baselines_forecasts.csv", index=False)
print("done", len(out))
