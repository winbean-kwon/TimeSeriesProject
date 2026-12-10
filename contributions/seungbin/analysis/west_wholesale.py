"""Exploratory (not preregistered): West Coast margins built from Los Angeles wholesale instead of New York Harbor.
Only the wholesale benchmark of the margin changes; Brent inputs, ARMA(1,0), expanding window are as in realtime_forecast.py."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import realtime_forecast as rf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "improved_forecast"; OUT.mkdir(parents=True, exist_ok=True)
SNAP = rf.SNAP_DIR / "2026-11-11"
REGIONS = {"California": "SCA", "Washington": "SWA"}
BC = rf.BC

def frame(code):
    x = rf.build_frame(SNAP, code)
    la = pd.read_csv(ROOT / "data" / "raw" / "DRGASLA.csv", na_values=["."]).dropna()
    la.columns = ["obs", "la"]; la["obs"] = pd.to_datetime(la["obs"])
    la = rf.to_monday(la, "la")[["date", "la"]]
    x = x.merge(la, on="date", how="left")
    m = x["g"] - x["la"]; x["m_dev_la"] = m - m.rolling(52).mean()
    need = ["d_g", "y", "m_dev", "m_dev_la"] + BC
    return x.dropna(subset=need).reset_index(drop=True)

MODELS = {"ARIMA": [], "devECM (NY Harbor)": BC + ["m_dev"], "devECM (Los Angeles)": BC + ["m_dev_la"]}

def one(x, model, i):
    warnings.filterwarnings("ignore")
    cols = MODELS[model]
    X = x[cols].to_numpy(float) if cols else None
    mu, _, _ = rf.fit_one(x["y"].to_numpy(float), X, i)
    return x.at[i, "g"] + mu

def main():
    rows = []
    for name, code in REGIONS.items():
        x = frame(code)
        idx = x.index[x["target_date"] >= "2015-01-01"].to_numpy()
        for mdl in MODELS:
            pred = Parallel(n_jobs=8)(delayed(one)(x, mdl, i) for i in idx)
            rows.append(pd.DataFrame({"region": name, "model": mdl, "origin": x.loc[idx, "date"].values,
                                      "target": x.loc[idx, "target_date"].values, "actual": x.loc[idx, "g"].values + x.loc[idx, "y"].values,
                                      "last_price": x.loc[idx, "g"].values, "forecast": pred}))
        print(name, "sample", x["date"].iloc[0].date(), "~", x["date"].iloc[-1].date(), "| origins", len(idx))
    pd.concat(rows).to_csv(OUT / "west_la_forecasts.csv", index=False)

if __name__ == "__main__":
    main()
