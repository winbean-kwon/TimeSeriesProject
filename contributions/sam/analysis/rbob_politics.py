"""
Does adding political indices (EPU, GPR) improve the team's RBOB futures-spread model?

Team model C (national): weekly change in US retail gasoline, regression with AR(1) errors,
estimated by conditional least squares on an expanding window, refit every week.
  regressor: deviation of (retail_t - last RBOB close of the preceding trading week)
             from its mean over the previous 52 weeks (current week excluded).
Political additions follow the notebook (notebooks/TimeSeries.ipynb): weekly means (Mon-Sun) of the daily indices,
converted to log changes. Only the last complete week before the forecast origin is used.

Run from contributions/sam/:  python analysis/rbob_politics.py
Inputs : data/raw/weekly_raw.txt, data/raw/data_gpr_daily_recent.dta
Outputs: outputs/errors_by_week.csv, outputs/results.txt (printed tables)
Tests  : DM p-values use Newey-West HAC standard errors with 4 lags; 95% intervals for the
         RMSE change come from 10,000 paired 8-week block resamples.
"""
import os
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
import statsmodels.api as sm

rng = np.random.default_rng(12)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # contributions/sam
P = lambda *a: os.path.join(HERE, *a)

# ---------------------------------------------------------------- data
raw = {}
for line in open(P("data", "raw", "weekly_raw.txt")):
    k, v = line.strip().split("=", 1)
    raw[k] = np.array([float(x) for x in v.split(",")])
idx = pd.date_range("2005-01-03", periods=len(raw["GAS"]), freq="7D")
gas = pd.Series(raw["GAS"] / 10, idx)            # cents/gal, Monday 8am survey
rbob = pd.Series(raw["RB"] / 100, idx)           # cents/gal, last close in week Mon-Sun labeled by its Monday
epu = pd.Series(raw["EPU"] / 10, idx)            # weekly mean of daily EPU, week Mon-Sun

g = pd.read_stata(P("data", "raw", "data_gpr_daily_recent.dta"))
g["d"] = pd.to_datetime(g["DAY"].astype(int).astype(str), format="%Y%m%d")
g = g.set_index("d")[["GPRD", "GPRD_ACT", "GPRD_THREAT"]]
gw = g.resample("W-MON", closed="left", label="left").mean().reindex(idx)

# ---------------------------------------------------------------- features (all known at origin Monday t)
spread = gas - rbob.shift(1)                                  # retail_t minus last close of previous trading week
dev = spread - spread.shift(1).rolling(52).mean()             # minus mean of previous 52 weeks
lag1 = lambda s: s.shift(1)                                    # last complete Mon-Sun week before origin t
dlog = lambda s: np.log(s).diff()

F = pd.DataFrame({
    "dev": dev,
    "epu": lag1(dlog(epu)),
    "gpr": lag1(dlog(gw["GPRD"])),
    "gpr_act": lag1(dlog(gw["GPRD_ACT"])),
    "gpr_threat": lag1(dlog(gw["GPRD_THREAT"])),
    # level versions: log index minus its own previous-52-week mean (same idea as the spread deviation)
    "epu_lvl": lag1(np.log(epu) - np.log(epu).shift(1).rolling(52).mean()),
    "gpr_lvl": lag1(np.log(gw["GPRD"]) - np.log(gw["GPRD"]).shift(1).rolling(52).mean()),
})
dp = gas.diff()

# target week j uses origin j-1 information: shift features forward one week
D = pd.DataFrame({"y": dp}).join(F.shift(1)).dropna()
D["y_lag"] = dp.shift(1).reindex(D.index)
D = D.dropna()

# ---------------------------------------------------------------- model: regression with AR(1) errors, CSS
def fit_css(y, X):
    y0, y1, X0, X1 = y[1:], y[:-1], X[1:], X[:-1]
    def sse(phi):
        b, *_ = np.linalg.lstsq(X0 - phi * X1, y0 - phi * y1, rcond=None)
        r = (y0 - phi * y1) - (X0 - phi * X1) @ b
        return r @ r
    phi = minimize_scalar(sse, bounds=(-0.99, 0.99), method="bounded").x
    b, *_ = np.linalg.lstsq(X0 - phi * X1, y0 - phi * y1, rcond=None)
    return b, phi

def backtest(cols, start, end):
    y = D["y"].values
    X = np.column_stack([np.ones(len(D))] + [D[c].values for c in cols])
    dates = D.index
    tgt = np.where((dates >= start) & (dates <= end))[0]
    errs = []
    for j in tgt:
        b, phi = fit_css(y[:j], X[:j])                        # data through origin week j-1 only
        f = X[j] @ b + phi * (y[j - 1] - X[j - 1] @ b)
        errs.append(y[j] - f)
    return pd.Series(errs, dates[tgt])

SPECS = {
    "A  price history": [],
    "C  RBOB spread (team)": ["dev"],
    "C + EPU": ["dev", "epu"],
    "C + GPR": ["dev", "gpr"],
    "C + EPU + GPR": ["dev", "epu", "gpr"],
    "C + GPR acts/threats": ["dev", "gpr_act", "gpr_threat"],
    "C + EPU, GPR levels": ["dev", "epu_lvl", "gpr_lvl"],
    "A + EPU + GPR": ["epu", "gpr"],
}

def dm(e_base, e_new, lags=4):
    """Two-sided Diebold-Mariano test on the squared-error differential.

    The mean of d = e_base^2 - e_new^2 is tested with a Newey-West (HAC, Bartlett kernel)
    standard error with 4 lags, the same calculation as the team's other one-week DM tests
    (OLS of d on a constant with cov_type="HAC"). Positive statistic = new model is more accurate.
    """
    d = np.asarray(e_base**2 - e_new**2, dtype=float)
    r = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(r.tvalues[0]), float(r.pvalues[0])

def block_ci(e_base, e_new, B=10000, L=8):
    n = len(e_base); a, b = e_base.values**2, e_new.values**2
    nb = int(np.ceil(n / L)); out = np.empty(B)
    for k in range(B):
        s = rng.integers(0, n - L + 1, nb)
        ii = (s[:, None] + np.arange(L)).ravel()[:n]
        out[k] = 1 - np.sqrt(b[ii].mean() / a[ii].mean())
    return np.percentile(out, [2.5, 97.5]) * 100

def table(errs, ref, mask=None, ci=True):
    rows = []
    base = errs[ref] if mask is None else errs[ref][mask]
    for k, e in errs.items():
        e = e if mask is None else e[mask]
        r = {"model": k, "n": len(e), "RMSE": np.sqrt((e**2).mean()), "MAE": e.abs().mean()}
        if k != ref:
            r["vs C %"] = (1 - r["RMSE"] / np.sqrt((base**2).mean())) * 100
            r["DM p"] = dm(base, e)[1]
            if ci:
                lo, hi = block_ci(base, e); r["95% CI"] = f"[{lo:+.2f}, {hi:+.2f}]"
        rows.append(r)
    return pd.DataFrame(rows).set_index("model")

if __name__ == "__main__":
    pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print("feature sample:", D.index[0].date(), "to", D.index[-1].date(), len(D))
    START, END = "2020-01-06", "2026-10-05"
    errs = {k: backtest(v, START, "2026-12-07") for k, v in SPECS.items()}
    allw = pd.concat(errs, axis=1)
    allw.to_csv(P("outputs", "errors_by_week.csv"))
    main = allw.loc[START:END]
    E = {k: main[k] for k in SPECS}
    print("\n=== Main window", START, "-", END, "(matches team's matched comparison) ===")
    t_main = table(E, "C  RBOB spread (team)"); print(t_main)
    A_vs_C = 1 - np.sqrt((E["C  RBOB spread (team)"]**2).mean()) / np.sqrt((E["A  price history"]**2).mean())
    print(f"C vs A RMSE reduction: {A_vs_C*100:.2f}%  DM p={dm(E['A  price history'], E['C  RBOB spread (team)'])[1]:.3f}")
    print("A + EPU + GPR vs A:", f"{(1-np.sqrt((E['A + EPU + GPR']**2).mean())/np.sqrt((E['A  price history']**2).mean()))*100:.2f}%",
          f"DM p={dm(E['A  price history'], E['A + EPU + GPR'])[1]:.3f}")

    subs = {"2020-2024": ("2020-01-06", "2024-12-30"), "2025-Oct 2026": ("2025-01-06", END),
            "Notebook test window Jul 2023-Dec 2024": ("2023-07-10", "2024-12-30"),
            "Through latest (Dec 7 2026)": (START, "2026-12-07")}
    tabs = {"main": t_main}
    for name, (a, b) in subs.items():
        Es = {k: allw.loc[a:b, k] for k in SPECS}
        t = table(Es, "C  RBOB spread (team)"); tabs[name] = t
        print(f"\n=== {name} ==="); print(t[["n", "RMSE", "vs C %", "DM p", "95% CI"]])

    # high political-uncertainty weeks: top decile of the lagged index level (thresholds from 2015-2019)
    lvl = pd.DataFrame({"epu": epu.shift(1), "gpr": gw["GPRD"].shift(1)}).shift(1).reindex(main.index)
    ref = pd.DataFrame({"epu": epu.shift(2), "gpr": gw["GPRD"].shift(2)}).loc["2015":"2019"]
    hi = (lvl["epu"] > ref["epu"].quantile(.9)) | (lvl["gpr"] > ref["gpr"].quantile(.9))
    Eh = {k: main[k] for k in SPECS}
    print(f"\n=== High political-uncertainty weeks (EPU or GPR above 2015-19 90th pct): n={hi.sum()} ===")
    th = table(Eh, "C  RBOB spread (team)", mask=hi.values); print(th[["n", "RMSE", "vs C %", "DM p", "95% CI"]])
    tabs["high"] = th
    # political shock weeks: big jump in the lagged weekly log change (top decile of 2015-2019 changes)
    q = F.loc["2015":"2019"]
    Xm = D.reindex(main.index)
    spike = (Xm["epu"] > q["epu"].quantile(.9)) | (Xm["gpr"] > q["gpr"].quantile(.9))
    print(f"\n=== Political shock weeks (EPU or GPR jump above 2015-19 90th pct of weekly changes): n={spike.sum()} ===")
    ts_ = table(Eh, "C  RBOB spread (team)", mask=spike.values); print(ts_[["n", "RMSE", "vs C %", "DM p", "95% CI"]])
    print(f"\n=== Other weeks: n={(~hi).sum()} ===")
    tl = table(Eh, "C  RBOB spread (team)", mask=(~hi).values); print(tl[["n", "RMSE", "vs C %", "DM p", "95% CI"]])
    tabs["low"] = tl

    # coefficients on the full sample through the last origin of the main window
    y = D.loc[:END, "y"].values
    for name, cols in [("C + EPU + GPR", ["dev", "epu", "gpr"]), ("C + EPU, GPR levels", ["dev", "epu_lvl", "gpr_lvl"])]:
        X = np.column_stack([np.ones(len(y))] + [D.loc[:END, c].values for c in cols])
        b, phi = fit_css(y, X)
        Xs = X[1:] - phi * X[:-1]; r = (y[1:] - phi * y[:-1]) - Xs @ b
        s2 = r @ r / (len(r) - len(b)); se = np.sqrt(np.diag(s2 * np.linalg.inv(Xs.T @ Xs)))
        print(f"\n{name}  phi={phi:.3f}")
        for c, bb, ss in zip(["const"] + cols, b, se): print(f"  {c:10s} {bb:8.3f}  se {ss:6.3f}  t {bb/ss:6.2f}")
