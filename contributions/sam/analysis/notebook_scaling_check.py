"""Effect of the notebook scaling fix on the SARIMAX comparison.

Runs the notebook's data and SARIMAX code twice on the same data: once with the old full-sample
standardization of the exogenous variables and once with the training-sample-only version.
The neural networks are not rerun: prep() re-standardizes with training statistics, so their
inputs are identical under both versions.

Run from contributions/sam/:  python analysis/notebook_scaling_check.py
"""
import nbformat, sys, numpy as np, pandas as pd
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks"))
nb = nbformat.read("TimeSeries.ipynb", as_version=4)
code = [c.source for c in nb.cells if c.cell_type == "code"]
out = {}
for mode in ["old_full_sample", "new_train_only"]:
    g = {}
    exec(code[0], g)
    src = code[1]
    if mode == "old_full_sample":
        src = src.replace("X = (X - mu) / sd", "X = (X - X.mean()) / X.std()")
    exec(src, g)
    # run() and dm() definitions only (skip the spec loop)
    exec(code[2].split("specs = {")[0], g)
    specs = {"ARMA(1,1) baseline": [], "+brent": ["brent"], "+epu": ["epu"], "+gpr": ["gpr"],
             "+gpr threat/act": ["gpr_threat", "gpr_act"], "+epu+gpr": ["epu", "gpr"], "+brent+epu+gpr": ["brent", "epu", "gpr"]}
    errs = {k: g["run"](v) for k, v in specs.items()}
    base = errs["ARMA(1,1) baseline"]
    for k, e in errs.items():
        out[(mode, k)] = {"RMSE": np.sqrt((e**2).mean()) * 100, "DM p vs ARMA(1,1)": g["dm"](base, e)[1] if k != "ARMA(1,1) baseline" else np.nan}
df = pd.DataFrame(out).T.unstack(0)
pd.set_option("display.width", 200)
print(df.round(4))
df.columns = [f"{a} | {b}" for a, b in df.columns]
df.round(5).to_csv("../outputs/notebook_scaling_check.csv", index_label="SARIMAX model")
