"""Run the gasoline forecasting analyses."""

import argparse
import ast
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EDA = ["prepare_eda", "state_eda"]
INTERMEDIATE = [*EDA, "intermediate_feedback", "forecast_margin_followup", "margin_robustness",
                "retail_release_forecast", "multihorizon_brent", "exogenous_hypotheses",
                "state_supply_forecast", "forecast_as_of_20261112"]
CORE = ["final_state_forecast", "final_regional_forecast"]
FINAL = [*CORE, "alternative_retail_models", "ml_signal_comparison", "brent_rbob_matched_test",
         "price_direction_evaluation", "retail_signal_followup", "fuel_budget_backtest",
         "four_week_budget_baseline"]
STAGES = {"eda": EDA, "intermediate": INTERMEDIATE, "core": CORE, "final": FINAL,
          "evaluation": ["price_direction_evaluation", "fuel_budget_backtest"],
          "all": [*INTERMEDIATE, *FINAL]}
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "statsmodels": "statsmodels",
            "scikit-learn": "sklearn", "matplotlib": "matplotlib", "seaborn": "seaborn",
            "threadpoolctl": "threadpoolctl"}
FINAL_INPUTS = ["inputs/final_analysis/team_data_20261113.zip",
                "inputs/final_analysis/eia_retail_20261117.csv",
                "inputs/final_analysis/team_live_forecasts.csv"]
HISTORICAL_INPUTS = ["inputs/additional_materials/data_2.zip",
                     "data/raw/DCOILBRENTEU_2000_2024.csv", "data/raw/GASREGW_2000_2024.csv"]
BRENT_SNAPSHOTS = ["outputs/matched_brent/weekly_forecasts.csv",
                   "outputs/matched_brent_1990/weekly_forecasts.csv"]
EVALUATION_SNAPSHOTS = [f"outputs/final_analysis/{name}_forecasts.csv" for name in
                        ("regional_weekly", "alternative_retail_weekly", "ml_signal_weekly", "brent_rbob_matched")]


def check(stage):
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or newer is required.")
    required = []
    if stage in {"final", "core", "evaluation", "all"}:
        required.extend(FINAL_INPUTS)
    if stage in {"eda", "intermediate", "all"}:
        required.extend(HISTORICAL_INPUTS)
    if stage in {"intermediate", "all"}:
        required.extend([*BRENT_SNAPSHOTS, "data/processed/weekly_supply_2025_2026.csv"])
    if stage == "evaluation":
        required.extend(EVALUATION_SNAPSHOTS)
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing bundle files:\n" + "\n".join(missing))
    unavailable = [name for name, module in PACKAGES.items() if importlib.util.find_spec(module) is None]
    if unavailable:
        raise RuntimeError("Install requirements first. Missing: " + ", ".join(unavailable))
    for script in (ROOT / "analysis").glob("*.py"):
        ast.parse(script.read_text(encoding="utf-8-sig"), filename=str(script))
    for name in PACKAGES:
        print(f"{name}=={importlib.metadata.version(name)}", flush=True)
    print(f"Preflight passed for stage '{stage}' ({len(required)} required input/snapshot files).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=list(STAGES), default="final")
    parser.add_argument("--check", action="store_true", help="check inputs, syntax and dependencies; then exit")
    parser.add_argument("--list", action="store_true", help="list the selected execution order; then exit")
    args = parser.parse_args()
    scripts = STAGES[args.stage]
    if args.list:
        for index, script in enumerate(scripts, 1):
            print(f"{index}. analysis/{script}.py")
        return
    check(args.stage)
    if args.check:
        return
    environment = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8",
                   "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                   "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    for index, script in enumerate(scripts, 1):
        print(f"\n[{index}/{len(scripts)}] Running {script}.py", flush=True)
        subprocess.run([sys.executable, "-u", str(ROOT / "analysis" / f"{script}.py")],
                       cwd=ROOT, env=environment, check=True)
    print(f"\nCompleted stage '{args.stage}'. Results: {ROOT / 'outputs'}", flush=True)


if __name__ == "__main__":
    main()
