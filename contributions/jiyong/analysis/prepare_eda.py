"""Preprocess FRED gasoline and Brent series and generate reproducible EDA outputs.

Forecast-origin convention
--------------------------
For a gasoline observation dated Monday t, Brent information is restricted to
the seven calendar days [t-7, t-1].  The prediction target is gasoline at t+7.
Thus every feature is observable no later than the forecast origin t.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BRENT = ROOT / "data/raw/DCOILBRENTEU_2000_2024.csv"
DEFAULT_GAS = ROOT / "data/raw/GASREGW_2000_2024.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--brent", type=Path, default=DEFAULT_BRENT)
    parser.add_argument("--gas", type=Path, default=DEFAULT_GAS)
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed/gas_brent_weekly_preprocessed.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/eda")
    return parser.parse_args()


def read_fred_csv(path: Path, value_name: str) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=[".", "", "NA", "N/A"])
    if list(df.columns) != ["observation_date", value_name]:
        raise ValueError(f"Unexpected columns in {path}: {list(df.columns)}")
    df["observation_date"] = pd.to_datetime(df["observation_date"], errors="raise")
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
    if df["observation_date"].duplicated().any():
        raise ValueError(f"Duplicate dates found in {path}")
    return df.sort_values("observation_date").reset_index(drop=True)


def preprocess(brent: pd.DataFrame, gas: pd.DataFrame) -> pd.DataFrame:
    b = brent.rename(columns={"observation_date": "brent_date"}).copy()
    g = gas.rename(columns={"observation_date": "date", "GASREGW": "gas_price"}).copy()

    # Align daily observations to the following Monday.
    b["date"] = b["brent_date"] + pd.offsets.Week(weekday=0)
    weekly = (
        b.groupby("date", as_index=False)
        .agg(
            brent_prev_week_mean=("DCOILBRENTEU", "mean"),
            brent_prev_week_median=("DCOILBRENTEU", "median"),
            brent_prev_week_first=("DCOILBRENTEU", "first"),
            brent_prev_week_last=("DCOILBRENTEU", "last"),
            brent_prev_week_min=("DCOILBRENTEU", "min"),
            brent_prev_week_max=("DCOILBRENTEU", "max"),
            brent_prev_week_std=("DCOILBRENTEU", "std"),
            brent_prev_week_obs=("DCOILBRENTEU", "count"),
        )
    )

    df = g.merge(weekly, on="date", how="left", validate="one_to_one").sort_values("date")
    df["gas_change"] = df["gas_price"].diff()
    df["gas_pct_change"] = df["gas_price"].pct_change(fill_method=None) * 100
    df["brent_change"] = df["brent_prev_week_mean"].diff()
    df["brent_pct_change"] = df["brent_prev_week_mean"].pct_change(fill_method=None) * 100
    df["brent_change_pos"] = df["brent_change"].clip(lower=0)
    df["brent_change_neg"] = df["brent_change"].clip(upper=0)

    # One-week-ahead target and no-change benchmark forecast.
    df["target_gas_price_t_plus_1"] = df["gas_price"].shift(-1)
    df["target_gas_change_t_plus_1"] = df["gas_change"].shift(-1)
    df["naive_forecast_t_plus_1"] = df["gas_price"]

    for lag in range(1, 5):
        df[f"gas_price_lag_{lag}"] = df["gas_price"].shift(lag)
        df[f"gas_change_lag_{lag}"] = df["gas_change"].shift(lag)
        for col in ("brent_change", "brent_change_pos", "brent_change_neg"):
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)

    iso = df["date"].dt.isocalendar()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["iso_week"] = iso.week.astype(int)
    df["week_sin"] = np.sin(2 * np.pi * df["iso_week"] / 52.1775)
    df["week_cos"] = np.cos(2 * np.pi * df["iso_week"] / 52.1775)

    order = [
        "date", "gas_price", "target_gas_price_t_plus_1", "naive_forecast_t_plus_1",
        "gas_change", "target_gas_change_t_plus_1", "gas_pct_change",
        "brent_prev_week_mean", "brent_prev_week_median", "brent_prev_week_first",
        "brent_prev_week_last", "brent_prev_week_min", "brent_prev_week_max",
        "brent_prev_week_std", "brent_prev_week_obs", "brent_change",
        "brent_pct_change", "brent_change_pos", "brent_change_neg",
    ]
    remaining = [c for c in df.columns if c not in order]
    return df[order + remaining].reset_index(drop=True)


def stationarity_row(name: str, series: pd.Series) -> dict[str, float | int | str]:
    x = series.dropna().astype(float)
    adf_stat, adf_p, *_ = adfuller(x, autolag="AIC")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InterpolationWarning)
            kpss_stat, kpss_p, *_ = kpss(x, regression="c", nlags="auto")
    except ValueError:
        kpss_stat, kpss_p = np.nan, np.nan
    return {
        "series": name,
        "n": len(x),
        "adf_stat": adf_stat,
        "adf_p_value": adf_p,
        "kpss_stat": kpss_stat,
        "kpss_p_value": kpss_p,
    }


def save_tables(df: pd.DataFrame, brent_raw: pd.DataFrame, out_dir: Path) -> dict:
    numeric = [
        "gas_price", "gas_change", "brent_prev_week_mean", "brent_change",
        "brent_change_pos", "brent_change_neg", "target_gas_change_t_plus_1",
    ]
    summary = df[numeric].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    summary.to_csv(out_dir / "summary_statistics.csv", encoding="utf-8-sig")

    stationarity = pd.DataFrame([
        stationarity_row("gas_price_level", df["gas_price"]),
        stationarity_row("gas_price_first_difference", df["gas_change"]),
        stationarity_row("brent_weekly_level", df["brent_prev_week_mean"]),
        stationarity_row("brent_weekly_first_difference", df["brent_change"]),
    ])
    stationarity.to_csv(out_dir / "stationarity_tests.csv", index=False, encoding="utf-8-sig")

    lag_corr = []
    for lag in range(0, 13):
        x = df["brent_change"].shift(lag)
        y = df["target_gas_change_t_plus_1"]
        valid = x.notna() & y.notna()
        lag_corr.append({"brent_lag_weeks": lag, "correlation_with_next_gas_change": x[valid].corr(y[valid]), "n": int(valid.sum())})
    lag_corr_df = pd.DataFrame(lag_corr)
    lag_corr_df.to_csv(out_dir / "lag_correlations.csv", index=False, encoding="utf-8-sig")

    monthly = df.groupby("month", as_index=False).agg(
        mean_gas_price=("gas_price", "mean"),
        mean_gas_change=("gas_change", "mean"),
        mean_brent_change=("brent_change", "mean"),
        observations=("date", "size"),
    )
    monthly.to_csv(out_dir / "monthly_patterns.csv", index=False, encoding="utf-8-sig")

    raw_missing = brent_raw.assign(year=brent_raw["observation_date"].dt.year).groupby("year").agg(
        scheduled_weekdays=("DCOILBRENTEU", "size"),
        observed_days=("DCOILBRENTEU", "count"),
    )
    raw_missing["missing_days"] = raw_missing["scheduled_weekdays"] - raw_missing["observed_days"]
    raw_missing["missing_rate_pct"] = raw_missing["missing_days"] / raw_missing["scheduled_weekdays"] * 100
    raw_missing.to_csv(out_dir / "brent_missingness_by_year.csv", encoding="utf-8-sig")

    metrics = {
        "weekly_rows": int(len(df)),
        "model_rows_with_target_and_brent": int(df[["target_gas_price_t_plus_1", "brent_prev_week_mean", "brent_change"]].dropna().shape[0]),
        "date_start": str(df["date"].min().date()),
        "date_end": str(df["date"].max().date()),
        "raw_brent_missing": int(brent_raw["DCOILBRENTEU"].isna().sum()),
        "weeks_without_brent": int(df["brent_prev_week_mean"].isna().sum()),
        "weeks_without_brent_dates": [str(x.date()) for x in df.loc[df["brent_prev_week_mean"].isna(), "date"]],
        "weeks_with_fewer_than_4_brent_observations": int((df["brent_prev_week_obs"] < 4).sum()),
        "best_absolute_lag_correlation": lag_corr_df.loc[lag_corr_df["correlation_with_next_gas_change"].abs().idxmax()].to_dict(),
        "up_weeks": int((df["brent_change"] > 0).sum()),
        "down_weeks": int((df["brent_change"] < 0).sum()),
        "flat_weeks": int((df["brent_change"] == 0).sum()),
        "stationarity": stationarity.set_index("series").to_dict(orient="index"),
    }
    (out_dir / "eda_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def save_figures(df: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig, ax1 = plt.subplots(figsize=(12, 5.5))
    ax1.plot(df["date"], df["gas_price"], color="#1f4e79", linewidth=1.4, label="Gasoline ($/gal)")
    ax1.set_ylabel("Gasoline ($/gal)", color="#1f4e79")
    ax2 = ax1.twinx()
    ax2.plot(df["date"], df["brent_prev_week_mean"], color="#c55a11", linewidth=1.0, alpha=0.8, label="Brent ($/bbl)")
    ax2.set_ylabel("Brent ($/bbl)", color="#c55a11")
    ax1.set_title("Weekly U.S. gasoline and prior-week Brent prices")
    ax1.set_xlabel("")
    fig.tight_layout()
    fig.savefig(fig_dir / "01_price_levels.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df["gas_change"].dropna(), bins=50, ax=axes[0], color="#1f4e79")
    axes[0].set_title("Weekly gasoline price changes")
    axes[0].set_xlabel("Change ($/gal)")
    sns.histplot(df["brent_change"].dropna(), bins=50, ax=axes[1], color="#c55a11")
    axes[1].set_title("Weekly Brent price changes")
    axes[1].set_xlabel("Change ($/bbl)")
    fig.tight_layout()
    fig.savefig(fig_dir / "02_change_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    plot_df = df[["brent_change", "target_gas_change_t_plus_1"]].dropna().copy()
    plot_df["direction"] = np.where(plot_df["brent_change"] >= 0, "Brent increase", "Brent decrease")
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.scatterplot(data=plot_df, x="brent_change", y="target_gas_change_t_plus_1", hue="direction", alpha=0.45, s=28, ax=ax, palette={"Brent increase": "#c55a11", "Brent decrease": "#1f4e79"})
    for direction, color in [("Brent increase", "#c55a11"), ("Brent decrease", "#1f4e79")]:
        sub = plot_df[plot_df["direction"] == direction]
        if len(sub) > 2:
            coef = np.polyfit(sub["brent_change"], sub["target_gas_change_t_plus_1"], 1)
            xs = np.linspace(sub["brent_change"].min(), sub["brent_change"].max(), 100)
            ax.plot(xs, coef[0] * xs + coef[1], color=color, linewidth=2)
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.axvline(0, color="#777777", linewidth=0.8)
    ax.set_title("Brent changes and next-week gasoline changes")
    ax.set_xlabel("Prior-week Brent change ($/bbl)")
    ax.set_ylabel("Next-week gasoline change ($/gal)")
    fig.tight_layout()
    fig.savefig(fig_dir / "03_asymmetric_scatter.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    correlations = []
    for lag in range(13):
        x = df["brent_change"].shift(lag)
        correlations.append(x.corr(df["target_gas_change_t_plus_1"]))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(13), correlations, color="#4472c4")
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set_xticks(range(13))
    ax.set_title("Lagged Brent-change correlation with next-week gasoline change")
    ax.set_xlabel("Brent lag (weeks)")
    ax.set_ylabel("Pearson correlation")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_lag_correlations.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    monthly = df.groupby("month", as_index=False)[["gas_change", "brent_change"]].mean()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(monthly["month"], monthly["gas_change"], marker="o", color="#1f4e79")
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_title("Average weekly gasoline change by calendar month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average change ($/gal)")
    fig.tight_layout()
    fig.savefig(fig_dir / "05_monthly_gas_change.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(df: pd.DataFrame, metrics: dict, out_dir: Path) -> None:
    corr0 = df["brent_change"].corr(df["target_gas_change_t_plus_1"])
    corr_level = df["brent_prev_week_mean"].corr(df["gas_price"])
    up = df.loc[df["brent_change"] > 0, ["brent_change", "target_gas_change_t_plus_1"]].dropna()
    down = df.loc[df["brent_change"] < 0, ["brent_change", "target_gas_change_t_plus_1"]].dropna()
    up_slope = np.polyfit(up["brent_change"], up["target_gas_change_t_plus_1"], 1)[0]
    down_slope = np.polyfit(down["brent_change"], down["target_gas_change_t_plus_1"], 1)[0]
    stat = metrics["stationarity"]
    gas_level = stat["gas_price_level"]
    gas_diff = stat["gas_price_first_difference"]
    brent_level = stat["brent_weekly_level"]
    brent_diff = stat["brent_weekly_first_difference"]
    report = f"""# 브렌트유와 미국 휘발유 가격의 기초 분석

## 전처리 기준

- 휘발유 가격을 관측한 월요일 `t`를 예측 기준일로 정했다.
- 브렌트유는 `t-7일`부터 `t-1일`까지의 값이 있는 일별 관측치만 사용해 주간 통계를 계산했다.
- 목표변수는 `t+7일`의 휘발유 가격이다. 따라서 미래 브렌트유 값은 설명변수에 포함되지 않는다.
- 휴일의 브렌트유 결측치는 0이나 직전값으로 대체하지 않았다. 주간 평균은 해당 주의 실제 관측일만 사용했다.
- 비대칭 변수는 `brent_change_pos=max(주간변화, 0)`, `brent_change_neg=min(주간변화, 0)`으로 정의했다.

## 데이터 품질

- 주별 관측값: {metrics['weekly_rows']:,}개 ({metrics['date_start']} ~ {metrics['date_end']})
- 원자료에서 빠진 브렌트유 관측값: {metrics['raw_brent_missing']:,}개. 대부분 휴일·비거래일 표기이며 0으로 바꾸지 않았다.
- 브렌트유 주간값이 완전히 없는 주: {metrics['weeks_without_brent']:,}개
- 완전 결측 주의 휘발유 기준일: {', '.join(metrics['weeks_without_brent_dates'])}. 첫 날짜는 원유 자료 시작 전이며, 2002-02-18은 직전 주 원유 관측 5개가 모두 결측이다.
- 브렌트유 유효 관측이 4일 미만인 주: {metrics['weeks_with_fewer_than_4_brent_observations']:,}개
- 목표값과 핵심 유가 변수가 모두 있는 주차: {metrics['model_rows_with_target_and_brent']:,}개

## 기초 분석 결과

- 가격 수준 간 상관계수는 {corr_level:.3f}이다. 두 가격에 공통된 추세가 있어 이 상관계수만으로 예측력을 판단하기는 어렵다.
- 직전 주 브렌트유 변화와 다음 주 휘발유 변화의 단순 상관계수는 {corr0:.3f}이다.
- 브렌트유 상승 구간의 단순 회귀 기울기는 {up_slope:.4f}, 하락 구간은 {down_slope:.4f}이다. 이 수치는 상승·하락 구간의 관계를 요약한 것으로, 인과효과나 새로운 기간에서의 예측력은 별도로 검증해야 한다.
- 휘발유 수준은 ADF p={gas_level['adf_p_value']:.3f}, KPSS p={gas_level['kpss_p_value']:.3f}로 검정이 엇갈린다. 구조변화와 장기 추세의 영향을 함께 살펴볼 필요가 있다.
- 브렌트유 수준은 ADF p={brent_level['adf_p_value']:.3f}, KPSS p={brent_level['kpss_p_value']:.3f}로 정상 시계열로 보기 어렵다는 결과에 가깝다.
- 1차 차분은 휘발유(ADF p={gas_diff['adf_p_value']:.3g}, KPSS p={gas_diff['kpss_p_value']:.3f})와 브렌트유(ADF p={brent_diff['adf_p_value']:.3g}, KPSS p={brent_diff['kpss_p_value']:.3f}) 모두 정상성에 부합한다. ARIMA 차분 차수는 이후 잔차 진단과 롤링 검증으로 최종 결정한다.
- 시차별 단순 상관은 `lag_correlations.csv`에 저장했다. 시차를 선택할 때는 전체 표본의 상관계수 대신 각 예측 시점의 학습 자료만 사용해야 한다.

## 후속 예측 분석의 비교 기준

1. 공통 평가기간과 초기 학습기간을 정한다.
2. 같은 이동창 또는 확장창에서 가격 유지 기준, ARIMA, 대칭·비대칭 ARIMAX를 비교한다.
3. 시차와 ARIMA 차수는 각 예측 원점의 학습자료만 이용해 선택한다.
4. MAE·RMSE와 함께 Diebold-Mariano 검정 또는 예측손실 차이의 블록 부트스트랩을 검토한다.
"""
    (out_dir / "eda_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.processed.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    brent = read_fred_csv(args.brent, "DCOILBRENTEU")
    gas = read_fred_csv(args.gas, "GASREGW")
    df = preprocess(brent, gas)
    df.to_csv(args.processed, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    metrics = save_tables(df, brent, args.output_dir)
    save_figures(df, args.output_dir)
    write_report(df, metrics, args.output_dir)
    print(json.dumps({"processed": str(args.processed), "output_dir": str(args.output_dir), **metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
