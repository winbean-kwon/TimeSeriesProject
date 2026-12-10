"""Compare direct forecasts of U.S. retail gasoline over one to four weeks."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from forecast_margin_followup import OUTPUT, ROOT, read_series, weekly_price


PERIODS = {
    "2020–2024": ("2020-01-06", "2024-12-30"),
    "2025–2026": ("2025-01-06", "2026-10-12"),
}
HORIZONS = (1, 2, 3, 4)


def build_inputs():
    with ZipFile(ROOT / "inputs/additional_materials/data_2.zip") as archive:
        retail = read_series(archive, "GASREGW", "GASREGW").asfreq("W-MON")
        brent = read_series(archive, "DCOILBRENTEU", "DCOILBRENTEU")

    recent_brent_change = weekly_price(brent, "mean").reindex(retail.index).diff() / 42
    features = pd.DataFrame({"constant": 1.0}, index=retail.index)
    for month in range(2, 13):
        features[f"month_{month}"] = (retail.index.month == month).astype(float)
    for lag in range(3):
        features[f"gas_change_{lag}"] = retail.diff().shift(lag)
    controls = list(features.columns)

    symmetric, asymmetric = [], []
    for lag in range(3):
        name = f"brent_change_{lag}"
        features[name] = recent_brent_change.shift(lag)
        features[f"{name}_up"] = features[name].clip(lower=0)
        features[f"{name}_down"] = features[name].clip(upper=0)
        symmetric.append(name)
        asymmetric.extend([f"{name}_up", f"{name}_down"])

    specifications = {
        "가격 이력": controls,
        "대칭 브렌트유": controls + symmetric,
        "비대칭 브렌트유": controls + asymmetric,
    }
    return retail, features, specifications


def direct_forecasts(retail, features, specifications, horizon):
    horizon_delta = pd.Timedelta(weeks=horizon)
    observed = features.assign(
        target_date=features.index + horizon_delta,
        actual_change=retail.shift(-horizon) - retail,
    ).dropna()
    targets = pd.DatetimeIndex(observed["target_date"])
    start, end = next(iter(PERIODS.values()))[0], list(PERIODS.values())[-1][1]
    evaluation = np.flatnonzero((targets >= start) & (targets <= end))
    origin = observed.index[evaluation]
    # Fit only against target prices already observed at the forecast origin.
    stops = targets.searchsorted(origin, side="right")
    assert (targets[stops - 1] <= origin).all()
    assert (targets[stops] > origin).all()
    y = observed["actual_change"].to_numpy()
    result = pd.DataFrame({"actual_change": y[evaluation], "이번 주 가격 유지": 0.0},
                          index=targets[evaluation])
    for model, columns in specifications.items():
        x = observed[columns].to_numpy()
        predictions = []
        for position, stop in zip(evaluation, stops):
            coef, _, rank, _ = np.linalg.lstsq(x[:stop], y[:stop], rcond=None)
            assert rank == len(columns)
            predictions.append(x[position] @ coef)
        result[model] = predictions
    return result


def gains_interval(errors, block):
    n = len(errors)
    rng = np.random.default_rng(20261112)
    starts = rng.integers(0, n - block + 1, (10000, int(np.ceil(n / block))))
    indexes = (starts[:, :, None] + np.arange(block)).reshape(10000, -1)[:, :n]
    symmetric, asymmetric = np.sqrt(np.mean(errors[indexes] ** 2, axis=1)).T
    return np.quantile(100 * (1 - asymmetric / symmetric), [0.025, 0.975])


def main():
    retail, features, specs = build_inputs()
    table = [
        "# 브렌트유 상승·하락 분리의 예측 기간별 검증",
        "",
        "각 예측 시점에 이미 관측된 자료만 사용해 1~4주 뒤 가격 변화를 기간별로 직접 예측했다. "
        "매주 확장창으로 선형회귀를 다시 적합했다. 가격 이력 모형에는 최근 휘발유 가격 변화 3개와 월별 계절항을 넣었다. "
        "대칭·비대칭 모형에는 같은 브렌트유 주간 평균 변화 3개를 추가했다. "
        "아래 기간은 예측 대상일 기준이며, 기간 안의 같은 목표 주차에서 모든 모형을 평가했다. "
        "기존 1주 ARIMAX와 추정법이 달라 이 표에는 직접회귀의 1주 결과를 다시 포함했다.",
        "",
        "| 평가 기간 | 예측 기간 | 주수 | 유지 RMSE | 가격 이력 RMSE | 대칭 RMSE | 비대칭 RMSE | "
        "대칭 MAE | 비대칭 MAE | 분리 시 RMSE 감소율 | 95% 구간 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        predictions = direct_forecasts(retail, features, specs, horizon)
        for period, (start, end) in PERIODS.items():
            rows = predictions.loc[start:end]
            assert rows.index.equals(pd.date_range(start, end, freq="W-MON"))
            errors = rows.drop(columns="actual_change").rsub(rows["actual_change"], axis=0)
            rmse = errors.pow(2).mean().pow(0.5) * 100
            mae = errors.abs().mean() * 100
            sym, asym = "대칭 브렌트유", "비대칭 브렌트유"
            gain = 100 * (1 - rmse[asym] / rmse[sym])
            low, high = gains_interval(errors[[sym, asym]].to_numpy(), block=13)
            values = " | ".join(f"{value:.3f}" for value in rmse)
            table.append(
                f"| {period} | {horizon}주 | {len(rows)} | {values} | {mae[sym]:.3f} | "
                f"{mae[asym]:.3f} | {gain:+.2f}% | {low:+.2f}%~{high:+.2f}% |"
            )
    table.extend([
        "",
        "오차 단위는 갤런당 센트다. 감소율 양수는 비대칭 모형의 RMSE가 더 낮다는 뜻이다. "
        "95% 구간은 인접 예측의 오차를 13주 이동 블록으로 1만 회 재표집한 비교별 구간이다. "
        "여러 예측 기간을 살펴본 탐색적 분석이며 다중비교 보정을 적용하지 않았다.",
    ])
    report = "\n".join(table) + "\n"
    (OUTPUT / "multihorizon_brent.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
