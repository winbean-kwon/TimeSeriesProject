"""Test whether weekly gasoline demand and refinery utilization help state forecasts."""

from zipfile import ZipFile

import pandas as pd

from exogenous_hypotheses import PERIODS, archive_series, summarize
from forecast_margin_followup import OUTPUT, ROOT, forecast, read_series
from retail_release_forecast import RECENT, STATES, model_panel, state_series


DEMAND = "WGFUPUS2"
UTILIZATION = "WPULEUS3"
BASELINE = "전국 소매가격 변화"
FEATURES = {
    "제품공급량": "demand_gap",
    "정유 가동률": "utilization_gap",
    "제품공급량 (추가 1주 지연)": "demand_gap_stale",
    "정유 가동률 (추가 1주 지연)": "utilization_gap_stale",
}


def supply_features(archive):
    history = pd.concat(
        [archive_series(archive, code, "date", code) for code in (DEMAND, UTILIZATION)],
        axis=1,
    )
    update = pd.read_csv(
        ROOT / "data/processed/weekly_supply_2025_2026.csv",
        parse_dates=["date"],
        index_col="date",
    )
    assert update.index.equals(pd.date_range("2025-01-03", "2026-10-02", freq="W-FRI"))
    supply = pd.concat([history, update], verify_integrity=True).sort_index().asfreq("W-FRI")
    # Smooth weekly shipment noise before comparing the same season across five prior years.
    demand = supply[DEMAND].rolling(4).mean()
    utilization = supply[UTILIZATION]
    features = pd.DataFrame({
        "demand_gap": demand.div(sum(demand.shift(52 * year) for year in range(1, 6)) / 5) - 1,
        "utilization_gap": utilization - sum(utilization.shift(52 * year) for year in range(1, 6)) / 5,
    })
    # Friday reference dates move to the Monday after the usual release week.
    features = features.shift(freq="10D")
    stale = features.shift(1).add_suffix("_stale")
    # EIA delayed the December 19 observation to December 29 at 5 p.m. ET.
    features.loc["2025-12-29"] = features.loc["2025-12-22"]
    return features.join(stale)


def main():
    specs = {BASELINE: ["national_change"]}
    specs.update({name: ["national_change", column] for name, column in FEATURES.items()})
    rows = []
    with ZipFile(ROOT / "inputs/additional_materials/data_2.zip") as archive:
        national = read_series(archive, "GASREGW", "GASREGW").asfreq("W-MON")
        features = supply_features(archive)
        for name, code in STATES.items():
            panel = model_panel(state_series(archive, code), national).join(features).dropna()
            predictions = forecast(panel, specs)
            for label, start, end in (*PERIODS, RECENT):
                sample = predictions.loc[predictions["target_date"].between(start, end)]
                expected = pd.date_range(start, end, freq="W-MON")
                assert pd.DatetimeIndex(sample["target_date"]).equals(expected), (name, label)
                for candidate in FEATURES:
                    rows.append(f"| {name} | {label} | {candidate} | {summarize(sample, BASELINE, candidate)} |")

    lines = [
        "# 9개 주의 다음 주 휘발유 가격 예측: 수급 지표의 추가 효과",
        "",
        "기준 모형은 각 주의 과거 가격과 당주 전국 소매가격 변화를 사용한다. 기존 9개 주 분석과 같은 확장창 및 평가 기간을 사용하고, 수급 "
        "변수를 하나씩 추가해 예측력이 달라지는지 비교했다.",
        "",
        "- 제품공급량은 EIA의 휘발유 소비 대리지표다. 최근 4주 평균을 과거 5년의 같은 시기 평균과 비교해 차이를 비율로 계산했다.",
        "- 정유 가동률은 같은 시기 과거 5년 평균과의 차이(퍼센트포인트)를 사용했다. 과거의 같은 시점은 52주 간격으로 맞췄다.",
        "- 금요일 기준 수급 지표를 10일 뒤 월요일부터 쓸 수 있다고 가정했다. 2025년 12월 29일의 추가 발표 지연을 반영했다. 수급 "
        "지표를 한 주 더 늦춰 사용하는 경우도 비교했다. 다만 그 밖의 과거 발표 일정 변경과 자료 개정 이력까지 모두 복원하지는 않았다.",
        "- 2024년까지는 팀 데이터, 2025년 이후는 EIA 공개 시계열을 사용했다. 95% 구간은 13주 이동 블록 재표집의 비교별 구간이며 다중비교 보정 전이다.",
        "",
        "[제품공급량](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=wgfupus2) · "
        "[정유 가동률](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=WPULEUS3) · "
        "[공개 일정](https://www.eia.gov/petroleum/supply/weekly/schedule.php)",
        "",
        "| 주 | 평가 기간 | 추가 변수 | 주수 | RMSE 기준 → 추가 (¢/갤런) | MAE 기준 → 추가 (¢/갤런) | RMSE 감소율 | 95% 구간 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *rows,
    ]
    (OUTPUT / "state_supply_forecast.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
