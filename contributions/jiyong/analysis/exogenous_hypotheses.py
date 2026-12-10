"""Compare regional spot prices and a gasoline-stock interaction in weekly forecasts."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from forecast_margin_followup import OUTPUT, ROOT, forecast, read_series, weekly_price
from multihorizon_brent import gains_interval


PERIODS = (
    ("2015–2019", "2015-01-01", "2019-12-31"),
    ("2020–2024", "2020-01-01", "2024-12-31"),
)


def archive_series(archive, path, date, value):
    with archive.open(f"data/raw/{path}.csv") as source:
        frame = pd.read_csv(source, parse_dates=[date], na_values=".")
    return frame.set_index(date)[value].sort_index()


def target_frame(retail):
    retail = retail.asfreq("W-MON")
    return pd.DataFrame({
        "target_date": retail.index + pd.Timedelta(weeks=1),
        "actual_change": retail.shift(-1) - retail,
        "constant": 1.0,
    }, index=retail.index)


def regional_forecasts(archive, state, local_spot, end_of_spot_sample):
    retail = archive_series(archive, f"state_prices/EMM_EPMR_PTE_{state}_DPG", "date", "price")
    # Both states are scored through the same fully observed spot week.
    ny = read_series(archive, "DGASNYH", "DGASNYH").loc[:end_of_spot_sample]
    local = archive_series(archive, local_spot, "observation_date", local_spot).loc[:end_of_spot_sample]
    panel = target_frame(retail)
    specs = {"가격 이력": []}
    for spot, daily in (("뉴욕항", ny), ("지역 도매가", local)):
        change = weekly_price(daily, "last").reindex(panel.index).diff()
        panel[spot] = change
        panel[f"{spot} 지연"] = change.shift(1)
        specs[spot] = [spot]
        specs[f"{spot} 지연"] = [f"{spot} 지연"]
    panel["지역 차이 변화"] = panel["지역 도매가"] - panel["뉴욕항"]
    panel["지역 차이 변화 지연"] = panel["지역 차이 변화"].shift(1)
    specs["뉴욕항과 지역 차이"] = ["뉴욕항", "지역 차이 변화"]
    specs["뉴욕항과 지역 차이 지연"] = ["뉴욕항 지연", "지역 차이 변화 지연"]
    return forecast(panel.dropna(), specs)


def inventory_forecasts(archive):
    retail = read_series(archive, "GASREGW", "GASREGW")
    ny = weekly_price(read_series(archive, "DGASNYH", "DGASNYH"), "last")
    stocks = archive_series(archive, "WGTSTUS1", "date", "WGTSTUS1").asfreq("W-FRI")
    same_season = pd.concat([stocks.shift(52 * year) for year in range(1, 6)], axis=1)
    reference = same_season.mean(axis=1).where(same_season.notna().all(axis=1))
    # Friday reference week + 10 days is the following Monday after the
    # ordinary publication week. The archive is not a historical vintage set.
    inventory_gap = (stocks / reference - 1).shift(freq="10D")
    panel = target_frame(retail)
    panel["도매가 변화"] = ny.reindex(panel.index).diff()
    panel["계절 대비 재고"] = inventory_gap
    panel["도매가 상승폭"] = panel["도매가 변화"].clip(lower=0)
    panel["재고 부족 정도"] = (-panel["계절 대비 재고"]).clip(lower=0)
    panel["상승폭과 재고 부족의 곱"] = panel["도매가 상승폭"] * panel["재고 부족 정도"]
    controls = ["도매가 변화", "계절 대비 재고", "도매가 상승폭", "재고 부족 정도"]
    specs = {
        "가격 이력": [],
        "도매가 변화": ["도매가 변화"],
        "상호작용 없는 모형": controls,
        "상호작용 추가 모형": controls + ["상승폭과 재고 부족의 곱"],
    }
    return forecast(panel.dropna(), specs)


def summarize(rows, baseline, model):
    assert rows["target_date"].diff().iloc[1:].eq(pd.Timedelta(weeks=1)).all()
    errors = rows[[baseline, model]].rsub(rows["actual_change"], axis=0) * 100
    old, new = errors.pow(2).mean().pow(0.5)
    old_mae, new_mae = errors.abs().mean()
    low, high = gains_interval(errors.to_numpy(), block=13)
    return (
        f"{len(rows)} | {old:.3f} → {new:.3f} | {old_mae:.3f} → {new_mae:.3f} | "
        f"{100 * (1 - new / old):+.2f}% | {low:+.2f}%~{high:+.2f}%"
    )


def main():
    with ZipFile(ROOT / "inputs/additional_materials/data_2.zip") as archive:
        regional = {
            "텍사스 · 걸프코스트": regional_forecasts(archive, "STX", "DGASUSGULF", "2026-09-04"),
            "캘리포니아 · 로스앤젤레스": regional_forecasts(archive, "SCA", "DRGASLA", "2026-09-04"),
        }
        inventory = inventory_forecasts(archive)
    lines = [
        "# 지역 도매가격과 재고 변수를 추가한 예측 비교",
        "",
        "2026년 11월 12일 기준으로 확보해 둔 프로젝트 데이터 스냅샷을 사용했다. 예측 대상은 다음 월요일의 소매가격이다. 주간 가격 변화에 "
        "AR(1) 오차를 둔 회귀 모형을 매주 확장창에서 조건부 최소제곱으로 추정했다. 각 지역과 기간에서 같은 예측 대상일을 기준으로 비교했다. "
        "오차 단위는 갤런당 센트다. 95% 구간은 주별 예측 오차를 쌍으로 묶어 13주 이동 블록을 1만 회 재표집한 결과다. 다중비교 보정은 "
        "적용하지 않았다.",
        "",
        "## 지역 도매가격",
        "",
        "텍사스 소매가격 예측에는 걸프코스트의 일반 휘발유 현물가를, 캘리포니아 소매가격 예측에는 로스앤젤레스의 RBOB 현물가를 사용했다. 지역뿐 "
        "아니라 제품 규격도 다를 수 있으므로, 성능 차이를 현물가의 지역 차이만으로 설명할 수는 없다. 기본 모형은 직전 주 마지막 관측값의 "
        "변화량을 사용하고, 지연 모형은 같은 정보를 한 주 더 늦춰 사용한다. 결합 사양은 뉴욕항 가격 변화에, 지역 도매가와 뉴욕항 도매가 사이 "
        "가격차의 주간 변화를 추가한다. 평가 종료일은 두 지역의 도매가 자료가 모두 있는 기간에 맞췄다.",
        "",
        "| 지역 | 기간 | 비교 | 주수 | RMSE | MAE | RMSE 감소율 | 95% 구간 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    regional_periods = (*PERIODS, ("2025–2026", "2025-01-01", "2026-09-14"))
    for region, predictions in regional.items():
        for period, start, end in regional_periods:
            rows = predictions.loc[predictions["target_date"].between(start, end)]
            for baseline, model in (
                ("가격 이력", "뉴욕항"),
                ("가격 이력", "지역 도매가"),
                ("뉴욕항", "지역 도매가"),
                ("뉴욕항", "뉴욕항과 지역 차이"),
                ("가격 이력", "뉴욕항 지연"),
                ("가격 이력", "지역 도매가 지연"),
                ("뉴욕항 지연", "지역 도매가 지연"),
                ("뉴욕항 지연", "뉴욕항과 지역 차이 지연"),
            ):
                lines.append(f"| {region} | {period} | {baseline} → {model} | {summarize(rows, baseline, model)} |")

    lines.extend([
        "",
        "## 재고 부족과 도매가 상승의 상호작용",
        "",
        "재고의 평년 기준은 해당 시점보다 52주씩 앞선 최근 5개 값의 평균이다. 재고 부족은 재고가 평년 기준보다 적은 경우의 차이로 정의하며, "
        "부족하지 않으면 0으로 둔다. 도매가 변화, 평년 대비 재고 차이, 도매가 상승폭, 재고 부족을 포함한 기준 모형에 도매가 상승폭과 재고 "
        "부족의 곱을 추가했다. 재고 관측일을 10일 늦춰 배치했으며 개별 과거 공표일과 자료 개정 이력은 재현하지 않았다. 기존 재고 자료는 "
        "2024년까지만 포함한다.",
        "",
        "| 기간 | 비교 | 주수 | RMSE | MAE | RMSE 감소율 | 95% 구간 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for period, start, end in PERIODS:
        rows = inventory.loc[inventory["target_date"].between(start, end)]
        for baseline, model in (
            ("도매가 변화", "상호작용 없는 모형"),
            ("상호작용 없는 모형", "상호작용 추가 모형"),
        ):
            lines.append(f"| {period} | {baseline} → {model} | {summarize(rows, baseline, model)} |")
    report = "\n".join(lines) + "\n"
    (OUTPUT / "exogenous_hypotheses.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
