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
        "# 지역 도매가격과 재고 상호작용 예비 검증",
        "",
        "2026년 11월 12일 기준 프로젝트의 기존 데이터 스냅숏을 사용했다. "
        "전망 대상은 다음 월요일 소매가격이다. 주간 가격 변화의 회귀와 AR(1) 오차를 "
        "매주 확장창 조건부 최소제곱으로 다시 추정했다. 비교는 각 지역·기간의 공통 목표일을 사용했다. "
        "오차 단위는 갤런당 센트다. 95% 구간은 주별 예측 오차를 쌍으로 묶어 13주 이동 블록을 "
        "1만 회 재표집한 결과다. 여러 비교에 대한 보정은 적용하지 않았다.",
        "",
        "## 지역 도매가격",
        "",
        "텍사스 일반 소매 휘발유에는 걸프코스트 일반 휘발유 현물, 캘리포니아 일반 소매 휘발유에는 "
        "로스앤젤레스 RBOB 현물을 사용했다. 지역과 제품 규격이 모두 달라질 수 있어 "
        "현물가의 지역 적합성 자체를 인과적으로 식별하지 않는다. "
        "일반 사양은 직전 주 마지막 관측치의 변화량, 지연 사양은 이를 한 주 늦춘 변화량을 쓴다. "
        "결합 사양은 뉴욕항 가격 변화에 지역 도매가와 뉴욕항 도매가의 차이의 주간 변화를 추가한다. "
        "평가 종료는 두 지역의 공통 도매가 보유 범위에 맞췄다.",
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
        "재고의 평년 기준은 해당 시점보다 52주씩 앞선 최근 5개 값의 평균이다. "
        "재고 부족은 평년 대비 부족분의 양수 크기다. 도매가 변화와 재고 괴리, 도매가 상승폭과 재고 부족을 "
        "이미 포함한 기준 모형에 두 변수의 곱만 추가했다. 재고 관측일을 10일 늦춰 배치했으며 "
        "개별 과거 공표일과 자료 개정 이력은 재현하지 않았다. 기존 재고 자료는 2024년까지만 포함한다.",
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
