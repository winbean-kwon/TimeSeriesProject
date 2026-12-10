"""Test whether national retail price changes improve state forecasts one week ahead."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from exogenous_hypotheses import PERIODS, archive_series, summarize, target_frame
from forecast_margin_followup import OUTPUT, ROOT, forecast, predict_ar_errors, read_series


STATES = {
    "텍사스": "STX", "뉴욕": "SNY", "캘리포니아": "SCA", "플로리다": "SFL",
    "콜로라도": "SCO", "매사추세츠": "SMA", "미네소타": "SMN", "오하이오": "SOH", "워싱턴": "SWA",
}
SPECS = {"지역 가격 이력": [], "전국 가격 변화 추가": ["national_change"]}
RECENT = ("2025–2026년 10월 5일까지", "2025-01-01", "2026-10-05")
NATIONAL_SOURCE = "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=EMM_EPMR_PTE_NUS_DPG"
TEXAS_SOURCE = "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=EMM_EPMR_PTE_STX_DPG"


def state_series(archive, code):
    return archive_series(archive, f"state_prices/EMM_EPMR_PTE_{code}_DPG", "date", "price").asfreq("W-MON")


def model_panel(retail, national):
    return target_frame(retail).assign(national_change=national.diff())


def live_example(texas, national):
    # EIA retail update of November 10, 2026, checked November 12 (KST).
    updates = pd.DataFrame({
        "texas": [3.779, 3.704, 3.632, 3.578, 3.408],
        "national": [4.331, 4.284, 4.269, 4.153, 3.995],
    }, index=pd.date_range("2026-10-12", "2026-11-09", freq="W-MON"))
    texas = pd.concat([texas, updates["texas"]]).sort_index()
    national = pd.concat([national.loc[: "2026-10-05"], updates["national"]]).sort_index()
    assert texas.index.is_unique and national.index.is_unique
    panel = model_panel(texas, national).dropna(subset=["national_change"])
    assert pd.isna(panel["actual_change"].iloc[-1]) and panel["actual_change"].iloc[:-1].notna().all()
    index = len(panel) - 1
    assert panel["target_date"].iloc[index] == pd.Timestamp("2026-11-16")
    adjacent = panel.index.to_series().diff().eq(pd.Timedelta(weeks=1)).to_numpy()
    current = texas.iloc[-1]
    forecasts = {}
    for name, columns in SPECS.items():
        change = predict_ar_errors(
            panel["actual_change"].to_numpy(), panel[["constant", *columns]].to_numpy(), adjacent, index,
        )
        forecasts[name] = current + change
    return forecasts


def main():
    lines = [
        "# 전국 소매가격으로 다음 주 텍사스 휘발유 가격 예측",
        "",
        "## 연구 흐름",
        "",
        "앞선 분석에서는 브렌트유 상승·하락을 구분하면 미국 평균 휘발유의 1주 후 예측이 개선되는지 검증했다. 가격 전이 속도에는 차이가 있었지만 "
        "예측 개선은 평가 기간을 바꿨을 때 재현되지 않았다. 후속 도매가격 모형은 과거 두 평가 구간에서 오차를 줄였지만, 도매가를 한 주 더 늦춰"
        " 사용하면 개선 효과가 약해졌다. 지역별 연료비 예산에 활용할 수 있는지 살펴보기 위해, 각 주의 소매가와 함께 공개되는 전국 소매가격 "
        "변화를 추가하면 텍사스의 다음 월요일 가격을 더 잘 예측하는지 살폈다.",
        "",
        "## 방법과 결과",
        "",
        "매주 과거 자료를 누적한 확장창에서 주간 가격 변화에 AR(1) 오차를 둔 회귀 모형을 조건부 최소제곱으로 추정했다. 가격 이력 모형과 전국"
        " 가격 변화 변수를 추가한 모형을 같은 주차에서 비교했다. 전국 가격은 당주 월요일까지의 변화만 사용한다. 전국 통계에는 텍사스도 포함되므로"
        " 결과는 전국 시장 움직임의 추가 예측력에 관한 것이며 지역 간 인과 전이를 식별하지 않는다. 이 사양은 사후 탐색에서 고른 후보이고, 과거"
        " 자료의 발표 이후 개정 이력은 재현하지 않았다.",
        "",
        "| 주 | 기간 | 평가 주수 | RMSE(¢/갤런) | MAE(¢/갤런) | RMSE 개선율 | 95% 구간 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    with ZipFile(ROOT / "inputs/additional_materials/data_2.zip") as archive:
        national = read_series(archive, "GASREGW", "GASREGW").asfreq("W-MON")
        for state, code in STATES.items():
            retail = state_series(archive, code)
            predictions = forecast(model_panel(retail, national).dropna(), SPECS)
            for label, start, end in (*PERIODS, RECENT):
                sample = predictions.loc[predictions["target_date"].between(start, end)]
                lines.append(f"| {state} | {label} | {summarize(sample, *SPECS)} |")
            if code == "STX":
                texas = retail
                texas_predictions = predictions

    lines.extend(["", "## 큰 가격 변동 주차를 제외한 비교", ""])
    for label, start, end in (PERIODS[-1], RECENT):
        sample = texas_predictions.loc[texas_predictions["target_date"].between(start, end)]
        outliers = sample["actual_change"].abs().nlargest(5).index
        trimmed = sample.drop(index=outliers)
        errors = trimmed[list(SPECS)].rsub(trimmed["actual_change"], axis=0) * 100
        base, candidate = np.sqrt(errors.pow(2).mean())
        lines.append(
            f"- {label}의 실제 가격 변동폭이 가장 컸던 5주를 제외하고 다시 평가했을 때 "
            f"RMSE는 {base:.3f}¢에서 {candidate:.3f}¢로 바뀌었다"
            f"({100 * (1 - candidate / base):+.2f}% 개선, {len(trimmed)}주)."
        )

    new_forecasts = live_example(texas, national)
    lines.extend([
        "",
        "## 실측치 공개 전에 기록한 텍사스 예측",
        "",
        "2026년 11월 12일 한국시간에 11월 10일 발표된 전국·텍사스 소매가를 확인해 "
        "11월 16일 텍사스 일반 휘발유 가격을 예측했다. 직전 관측값은 3.408달러/갤런이다.",
        "",
        *[f"- {name} 모형은 갤런당 {price:.3f}달러를 예측했다." for name, price in new_forecasts.items()],
        "",
        "당시 목표일의 실측치는 미국 현지 11월 17일에 공개될 예정이었다. 위 예측값은 실측치 공개 전에 저장한 기록이다.",
        "",
        f"[EIA 전국 소매가격]({NATIONAL_SOURCE}) · [EIA 텍사스 소매가격]({TEXAS_SOURCE}) · "
        "[EIA 소매가격 공개 일정](https://www.eia.gov/petroleum/gasdiesel/notice.php?fs=e&s=cl)",
        "",
    ])
    report = "\n".join(lines)
    (OUTPUT / "retail_release_forecast.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
