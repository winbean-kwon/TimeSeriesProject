# 소매–선물 마진 편차를 이용한 휘발유 가격 예측

미국 휘발유 소매가를 1주 앞서 예측할 때, 소매가와 RBOB 선물의 마진이 최근 52주 평균에서 얼마나 벗어났는지를 ARIMA에 추가한 분석입니다. 전국과 9개 주, 2개 EIA 권역(12개 계열)을 같은 방식으로 백테스트했고, 2026-10-19 목표 주부터는 사전 등록한 모형으로 실시간 예측을 기록하고 있습니다.

## 폴더 구성

| 폴더 | 내용 |
| --- | --- |
| `analysis/` | 분석 스크립트 |
| `notebooks/` | 제안서·중간발표 단계 노트북 |
| `data/raw/` | FRED·EIA 원자료, 주별 소매가, Yahoo 선물 스냅샷 |
| `data/realtime/` | 실시간 예측에 쓴 날짜별 자료 스냅샷 |
| `outputs/` | 노트북·스크립트별 결과 (`final/`이 최종발표용) |
| `docs/` | 사전 등록 문서와 분석 정리 |

## 실행

Python 3.11에서 확인했습니다. 이 폴더(`contributions/seungbin/`)에서 실행합니다.

```bash
python -m pip install -r requirements.txt
python analysis/realtime_forecast.py --offline --check   # 저장된 최신 스냅샷으로 재현 확인
python analysis/realtime_forecast.py                      # 매주 월요일 EIA 공개 후 실행
```

`--check`는 2026-10-05 → 10-12 주의 예측을 노트북 결과와 비교합니다. `forecast_log.csv`는 추가만 하고 기존 행은 다시 계산하지 않습니다.

최종발표 분석은 아래 순서로 실행합니다. 앞 단계의 출력을 다음 단계가 읽습니다.

```bash
python analysis/final_analysis.py
python analysis/coverage_check.py --run
python analysis/final_extras.py
python analysis/structural_break.py
python analysis/final_experiments.py
python analysis/feedback_followup.py --run
```

노트북은 `notebooks/`에서 열어도 상위 폴더를 기준으로 경로를 찾습니다. 실행 순서는 `improved_forecast` → `midterm_eda`입니다(`midterm_eda`가 앞의 결과를 읽음).

## 모형

| 이름 | 추가 변수 | 비고 |
| --- | --- | --- |
| M0 | 없음 (ARIMA(1,1,0)) | 기준 |
| M1 | Brent 상승·하락 분리(시차 0–3) + 마진 상·하 | 제안서 단계 모형 |
| M2 | Brent 상승·하락 + 현물 마진 편차 | 현물은 약 1주 늦게 공개됨 |
| M3 | Brent 선물 상승·하락 + 선물 마진 편차 | 11-12 추가 |
| M4 | 선물 마진 편차만 | 11-12 추가, 주 모형 |
| M5 | 선물 마진 편차 + 이번 주 전국 변화 | 11-25 추가, 플로리다·텍사스 |
| M6 | 이번 주 전국 변화만 | 11-25 추가, 플로리다·텍사스 |

모든 모형은 매주 확장 창으로 다시 추정합니다. 기간은 2015–19 모형 선택, 2020–26 평가, 2026-10-19 이후 실시간입니다. 지용의 A–D와는 A ≈ M0, B ≈ M6, C ≈ M4, D ≈ M5로 대응하지만, 추정법(SARIMAX와 AR(1) 오차 회귀)과 표본이 조금 달라 숫자가 정확히 같지는 않습니다.

## 스크립트

| 파일 | 내용 |
| --- | --- |
| `realtime_forecast.py` | 사전 등록 모형의 실시간 예측과 평가. 다른 스크립트가 특징 생성과 추정을 여기서 가져다 씁니다. |
| `futures_realtime.py` | 현물 공개 지연을 반영하면 개선이 남는지, 선물로 바꾸면 어떤지 |
| `futures_regional.py` | M3·M4의 12개 계열 백테스트 |
| `futures_state_combo.py` | 플로리다·텍사스 M5·M6 백테스트 |
| `proposal_baselines.py` | 이동평균, Holt, 푸리에 계절항 ARIMA |
| `tax_adjusted.py` | 플로리다 유류세 면제(2022-10)를 미리 알려진 입력으로 처리 |
| `west_wholesale.py` | 서부 지역 마진을 LA 도매가로 계산 |
| `final_analysis.py` | 플로리다·텍사스 원인 분석, 1–4주 지평선 |
| `structural_break.py` | 되돌림 계수의 구조 변화 검정(sup-Wald) |
| `coverage_check.py` | 80% 예측구간 포함률, EWMA 폭 조정 |
| `final_extras.py` | 발표용 표(SARIMAX 통일), Winkler 점수, 현물–선물 가격차 |
| `final_experiments.py` | E1 모형 결합, E2 4주 예산, E3 지역 선택 규칙 |
| `feedback_followup.py` | 중간발표 피드백 후속: Brent 급등 주 검정, 충격 구간 제외 재평가 |

## 문서

- [사전 등록과 변경 기록](docs/PREREGISTRATION.md)
- [중간발표 후 추가 EDA](docs/추가EDA_정리.md)
- [최종발표 추가 분석](docs/최종_추가분석.md)
