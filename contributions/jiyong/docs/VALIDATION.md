# 분석 결과 재현 확인

## 2026-12-08: 결과 재현

Python 3.13.9와 `requirements-lock.txt`의 패키지 버전을 사용했습니다. 기존 출력이 없는 별도 작업 폴더에서 `--stage final`과 `--stage eda`를 실행했습니다.

최종 결과 CSV 20개와 EDA CSV 6개의 행과 열의 구성, 문자열, 결측값 위치를 비교했습니다. 수치 비교는 `rtol=1e-8`, `atol=1e-9`를 적용했으며 모두 통과했습니다. 최종 그림 2개와 Python 구문, 노트북의 JSON 형식, 입력 ZIP도 확인했습니다.

| 최종 결과 파일 | 행 수 | 수치의 최대 절대 차이 |
| --- | ---: | ---: |
| `alternative_retail_model_scores.csv` | 105 | 6.55e-14 |
| `alternative_retail_weekly_forecasts.csv` | 1860 | 2.66e-15 |
| `brent_rbob_matched_comparisons.csv` | 10 | 0 |
| `brent_rbob_matched_forecasts.csv` | 170 | 0 |
| `brent_rbob_matched_scores.csv` | 8 | 0 |
| `four_week_budget_baseline_forecasts.csv` | 1240 | 5.82e-11 |
| `four_week_budget_baseline_scores.csv` | 50 | 4.55e-12 |
| `fuel_budget_backtest.csv` | 80 | 0 |
| `live_forecast_scores.csv` | 11 | 0 |
| `ml_signal_comparisons.csv` | 840 | 0 |
| `ml_signal_scores.csv` | 690 | 0 |
| `ml_signal_weekly_forecasts.csv` | 7440 | 0 |
| `paired_state_comparisons.csv` | 315 | 0 |
| `price_direction_metrics.csv` | 816 | 0 |
| `regional_forecast_summary.csv` | 55 | 0 |
| `regional_weekly_forecasts.csv` | 6820 | 0 |
| `retail_signal_followup_correlations.csv` | 72 | 1.67e-16 |
| `retail_signal_followup_metrics.csv` | 104 | 3.78e-08 |
| `state_forecast_metrics.csv` | 252 | 0 |
| `weekly_state_forecasts.csv` | 4340 | 0 |

이 점검에서는 Brent 노트북의 전체 셀과 중간 분석 전체를 다시 실행하지 않았으며, 새 가상환경에서 패키지를 재설치하지도 않았습니다.

## 결과 확인에 사용한 주요 수치

- 353주 C → D RMSE 감소율: Florida 2.9132%, Texas 1.2142%
- 전국 A/C ROC-AUC: 0.7433 / 0.8090
- 전국 A/C AP: 0.7134 / 0.7994
- Florida C/D ROC-AUC: 0.7663 / 0.8020
- Texas C/D ROC-AUC: 0.7421 / 0.7582

## 2026-12-10: 문서·주석 정리 점검

Python 파일 20개는 주석과 설명 문자열을 제외한 구문 트리가 기존 코드와 동일했습니다. 입력 데이터, 결과 CSV와 그림, 노트북, 패키지 목록에 해당하는 61개 파일은 수정 전후의 SHA-256이 같았습니다.

`--check`와 `--list`를 확인하고, 별도 작업 폴더에서 `--stage evaluation`을 실행했습니다. `price_direction_metrics.csv` 816행과 `fuel_budget_backtest.csv` 80행은 기존 저장 결과와 값이 모두 일치했습니다.
전체 모형의 재실행 결과는 12월 8일 기록에 정리했습니다. 12월 10일에는 전국 A·C 모형을 다시 추정하고, 가격 상승 판별과 주간 예산 평가를 실행했습니다.

## 2026-12-13: 제출 전 재현 확인과 영문 그래프 추가

GitHub `main`의 `a887ef7`을 별도 폴더에 풀어 `--stage final`의 분석 9개를 모두 실행했습니다. 최종 결과 CSV 20개 중 14개는 기존 파일과 바이트까지 같았고, 6개는 `rtol=1e-7`, `atol=1e-8` 안에서 수치가 같았습니다. 결과 Markdown도 기존 파일과 같았습니다. `--stage all --check`는 통과했으며, 이 날짜에 중간 분석과 노트북 전체를 다시 실행한 것은 아닙니다.

`analysis/presentation_figures_en.py`와 `outputs/presentation_en/`를 추가했습니다. 영문 그래프 8종의 PNG·SVG를 재생성하고, 나머지 7개 주의 중앙값과 구조 변화 곡선의 최댓값을 저장된 결과와 대조했습니다. 그래프 설명과 페이지 대응은 해당 출력 폴더의 README에 있습니다. 승빈의 분석 코드와 원본 결과는 수정하지 않았습니다.

`brent_rbob_matched_test.py`의 설명문을 수정한 뒤 남아 있던 해시 불일치를 바로잡고, 추가한 그래프와 생성 코드를 포함해 `MANIFEST.json`을 갱신했습니다.
