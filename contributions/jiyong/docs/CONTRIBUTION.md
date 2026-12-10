# 분석 코드 안내

분석은 Brent 상승·하락 비교에서 시작해 전국 소매가격 신호, RBOB 가격차, 지역별 예측, 예산 평가로 이어집니다. 입력 데이터에는 팀 공통 자료가 포함되어 있습니다.

코드 경로는 `analysis/` 기준입니다. 별도 표시가 없으면 결과는 `outputs/final_analysis/`에 저장됩니다.

| 코드 | 분석 내용 | 주요 결과 |
| --- | --- | --- |
| `prepare_eda.py`, `state_eda.py` | 결측·정상성·시차·계절성, 지역별 단순·부분 상관 | `outputs/eda/` |
| `matched_brent_forecast*.ipynb`, `intermediate_feedback.py` | 대칭·비대칭 Brent 예측과 충격 구간 비교 | `outputs/matched_brent*/`, `outputs/intermediate_feedback/forecast_scores.csv` |
| `forecast_margin_followup.py`, `margin_robustness.py` | 현물 가격차와 공표 지연, 평균창·충격 민감도 | `outputs/intermediate_feedback/margin_*.csv` |
| `multihorizon_brent.py`, `exogenous_hypotheses.py` | 1~4주 직접 예측, 도매 현물과 재고 변수 | `outputs/intermediate_feedback/` |
| `retail_release_forecast.py`, `state_supply_forecast.py` | 전국 변화의 지역 예측 기여, 공급 변수 | `outputs/intermediate_feedback/` |
| `forecast_as_of_20261112.py` | 11월 12일 확인된 정보로 계산한 사전 예측 | `outputs/intermediate_feedback/live_forecast_2026-11-12.md` |
| `final_state_forecast.py` | FL·TX의 A–D 비교와 세금·학습 이력·52주 정의 민감도 | `state_forecast_metrics.csv`, `paired_state_comparisons.csv`, `weekly_state_forecasts.csv`, `live_forecast_scores.csv` |
| `final_regional_forecast.py` | 9개 주·2개 EIA 지역으로 확장 | `regional_forecast_summary.csv`, `regional_weekly_forecasts.csv` |
| `retail_signal_followup.py` | 타주 평균·다른 지역 신호, 4주 이력, 사건·극단값 제외 | `retail_signal_followup_*.csv` |
| `alternative_retail_models.py` | 확장창·3년·5년 학습창과 직접 OLS·Huber | `alternative_retail_*.csv` |
| `ml_signal_comparison.py` | 같은 신호를 이용한 OLS·Ridge·부스팅 | `ml_signal_*.csv` |
| `brent_rbob_matched_test.py` | 78주와 이후 92주에서 Brent·RBOB SARIMAX 비교 | `brent_rbob_matched_*.csv` |
| `price_direction_evaluation.py` | 예측 변화폭으로 상승 주 판별 | `price_direction_metrics.csv`, `price_direction_roc_pr.png` |
| `fuel_budget_backtest.py`, `four_week_budget_baseline.py` | 주 1만 갤런의 예산 오차와 별도 4주 직접 예측 | `fuel_budget_backtest.csv`, `four_week_budget_baseline_*.csv` |

`forecast_margin_followup.py`의 `forecast()`와 `predict_ar_errors()`는 여러 분석에서 공유합니다. 주 비교는 조건부 최소제곱 AR(1) 오차 회귀이며, Brent 보조 비교의 statsmodels SARIMAX와 추정법이 다릅니다.

가격 오차(RMSE·MAE), 상승 순위 판별(ROC-AUC·AP), 예산 오차는 별도로 평가합니다. 4주 예산 실험의 A–D에는 월 더미와 소매가격 시차가 들어가므로 1주 주 비교의 A–D와 구분해야 합니다.

변수 정의와 수치 해석은 [분석 결과](../outputs/final_analysis/final_analysis.md), 공개 시점과 자료 한계는 [데이터 설명](DATA.md)에 있습니다.
