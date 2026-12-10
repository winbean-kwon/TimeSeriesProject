# 분석 코드 안내

분석은 Brent 상승·하락 비교에서 시작해 전국 소매가격 변화와 RBOB 가격차를 활용한 지역별 예측, 연료비 예산 평가로 이어졌습니다. 입력 데이터에는 팀 공통 자료가 포함되어 있습니다.

코드 경로는 `analysis/` 기준입니다. 별도 표시가 없으면 결과는 `outputs/final_analysis/`에 저장됩니다.

| 코드 | 분석 내용 | 주요 결과 |
| --- | --- | --- |
| `prepare_eda.py`, `state_eda.py` | 결측값과 정상성, 시차와 계절성, 지역별 상관관계를 확인 | `outputs/eda/` |
| `matched_brent_forecast*.ipynb`, `intermediate_feedback.py` | 대칭·비대칭 Brent 예측과 충격 구간 비교 | `outputs/matched_brent*/`, `outputs/intermediate_feedback/forecast_scores.csv` |
| `forecast_margin_followup.py`, `margin_robustness.py` | 현물 가격차의 예측력과 공표 지연, 평균 기간과 시장 충격에 따른 차이 비교 | `outputs/intermediate_feedback/margin_*.csv` |
| `multihorizon_brent.py`, `exogenous_hypotheses.py` | 1~4주 직접 예측, 도매 현물과 재고 변수 | `outputs/intermediate_feedback/` |
| `retail_release_forecast.py`, `state_supply_forecast.py` | 전국 가격 변화와 공급 지표가 지역 예측에 주는 정보 비교 | `outputs/intermediate_feedback/` |
| `forecast_as_of_20261112.py` | 11월 12일 확인된 정보로 계산한 사전 예측 | `outputs/intermediate_feedback/live_forecast_2026-11-12.md` |
| `final_state_forecast.py` | 플로리다·텍사스 A–D 비교와 세금, 학습 기간, 52주 평균 정의에 따른 차이 확인 | `state_forecast_metrics.csv`, `paired_state_comparisons.csv`, `weekly_state_forecasts.csv`, `live_forecast_scores.csv` |
| `final_regional_forecast.py` | 9개 주·2개 EIA 지역으로 확장 | `regional_forecast_summary.csv`, `regional_weekly_forecasts.csv` |
| `retail_signal_followup.py` | 다른 주·지역의 가격 변화와 최근 4주 이력을 활용하고, 사건·극단값을 제외해 비교 | `retail_signal_followup_*.csv` |
| `alternative_retail_models.py` | 학습 기간을 누적하거나 최근 3년·5년으로 제한한 OLS·Huber 회귀 비교 | `alternative_retail_*.csv` |
| `ml_signal_comparison.py` | 같은 설명 변수를 사용한 OLS·Ridge·부스팅 비교 | `ml_signal_*.csv` |
| `brent_rbob_matched_test.py` | 78주와 이후 92주에서 Brent·RBOB SARIMAX 비교 | `brent_rbob_matched_*.csv` |
| `price_direction_evaluation.py` | 예측한 가격 변화폭으로 실제 상승 주를 얼마나 잘 구분하는지 평가 | `price_direction_metrics.csv`, `price_direction_roc_pr.png` |
| `fuel_budget_backtest.py`, `four_week_budget_baseline.py` | 주 1만 갤런의 예산 오차와 별도 4주 직접 예측 | `fuel_budget_backtest.csv`, `four_week_budget_baseline_*.csv` |

`forecast_margin_followup.py`의 `forecast()`와 `predict_ar_errors()`는 여러 분석에서 공유합니다. 기본 비교에서는 AR(1) 오차를 둔 회귀 모형을 조건부 최소제곱으로 추정했습니다. Brent 보조 분석에서 사용한 statsmodels SARIMAX와는 추정법이 다릅니다.

가격 예측 오차는 RMSE·MAE로, 상승 주를 구분하는 성능은 ROC-AUC·AP로, 예산 오차는 달러로 평가합니다. 4주 예산 실험의 A–D에는 월 더미와 소매가격 시차가 들어가므로 1주 예측에서 비교한 A–D와 구분해야 합니다.

변수 정의와 수치 해석은 [분석 결과](../outputs/final_analysis/final_analysis.md), 자료의 공개 시점과 분석상 한계는 [데이터 설명](DATA.md)에 있습니다.
