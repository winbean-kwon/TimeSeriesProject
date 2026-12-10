# 주별 전처리 데이터의 변수

`gas_brent_weekly_preprocessed.csv`는 매주 월요일의 휘발유 가격 관측일을 기준으로 정리한 데이터다.

- `date`: 예측 원점이 되는 휘발유 관측일 `t`.
- `gas_price`: `t`의 미국 일반 휘발유 소매가격, 달러/갤런.
- `target_gas_price_t_plus_1`: 다음 월요일의 휘발유 가격.
- `naive_forecast_t_plus_1`: 이번 주 가격을 다음 주에도 그대로 적용한 기준 예측값. `gas_price`와 같다.
- `gas_change`: 전주 대비 휘발유 가격 변화.
- `target_gas_change_t_plus_1`: 다음 주 휘발유 가격 변화.
- `brent_prev_week_*`: `t-7일`부터 `t-1일`까지 실제로 관측된 브렌트유의 평균, 중앙값, 최초값, 최종값, 최솟값, 최댓값, 표준편차, 관측일 수.
- `brent_change`: 직전 주 평균 브렌트유 가격의 전주 대비 변화.
- `brent_change_pos`: `max(brent_change, 0)`.
- `brent_change_neg`: `min(brent_change, 0)`이며 하락 시 음수다.
- `*_lag_1`부터 `*_lag_4`: 각 변수의 1~4주 전 값.
- `year`, `month`, `iso_week`, `week_sin`, `week_cos`: 계절 및 달력 변수.

휴일 등으로 빠진 브렌트유 관측값은 0이나 직전 값으로 채우지 않았다. `2000-01-03`은 브렌트유 자료 시작 전이고, `2002-02-18`은 직전 주의 브렌트유 값이 모두 결측이므로 주간 집계값이 없다. 모형을 같은 표본에서 비교할 때는 이 두 주와 시차 변수를 만들면서 값이 빠진 초기 주차를 제외해야 한다.
