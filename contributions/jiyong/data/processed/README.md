# 전처리 데이터 정의

`gas_brent_weekly_preprocessed.csv`는 월요일 휘발유 관측일을 기준으로 만든 주별 데이터다.

- `date`: 예측 원점이 되는 휘발유 관측일 `t`.
- `gas_price`: `t`의 미국 일반 휘발유 소매가격, 달러/갤런.
- `target_gas_price_t_plus_1`: 다음 월요일의 휘발유 가격.
- `naive_forecast_t_plus_1`: 변화 없음 기준예측. 값은 `gas_price`와 같다.
- `gas_change`: 전주 대비 휘발유 가격 변화.
- `target_gas_change_t_plus_1`: 다음 주 휘발유 가격 변화.
- `brent_prev_week_*`: `t-7일`부터 `t-1일`까지 실제로 관측된 브렌트유의 평균, 중앙값, 최초값, 최종값, 최솟값, 최댓값, 표준편차, 관측일 수.
- `brent_change`: 직전 주 평균 브렌트유 가격의 전주 대비 변화.
- `brent_change_pos`: `max(brent_change, 0)`.
- `brent_change_neg`: `min(brent_change, 0)`이며 하락 시 음수다.
- `*_lag_1`부터 `*_lag_4`: 각 변수의 추가 주별 시차.
- `year`, `month`, `iso_week`, `week_sin`, `week_cos`: 계절 및 달력 변수.

브렌트유 휴일 결측은 0이나 직전값으로 대체하지 않았다. `2000-01-03`은 브렌트유 자료 시작 전이고, `2002-02-18`은 직전 주의 브렌트유 값이 모두 결측이므로 주간 집계값이 없다. 모델별 공통 평가 표본을 만들 때 이 행과 시차 생성으로 생긴 초기 결측을 명시적으로 제거해야 한다.
