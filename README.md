# U.S. Gasoline Price Forecasting

[English](#english) | [한국어](#한국어)

## English

This project forecasts next week's U.S. regular gasoline prices. It compares forecasts based on price history with models that also use national retail price changes and the gap between retail and RBOB futures prices.

The code, two Brent forecasting notebooks, data snapshots, and results are in [contributions/jiyong/](contributions/jiyong/). The input archives include data shared by the team.

### Run

Python 3.11 or later is required. The code was run with Python 3.13.9 and the package versions listed in `requirements-lock.txt`.

From the repository root:

```bash
python -m pip install -r contributions/jiyong/requirements-lock.txt
python contributions/jiyong/run_analysis.py --check
python contributions/jiyong/run_analysis.py --stage final
```

To evaluate price increases and weekly budgets using the saved forecasts, run the following command. The national A and C models are fitted again during this step.

```bash
python contributions/jiyong/run_analysis.py --stage evaluation
```

Instructions for other analysis stages and the notebooks are in the [analysis README](contributions/jiyong/README.md).

### Models and evaluation

The regional comparison uses four models: price history (A), history plus national retail change (B), history plus RBOB spread deviation (C), and both signals (D). The spread deviation is measured against its average over the preceding 52 weeks, excluding the current week.

- Validation/reference: 2015–2019.
- Main backtest: January 6, 2020–October 5, 2026, 353 target weeks.
- Recent retrospective comparison: October 12–November 16, 2026, six weeks.

The analysis uses saved data snapshots and does not reconstruct the data revisions available on each historical release date. The budget and supplementary Brent experiments use different model specifications, which are described in their reports.

### Exogenous political variables

A separate analysis tests whether news-based political indices improve next week's forecast: the Economic Policy Uncertainty index (EPU) and the Geopolitical Risk index (GPR, including its threats and acts components). The indices are averaged by Monday–Sunday week and converted to log changes. Only the last complete week before the forecast origin is used.

- **Simple model comparison (2020–2024).** Benchmarks, ARIMA, SARIMAX with Brent, EPU and GPR, and LSTM/GRU models on a 78-week test period. Exogenous variables are standardized with training-sample statistics only. SARIMAX models are re-estimated every 4 weeks, while the neural networks are trained once on the training sample, so the families do not share one retraining protocol. Lagged Brent was the only useful exogenous variable. EPU and GPR left RMSE essentially unchanged.
- **Political indices on top of the RBOB spread model.** The indices were added to a separately rebuilt national model C on the same 353 target weeks as the main backtest. No version changed RMSE by more than 0.6% or was statistically significant. The result held in 2020–2024, in 2025–2026, and in weeks with large political shocks. Because model C was rebuilt with its own data snapshot (RMSE 5.41¢ vs. about 5.80¢ in the main comparison), its figures should not be compared directly with the results above.

Diebold–Mariano tests use a Newey–West (HAC) standard error with 4 lags, as in the rest of the project.

EPU and GPR did not show measurable incremental forecasting value in these comparisons. This is consistent with information being reflected in market prices, but the analysis does not identify that transmission mechanism.

| File | Contents |
| --- | --- |
| [analysis/rbob_politics.py](contributions/sam/analysis/rbob_politics.py) | Backtest of model C with and without EPU/GPR, with Diebold–Mariano tests and block-bootstrap intervals |
| [notebooks/TimeSeries.ipynb](contributions/sam/notebooks/TimeSeries.ipynb) | Simple model comparison (26 models). Runs locally with the files in `data/raw/`, or on Google Colab |
| [docs/report.md](contributions/sam/docs/report.md) | Method, results tables, and robustness checks |
| [outputs/results.txt](contributions/sam/outputs/results.txt) | Printed result tables from the script |
| [outputs/errors_by_week.csv](contributions/sam/outputs/errors_by_week.csv) | One-week-ahead forecast errors for each target week and model |
| [outputs/notebook_model_comparison.csv](contributions/sam/outputs/notebook_model_comparison.csv) | Final 26-model table from the notebook |
| [analysis/notebook_scaling_check.py](contributions/sam/analysis/notebook_scaling_check.py) | Compares the notebook's SARIMAX results under full-sample and training-only scaling |
| [data/raw/](contributions/sam/data/raw/) | Gasoline, Brent and EPU series from FRED, weekly RBOB closes, and the daily GPR file |

To run it from the repository root:

```bash
python -m pip install -r contributions/sam/requirements.txt
python contributions/sam/analysis/rbob_politics.py
```

### Documentation

- [Analysis and results](contributions/jiyong/outputs/final_analysis/final_analysis.md)
- [Code guide](contributions/jiyong/docs/CONTRIBUTION.md)
- [Data sources](contributions/jiyong/docs/DATA.md)
- [Validation record](contributions/jiyong/docs/VALIDATION.md)
- [Integration notes](contributions/jiyong/docs/MERGE_GUIDE.md)
- [Political variables analysis](contributions/sam/docs/report.md)

## 한국어

미국 일반 휘발유의 다음 주 가격을 예측하는 프로젝트입니다. 과거 가격만 사용하는 모형에 전국 소매가격 변화와 소매가격·RBOB 선물 가격차를 추가해 예측 성능을 비교했습니다.

[contributions/jiyong/](contributions/jiyong/)에 Python 코드, Brent 예측 노트북 2개, 입력 데이터와 분석 결과를 정리했습니다. 입력 ZIP에는 팀에서 공유한 데이터가 포함되어 있습니다.

### 실행

Python 3.11 이상이 필요합니다. Python 3.13.9와 `requirements-lock.txt`의 패키지 버전에서 실행을 확인했습니다.

저장소 최상위 폴더에서 실행합니다.

```bash
python -m pip install -r contributions/jiyong/requirements-lock.txt
python contributions/jiyong/run_analysis.py --check
python contributions/jiyong/run_analysis.py --stage final
```

저장된 예측값으로 가격 상승 판별과 주간 예산 결과를 다시 계산하려면 다음 명령을 실행합니다. 이 과정에서 전국 A·C 모형은 다시 추정합니다.

```bash
python contributions/jiyong/run_analysis.py --stage evaluation
```

다른 실행 단계와 노트북 사용법은 [분석 README](contributions/jiyong/README.md)에 있습니다.

### 모형과 평가 기간

지역별 분석에서는 과거 가격만 사용하는 A, 전국 소매가격 변화를 추가한 B, RBOB 가격차 편차를 추가한 C, 두 변수를 모두 추가한 D를 비교했습니다. 가격차 편차는 당주의 가격차에서 당주를 제외한 직전 52주 평균을 뺀 값입니다.

- 검증 참고 기간: 2015~2019년
- 주요 백테스트: 2020년 1월 6일~2026년 10월 5일, 공통 353주
- 최근 사후 비교: 2026년 10월 12일~11월 16일, 6주

분석에는 당시 저장한 데이터 스냅샷을 사용했으며, 과거 발표일별 자료 개정 이력까지 복원하지는 않았습니다. 예산 실험과 Brent 보조 분석은 모형 구성이 달라 각 문서에서 따로 설명했습니다.

### 정치 관련 외생변수 분석

뉴스 기반 정치 지수가 다음 주 예측을 개선하는지 따로 검증했습니다. 사용한 지수는 경제정책 불확실성 지수(EPU)와 지정학적 위험 지수(GPR, 위협·행위 구성요소 포함)입니다. 두 지수는 월~일 주 단위로 평균해 로그 변화로 바꾸었고, 예측 시점 직전의 완결된 주 값만 사용했습니다.

- **단순 모형 비교(2020~2024년).** 벤치마크, ARIMA, Brent·EPU·GPR을 넣은 SARIMAX, LSTM/GRU를 78주 시험 기간에서 비교했습니다. 외생변수는 학습 구간의 평균·표준편차로만 표준화했습니다. SARIMAX는 4주마다 계수를 다시 추정하고 신경망은 학습 구간에서 한 번만 학습하므로, 모형군별 재학습 방식은 같지 않습니다. 유용한 외생변수는 시차 Brent뿐이었고, EPU와 GPR은 RMSE를 거의 바꾸지 못했습니다.
- **RBOB 가격차 모형에 정치 지수 추가.** 주요 백테스트와 같은 353주에서 별도로 재구현한 전국 C 모형에 지수를 추가했습니다. 어떤 조합도 RMSE를 0.6% 넘게 바꾸지 않았고 통계적으로 유의하지 않았습니다. 2020~2024년, 2025~2026년, 정치적 충격이 큰 주에서도 결과는 같았습니다. 이 C 모형은 별도 데이터 스냅숏으로 다시 만든 것이므로(RMSE 5.41¢, 본문 비교는 약 5.80¢) 위의 결과와 수치를 직접 비교하지 않습니다.

Diebold–Mariano 검정은 프로젝트의 다른 비교와 같이 Newey–West(HAC) 4시차 표준오차를 사용했습니다.

이번 비교에서 EPU와 GPR의 추가 예측력은 확인되지 않았다. 시장가격에 정보가 반영된다는 설명과 부합할 수 있지만, 이 분석으로 그 전달 경로를 식별한 것은 아니다.

| 파일 | 내용 |
| --- | --- |
| [analysis/rbob_politics.py](contributions/sam/analysis/rbob_politics.py) | EPU/GPR 포함·제외 C 모형 백테스트, Diebold–Mariano 검정과 블록 부트스트랩 구간 |
| [notebooks/TimeSeries.ipynb](contributions/sam/notebooks/TimeSeries.ipynb) | 단순 모형 비교(26개 모형). `data/raw/` 파일로 로컬에서 실행하거나 Google Colab에서 실행 |
| [docs/report.md](contributions/sam/docs/report.md) | 방법, 결과표, 강건성 점검 |
| [outputs/results.txt](contributions/sam/outputs/results.txt) | 스크립트가 출력한 결과표 |
| [outputs/errors_by_week.csv](contributions/sam/outputs/errors_by_week.csv) | 목표 주차·모형별 1주 후 예측 오차 |
| [outputs/notebook_model_comparison.csv](contributions/sam/outputs/notebook_model_comparison.csv) | 노트북의 최종 26개 모형 결과표 |
| [analysis/notebook_scaling_check.py](contributions/sam/analysis/notebook_scaling_check.py) | 전체 표본 표준화와 학습 구간 표준화의 SARIMAX 결과 비교 |
| [data/raw/](contributions/sam/data/raw/) | FRED 휘발유·Brent·EPU 계열, 주별 RBOB 종가, 일별 GPR 파일 |

저장소 최상위 폴더에서 실행합니다.

```bash
python -m pip install -r contributions/sam/requirements.txt
python contributions/sam/analysis/rbob_politics.py
```

### 분석 문서

- [분석 결과](contributions/jiyong/outputs/final_analysis/final_analysis.md)
- [코드 안내](contributions/jiyong/docs/CONTRIBUTION.md)
- [데이터 출처](contributions/jiyong/docs/DATA.md)
- [검증 기록](contributions/jiyong/docs/VALIDATION.md)
- [코드 통합 시 참고사항](contributions/jiyong/docs/MERGE_GUIDE.md)
- [정치 관련 외생변수 분석](contributions/sam/docs/report.md)
