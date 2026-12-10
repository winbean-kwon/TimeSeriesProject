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

### Documentation

- [Analysis and results](contributions/jiyong/outputs/final_analysis/final_analysis.md)
- [Code guide](contributions/jiyong/docs/CONTRIBUTION.md)
- [Data sources](contributions/jiyong/docs/DATA.md)
- [Validation record](contributions/jiyong/docs/VALIDATION.md)
- [Integration notes](contributions/jiyong/docs/MERGE_GUIDE.md)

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

### 분석 문서

- [분석 결과](contributions/jiyong/outputs/final_analysis/final_analysis.md)
- [코드 안내](contributions/jiyong/docs/CONTRIBUTION.md)
- [데이터 출처](contributions/jiyong/docs/DATA.md)
- [검증 기록](contributions/jiyong/docs/VALIDATION.md)
- [코드 통합 시 참고사항](contributions/jiyong/docs/MERGE_GUIDE.md)
