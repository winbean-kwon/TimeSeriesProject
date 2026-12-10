# U.S. Gasoline Price Forecasting

[English](#english) | [한국어](#한국어)

## English

Weekly U.S. regular gasoline price forecasts using price history, national retail changes, and the retail–RBOB futures spread.

The analysis is in [contributions/jiyong/](contributions/jiyong/). It includes Python scripts, two Brent notebooks, input snapshots, and saved results. Input archives contain shared team data.

### Run

Python 3.11 or later is required. The analysis was checked with Python 3.13.9 and the versions in `requirements-lock.txt`.

From the repository root:

```bash
python -m pip install -r contributions/jiyong/requirements-lock.txt
python contributions/jiyong/run_analysis.py --check
python contributions/jiyong/run_analysis.py --stage final
```

To recalculate ROC/PR and weekly budget results using the saved forecasts:

```bash
python contributions/jiyong/run_analysis.py --stage evaluation
```

Other stages and notebook instructions are in the [analysis README](contributions/jiyong/README.md).

### Models and evaluation

The regional comparison uses four models: price history (A), history plus national retail change (B), history plus RBOB spread deviation (C), and both signals (D). The spread reference is the preceding 52 weeks, excluding the forecast origin.

- Validation/reference: 2015–2019.
- Main backtest: January 6, 2020–October 5, 2026, 353 target weeks.
- Recent retrospective comparison: October 12–November 16, 2026, six weeks.

Data are fixed snapshots. The main historical results do not reconstruct data revisions available at each original release date. Budget and auxiliary Brent experiments use separately documented specifications.

### Documentation

- [Analysis and results](contributions/jiyong/outputs/final_analysis/final_analysis.md)
- [Code guide](contributions/jiyong/docs/CONTRIBUTION.md)
- [Data sources](contributions/jiyong/docs/DATA.md)
- [Validation record](contributions/jiyong/docs/VALIDATION.md)
- [Integration notes](contributions/jiyong/docs/MERGE_GUIDE.md)

## 한국어

가격 이력, 전국 소매가격 변화, 소매가격과 RBOB 선물의 가격차를 이용해 미국 일반 휘발유의 주간 가격을 예측합니다.

분석은 [contributions/jiyong/](contributions/jiyong/)에 있습니다. Python 코드, Brent 노트북 2개, 입력 데이터와 결과 파일을 포함합니다. 입력 ZIP에는 팀 공통 자료가 들어 있습니다.

### 실행

Python 3.11 이상이 필요합니다. Python 3.13.9와 `requirements-lock.txt`의 패키지 버전에서 실행을 확인했습니다.

저장소 최상위 폴더에서 실행합니다.

```bash
python -m pip install -r contributions/jiyong/requirements-lock.txt
python contributions/jiyong/run_analysis.py --check
python contributions/jiyong/run_analysis.py --stage final
```

저장된 예측값으로 ROC·PR과 주간 예산 결과를 다시 계산하려면 다음을 실행합니다.

```bash
python contributions/jiyong/run_analysis.py --stage evaluation
```

다른 실행 단계와 노트북 사용법은 [분석 README](contributions/jiyong/README.md)에 있습니다.

### 모형과 평가 기간

지역별 비교는 가격 이력(A), 이력에 전국 소매가격 변화를 추가한 모형(B), RBOB 가격차 편차를 추가한 모형(C), 두 변수를 함께 사용한 모형(D)으로 구성됩니다. 가격차의 기준 평균은 예측 원점을 제외한 직전 52주입니다.

- 검증·참고 구간: 2015~2019년
- 주 백테스트: 2020년 1월 6일~2026년 10월 5일, 공통 353주
- 최근 사후 비교: 2026년 10월 12일~11월 16일, 6주

분석에는 고정된 데이터 스냅샷을 사용합니다. 주 백테스트는 과거 발표일별 자료 개정 이력까지 재구성한 결과는 아닙니다. 예산 실험과 Brent 보조 비교의 사양은 각 분석 문서에 별도로 설명했습니다.

### 분석 문서

- [분석 결과](contributions/jiyong/outputs/final_analysis/final_analysis.md)
- [코드 안내](contributions/jiyong/docs/CONTRIBUTION.md)
- [데이터 출처](contributions/jiyong/docs/DATA.md)
- [검증 기록](contributions/jiyong/docs/VALIDATION.md)
- [코드 통합 시 참고사항](contributions/jiyong/docs/MERGE_GUIDE.md)
