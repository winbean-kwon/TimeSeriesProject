# 미국 휘발유 가격 예측

미국 일반 휘발유의 다음 주 소매가격을 예측하는 분석입니다. 과거 가격만 사용하는 기준 모형에 전국 소매가격 변화와 RBOB 휘발유 선물 관련 변수를 추가해 예측 오차를 비교했습니다. 플로리다와 텍사스를 중심으로 분석한 뒤, 9개 주와 2개 EIA 지역으로 범위를 넓혔습니다.

## 실행 방법

Python 3.11 이상이 필요하며, 실행을 확인한 버전은 3.13.9입니다. 터미널에서 이 README가 있는 `contributions/jiyong/` 폴더로 이동한 뒤 다음 명령을 실행합니다.

```bash
python -m pip install -r requirements-lock.txt
python run_analysis.py --check
python run_analysis.py --stage final
```

첫 번째 명령은 필요한 패키지를 설치하고, 두 번째 명령은 입력 파일과 실행 환경을 확인합니다. 마지막 명령은 최종 분석 9개를 실행해 결과를 `outputs/final_analysis/`에 저장합니다.

일부 분석만 실행하려면 `--stage`로 범위를 선택합니다.

| 실행 옵션 | 실행하는 분석 |
| --- | --- |
| `--stage core` | 플로리다와 텍사스의 A–D 모형을 비교하고, 11개 주·지역으로 분석 범위를 넓힙니다. |
| `--stage final` | `core`를 포함해 대안 모형 비교, 민감도 분석, 가격 상승 판별, 주간 및 4주 예산 평가를 실행합니다. 기본 실행 옵션입니다. |
| `--stage evaluation` | 저장된 예측값을 바탕으로 가격 상승 판별과 주간 예산 결과를 다시 계산합니다. |
| `--stage eda` | 기초 통계, 시차와 계절성을 살펴보고, 9개 주의 단순상관계수와 부분상관계수를 계산합니다. |
| `--stage intermediate` | EDA와 중간발표 후속 분석을 실행합니다. Brent 모형의 성능은 노트북에서 계산해 둔 예측값으로 다시 평가합니다. |
| `--stage all` | `intermediate`와 `final`에 포함된 분석을 모두 실행합니다. |

예를 들어, 가격 상승 판별과 주간 예산 결과를 다시 계산하려면 다음 명령을 사용합니다. 이때 전국 A·C 모형은 다시 추정해 예측값을 계산합니다.

```bash
python run_analysis.py --stage evaluation
```

`--check`는 필요한 입력 파일, 설치된 패키지, Python 코드의 구문을 확인합니다. `--list`를 붙이면 선택한 단계에서 실행할 분석을 순서대로 보여줍니다.

### Brent 노트북 실행

초기 Brent 대칭·비대칭 모형을 새로 추정하려면 이 폴더에서 Jupyter를 실행합니다.

```bash
python -m pip install jupyterlab
python -m jupyter lab
```

다음 두 노트북을 열어 각각의 셀을 처음부터 끝까지 실행합니다.

- [matched_brent_forecast.ipynb](analysis/matched_brent_forecast.ipynb)
- [matched_brent_forecast_1990.ipynb](analysis/matched_brent_forecast_1990.ipynb)

노트북 실행 후 `--stage intermediate`를 실행하면 새로 저장한 예측값으로 성능을 평가합니다. `--stage all`을 사용해도 노트북 자체는 자동으로 실행되지 않습니다.

## 폴더와 파일

| 경로 | 저장된 내용 |
| --- | --- |
| `analysis/` | 분석용 Python 코드와 Brent 예측 노트북 |
| `inputs/` | 팀 공통 데이터 ZIP, 이후에 추가한 EIA 소매가격, 사전 예측 기록 |
| `data/` | 초기 분석에 사용한 원자료, 전처리 데이터, 공급량 자료 |
| `outputs/final_analysis/` | 지역별 예측값, 모형 비교표, 가격 상승 판별 및 예산 평가 결과 |
| `outputs/eda/` | 기초 통계와 상관분석 결과, EDA 그림 |
| `outputs/presentation_en/` | Final 발표에 사용한 영문 그래프, SVG 원본과 페이지별 교체 목록 |
| `outputs/intermediate_feedback/` | 중간발표 후속 분석의 결과표와 설명 |
| `outputs/matched_brent/`, `outputs/matched_brent_1990/` | 두 Brent 노트북에서 계산한 주별 예측값과 평가 결과 |
| `docs/` | 코드 설명, 데이터 출처, 재현 확인 결과 |
| `MANIFEST.json` | 분석 파일과 데이터의 SHA-256 해시 |

### 발표용 영문 그래프

저장소 최상위 폴더에서 다음 명령으로 영문 그래프 8종을 PNG와 SVG로 생성합니다.

```bash
python contributions/jiyong/analysis/presentation_figures_en.py
```

이 스크립트는 `contributions/seungbin/outputs/final/`의 저장된 결과 CSV를 읽습니다. 따라서 저장소의 두 기여 폴더를 함께 받아야 합니다. 구조 변화 탐색 곡선은 함께 저장한 캐시를 사용하며, 기본 실행은 모형을 다시 추정하지 않습니다.

사용한 결과 파일, 곡선 재계산 방법과 발표 페이지 대응은 [영문 그래프 안내](outputs/presentation_en/README.md)에 정리했습니다. 이 작업은 그래프의 제목·축·범례를 영어로 표시하며, 승빈의 분석 코드와 원본 결과는 수정하지 않습니다.

## 비교한 모형

지역별 1주 예측에서는 다음 네 모형을 같은 평가 주차에 비교했습니다. 기준 모형 A는 가격 변화에 대한 회귀 모형이며, 오차에 AR(1) 구조를 적용했습니다. RBOB 가격차는 해당 지역의 소매가격에서 RBOB 선물 종가를 뺀 값입니다.

| 모형 | 사용한 정보 |
| --- | --- |
| A | 해당 지역의 과거 가격 변화 |
| B | A에 전국 소매가격의 당주 변화를 추가 |
| C | A에 RBOB 가격차의 52주 평균 대비 편차를 추가 |
| D | 전국 소매가격 변화와 RBOB 가격차 편차를 모두 추가 |

월요일 소매가격이 발표된 뒤 다음 월요일의 가격을 예측합니다. RBOB 선물은 예측 원점 이전 거래주의 마지막 종가를 사용합니다. 가격차의 기준이 되는 52주 평균을 계산할 때는 당주의 값을 제외합니다.

예측 가격은 달러/갤런, RMSE와 MAE는 센트/갤런으로 표시했습니다.

## 평가 기간과 기준

- 검증 참고 기간: 2015~2019년
- 주요 백테스트: 2020년 1월 6일~2026년 10월 5일, 공통 평가 353주
- 별도 사후 비교: 2026년 10월 12일~11월 16일, 6주

분석에는 당시 저장한 데이터 스냅샷을 사용했습니다. Brent 보조 분석은 평가 기간이 다르며, 해당 평가표의 `period` 열에 기간을 표시했습니다.

가격 상승 판별에서는 실제 다음 주 가격이 이번 주보다 높으면 1, 같거나 낮으면 0으로 구분했습니다. 예측한 주간 가격 변화폭을 점수로 사용해 ROC-AUC와 AP를 계산했습니다. 이 점수는 가격 상승 확률을 뜻하지 않습니다.

자세한 내용은 [분석 결과](outputs/final_analysis/final_analysis.md), [코드 안내](docs/CONTRIBUTION.md), [데이터 설명](docs/DATA.md), [재현 확인 결과](docs/VALIDATION.md)에 정리했습니다.
