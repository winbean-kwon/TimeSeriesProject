# 휘발유 가격 예측 분석

전국·지역별 미국 일반 휘발유의 다음 주 가격을 예측합니다. 주요 비교는 가격 이력에 전국 소매가격 변화와 RBOB 선물 가격차를 추가했을 때의 예측 오차입니다.

## 실행

Python 3.11 이상에서 이 폴더를 기준으로 실행합니다. 확인한 환경은 Python 3.13.9입니다.

```bash
python -m pip install -r requirements-lock.txt
python run_analysis.py --check
python run_analysis.py --stage final
```

결과는 `outputs/final_analysis/`에 저장됩니다. `final`에는 부스팅과 SARIMAX의 반복 적합이 포함됩니다.

| 단계 | 실행 내용 |
| --- | --- |
| `core` | 플로리다·텍사스 A–D 비교, 11개 지역 확장 |
| `final` | core, 대안 회귀·ML, Brent/RBOB 비교, ROC·PR, 소매 신호 민감도, 주간·4주 예산 |
| `evaluation` | 저장된 주별 예측으로 ROC·PR과 주간 예산 재계산. 전국 A/C는 다시 적합 |
| `eda` | 기초 EDA와 9개 주의 단순·부분 상관 |
| `intermediate` | EDA와 중간 분석. Brent 노트북의 저장된 예측을 재채점 |
| `all` | intermediate와 final |

`python run_analysis.py --stage evaluation`처럼 실행합니다. `--check`는 입력·패키지·구문을 확인하고, `--list`는 실행 순서를 출력합니다.

Brent 모형을 다시 적합하려면 `jupyterlab`을 설치한 뒤 이 폴더에서 Jupyter를 실행하고 `analysis/matched_brent_forecast.ipynb`와 `analysis/matched_brent_forecast_1990.ipynb`의 셀을 모두 실행합니다. 노트북 전체 재적합은 `all`에 포함되지 않습니다.

## 파일 구성

| 경로 | 내용 |
| --- | --- |
| `analysis/` | 분석 코드와 Brent 노트북 |
| `inputs/` | 팀 원자료 ZIP, EIA 보완 관측, 사전 예측 로그 |
| `data/` | 초기 EDA 원자료와 전처리·공급량 자료 |
| `outputs/final_analysis/` | 지역별 예측, 모형 비교, ROC·PR, 예산 결과 |
| `outputs/eda/`, `outputs/intermediate_feedback/` | EDA와 중간 분석 결과 |
| `outputs/matched_brent*/` | Brent 노트북의 예측과 평가표 |
| `docs/` | 코드·데이터 안내와 검증 기록 |
| `MANIFEST.json` | 분석 파일과 데이터의 SHA-256 |

## 주 비교

| 모형 | 설명 변수 |
| --- | --- |
| A | 해당 지역 가격 이력: 가격 변화 회귀와 AR(1) 오차 |
| B | A + 당주 전국 소매가격 변화 |
| C | A + RBOB 선물 가격차의 52주 평균 대비 편차 |
| D | A + 전국 변화 + RBOB 가격차 편차 |

소매가격의 월요일 관측치가 공개된 뒤 다음 월요일을 예측합니다. 선물은 예측 원점 이전 거래주의 마지막 종가를 사용하고, 52주 평균에서는 당주를 제외합니다. 예측 가격 단위는 달러/갤런, RMSE·MAE는 센트/갤런입니다.

검증 참고 구간은 2015~2019년입니다. 주 백테스트는 2020-01-06~2026-10-05의 353주이며, 2026-10-12~11-16의 6주는 별도 사후 비교입니다. Brent 보조 실험은 평가 기간이 다르므로 결과의 `period` 열을 확인해야 합니다.

상승 판별에서는 다음 주 가격이 당주보다 높으면 1, 같거나 낮으면 0으로 정의합니다. 예측 변화폭을 연속 점수로 사용해 ROC-AUC와 AP를 계산합니다. 이 점수는 보정된 상승 확률이 아닙니다.

[분석 결과](outputs/final_analysis/final_analysis.md), [코드 안내](docs/CONTRIBUTION.md), [데이터 설명](docs/DATA.md), [검증 기록](docs/VALIDATION.md)을 참고합니다.
