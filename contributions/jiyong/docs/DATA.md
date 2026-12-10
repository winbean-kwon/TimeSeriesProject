# 입력 데이터와 기간

코드는 저장된 데이터 스냅샷을 사용합니다. 코드에서 ZIP 내부의 파일을 직접 읽으므로 파일명과 폴더 구조를 유지해야 합니다.

| 경로 | 용도와 출처 |
| --- | --- |
| `inputs/final_analysis/team_data_20261113.zip` | 팀이 보관한 전국·지역 EIA/FRED 자료 및 2026-11-12 Yahoo Brent/RBOB 연속 선물 자료. 최종 분석에서 공통으로 사용 |
| `inputs/final_analysis/eia_retail_20261117.csv` | 전국·11개 지역 소매가격을 추가로 수집한 자료. 2026-11-16 목표일까지 평가 |
| `inputs/final_analysis/team_live_forecasts.csv` | 팀에서 실측치 공개 전에 남긴 예측 기록. 지용의 텍사스 예측은 `final_state_forecast.py`에서 별도로 추가 |
| `inputs/additional_materials/data_2.zip` | 중간발표 당시 팀 공통 원자료. FRED 전국 소매가·Brent·도매 현물, EIA 주별 가격·재고·공급 등 |
| `inputs/additional_materials/fred_gas_brent_history.zip` | 1990년 시작 Brent 노트북의 추가 FRED 자료 |
| `data/raw/DCOILBRENTEU_2000_2024.csv` | 초기 EDA용 FRED Brent 스냅샷. 달러/배럴 |
| `data/raw/GASREGW_2000_2024.csv` | 초기 EDA용 FRED 미국 일반 휘발유 스냅샷. 달러/갤런 |
| `data/processed/gas_brent_weekly_preprocessed.csv` | 초기 EDA의 주별 전처리 결과. 변수 정의는 같은 폴더의 README에 설명 |
| `data/processed/weekly_supply_2025_2026.csv` | 중간발표 공급량·정유 가동률 비교의 2025–2026년 추가 자료 |

## 시점과 모형

최종 분석의 A–D 모형은 월요일 소매가격이 공개된 뒤 다음 월요일의 가격을 예측합니다. `origin_date`는 관측 기준일이며 실제 자료가 공개된 시각을 뜻하지는 않습니다. 선물은 해당 월요일 전 거래주의 마지막 종가로 맞춥니다. 가격차는 소매가격에서 선물가격(둘 다 달러/갤런)을 빼고, 당주를 제외한 직전 달력 52주의 평균을 차감합니다.

지역별 기본 분석에서는 유효한 과거 관측을 누적하는 확장창으로 모형을 추정합니다. 평가가 시작되기 전의 관측값도 학습에 사용합니다. 2015–2019년은 검증 참고 기간입니다. 주요 백테스트는 2020년부터 2026년 10월 5일까지의 공통 353주이며, 이후 6주는 별도 사후 비교로 구분했습니다. `brent_rbob_matched_test.py`는 Sam의 평가 기간에 맞춰 학습과 평가 조건을 따로 설정한 분석입니다.

팀이 보관한 Yahoo 연속 자료에 RBOB 계약 도입 전 관측치가 포함되어 있어, 최종 분석 코드에는 2007년 이후 자료만 사용한 민감도 분석도 있습니다. 당시 공개본의 개정 이력과 근월물 전환 영향은 완전히 복원하지 않았습니다. 새로 수집한 자료를 넣어 실행한 결과는 기존 스냅샷을 재현한 결과와 구분해야 합니다.

## 출처

원자료 ZIP과 사전 예측 로그는 팀 공통 자료입니다. 지역·전국 소매가격은 EIA/FRED, 선물 시계열은 팀이 보관한 Yahoo 자료를 사용합니다.

- [FRED Brent](https://fred.stlouisfed.org/series/DCOILBRENTEU), [FRED gasoline](https://fred.stlouisfed.org/series/GASREGW)
- [EIA gasoline prices](https://www.eia.gov/dnav/pet/PET_PRI_GND_A_EPMR_PTE_DPGAL_W.htm)
- [Yahoo RBOB](https://finance.yahoo.com/quote/RB%3DF/history/)
- [팀 분석 문서](https://docs.google.com/document/d/1TJpF-JsMVaVtluiD5n3Otc0Ep-dBV82pP7H6HiSKRc0/edit?tab=t.y98cw1qve0yc)

각 자료의 수록 기간은 파일의 날짜 열에서 확인할 수 있습니다.
