# Political indices and gasoline price forecasts (Sam)

This folder tests whether news-based political indices help forecast next week's US regular gasoline price. The indices are Economic Policy Uncertainty (EPU) and the Geopolitical Risk index (GPR). The notebook compares them against benchmarks, ARIMA/SARIMAX, and LSTM/GRU models. The follow-up script adds them to the team's RBOB futures-spread model (model C).

**Result:** neither index improves forecasts. Within the RBOB model, every political version changes RMSE by less than 0.6% over the 353-week backtest (January 2020 – October 2026), and none is statistically significant. See [docs/report.md](docs/report.md).

## Folder contents

| Path | Contents |
| --- | --- |
| `notebooks/TimeSeries.ipynb` | Simple analysis: 26 models, 2020–2024, Brent/EPU/GPR as exogenous variables (run on Colab) |
| `analysis/rbob_politics.py` | Follow-up: model C (RBOB spread deviation) with and without EPU/GPR |
| `data/raw/weekly_raw.txt` | Weekly series from 2005-01-03 to 2026-12-07 (1,145 weeks). `GAS` is GASREGW in $/gal × 1000. `EPU` is the Monday–Sunday mean of USEPUINDXD × 10. `RB` is the last RBOB (Yahoo `RB=F`) close of each Monday–Sunday week in $/gal × 10000 |
| `data/raw/data_gpr_daily_recent.dta` | Daily GPR (Caldara & Iacoviello), 1985 – 2026-12-07 |
| `outputs/results.txt` | Printed tables from the script |
| `outputs/errors_by_week.csv` | One-week-ahead forecast errors (cents) for each target week and model |
| `docs/report.md` | Method and results for both parts |

## Run

Run from this folder (`contributions/sam/`):

```bash
python -m pip install -r requirements.txt
python analysis/rbob_politics.py > outputs/results.txt
```

The script takes about 10 seconds. The notebook was written for Google Colab. It asks you to upload `GASREGW.csv` and `DCOILBRENTEU.csv` from FRED and downloads EPU and GPR itself.

## Data sources

- GASREGW and USEPUINDXD: FRED, retrieved 2026-12-12.
- RBOB front-month futures (`RB=F`): Yahoo Finance, retrieved 2026-12-12.
- GPR daily: [matteoiacoviello.com/gpr.htm](https://www.matteoiacoviello.com/gpr.htm), via the authors' GitHub mirror, retrieved 2026-12-12.

## 한국어 요약

EPU(경제정책 불확실성)와 GPR(지정학적 위험) 지수가 미국 휘발유 가격의 1주 후 예측을 개선하는지 검증했습니다. 팀의 RBOB 가격차 모형(C)에 두 지수를 추가해도 2020년 1월~2026년 10월 353주 백테스트에서 RMSE 변화는 모두 0.6% 미만이었고 통계적으로 유의하지 않았습니다. 정치적 충격이 큰 주만 따로 봐도 결과는 같았습니다. 자세한 내용은 [docs/report.md](docs/report.md)에 있습니다.
