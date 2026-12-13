# Political indices and gasoline price forecasts (Sam)

This folder tests whether news-based political indices help forecast next week's US regular gasoline price. The indices are Economic Policy Uncertainty (EPU) and the Geopolitical Risk index (GPR). The notebook compares them against benchmarks, ARIMA/SARIMAX, and LSTM/GRU models. The follow-up script adds them to the team's RBOB futures-spread model (model C).

**Result:** EPU and GPR did not show measurable incremental forecasting value. Within the RBOB model, every political version changes RMSE by less than 0.6% over the 353-week backtest (January 2020 – October 2026), and none is statistically significant (Diebold–Mariano with Newey–West HAC, 4 lags). See [docs/report.md](docs/report.md).

## Folder contents

| Path | Contents |
| --- | --- |
| `notebooks/TimeSeries.ipynb` | Simple analysis: 26 models, 2020–2024, Brent/EPU/GPR as exogenous variables. Saved with outputs |
| `analysis/rbob_politics.py` | Follow-up: model C (RBOB spread deviation) with and without EPU/GPR |
| `analysis/notebook_scaling_check.py` | Reruns the notebook's SARIMAX comparison under full-sample and training-only scaling |
| `data/raw/weekly_raw.txt` | Weekly series from 2005-01-03 to 2026-12-07 (1,145 weeks). `GAS` is GASREGW in $/gal × 1000. `EPU` is the Monday–Sunday mean of USEPUINDXD × 10. `RB` is the last RBOB (Yahoo `RB=F`) close of each Monday–Sunday week in $/gal × 10000 |
| `data/raw/data_gpr_daily_recent.dta` | Daily GPR (Caldara & Iacoviello), 1985 – 2026-12-07 |
| `data/raw/GASREGW.csv`, `data/raw/DCOILBRENTEU.csv` | FRED weekly gasoline and daily Brent, 2000–2024, used by the notebook (copies of `contributions/seungbin/data/raw/*_2000_2024.csv`) |
| `data/raw/USEPUINDXD.csv` | FRED daily EPU, 2019-11-01 – 2024-12-31, used by the notebook |
| `outputs/results.txt` | Printed tables from the script |
| `outputs/errors_by_week.csv` | One-week-ahead forecast errors (cents) for each target week and model |
| `outputs/notebook_model_comparison.csv` | The notebook's final 26-model table |
| `outputs/notebook_scaling_check.csv` | SARIMAX RMSE and DM p-values under both scaling versions |
| `docs/report.md` | Method and results for both parts |

## Run

Run from this folder (`contributions/sam/`):

```bash
python -m pip install -r requirements.txt
python analysis/rbob_politics.py > outputs/results.txt      # about 10 seconds
python analysis/notebook_scaling_check.py                     # about 2 minutes
```

The notebook runs from `notebooks/` with the files in `data/raw/`; the neural networks take a few minutes on a CPU. On Google Colab without those files, it asks you to upload `GASREGW.csv` and `DCOILBRENTEU.csv` from FRED and downloads EPU and GPR itself.

How models are updated: in the notebook, ARIMA/SARIMAX models are re-estimated every 4 test weeks (with state updates in between), while LSTM/GRU are trained once on the training weeks. In `rbob_politics.py`, every model is re-estimated every week. See the report for details.

## Data sources

- GASREGW and USEPUINDXD: FRED, retrieved 2026-12-12 (`weekly_raw.txt`) and 2026-12-13 (`USEPUINDXD.csv`). `GASREGW.csv` and `DCOILBRENTEU.csv` come from the team's FRED snapshots.
- RBOB front-month futures (`RB=F`): Yahoo Finance, retrieved 2026-12-12.
- GPR daily: [matteoiacoviello.com/gpr.htm](https://www.matteoiacoviello.com/gpr.htm), via the authors' GitHub mirror, retrieved 2026-12-12.

## 한국어 요약

EPU(경제정책 불확실성)와 GPR(지정학적 위험) 지수가 미국 휘발유 가격의 1주 후 예측을 개선하는지 검증했습니다. RBOB 가격차 모형(C)에 두 지수를 추가해도 2020년 1월~2026년 10월 353주 백테스트에서 RMSE 변화는 모두 0.6% 미만이었고, HAC(4시차) Diebold–Mariano 검정에서 유의하지 않았습니다. 정치적 충격이 큰 주만 따로 봐도 결과는 같았습니다. 이번 비교에서 두 지수의 추가 예측력은 확인되지 않았지만, 시장가격을 통한 전달 경로를 식별한 것은 아닙니다. 자세한 내용은 [docs/report.md](docs/report.md)에 있습니다.
