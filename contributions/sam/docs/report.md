# Do political indices improve gasoline forecasts?

Sam's contribution has two parts:

1. **Simple analysis** (`notebooks/TimeSeries.ipynb`). This compares benchmarks, ARIMA, SARIMAX with Brent and political indices, and LSTM/GRU models for the weekly change in the US regular gasoline price, 2020–2024.
2. **Follow-up** (`analysis/rbob_politics.py`). This adds the same political indices to the team's RBOB futures-spread model (model C) and tests whether they add anything.

The answer in both cases is no. Political indices do not measurably improve one-week-ahead gasoline forecasts.

## 1. Simple analysis (notebook)

| Item | Setting |
| --- | --- |
| Target | Weekly change in GASREGW (US regular, all formulations), 2020–2024, 260 weeks after differencing |
| Exogenous variables | Brent (DCOILBRENTEU), Economic Policy Uncertainty (FRED USEPUINDXD), Geopolitical Risk index (Caldara & Iacoviello daily GPR, total, acts and threats) |
| Feature construction | Daily series averaged by Monday–Sunday week, log-differenced, lagged one week |
| Evaluation | First 182 weeks train, last 78 weeks (Jul 2023 – Dec 2024) test, one-step-ahead, expanding window |
| Models | 26 in total: naive, moving averages, drift, AR/MA/ARMA, SARIMAX with exogenous variables, LSTM and GRU (5 seeds) |

Main results (test period, RMSE in cents):

| Model | RMSE | DM p vs ARMA(1,1) |
| --- | --- | --- |
| GRU + Brent | 4.02 | 0.031 |
| SARIMAX + Brent + EPU + GPR | 4.09 | 0.033 |
| SARIMAX + Brent | 4.12 | 0.0095 |
| AR(1) | 4.35 | 0.044 |
| SARIMAX + EPU / GPR / GPR acts and threats | 4.49–4.50 | 0.35–0.94 |
| ARMA(1,1) baseline | 4.51 | — |
| Naive (no change) | 4.94 | — |

Lagged Brent was the only useful exogenous variable. EPU and GPR left the RMSE unchanged on their own and changed it by 0.03¢ on top of Brent.

## 2. Follow-up: political indices on top of the RBOB model

### Setup

- **Baseline (team model C, national).** Regression of the weekly retail price change with AR(1) errors, estimated by conditional least squares and refit every week on an expanding window. The regressor is the deviation of (retail price − last RBOB close of the preceding trading week) from its mean over the previous 52 weeks, excluding the current week.
- **Additions.** Lagged weekly log changes of EPU, GPR, and GPR acts/threats, defined as in the notebook. Only the last complete Monday–Sunday week before the forecast origin is used. A level version (log index minus its previous-52-week mean) is also tested.
- **Evaluation.** 353 target weeks, January 6, 2020 – October 5, 2026, the same window as the team's matched comparison. Reported statistics are RMSE, MAE, a Diebold–Mariano test against model C, and a 95% interval for the RMSE change from 10,000 paired 8-week block resamples.

### Results (main window, 353 weeks)

| Model | RMSE (¢) | MAE (¢) | vs C | DM p | 95% interval |
| --- | --- | --- | --- | --- | --- |
| A: price history | 6.251 | 4.056 | −15.46% | <0.001 | [−27.7%, −8.6%] |
| **C: RBOB spread (team)** | **5.414** | **3.369** | — | — | — |
| C + EPU | 5.415 | 3.380 | −0.02% | 0.90 | [−0.3%, +0.4%] |
| C + GPR | 5.414 | 3.372 | +0.00% | 0.98 | [−0.2%, +0.2%] |
| C + EPU + GPR | 5.416 | 3.383 | −0.03% | 0.88 | [−0.4%, +0.4%] |
| C + GPR acts/threats | 5.414 | 3.371 | −0.01% | 0.97 | [−0.3%, +0.2%] |
| C + EPU, GPR levels | 5.445 | 3.391 | −0.57% | 0.13 | [−1.3%, +0.3%] |
| A + EPU + GPR | 6.240 | 4.049 | −15.25% | <0.001 | [−27.3%, −8.5%] |

Positive "vs C" values mean a lower RMSE than model C.

### Robustness

| Sample | Weeks | Best political change vs C | Significant? |
| --- | --- | --- | --- |
| 2020–2024 | 261 | +0.08% (C + GPR) | No (p = 0.34) |
| 2025 – Oct 2026 | 92 | +0.05% (C + EPU) | No (p = 0.84) |
| Notebook test window, Jul 2023 – Dec 2024 | 78 | +0.84% (C + EPU + GPR) | No (p = 0.42) |
| Political shock weeks (EPU or GPR jump in the top 10% of 2015–19 changes) | 69 | +0.08% (C + GPR acts/threats) | No (p = 0.75) |
| Through the latest data, Dec 7, 2026 | 362 | +0.04% (C + GPR acts/threats) | No (p = 0.82) |

Without the RBOB spread, adding EPU and GPR to the price-history model improves RMSE by only 0.19% (p = 0.44). So the null result is not just a sign that the RBOB spread already contains the same information.

In the full-sample fit of C + EPU + GPR, the spread coefficient is −0.28 (t = −21.8). EPU is −0.66 (t = −1.8) and GPR is +0.49 (t = 1.0). Higher policy uncertainty goes with slightly smaller price rises the following week, but the effect is too weak and unstable to improve forecasts.

The full output is in `outputs/results.txt`, and the forecast errors for each week and model are in `outputs/errors_by_week.csv`.

### Interpretation

Political risk most likely reaches retail gasoline through wholesale and futures prices. By the time the next-week forecast is made, the RBOB spread has already absorbed whatever the news indices carry. Neither EPU nor GPR adds information beyond that, even in weeks with large political shocks.

### Notes and limitations

- **Replication.** The price-history model reproduces the team's national figure (6.25¢ vs. 6.23¢ reported). Model C here is more accurate than the team's reported 5.80¢, probably because of differences in the futures data snapshot or the spread construction. Every political model is compared against the same C, so the conclusion does not depend on this.
- **Vintages.** EPU is revised after release, and the latest GPR values are preliminary. The test uses current vintages, not real-time ones.
- **Multiple comparisons.** Seven models across several samples were compared, so an occasional p < 0.05 would be expected by chance. None appeared in the main tests.
