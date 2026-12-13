# Do political indices improve gasoline forecasts?

This analysis has two parts:

1. **Model comparison** (`notebooks/TimeSeries.ipynb`). Benchmarks, ARIMA, SARIMAX with Brent and political indices, and LSTM/GRU models for the weekly change in the US regular gasoline price, 2020–2024.
2. **Follow-up** (`analysis/rbob_politics.py`). The same political indices are added to the team's RBOB futures-spread model (model C) to test whether they add forecasting value.

In both parts, EPU and GPR did not show measurable incremental forecasting value.

All Diebold–Mariano (DM) p-values in this report are two-sided tests on the squared-error differential with a Newey–West (HAC, Bartlett kernel) standard error and 4 lags. This is the same calculation as the team's other one-week comparisons: OLS of the loss differential on a constant with `cov_type="HAC"`.

## 1. Model comparison (notebook)

| Item | Setting |
| --- | --- |
| Target | Weekly change in GASREGW (US regular, all formulations), 2020–2024, 260 weeks after differencing |
| Exogenous variables | Brent (DCOILBRENTEU), Economic Policy Uncertainty (FRED USEPUINDXD), Geopolitical Risk index (Caldara & Iacoviello daily GPR: total, acts and threats) |
| Feature construction | Daily series averaged by Monday–Sunday week, log-differenced, lagged one week. Standardized with the training-sample mean and standard deviation only |
| Samples | First 182 weeks for training, last 78 weeks (Jul 10, 2023 – Dec 30, 2024) for testing, one-step-ahead forecasts |
| Models | 26 in total: naive, moving averages, drift, AR/MA/ARMA, SARIMAX with exogenous variables, LSTM and GRU |

### How each model is updated over the test period

The model families do not use the same updating protocol. The comparison should be read with this in mind.

| Family | Protocol |
| --- | --- |
| ARIMA and SARIMAX (`run`) | Coefficients are re-estimated every 4 test weeks on all data before the forecast week (expanding window). Between refits, the model state is updated with each new observation while the coefficients stay fixed. |
| LSTM and GRU (`run_nn`) | Trained once on the 182 training weeks (the last 15% of them used for early stopping), then used to forecast all 78 test weeks without retraining. Forecasts are averaged over 5 random seeds. |
| Naive, moving averages, drift | No estimation. Each forecast uses only the data before the forecast week. |

The neural networks therefore see no test-period data when they are fitted, while the statistical models are refit as the test period goes on. The results are not a comparison under identical retraining conditions. Retraining the networks every week (or every 4 weeks) would be needed for that.

### Results (test period, 78 weeks, RMSE in cents)

| Model | RMSE | MAE | DM p vs naive | DM p vs ARMA(1,1) |
| --- | --- | --- | --- | --- |
| GRU + Brent | 4.02 | 3.13 | 0.0004 | 0.028 |
| SARIMAX + Brent + EPU + GPR | 4.09 | 3.24 | 0.032 | 0.032 |
| SARIMAX + Brent | 4.12 | 3.23 | 0.030 | 0.003 |
| AR(1) | 4.35 | 3.30 | 0.081 | 0.025 |
| AR(2) | 4.45 | 3.37 | 0.147 | 0.058 |
| SARIMAX + EPU / GPR / GPR acts and threats / EPU + GPR | 4.49–4.50 | 3.41–3.46 | 0.19–0.20 | 0.36–0.94 |
| ARMA(1,1) baseline | 4.51 | 3.41 | 0.207 | — |
| GRU and LSTM without Brent | 4.74–4.91 | 3.72–3.85 | 0.04–0.72 | 0.26–0.49 |
| GRU + Brent + EPU + GPR | 4.78 | 3.74 | 0.064 | 0.447 |
| LSTM + Brent; LSTM + Brent + EPU + GPR | 4.93 | 3.88–3.90 | 0.83–0.85 | 0.25–0.26 |
| Naive (no change) | 4.94 | 3.87 | — | 0.207 |
| Drift (expanding mean) | 5.01 | 3.92 | 0.414 | 0.191 |
| Moving average (13 weeks) | 5.20 | 3.97 | 0.441 | 0.129 |

The full 26-model table is in `outputs/notebook_model_comparison.csv` and in the notebook's last cells.

Lagged Brent was the only exogenous variable with a clear gain. Political indices alone left RMSE essentially at the baseline (4.49–4.50¢ vs. 4.51¢), and on top of Brent they changed it by 0.03¢. The GRU with Brent was nominally best, but its edge over SARIMAX + Brent is 0.1¢ and was not tested directly. 26 models were compared, so the Bonferroni threshold is about 0.002. Only GRU + Brent against naive (p = 0.0004) clears it.

### Effect of the scaling fix

Earlier versions standardized the exogenous variables with the mean and standard deviation of the whole 2020–2024 sample, including the 78 test weeks. They are now standardized with the training weeks only. On the same data, the fix changes the SARIMAX RMSEs by at most 0.0002¢ and the DM p-values in the third decimal place (`outputs/notebook_scaling_check.csv`, produced by `analysis/notebook_scaling_check.py`). The weekly log changes average close to zero in both samples, so the centering offset was very small. The neural-network inputs are re-standardized with training statistics inside `prep()`, so the networks' forecasts are unchanged.

## 2. Follow-up: political indices on top of the RBOB model

### Setup

- **Baseline (model C, national).** Regression of the weekly retail price change with AR(1) errors, estimated by conditional least squares and refit every week on an expanding window. The regressor is the deviation of (retail price − last RBOB close of the preceding trading week) from its mean over the previous 52 weeks, excluding the current week. Every model in this part, with or without political variables, is refit every week in the same way.
- **Additions.** Lagged weekly log changes of EPU, GPR, and GPR acts/threats, defined as in the notebook. Only the last complete Monday–Sunday week before the forecast origin is used. A level version (log index minus its previous-52-week mean) is also tested. No standardization step is applied.
- **Evaluation.** 353 target weeks, January 6, 2020 – October 5, 2026, the same target weeks as the team's matched comparison. Reported statistics are RMSE, MAE, the HAC DM test against model C, and a 95% interval for the RMSE change from 10,000 paired 8-week block resamples.

### Results (main window, 353 weeks)

| Model | RMSE (¢) | MAE (¢) | vs C | DM p | 95% interval |
| --- | --- | --- | --- | --- | --- |
| A: price history | 6.251 | 4.056 | −15.46% | <0.001 | [−27.7%, −8.6%] |
| **C: RBOB spread** | **5.414** | **3.369** | — | — | — |
| C + EPU | 5.415 | 3.380 | −0.02% | 0.895 | [−0.3%, +0.4%] |
| C + GPR | 5.414 | 3.372 | +0.00% | 0.977 | [−0.2%, +0.2%] |
| C + EPU + GPR | 5.416 | 3.383 | −0.03% | 0.877 | [−0.4%, +0.4%] |
| C + GPR acts/threats | 5.414 | 3.371 | −0.01% | 0.965 | [−0.3%, +0.2%] |
| C + EPU, GPR levels | 5.445 | 3.391 | −0.57% | 0.188 | [−1.3%, +0.3%] |
| A + EPU + GPR | 6.240 | 4.049 | −15.25% | <0.001 | [−27.3%, −8.5%] |

Positive "vs C" values mean a lower RMSE than model C.

### Robustness

| Sample | Weeks | Best political change vs C | DM p |
| --- | --- | --- | --- |
| 2020–2024 | 261 | +0.08% (C + GPR) | 0.354 |
| 2025 – Oct 2026 | 92 | +0.05% (C + EPU) | 0.816 |
| Notebook test window, Jul 2023 – Dec 2024 | 78 | +0.84% (C + EPU + GPR) | 0.435 |
| Political shock weeks (EPU or GPR jump in the top 10% of 2015–19 weekly changes) | 69 | +0.08% (C + GPR acts/threats) | 0.656 |
| Through the latest data, Dec 7, 2026 | 362 | +0.04% (C + GPR acts/threats) | 0.765 |
| Weeks with high index levels (EPU or GPR above the 2015–19 90th percentile) | 274 | none (all political versions are worse) | 0.11–0.60 |
| Remaining weeks with lower index levels | 79 | +1.15% (C + EPU + GPR) | 0.135 |

In the 79 lower-level weeks, C + GPR (+0.54%, p = 0.006) and C + GPR acts/threats (+0.56%, p = 0.004) are below 0.05. This is one subsample among about 60 tests in `outputs/results.txt`, so a few p-values below 0.05 are expected by chance. Neither clears a Bonferroni threshold of about 0.001, and the gains are about 0.02¢. The same models are slightly worse in the high-level weeks, where political information would be expected to matter most. We do not treat this subsample as evidence of forecasting value.

Adding EPU and GPR to the price-history model A, without the RBOB spread, improves RMSE by only 0.19% (p = 0.443). The indices add little whether or not the RBOB spread is in the model.

In the full-sample fit of C + EPU + GPR, the spread coefficient is −0.28 (t = −21.8). EPU is −0.66 (t = −1.8) and GPR is +0.49 (t = 1.0). These coefficients describe the in-sample fit and did not translate into better out-of-sample forecasts.

The full output is in `outputs/results.txt`, and the forecast errors for each week and model are in `outputs/errors_by_week.csv`.

### Interpretation

EPU and GPR did not show measurable incremental forecasting value in these comparisons. This is consistent with information being reflected in market prices, but the analysis does not identify that transmission mechanism. The indices also added almost nothing to the price-history model, so the null result cannot be attributed to the RBOB spread absorbing them.

### Notes and limitations

- **Separate reconstruction of model C.** Model C was rebuilt for this analysis from the team's description, with its own data snapshot. The price-history model is close to the team's national figure (6.25¢ here vs. 6.23¢ reported), but model C here has an RMSE of 5.414¢ against about 5.80¢ in the team's comparison. The cause is probably the futures data snapshot or the spread construction. Every political model is compared against this same reconstruction, so the comparisons within this report are consistent. **The RMSE values in this part should not be combined with or compared directly against the team's model C results**, even though the target weeks are the same.
- **Vintages.** EPU is revised after release, and the latest GPR values are preliminary. Both parts use current vintages, not the data available in real time.
- **Multiple comparisons.** Many models and samples were compared, so an occasional p < 0.05 is expected by chance. P-values are not adjusted for this.
- **Update protocols.** Part 1 mixes models refit every 4 weeks with neural networks trained once (see the protocol table). Part 2 refits all models every week.

## Revision history

**2026-12-13**, after the team's pre-submission review:

- Notebook: exogenous variables are standardized with training-sample statistics only. The effect on the results is negligible (see "Effect of the scaling fix").
- Notebook and follow-up script: DM tests use a Newey–West HAC standard error with 4 lags instead of the plain sample variance. All p-values in this report are updated. No main conclusion changed. The level specification's p-value moved from 0.132 to 0.188, and SARIMAX + Brent vs ARMA(1,1) from 0.0095 to 0.003.
- Report: the update protocol of each model family is described, and the interpretation separates the forecasting result from the transmission hypothesis.
- Notebook: it now reads the data snapshots in `data/raw/` when run inside the repository, so it runs without Colab uploads.
