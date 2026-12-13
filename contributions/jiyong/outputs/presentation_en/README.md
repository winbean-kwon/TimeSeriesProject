# Final presentation figures

English versions of the saved analysis figures used in the team's final presentation. Each figure is provided as a 300 dpi PNG and an SVG. The SVG files retain text labels.

From the repository root:

```bash
python contributions/jiyong/analysis/presentation_figures_en.py
```

The script uses NumPy, pandas and Matplotlib from Jiyong's requirements. It reads the saved CSV files under `contributions/seungbin/outputs/final/`; keep both contribution folders in their repository locations. The standard command uses the included break-search cache and does not refit forecast models.

| Slide | Figure | Content |
| --- | --- | --- |
| 3 | `F7a_large_rise_en` | Large Brent rises |
| 6 | `F2_why_fl_tx_en` | Regional differences |
| 7 | `F7b_shock_exclusion_en` | Shock-window exclusions |
| 8 | `F1_horizons_en` | Forecast horizons |
| 16 | `F4_structural_break_en` | Rolling coefficients and break-date search |
| 17 | `F3_interval_coverage_en` | Prediction-interval coverage |
| 18 | `F6_experiments_en` | Forecast combinations and four-week budgets |

`F7_large_rise_shocks_en` combines the two feedback panels in one figure. The same page mapping is available in `slide_image_map.csv`.

The horizon and regional figures use the **2015–November 2026** comparison. The seven-state median excludes the US, Florida, Texas and both PADD regions. For spread deviation, the median RMSE changes are −5.9196% at one week and −11.0444% at four weeks. These are different evaluation dates from the 353-week main comparison. Other panels show their own evaluation periods in the labels.

The source tables are `state_scores.csv`, `why_fl_tx_diagnostics.csv`, `coverage_by_year_M4.csv`, `coverage_by_regime.csv`, `structural_break_rolling.csv`, `structural_break_tests.csv`, `exp1_combination_forecasts.csv`, `exp2_budget_scores.csv`, `feedback_large_rise.csv` and `feedback_shock_exclusion.csv`. They were unchanged between commits `c48d475` and `a887ef7`.

`structural_break_profiles.csv` contains the four break-search curves reconstructed from Seungbin's analysis. To rebuild that cache, install Seungbin's dependencies and `xlrd`, then run:

```bash
python contributions/jiyong/analysis/presentation_figures_en.py --refresh-break-profiles
```

Cache reconstruction checks each maximum and break date against `structural_break_tests.csv`. `figure_checks.json` records the state list, median improvements, regional correlation and break-profile maxima. The saved results and source analysis code in Seungbin's folder are read only.

## 한국어

Final 발표의 한글 그래프를 영어 제목·축·범례로 다시 그린 파일입니다. 위 명령은 저장된 CSV와 구조 변화 곡선 캐시를 사용해 PNG·SVG 8종을 만듭니다. `--refresh-break-profiles`를 붙일 때만 구조 변화 곡선을 다시 계산하며, 이때는 `.xls` 입력을 읽는 `xlrd`가 추가로 필요합니다.

슬라이드 번호는 그래프 교체 당시의 18페이지 발표 자료 기준입니다. 12페이지의 편집 가능한 표는 미리캔버스에서 별도로 작성했으며 이 그래프 묶음에는 포함하지 않았습니다.
