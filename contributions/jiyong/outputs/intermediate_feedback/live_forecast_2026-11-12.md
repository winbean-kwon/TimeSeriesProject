# Weekly U.S. regular gasoline forecast

- Data snapshot checked: 2026-11-12 09:31 KST (data availability check).
- The latest retail price, observed on 2026-11-09, was $3.995/gal, released November 10.
- The retail price for the target date, 2026-11-16, was scheduled for release on November 17.
- The latest available wholesale release was dated November 4 and covered observations through November 3.
- The models with an extra week of lag use the last available complete weekly close: $2.968/gal on October 30.
- The original wholesale models require the prior week's close, November 6, which was not available in this snapshot.
- All three fitted models use the same expanding training sample, including the latest observed retail price change.

| Model | Forecast ($/gal) | Change vs November 9 |
|---|---:|---:|
| No change | 3.995 | +0.0¢ |
| ARIMA(1,1,0) | 3.908 | -8.7¢ |
| Wholesale weekly change, one extra week of lag | 3.904 | -9.1¢ |
| 52-week centered spread, wholesale one extra week of lag | 3.907 | -8.8¢ |

[EIA retail series](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=EMM_EPMR_PTE_NUS_DPG) · [EIA wholesale series](https://www.eia.gov/dnav/pet/hist/eer_epmru_pf4_y35ny_dpgD.htm)
