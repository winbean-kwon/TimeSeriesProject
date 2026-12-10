# Weekly U.S. regular gasoline forecast

- Source snapshot checked 2026-11-12 09:31 KST (data availability check).
- Latest retail observation 2026-11-09 was $3.995/gal, released November 10.
- Target observation 2026-11-16 was scheduled to be released November 17.
- Latest wholesale release checked was November 4, with observations through November 3.
- The delayed models use the latest complete weekly close, October 30 at $2.968/gal.
- The original wholesale models require the prior week's close, November 6, which was unavailable in this snapshot.
- The three fitted models use the same expanding training sample and the latest observed retail change.

| Model | Forecast ($/gal) | Change vs November 9 |
|---|---:|---:|
| No change | 3.995 | +0.0¢ |
| ARIMA(1,1,0) | 3.908 | -8.7¢ |
| Wholesale weekly change, one extra week of lag | 3.904 | -9.1¢ |
| 52-week centered spread, wholesale one extra week of lag | 3.907 | -8.8¢ |

[EIA retail series](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=EMM_EPMR_PTE_NUS_DPG) · [EIA wholesale series](https://www.eia.gov/dnav/pet/hist/eer_epmru_pf4_y35ny_dpgD.htm)
