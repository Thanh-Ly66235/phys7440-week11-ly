| model | RMSE (kcal/mol) | 95 % CI | ΔRMSE vs baseline [95 % CI] | Pearson r | meets 1.36 |
|---|---|---|---|---|---|
| Null (S2648 mean) | **1.623** | 1.41–1.89 | +0.084 [-0.002, +0.165] | 0.00 | no |
| PhysChem-Ridge baseline (Week 8) | **1.538** | 1.27–1.87 | – | 0.32 | no |
| HGB, sequence only (control) | **1.559** | 1.28–1.89 | +0.021 [-0.020, +0.080] | 0.32 | no |
| AF-ΔΔG (sequence + AlphaFold) | **1.568** | 1.27–1.92 | +0.030 [-0.049, +0.093] | 0.34 | no |

n = 669 S669 variants (87 proteins); 620 have AlphaFold features, the rest use the baseline prediction (protocol rule). RMSE = 1.568 kcal/mol vs threshold 1.36 kcal/mol (RT ln10 at 298.15 K): DOES NOT MEET the success threshold; improvement over baseline is NOT significant.
