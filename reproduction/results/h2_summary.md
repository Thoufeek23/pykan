| target | budget (CPU-s) | KAN test | KAN G reached | MLP-LBFGS test | MLP-Adam test | MLP-best test | Adam chosen | gap log10(MLP/KAN) | KAN wins |
|---|---|---|---|---|---|---|---|---|---|
| exp | 10 | 6.58e-01 | 3 | 3.09e-03 | 3.07e-02 | 3.09e-03 | 0/10 | -2.33 | 0/10 |
| exp | 30 | 6.39e-01 | 3 | 2.46e-03 | 6.57e-03 | 2.46e-03 | 0/10 | -2.33 | 0/10 |
| exp | 100 | 5.20e-01 | 10 | 2.43e-03 | 2.31e-03 | 1.90e-03 | 4/10 | -2.34 | 2/10 |
| exp | 300 | 3.48e-01 | 100 | 2.39e-03 | 1.32e-03 | 1.36e-03 | 7/10 | -2.32 | 2/10 |
| xy | 10 | 3.34e-01 | 3 | 3.41e-04 | 2.27e-03 | 3.41e-04 | 0/10 | -3.01 | 0/10 |
| xy | 30 | 2.79e-04 | 3 | 3.10e-04 | 2.36e-04 | 2.35e-04 | 9/10 | -0.06 | 2/10 |
| xy | 100 | 6.90e-05 | 5 | 2.97e-04 | 2.14e-04 | 2.15e-04 | 8/10 | +0.54 | 8/10 |
| xy | 300 | 1.20e-04 | 100 | 2.61e-04 | 1.21e-04 | 1.21e-04 | 10/10 | -0.05 | 5/10 |

- **exp**: reference gap (LBFGS vs LBFGS, full budget) = -2.11; KAN runs with train RMSE > 0.05: [0, 2, 4, 5, 6, 7, 9]
  - H2a_adam_full_budget: gap -2.32, closed nan%, Wilcoxon p = nan -> does not hold (no KAN advantage in the reference comparison)
  - H2b_equal_compute_B10: gap -2.33, closed nan%, Wilcoxon p = nan -> does not hold (no KAN advantage in the reference comparison)
  - H2b_equal_compute_B30: gap -2.33, closed nan%, Wilcoxon p = nan -> does not hold (no KAN advantage in the reference comparison)
  - H2b_equal_compute_B100: gap -2.34, closed nan%, Wilcoxon p = nan -> does not hold (no KAN advantage in the reference comparison)
- **xy**: reference gap (LBFGS vs LBFGS, full budget) = +0.49; KAN runs with train RMSE > 0.05: none
  - H2a_adam_full_budget: gap -0.05, closed 111%, Wilcoxon p = 0.000977 -> holds
  - H2b_equal_compute_B10: gap -3.01, closed 715%, Wilcoxon p = 0.000977 -> holds
  - H2b_equal_compute_B30: gap -0.06, closed 113%, Wilcoxon p = 0.00977 -> holds
  - H2b_equal_compute_B100: gap +0.54, closed -11%, Wilcoxon p = 0.312 -> does not hold
- **Verdict: Partially supported** (a part holds on a target if the median gap closes by >=50% vs the paper-style reference and a one-sided paired Wilcoxon gives p<0.05; H2 holds on a target if H2a (Adam) or H2b (B=30 CPU-s) holds)
