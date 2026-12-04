**Exploratory (post hoc): converged KAN runs only.** run excluded if KAN train RMSE at G* > sigma + 0.05 (post hoc, exploratory). Failed seeds per σ: σ=0.0: [2, 5, 6, 8]; σ=0.01: [2, 5, 6, 8]; σ=0.05: [2, 5, 6, 8]; σ=0.1: [2, 5, 6, 8]

| σ | seeds | median G* (IQR) | KAN test RMSE | MLP test RMSE | KAN/MLP (median) | KAN wins | oracle KAN/MLP |
|---|---|---|---|---|---|---|---|
| 0 | 6 | 50 (27.5-87.5) | 2.75e-04 | 1.71e-03 | 0.14 | 4/6 | 0.03 |
| 0.01 | 6 | 10 (10-10) | 2.50e-03 | 4.08e-03 | 0.60 | 6/6 | 0.60 |
| 0.05 | 6 | 5 (5-8.75) | 1.04e-02 | 1.25e-02 | 0.93 | 4/6 | 0.82 |
| 0.1 | 6 | 5 (3.5-8.75) | 1.71e-02 | 2.36e-02 | 0.81 | 5/6 | 0.79 |

- Spearman(σ, G*): ρ = -0.76, p = 1.44e-05 (n = 24)
- Spearman(σ, log KAN/MLP): ρ = 0.38, p = 0.0695
- Wilcoxon σ=0.1 vs σ=0, G* smaller: p = 0.0156; KAN/MLP larger: p = 0.156
- **Verdict: Partially supported** (H1a G* shrinks: True, H1b gap shrinks: False; rule: each part needs both its Spearman and its Wilcoxon test at p<0.05 in the predicted direction)
