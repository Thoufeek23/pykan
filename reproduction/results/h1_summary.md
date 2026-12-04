| σ | seeds | median G* (IQR) | KAN test RMSE | MLP test RMSE | KAN/MLP (median) | KAN wins | oracle KAN/MLP |
|---|---|---|---|---|---|---|---|
| 0 | 10 | 50 (50-100) | 1.12e-02 | 1.65e-03 | 6.65 | 4/10 | 0.52 |
| 0.01 | 10 | 15 (10-87.5) | 3.11e-03 | 3.81e-03 | 0.82 | 6/10 | 0.73 |
| 0.05 | 10 | 10 (5-87.5) | 1.41e-02 | 1.08e-02 | 1.16 | 4/10 | 0.92 |
| 0.1 | 10 | 15 (5-50) | 2.68e-02 | 2.22e-02 | 1.05 | 5/10 | 0.84 |

- Spearman(σ, G*): ρ = -0.36, p = 0.0238 (n = 40)
- Spearman(σ, log KAN/MLP): ρ = -0.01, p = 0.943
- Wilcoxon σ=0.1 vs σ=0, G* smaller: p = 0.0312; KAN/MLP larger: p = 0.577
- **Verdict: Partially supported** (H1a G* shrinks: True, H1b gap shrinks: False; rule: each part needs both its Spearman and its Wilcoxon test at p<0.05 in the predicted direction)
