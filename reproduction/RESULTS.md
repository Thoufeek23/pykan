# KAN reproduction + extensions: results

Paper: Liu et al., *KAN: Kolmogorov-Arnold Networks* (arXiv 2404.19756). All numbers are from `results/*.csv|json`; seeds 0,1,2 unless stated. Values are mean unless stated. **Headline: the qualitative story (KAN beats MLP in few-parameter regimes, MLPs plateau, KAN ~10x slower, KAN resists forgetting better) reproduces; the paper's clean G^-3/G^-4 scaling and machine-precision symbolic recovery do not reproduce in our setup, and large-G training is unstable.** **Hypotheses:** H1 (label noise) partially supported; H2 (equal compute) partially supported; H3 (more forgetting in 2D) not supported; H4 (hybrid MLP+KAN) partially supported, for KAN→MLP only.

## 1. Environment
| Item | Value |
|---|---|
| Hardware | Intel Core i7-1255U (12 logical cores), 15.7 GB RAM, no GPU. Device: `cpu` |
| OS | Windows 11 Home 10.0.26200 |
| Software | Python 3.11.0, torch 2.15.0, **pykan 0.2.8**, numpy 2.4.6, pandas 3.1.1, matplotlib 3.11.2, sympy 1.14.0 (full list: `results/pip_freeze.txt`) |
| API used | `KAN(...)`, `model.fit(dataset, opt=..., steps=..., update_grid=...)`, `model.refine(G)` (returns a new, function-preserving model), `model.prune()`, `model.auto_symbolic(lib=...)`, `model.symbolic_formula()`. The older `model.train` / `initialize_grid_from_another_model` do not exist in this version. |

## 2. Reproduction (Part A)
"Converged seeds" = seeds whose KAN [2,1,1] train RMSE at G=20 is < 1e-2 (seeds 0,1 in float32; seed 2 sits in a bad local minimum at train RMSE ≈ 0.4–0.6 for all G; this rule was applied after seeing results). "Median error" = sqrt of the median squared test error.

| Claim | Paper result | Our result | Match? | Notes |
|---|---|---|---|---|
| R1a: staircase loss curves | Visible steps at each grid extension | Clear for [2,5,1] up to G=200 (`r1_loss_curves.png`). From G=500 the train loss jumps up (≈5e-6 mean at G=200 to 1.4e-1 at G=500 and 8.7e-1 at G=1000) and test blows up. | Partial | Large-G failure in all 3 recipes: default, grid-update-first-stage-only (R1b), float64 (R1c). |
| R1b: U-shaped test loss for [2,5,1], min near G≈50 | U-shape, min ≈ G 50 | U-shape yes. Mean test RMSE: 4.0e-4 (G=10, min), 1.2e-3 (G=20), 1.7e-2 (G=50), 6.6e-2 (G=100). Per-seed argmin G = 20, 10, 10. | Partial | Minimum is at G≈10, not 50. Median error stays ≈3e-5 until G=50, so the mean-RMSE rise is driven by a few outlier test points. |
| R1c: [2,1,1] beats [2,5,1] | [2,1,1] lower | Mean RMSE, best over G: [2,1,1] 6.5e-4 (converged f32 seeds) / 5.7e-4 (f64) vs [2,5,1] 4.0e-4. Median error: [2,1,1] 9.0e-6 (f32) / ≈5e-6 (f64) vs [2,5,1] 2.7e-5. All-seed f32 [2,1,1]: 1.2e-1 (one failed seed). | Partial | No by mean RMSE; yes by median error. |
| R1d: [2,1,1] test RMSE ∝ G^-3 (mean); ~G^-4 (median) | slopes -3 and ≈-4 | Fitted slopes (G=3–50 / 3–100). **Mean RMSE:** f32 converged -0.27 / +0.51; f64 -1.5 / -0.72. **Median error:** f32 converged -2.6 / -1.9; f64 (3 seeds) -3.1 / -2.7. Slope over G=3–1000 is positive (+0.4 to +2.7). | Partial | Median error approaches G^-3 below G≈50–100 (not -4); mean RMSE does not follow G^-3. `results/r1_slopes.csv`, `r1_variants_scaling.png`. |
| R2: KAN α≈4; MLPs plateau quickly | KAN ≈ 4, MLP flat | **MLP plateau reproduced:** α = 0.15–0.5 for all depths and targets. **KAN α not reproduced:** x·y α≈3.4 but over only 3 points (72–114 params); exp: 0.43; 20D: no usable fit. KAN saturates at ~1e2–1e3 params, then degrades. Best test RMSE: x·y KAN 1.5e-4 (114 params) vs MLP 3.0e-4 (6.8e3 params); 20D KAN 3.4e-4 (294 params; median over seeds 3.3e-6 at G=20) vs MLP 9.1e-3 (8.2e3 params); exp KAN converged seeds 4.4e-4 vs MLP 1.7e-3. | Partial | KAN is better with 20–60x fewer parameters; the N^-4 slope is not demonstrated. `r2_alphas.csv`. 20D not 100D. |
| R3: recovers `1.0·e^(1.0y²+1.0·sin(3.14x))`, machine-precision loss | [2,1,1], loss ≈ machine eps | See table below. Pruned to [2,1,1] in 2/3 seeds (λ=1e-3), 0/3 (λ=1e-2). Correct formula in 3/3 (λ=1e-3) and 2/3 (λ=1e-2). Best test RMSE 1.4e-5; typical 3e-4 to 3e-3; not machine precision. | Partial | One λ=1e-3 seed and one λ=1e-2 seed hit an LBFGS NaN in the affine retrain; we fell back to the pre-retrain symbolic model (flagged). |
| R4: KAN does not forget, MLP does | KAN retains old peaks | Visually reproduced (`r4_continual.png`). Old-region RMSE after phase 5: KAN 0.24 ± 0.02 vs MLP 1.7e2 ± 1.5e2. | Partial | KAN does **not** retain perfectly: old-region RMSE is 0.19–0.24 vs 6.7e-5 for joint training; peak 1 gets distorted (overshoots to ≈2). MLP number is dominated by extrapolation blow-up (predictions up to ≈230), so it overstates forgetting. |
| R5: KAN ~10x slower than MLP at equal params | ≈10x | Per LBFGS step, KAN/MLP median 7.4x (exp), 9.4x (x·y); range 4.4x–80x. Per forward+backward pass: median 15x / 22x. Ratio grows with G: 26–45x at G=1000. | Yes | Clean serial run, 4 threads (`results/r5_timing.csv`, depth-2/3/4 MLPs matched to KAN params). |

**R3 detail** (pipeline: [2,5,1], G=5, 50 LBFGS steps with entropy reg, prune, refit, auto_symbolic with lib x, x², sin, exp, tanh, log, affine retrain). Primary config declared in advance: λ=1e-3.

| λ | seed | pruned shape | recovered formula (rounded) | test RMSE |
|---|---|---|---|---|
| 1e-3 | 0 | [2,1,1] | 0.995·exp(1.02·y² + 1.003·sin(3.142x)) + 0.005 (NaN fallback, affine not retrained) | 2.8e-3 |
| 1e-3 | 1 | [2,1,1] | 0.999·exp(1.008·y² + 1.001·sin(3.141x)) + 0.001 | 2.9e-4 |
| 1e-3 | 2 | [2,2,1] | 1.0·exp(1.001·y² + 1.0·sin(3.142x)) | 1.5e-5 |
| 1e-2 | 0 | [2,2,1] | 1.0·exp(0.978·y² + 1.0·sin(3.142x)) | 1.4e-5 |
| 1e-2 | 1 | [2,2,1] | wrong (3.07·exp(0.998·sin(3.14x) + 1.41·sin(1.4y − 1.57)) − …); NaN fallback | 1.1e-1 |
| 1e-2 | 2 | [2,2,1] | correct main term + spurious 0.013·sin(0.881x − 1.245) | 1.1e-3 |

## 3. Hypotheses (Part B)
All four hypotheses were run. Each was developed on its own branch (`h1-label-noise`, `h2-equal-compute`, `h3-2d-forgetting`, `h4-hybrid`) and merged into `master`; the commit history on each branch shows who did what.

### H1: label noise
*Hypothesis:* adding label noise shrinks the best grid size G* and reduces KAN's advantage over MLPs.

*Setup (fixed before running):* f(x,y) = exp(sin(πx)+y²). 1000 labelled points split 800 train / 200 validation, with Gaussian noise σ ∈ {0, 0.01, 0.05, 0.1} on train **and** validation labels (the same noise draw scaled by σ, so runs are paired across σ); 1000 clean test points. KAN [2,1,1], grid extension G = 3,5,10,20,50,100, 200 LBFGS steps per grid (R1 recipe, float32). MLP depth 4, width ∈ {10, 28} (the two best R2 shapes), 1800 LBFGS steps. **G\*, the MLP width and the MLP checkpoint (every 50 steps) are all chosen on validation RMSE**; we report clean-test RMSE. 10 seeds (0–9). Primary statistic: median over seeds. Pre-declared tests: Spearman(σ, G\*) < 0 and Spearman(σ, log KAN/MLP) > 0 over all 40 (σ, seed) pairs, plus one-sided paired Wilcoxon σ=0.1 vs σ=0; each part needs both at p < 0.05. Run on Google Colab (Intel Xeon @ 2.20 GHz, 2 vCPU, Python 3.13, torch 2.14.1+cpu, pykan 0.2.8; `results/h1_pip_freeze_colab.txt`): 80 jobs, 3.5 CPU-hours (median 3.9 min per KAN run, 1.4 min per MLP run). Code: `src/h1_label_noise.py`; notebook: `notebooks/h1_label_noise_colab.ipynb`.

*Primary result (all 10 seeds; `results/h1_table.csv`, `h1_stats.json`, `h1_per_seed.csv`):*

| σ | median G* (IQR) | KAN test RMSE | MLP test RMSE | KAN/MLP (median) | KAN wins | oracle KAN/MLP |
|---|---|---|---|---|---|---|
| 0 | 50 (50–100) | 1.1e-2 | 1.6e-3 | 6.65 | 4/10 | 0.52 |
| 0.01 | 15 (10–87.5) | 3.1e-3 | 3.8e-3 | 0.82 | 6/10 | 0.73 |
| 0.05 | 10 (5–87.5) | 1.4e-2 | 1.1e-2 | 1.16 | 4/10 | 0.92 |
| 0.1 | 15 (5–50) | 2.7e-2 | 2.2e-2 | 1.05 | 5/10 | 0.84 |

Spearman(σ, G\*) ρ = −0.36, p = 0.024; Wilcoxon (G\* smaller at σ=0.1) p = 0.031. Spearman(σ, log KAN/MLP) ρ = −0.01, p = 0.94; Wilcoxon (ratio larger at σ=0.1) p = 0.58.

**Verdict: Partially supported.** H1a (G\* shrinks with noise) is supported by both pre-declared tests. H1b (the KAN advantage shrinks) is **not** supported on all 10 seeds. The reason is not noise. KAN seeds 2, 5, 6 and 8 fail to optimise at **every** σ (train RMSE 0.13–0.56, far above σ; the same failure as R1 seed 2). They give KAN/MLP ratios of 16–368 regardless of noise and swamp the medians: at σ=0 the median KAN loses to the MLP (6.65), although the oracle ratio is 0.52.

*Exploratory, post hoc (`results/h1_converged.md`, `figures/h1_summary_marked.png`):* excluding KAN runs whose train RMSE at G\* exceeds σ + 0.05 removes exactly seeds 2, 5, 6 and 8 at every σ (n = 6 seeds left).

| σ | median G* (IQR) | KAN test RMSE | MLP test RMSE | KAN/MLP (median) | KAN wins |
|---|---|---|---|---|---|
| 0 | 50 (27.5–87.5) | 2.8e-4 | 1.7e-3 | 0.14 | 4/6 |
| 0.01 | 10 (10–10) | 2.5e-3 | 4.1e-3 | 0.60 | 6/6 |
| 0.05 | 5 (5–8.75) | 1.0e-2 | 1.2e-2 | 0.93 | 4/6 |
| 0.1 | 5 (3.5–8.75) | 1.7e-2 | 2.4e-2 | 0.81 | 5/6 |

Here G\* falls 50 → 10 → 5 → 5 (Spearman ρ = −0.76, p = 1.4e-5), and the KAN advantage shrinks from about 7x to about 1.1–1.7x (median ratio 0.14 → 0.60 → 0.93 → 0.81). That trend is not significant with 6 seeds (Spearman ρ = 0.38, p = 0.07; Wilcoxon p = 0.16), and it is not monotone between σ = 0.05 and 0.1. Two further observations:
- With clean labels, validation-based selection is fragile. For seeds 1 and 7 at σ=0, validation RMSE is lowest at large G (50 / 20), but test RMSE is 4–20x worse than at G=10. The large-G blow-up hits a few test regions the 200 validation points do not cover.
- Once σ ≥ 0.01, validation selection matches the test-set oracle closely (median ratio 0.60 vs 0.60 at σ=0.01).

### H2: equal compute and optimizer choice
**Hypothesis.** With Adam or an equal compute budget, MLPs close a meaningful part of the gap to KANs.

**Setup.**
- **Targets:** exp(sin(πx)+y²) and x·y. Data: 800 train / 200 validation / 1000 test.
- **Models:**
  - KAN: [2,1,1] for exp and [2,2,1] for x·y, trained with the paper's recipe (LBFGS; grid 3→5→10→20→50→100; 200 steps per grid).
  - MLP: the best R2 shape (depth 4, width 10 for exp; depth 2, width 80 for x·y), trained with LBFGS (R2 settings) or with Adam (lr 1e-3).
- **Compute and selection:**
  - Each job runs on 1 thread, in float64, with a hard cap of **300 training CPU-seconds**. Evaluation time is not counted.
  - Checkpoints are scored on validation. Test RMSE is read at budgets B = 10, 30, 100 and 300 CPU-s, using the best-validation checkpoint within the budget.
  - "MLP-best" picks LBFGS or Adam by validation.
- **Seeds and machine:** 10 seeds (one seed sets both data and init). Colab: Intel Xeon @ 2.20 GHz, 2 vCPU, Python 3.13.18, torch 2.14.1+cpu, pykan 0.2.8. Total time was 6.2 job-hours (`results/h2_pip_freeze_colab.txt`).
- **Pre-declared test.**
  - Gap = log10(MLP RMSE / KAN RMSE); positive means the KAN is better.
  - Reference = LBFGS-vs-LBFGS gap at the full budget (the paper's setting).
  - H2a = MLP-best gap at the full budget. H2b = MLP-best gap at B = 30.
  - A part holds if the median gap closes by ≥ 50% and a one-sided paired Wilcoxon gives p < 0.05. If the reference gap is ≤ 0, there is no KAN advantage to close.

**Results** (median test RMSE over 10 seeds; `results/h2_table.csv`, `h2_stats.json`):

| target | B (CPU-s) | KAN | MLP-LBFGS | MLP-Adam | MLP-best | median gap | KAN wins |
|---|---|---|---|---|---|---|---|
| exp | 10 | 6.6e-1 | 3.1e-3 | 3.1e-2 | 3.1e-3 | −2.33 | 0/10 |
| exp | 30 | 6.4e-1 | 2.5e-3 | 6.6e-3 | 2.5e-3 | −2.33 | 0/10 |
| exp | 100 | 5.2e-1 | 2.4e-3 | 2.3e-3 | 1.9e-3 | −2.34 | 2/10 |
| exp | 300 | 3.5e-1 | 2.4e-3 | 1.3e-3 | 1.4e-3 | −2.32 | 2/10 |
| x·y | 10 | 3.3e-1 | 3.4e-4 | 2.3e-3 | 3.4e-4 | −3.01 | 0/10 |
| x·y | 30 | 2.8e-4 | 3.1e-4 | 2.4e-4 | 2.4e-4 | −0.06 | 2/10 |
| x·y | 100 | 6.9e-5 | 3.0e-4 | 2.1e-4 | 2.2e-4 | +0.54 | 8/10 |
| x·y | 300 | 1.2e-4 | 2.6e-4 | 1.2e-4 | 1.2e-4 | −0.05 | 5/10 |

| target | reference gap | H2a (Adam, full budget) | H2b (B = 30) | holds? |
|---|---|---|---|---|
| x·y | +0.49 (KAN ≈ 3x better) | gap −0.05, 111% closed, p = 0.001 | gap −0.06, 113% closed, p = 0.010 | **yes** |
| exp | −2.11 (no KAN advantage) | n/a | n/a | **no** (nothing to close) |

**Verdict: Partially supported.**
- On x·y, a KAN advantage exists (about 3x at the full budget with LBFGS). MLPs close all of it, either with Adam at the full budget or by stopping both models at 30 CPU-s.
- On exp, the pre-declared test cannot apply. The KAN [2,1,1] got stuck in the known bad local minimum (train RMSE 0.2–0.65 at every G) on **7 of 10 seeds (0, 2, 4, 5, 6, 7, 9)**, even in float64, so the median KAN never beats the MLP.

**Observations.**
- **The KAN needs compute before its advantage appears.**
  - On x·y, the median KAN only overtakes the MLPs after about 30 CPU-s and leads clearly at 100 CPU-s (gap +0.54, 8/10 wins). This lead is not significantly different from the reference (p = 0.31).
  - At 300 CPU-s the KAN's median gets slightly worse, because G = 100 overfits or destabilises (train RMSE rises at G = 100, as in R1). Adam meanwhile keeps improving, so the gap closes again.
  - MLPs reach about 3e-4 in 1–2 CPU-s (`h2_curves.png`).
- **Exploratory, post hoc: exp seeds where the KAN converged (1, 3, 8).**
  - With LBFGS at the full budget, the KAN leads by −0.12, +1.86 and +1.46 decades. MLP-best barely changes this: −0.35, +1.79, +1.73.
  - So on a converged exp KAN, Adam does **not** close the gap. Only a small budget does: at B ≤ 30 the MLP wins on all three seeds, because the KAN is still at G = 3.
- **B = 10 is partly a measurement artifact.** The first KAN checkpoint comes after a 50-step chunk, which costs about 10–12 CPU-s. At B = 10 the KAN is therefore scored at initialisation. B = 30 (the pre-declared main budget) is not affected.
- **Adam vs LBFGS for the MLP:**
  - LBFGS is better at small budgets.
  - Adam overtakes it by 100–300 CPU-s on both targets: it was chosen in 7/10 (exp) and 10/10 (x·y) seeds at 300 CPU-s.
  - LBFGS plateaus early, around 2.4e-3 for exp and 2.6e-4 for x·y, matching R2.

**Bottom line.** When the KAN trains successfully, its advantage depends on compute. MLPs match or beat it at small budgets (≤ 30 CPU-s on one thread). With Adam at 300 CPU-s, MLPs fully close the gap on x·y but not on exp. KAN [2,1,1] on exp is unreliable to train (7/10 failures here, 4/10 in H1), and this unreliability matters more for the comparison than the optimizer does.

### H3: forgetting in 2D continual learning
**Hypothesis.** In 2D, KANs forget more than in 1D. A spline covers a whole input axis, so a bump in one quadrant shares splines with the bumps in other quadrants.

**Setup** (`src/h3_forgetting_2d.py`, `notebooks/h3_forgetting_2d.ipynb`).
- **Target:** 4 Gaussian bumps (σ = 0.15), one per quadrant, centred at (±0.5, ±0.5).
- **Phases:** 4 phases, each trained only on one quadrant (order TR, TL, BL, BR). Each phase has 400 train and 500 test points.
- **Training:** copies R4 exactly (Adam lr 1e-2, 1500 full-batch steps per phase). KAN grids stay fixed at G = 20, k = 3, so the default [-1, 1] grid range covers every quadrant.
- **Models:** KAN [2,5,1] (435 params), KAN [2,1,1] (87 params) and MLP [2,16,16,1] (337 params).
- **Control:** joint training on all 4 quadrants (6000 steps).
- **Seeds and machine:** 3 seeds (0, 1, 2), the same as R4. Run locally on macOS in Python 3.13.5, torch 2.14.1, pykan 0.2.8.
- **Pre-declared test:**
  - Forgetting ratio = mean test RMSE on the old quadrants after the last phase ÷ joint-training RMSE.
  - H3 holds if the KAN's 2D ratio is larger than its 1D ratio from R4.

**Results** (old quadrants = Q1–Q3 after phase 4; median over 3 seeds, per-seed values in brackets; `results/h3_forgetting_2d.csv`, `h3_forgetting_2d_per_seed.csv`):

| model | params | old-region RMSE | joint RMSE | ratio |
|---|---|---|---|---|
| KAN [2,5,1], 2D | 435 | 0.088 [0.064, 0.131, 0.088] | 4.0e-4 | **243** [160, 298, 243] |
| KAN [2,1,1], 2D | 87 | 0.199 [0.165, 0.606, 0.199] | 9.2e-2 | 1.8 [1.8, 10.3, 1.8] |
| MLP, 2D | 337 | 16.5 [16.5, 23.1, 3.9] | 3.2e-2 | 520 [520, 1101, 119] |
| KAN [1,1] G=200, 1D (R4) | 209 | 0.247 [0.217, 0.258, 0.247] | 3.7e-5 | **6726** [1568, 9391, 6726] |
| MLP, 1D (R4) | 213 | 95.1 [95.1, 380, 36.9] | 1.5e-2 | 7389 [7389, 15676, 2491] |

**Verdict: Not supported.**
- The KAN's 2D forgetting ratio is about 28x **smaller** than its 1D ratio: median 243 vs 6726. Every 2D seed is below every 1D seed.
- The absolute old-region error is also lower in 2D: 0.088 vs 0.247.
- So, by the pre-declared test, KANs do not forget more in 2D than in 1D.

**Observations.**
- **KANs do forget in 2D.**
  - KAN [2,5,1] fits each quadrant to about 7e-4 RMSE right after learning it.
  - One phase later, the error on that quadrant jumps to 0.06–0.15 (`h3_forget_matrix.png`).
  - After the last phase, the old quadrants sit at 0.06–0.13, about 220x the joint-training floor.
  - So the forgetting is clearly measurable. It is just not worse than in 1D.
- **The KAN still forgets far less than the MLP.** The MLP's old-region RMSE of 3.9–23 is mostly caused by predictions blowing up in quadrants it is not trained on (`h3_forgetting_2d.png`), as in R4. So it overstates "forgetting" in the usual sense.
- **KAN [2,1,1] cannot represent the four-bump target.** Even joint training only reaches about 0.09 RMSE. Its low ratio (1.8) reflects underfitting, not good retention, so it should not be read as evidence either way.
- **The ratio depends heavily on its denominator.**
  - The 1D KAN's joint floor (3.7e-5) is 10x lower than the 2D KAN's (4.0e-4). This alone accounts for a factor of about 10 in the ratio.
  - The 1D and 2D tasks also differ in bump width (0.07 vs 0.15), number of regions (5 vs 4) and model size.
  - The 2D-vs-1D comparison therefore shows the direction of the effect, but not its exact size.

### H4: hybrid MLP + KAN
**Hypothesis.** A hybrid with one MLP layer and one KAN layer keeps most of a KAN's accuracy per parameter and its resistance to forgetting, while training faster than a full KAN.

**Setup** (`src/h4_hybrid.py`, `notebooks/h4_hybrid.ipynb`).
- **Models:**
  - MLP [d, h, h, 1] (SiLU).
  - KAN [d, h, 1].
  - MLP→KAN: Linear(d, h) → tanh → KAN layer [h, 1]. The tanh keeps the KAN's inputs inside its [-1, 1] grid.
  - KAN→MLP: KAN layer [d, h] → SiLU → Linear(h, 1).
  - KAN parts use G = 5, k = 3. The hidden width h is chosen per model so the parameter count is closest to a budget of 150, 300 or 600.
- **Accuracy test:** x·y, exp(sin(πx)+y²) and a 20-D target exp(0.01·Σ sin²(πxᵢ/2)). 1000 train / 1000 test points. Every model gets the same Adam loop as R4 (lr 1e-2, 2000 full-batch steps). Final test RMSE is reported.
- **Speed test:** median wall-clock time per Adam step (30 steps after 5 warm-up steps) on the full training set. pykan's symbolic branch and activation saving are switched off for every KAN part (`fast_kan`), as the pykan README advises for custom training loops.
- **Forgetting test:** R4's 1D five-peak test. R4's KAN [1,1] G=200 (209 params) and MLP [1,16,10,1] (213 params) are compared with hybrids at h = 8, G = 20 (KAN→MLP 241, MLP→KAN 248 params).
- **Seeds and machine:** 3 seeds (0, 1, 2), medians reported. Apple M1 Pro CPU, 2 torch threads, float32.
- No pass/fail rule was fixed in advance.

**Accuracy** (median test RMSE; `results/h4_acc_median.csv`, `h4_acc_per_seed.csv`):

| task | budget | KAN | KAN→MLP | MLP→KAN | MLP |
|---|---|---|---|---|---|
| x·y | 150 | 8.8e-4 | 8.0e-4 | 8.2e-4 | 2.1e-3 |
| x·y | 300 | 4.4e-4 | 5.3e-4 | 6.9e-4 | 7.8e-4 |
| x·y | 600 | 4.4e-4 | 2.8e-4 | 5.1e-4 | 6.8e-4 |
| exp | 150 | 5.8e-3 | 1.8e-2 | 7.4e-2 | 3.5e-2 |
| exp | 300 | 5.4e-3 | 1.7e-2 | 3.6e-2 | 3.2e-2 |
| exp | 600 | 4.7e-3 | 1.1e-2 | 1.9e-2 | 1.9e-2 |
| 20-D | 150* | 1.5e-3 | 2.8e-3 | 1.8e-2 | 1.8e-2 |
| 20-D | 300* | 1.5e-3 | 2.8e-3 | 1.9e-2 | 1.7e-2 |
| 20-D | 600 | 9.2e-4 | 7.6e-4 | 1.8e-2 | 1.6e-2 |

\* At 20-D the smallest possible KAN (294 params) and KAN→MLP (282 params) are already near 300, so at budget 150 they have about twice the MLP's and MLP→KAN's parameters.

**Speed** (time per step of the KAN divided by that of each model, range over the three budgets; >1 means faster than the KAN):

| task | KAN→MLP | MLP→KAN | MLP |
|---|---|---|---|
| x·y | 3.2–3.9x | 0.61–0.84x | 9.7–14.0x |
| exp | 3.3–3.9x | 0.60–0.87x | 9.6–13.0x |
| 20-D | 1.3–1.4x | 0.84–1.24x | 9.1–13.1x |

**Forgetting** (1D five-peak test; RMSE on peaks 1–4 after phase 5; `results/h4_forget_median.csv`, `h4_forget_per_seed.csv`):

| model | params | old-region RMSE | joint RMSE |
|---|---|---|---|
| KAN (R4) | 209 | 0.247 [0.217, 0.258, 0.247] | 9.5e-6 |
| KAN→MLP | 241 | 0.311 [0.293, 0.332, 0.311] | 8.9e-4 |
| MLP→KAN | 248 | 0.783 [0.783, 0.684, 1.017] | 3.2e-3 |
| MLP (R4) | 213 | 200 [296, 80.6, 200] | 1.9e-2 |

**Verdict: Partially supported, for KAN→MLP only.**
- **KAN→MLP** trains 3.2–3.9x faster per step than the KAN on the 2D tasks (1.3–1.4x on 20-D).
  - It roughly keeps KAN accuracy on x·y and 20-D. It is better than the KAN at 600 params on both, and beats the KAN in 5/9 (x·y) and 3/9 (20-D) seed-budget runs.
  - On exp it is 2.3–3.2x worse than the KAN (0/9 wins). It is still 1.5–21x better than the MLP on every task.
  - It forgets slightly more than the KAN (0.31 vs 0.25) and far less than the MLP.
- **MLP→KAN** fails on both counts.
  - It is not faster than the KAN (0.6–1.2x).
  - Its accuracy falls to MLP level on exp and 20-D (4–19x worse than the KAN). It matches the KAN only on x·y.
  - It forgets about 3x more than the KAN.

**Observations.**
- **Which way round the layers go matters.** With the KAN layer on the raw inputs, the network still learns one smooth 1D function per input coordinate, which suits these additive targets. With the KAN after a Linear + tanh layer, it only sees mixed, squashed features and loses most of that advantage.
- **The pure KAN is still 9–14x slower per step than a parameter-matched MLP.** This matches R5 (about 10x). The fastest hybrid narrows the gap to about 3x on the 2D tasks.

## 4. Deviations from the spec / paper
- **Grid updates:** all stages use pykan's default `update_grid=True` (the pykan grid-extension tutorial default). My first attempt with `update_grid=False` broke [2,1,1] (hidden-node range [-1,2] outside the fixed grid) and was discarded. Variant R1b (grid updated only in the first stage) behaves the same at large G.
- **Precision:** everything runs in float32 (torch default). pykan's tutorials use float64; R1c repeats [2,1,1] in float64 (3 seeds). It converged on all 3 seeds, but note float64 also changes the random init, so seeds are not comparable across precisions. R2, R3 and R4 were **not** rerun in float64.
- **Steps:** [2,5,1] and [2,2,1] use 200 LBFGS steps for G ≤ 100 and only **50 for G ≥ 200** (CPU cost; 1350 total steps instead of 1800). [2,1,1] uses the full 200 per grid. One "step" = one `optimizer.step` (≤25 function evaluations).
- **R2:** 20-D target instead of 100-D, KAN [20,1,1] with G ≤ 100 only (200 steps each). The exp panel reuses the R1 [2,1,1] runs. MLP depth = number of hidden layers (2,3,4), widths {6,10,16,28,48,80}, kept if 80 ≤ params ≤ 1.2e4; 1800 LBFGS steps, **final-step** test RMSE reported. Fitted α is over mean test RMSE; the KAN fit stops at the argmin.
- **Seeds:** one seed sets both the dataset and the init, so seed-to-seed variance includes data variance. Seed 2 of [2,1,1] never leaves a local minimum, which dominates every mean involving that model; we report converged seeds and medians alongside and flag the post hoc rule.
- **R3:** both λ=1e-3 (primary, declared first) and 1e-2 are reported; a NaN fallback was added to the affine retrain; "correct formula" means the exp(≈y² + ≈sin(πx)) term is present with coefficients within a few % (extra small terms noted). Prune thresholds are pykan defaults.
- **R4:** the optimizer, learning rate and steps (Adam, 1e-2, 1500 per phase), widths and Gaussian parameters were fixed before running and not tuned. KAN grids are not updated during phases, and the 1D test regions are ±0.2 around each peak.
- **R5:** timings from a separate clean serial run, not the (contended) R2 runs.
- **H1:** G ≤ 100 (G=500/1000 diverged in R1 and cost ~45 min per run; G=200 was already past the optimum). G\* is chosen on a noisy validation split, not on test; the oracle ratio is reported only for comparison. The converged-run analysis and its σ+0.05 rule were added after seeing the results. H1 ran on Google Colab (Xeon, 2 vCPU), not on the R1–R5 laptop; every H1 comparison is between models trained in that same environment.
- pykan's per-call checkpoint saving was patched off (`MultKAN.log_history`); it breaks parallel runs and does not affect training.
- **H2:**
  - **Compute measure.** Compute is measured as process CPU time on one thread, not wall-clock, because the Colab VM is shared. Colab hardware differs from the laptop used for R1–R5.
  - **Precision.** H2 runs in float64; R1–R5 and H1 use float32.
  - **Chunked training.**
    - KAN and MLP-LBFGS train in chunks (50 KAN steps, 10 MLP-LBFGS steps), and each chunk starts a fresh LBFGS history.
    - The KAN grid is updated only in the first chunk of each grid. That chunk is 50 steps, so this matches pykan's update every 5 steps up to step 50.
    - MLP-LBFGS stops early after 5 chunks with no improvement.
  - **Budget overshoot.** Jobs stop at the first checkpoint past 300 CPU-s (up to 342 s). Scoring only uses checkpoints at or below each budget.
  - **Reporting.** The exp "converged seeds" analysis is post hoc.
- **H3:**
  - 3 seeds and no significance test, the same as R4.
  - Run on a different machine from R4. This affects only accuracy, which does not depend on the machine beyond float32 rounding.
  - The run log was not committed.
- **H4:**
  - At 20-D, budgets 150 and 300 are not parameter-matched for the KAN and KAN→MLP (see the table note).
  - Times are wall-clock per step on an M1 Pro. They are comparable within H4 only, not with R5 or H2.
  - The first H4 run left pykan's symbolic branch on, which inflated every KAN time. It was re-run with it off. Test RMSE was bit-identical before and after, confirming the fix changed only the timing.
  - The forgetting results come from the first run. They do not depend on timing, so they were not re-run.
  - 3 seeds, no significance tests, and no pass/fail rule fixed in advance.

## 5. Figure index (`figures/`)
| File | Description |
|---|---|
| `r1_loss_curves.png` | Train/test RMSE per LBFGS step for KAN [2,5,1] and [2,1,1] (staircase; band = min/max over seeds) |
| `r1_scaling_vs_G.png` | Test RMSE (mean, median) and train RMSE vs G, with G^-2, G^-3, G^-4 reference lines |
| `r1_variants_scaling.png` | [2,1,1] converged seeds: default vs grid-update-first-only vs float64 |
| `r2_scaling_exp.png`, `r2_scaling_xy.png`, `r2_scaling_hd.png` | Test RMSE vs parameter count (log-log), KAN vs MLP depths 2/3/4, with N^-4 and N^-4/d lines |
| `r3_step1_trained.png`, `r3_step2_pruned.png`, `r3_step3_symbolic.png` | `model.plot()` at each stage (λ=1e-3, seed 0) |
| `r4_continual.png` | 3×5 grid (data / KAN / MLP) after each of 5 phases, seed 0; y-axis clipped to [-0.3, 1.5] |
| `r4_forgetting_region1.png` | Test RMSE on region 1 after each phase |
| `h1_rmse_vs_G.png` | H1: KAN median validation (noisy) and test (clean) RMSE vs G for each σ; dotted = MLP at the same σ |
| `h1_summary.png` | H1: per-seed G\* and KAN/MLP test-RMSE ratio vs σ, all 10 seeds (primary analysis) |
| `h1_summary_marked.png` | H1: same, failed KAN runs hollow, medians over converged runs (exploratory) |
| `demo_terminal.png` | Terminal-style render of `logs/demo_output.txt` |
| `h2_curves.png` | H2: median test RMSE (IQR band) vs training CPU-seconds for KAN-LBFGS, MLP-LBFGS and MLP-Adam, per target |
| `h2_gap.png` | H2: per-seed gap log10(MLP-best/KAN) at each budget, with the LBFGS-vs-LBFGS reference line |
| `h3_forgetting_2d.png` | H3: predictions of each model after each phase (seed 0; colour clipped at 1.5) |
| `h3_forget_matrix.png` | H3: median test RMSE per quadrant (columns) after each phase (rows), per model |
| `h3_forgetting_bars.png` | H3: old-region RMSE after the last phase vs the joint-training control |
| `h3_2d_vs_1d.png` | H3: forgetting ratio, 2D vs 1D (R4): the pre-declared test |
| `h4_acc.png` | H4: test RMSE vs parameter budget for MLP, KAN and both hybrids, per task |
| `h4_time.png` | H4: time per Adam step at about 300 params, and slowdown relative to the MLP |
| `h4_forget.png` | H4: 1D forgetting (R4 test): old-peak RMSE after the last phase vs the joint-training control, for the KAN, MLP and both hybrids |

Other files: `demo.py` (~25 lines of code; KAN [2,5,1] → grid extension → prune → symbolic; output `logs/demo_output.txt`, formula `1.001·exp(1.0·y² + 1.0·sin(3.142x)) − 0.001`, test RMSE 3.6e-4), `run_all.sh` (end-to-end driver; not re-run as a single script, since the actual runs were launched in stages), per-run logs in `logs/`.
