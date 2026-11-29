# Exp 01: Phase 1, problem detection on real data (30 Nov 2026)

## Question
1. Does RP-PCA beat PCA out of sample on the flattened OSAP tensor, as in Lettau–Pelger (LP)?
2. After K = 5 factors, how correlated is the noise across deciles?
3. Is the 10 × C matrix of mean returns approximately low-rank?

## Setup
- **Data.** OSAP release 202510, value-weighted deciles, 1972-01 to 2024-12: T = 636, 10 deciles ×
  C = 106 signals (N = 1060). Excess of Ken French's monthly RF (SHA-256 of the file used is in
  `results.json`).
- **Not a like-for-like replication.** We use all 106 full-coverage signals, not LP's 37
  characteristics; `STreversal` is missing (incomplete coverage); the data source and sample differ.
  The targets (OOS SR ≈ 0.45 RP-PCA vs 0.17 PCA at K = 5) are as recorded in `docs/plan.md`;
  they were not re-checked against the paper here.
- **(a)** 240-month rolling window, one-month-ahead, OOS 1992-01 to 2024-12 (396 months). Loadings
  from $M_\gamma$ (γ = −1 is PCA); factors by cross-sectional regression; tangency weights
  $\hat\Sigma_F^{-1}\hat\mu_F$ from the window, not rescaled. OOS α is the time average of
  $x_t-\hat U\hat f_t$. $R^2_{xs}=1-\sum_n\alpha_n^2/\sum_n(\bar x_n-\text{mean}(\bar x))^2$
  (demeaned denominator, so it can be negative). Definitions are in `rptensor.backtest`; they were
  not checked against LP's code.
- **(b)** Full-sample K = 5 fits: PCA, RP-PCA (γ = 10), CP RP-Tensor (γ = 10).
  $\hat C=\frac1{TC}\sum_t\hat E_t\hat E_t^\top$.
- **(c)** Singular values of the full-sample mean excess-return matrix, raw and with each signal's
  decile average removed. Noise benchmark: block-bootstrap mean matrix minus the sample one.
- **Uncertainty.** Circular block bootstrap, block 12, B = 2000, seed 20261130. In (a) it resamples
  OOS months with loadings and weights fixed; in (b) it holds the fitted loadings fixed. Neither
  includes all estimation uncertainty. Intervals below are ±2 s.e., not adjusted for the many
  K / γ comparisons.

## Result

### (a) Out of sample: RP-PCA beats PCA, but falls short of the 0.45 target
![OOS](fig1_oos.png)

K = 5:

| | OOS SR (monthly) | RMS α (%/month) | $R^2_{xs}$ |
|---|---|---|---|
| PCA | 0.162 ± 0.110 | 0.159 ± 0.038 | 0.14 ± 0.28 |
| RP-PCA γ = 0 | 0.190 ± 0.099 | 0.145 ± 0.036 | 0.29 ± 0.25 |
| RP-PCA γ = 10 | 0.355 ± 0.096 | 0.098 ± 0.035 | 0.67 ± 0.18 |
| RP-PCA γ = 20 | 0.370 ± 0.095 | 0.100 ± 0.036 | 0.66 ± 0.18 |
| γ = 10 minus PCA (paired) | +0.192 ± 0.093 | −0.061 ± 0.017 | +0.53 ± 0.16 |

OOS Sharpe ratio for all K:

| K | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| PCA | 0.122 | 0.144 | 0.139 | 0.147 | 0.162 | 0.229 |
| γ = 0 | 0.122 | 0.145 | 0.142 | 0.149 | 0.190 | 0.272 |
| γ = 10 | 0.123 | 0.162 | 0.168 | 0.258 | 0.355 | 0.375 |
| γ = 20 | 0.125 | 0.196 | 0.200 | 0.281 | 0.370 | 0.389 |

- For γ = 10 and 20, the paired Sharpe gain over PCA is more than 2 s.e. for K = 4–6, but not for
  K ≤ 3. Their RMS α and $R^2_{xs}$ gains exceed 2 s.e. at every K.
- Sensitivities at K = 5 (Sharpe: PCA / γ = 10 / γ = 20; full tables in `results.json`):
  OOS ending 2017-12: 0.149 / 0.366 / 0.382. Without the four thin-portfolio signals (AdExp,
  GrAdExp, Mom6mJunk, RDAbility; C = 102): 0.168 / 0.346 / 0.365. Neither closes the gap to 0.45.
  The effects of the signal set, the missing `STreversal` and the metric definitions are **untested**.

### (b) Residuals are clearly correlated across deciles
![Residual correlation](fig2_residual_corr.png)

| K = 5 fit | unexplained var. | mean lag-1 corr | $\lambda_{\max}/\bar\lambda$, corr | $\lambda_{\max}/\bar\lambda$, $\hat C$ | per-signal lag-1, 10–90% |
|---|---|---|---|---|---|
| PCA | 0.127 | 0.180 ± 0.018 | 1.84 ± 0.07 | 2.20 ± 0.07 | 0.04 to 0.30 |
| RP-PCA γ = 10 | 0.129 | 0.186 ± 0.018 | 1.86 ± 0.07 | 2.22 ± 0.07 | 0.05 to 0.31 |
| CP RP-Tensor γ = 10 | 0.160 | 0.298 ± 0.023 | 2.07 ± 0.12 | 2.35 ± 0.12 | 0.11 to 0.46 |

- **Banded pattern.** Neighbouring deciles are positively correlated (largest at the two ends, about
  0.20–0.24); most pairs four or more deciles apart are negative (down to −0.14). A single positive-ρ AR(1) cannot
  produce negative values. Some may be mechanical (factor removal; value-weighted deciles of one
  sort adding up to roughly the same market). We have **not** measured how much.
- **Size.** For scale, an AR(1) correlation matrix has $\lambda_{\max}/\bar\lambda$ = 1.47, 1.78 and
  2.68 at ρ = 0.2, 0.3 and 0.5. Exp 00 simulated only ρ = 0 and ρ = 0.5.
- **Unequal variances.** In $\hat C$, deciles 1 and 10 have about 2.4 times the residual variance of
  the middle deciles (RP-PCA: 1.59 and 1.71 vs 0.68–0.72, relative to the average).
- **Separability is only approximate at best.** The lag-1 correlation varies widely across signals.
  This spread includes sampling noise, and no formal test of $\Sigma_C\otimes\Sigma_D$ was run.
  Correlation across signals (mode 2) was not examined.
- **Tensor caveats.** The CP fit leaves more variance unexplained, so its residuals may contain
  omitted factor structure. It is also not fully converged: going from 30 to 90 iterations raises
  the objective from 3.055 to 3.063, changes correlations by up to 0.053, and lowers its
  correlation eigenvalue ratio from 2.07 to 1.90. The table and figure use 30 iterations.
- Demeaning the residuals changes no PCA / RP-PCA correlation by more than 0.003.

### (c) The mean matrix is dominated by few components
![Mean spectrum](fig3_mean_spectrum.png)

| | singular values 1–4 (%/month) | cum. share of squares, ranks 1–3 | above conservative bar | above same-rank 95% noise | est. non-noise share of squared norm |
|---|---|---|---|---|---|
| Raw | 20.62, 3.39, 2.00, 1.03 | 95.6, 98.2, 99.1% | 1 | ranks 1–3 | 0.89 |
| Decile-demeaned | 4.52, 2.02, 1.07, 0.90 | 71.4, 85.7, 89.7% | 1 | rank 1 (rank 2: 2.02 vs 2.08) | 0.66 |

- The raw 95.6% is mostly the common level (market premium), so it says little about the
  cross-section. The decile-demeaned row is the informative one.
- Its first decile vector rises monotonically and loads most on decile 1:
  (−0.76, −0.30, −0.11, −0.03, 0.07, 0.08, 0.15, 0.21, 0.27, 0.41). The second is U-shaped
  (curvature) and borderline. No uncertainty was computed for these vectors.
- The conservative bar (the largest noise value, applied to every rank) has little power beyond
  rank 1. "Not detected" does not mean zero.
- OSAP orients signals so that decile 10 is the side the original study predicts to earn more.
  Reversing one signal's decile order can change the matrix's rank, so this convention helps align
  slopes. It is also based on published results whose samples overlap ours.

## Other limitations
- Signals are chosen for full 1972–2024 coverage, and come from published research. The "OOS"
  period is out of the estimation window, not out of the publication sample.
- Raw-to-excess conversion subtracts the same RF from all portfolios.

## Takeaway
1. **Replication: qualitative only.** The mean penalty raises the K = 5 OOS Sharpe from 0.16 to
   0.36–0.37 and cuts pricing errors. PCA is close to its 0.17 target; RP-PCA is below 0.45.
2. **Noise: not isotropic.** Decile correlation and unequal variances are both well away from the
   iid case in which exp 00's tensor advantage appeared.
3. **Mean matrix: consistent with low rank.** One decile-slope component is clearly detected; a
   second is borderline. This is necessary, not sufficient, for a tensor APT: it does not show that
   CP loadings fit returns or improve pricing (the CP fit explains less variance than PCA here).

**Gate (proposed, not yet decided).** Keep the tensor-APT angle. Do not treat ρ as "small":
the plan sets no threshold, and these data fall between the two cases simulated in exp 00. Next,
simulate with the estimated $\hat C$ as decile noise covariance, with and without whitening, to
decide whether whitening is contribution #1.

## Reproduce
```bash
python -m rptensor.data.osap                      # from the repo root
cd experiments/01_phase1_real_data
python run_phase1.py && python plot_phase1.py     # about 2 min; downloads RF on first use
```
