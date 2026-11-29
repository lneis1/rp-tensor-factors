# Plan (phases and gates)

Status legend: [ ] todo · [~] in progress · [x] done. GATE = go/no-go checkpoint.

## Phase 0: Novelty + Monte Carlo v0 [x]
See `experiments/00_sim_v0/README.md`, `docs/literature.md`.

## Phase 1: Problem detection on real data (1–2 wk) GATE [~]
- [x] Loader: OSAP VW deciles → `data/processed/osap_deciles.npz`, tensor (636, 10, 106), all full-coverage signals
- [ ] Choose the C ≈ 37–50 subset (mirror Lettau–Pelger's list)
- [x] Risk-free rate → excess returns (`rptensor.data.french.load_rf`; the .npz stays raw)
- [~] Replicate Lettau–Pelger (exp 01: qualitative on 106 signals; 0.36 vs 0.16): RP-PCA vs PCA on flattened 10C, γ ∈ {−1, 0, 10, 20}; target OOS SR ≈ 0.45 vs 0.17
- [x] **Decisive** (exp 01): K = 5 residuals → $\hat C=\frac1{TC}\sum_t \hat E_t\hat E_t^\top$; report correlation structure, $\lambda_{\max}/\bar\lambda$
- [x] Is the 10 × C mean matrix approximately low-rank? (exp 01: consistent with rank 1–2 after decile demeaning)
- GATE: ρ small → proceed · ρ large → whitening = contribution #1 · mean not low-rank → drop tensor-APT angle

## Phase 2: Formulation (1 wk) [ ]
$X_t=\sum_k f_{kt}a_kb_k^\top+E_t$, $\mathrm{Cov}(\mathrm{vec}E_t)=\Sigma_C\otimes\Sigma_D$, $E[X_t]=\sum_k\mu_ka_kb_k^\top$.
Assumptions (factor-strength rates), identification, estimand.

## Phase 3: Method (2–3 wk) [ ]
RP-ISO (CP), RP-HOOI (Tucker); separable whitening (alternating GLS); data-driven γ
(mean-channel SNR test; rolling CV backup); K via eigenvalue ratio on $M_\gamma$; multiple starts.

## Phase 4: Theory (3–5 wk, parallel) [ ]
Prop 1 spike bound (Gordon / Gaussian matrix concentration) · Prop 2 detection threshold ·
Thm 1 consistency + rates (fixed γ) · stretch: asymptotic normality (adapt Chen–Han–Yu).

## Phase 5: Simulations (2 wk) [ ]
DGP calibrated to Phase 1; vary SR, σ, T, γ, ρ, loading sparsity; all estimators;
overlay theoretical thresholds on detection curves (key figure).

## Phase 6: Empirics + benchmarking (3 wk) [ ]
Rolling OOS (240m estimate / 1m test, identical for all).
Baselines: PCA, RP-PCA, CP-ISO, Tucker, 3D-PCA, FF5+MOM, (Bryzgalova et al. targets).
Metrics: OOS tangency SR; RMS α; $R^2_{xs}$; unexplained variance; #parameters; loading stability.

## Phase 7: Validation / robustness (2 wk) [ ]
Ledoit–Wolf SR-difference test, GRS, bootstrap CIs; subperiods; EW vs VW; K, γ;
alternative characteristic sets; quintiles; turnover / costs; interpret $a_k$, $b_k$.

## Phase 8: India (2–3 wk) [ ]
JKP India 3 × 153 first; LSEG / Prowess deciles if access.

## Phase 9: Writing + submission (3–4 wk) [ ]
arXiv (q-fin.ST, stat.ME) + SSRN after Phases 1–6 · conference (SoFiE, ICAIF, IGIDR) ·
journal: JFEC / JBES if Thm 1 holds, else J. Empirical Finance / Pacific-Basin Finance J.
