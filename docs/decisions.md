# Decision log

Newest first. One entry per decision or result that changes direction.

## 2026-11-30: exp 01, Phase 1 on real data (GATE not yet decided)
- OSAP 106 signals, excess of Ken French RF, 240m rolling, OOS 1992-2024.
- K = 5 OOS monthly SR: PCA 0.16, RP-PCA γ=10 0.36, γ=20 0.37 (γ=10 minus PCA +0.19 ± 0.09).
  Qualitative LP replication; short of the 0.45 target. Not like-for-like (106 signals, no
  STreversal). Ending OOS in 2017 or dropping thin signals does not close the gap.
- K = 5 residuals (RP-PCA): lag-1 decile correlation 0.19, negative at long lags;
  λmax/mean λ 1.86 (correlation), 2.22 (Ĉ); end deciles about 2.4x middle-decile variance.
  CP tensor residuals are more correlated but sensitive to convergence (30 vs 90 iterations).
- Decile-demeaned mean matrix: rank 1 clearly detected (71% of squared norm), rank 2 borderline.
- Proposed, for Samarth to decide: keep tensor-APT; do not call ρ small; simulate with Ĉ as the
  noise covariance, with/without whitening, before fixing whitening as contribution #1.

## 2026-11-30: OSAP decile loader
- Pinned release 202510 (data to Dec 2024), `deciles_vw`; `openassetpricing==0.1.0`
  (the package now defaults to 202610).
- 1972-01..2024-12 with all 10 deciles in every month, no imputation: T = 636, C = 106;
  73 of 179 signals dropped (reasons printed by `python -m rptensor.data.osap`).
- `STreversal` is dropped (610/636 complete months). It matters for the Lettau–Pelger
  replication, so how to handle it is open.
- AdExp, GrAdExp, Mom6mJunk, RDAbility have decile-months with only 3–5 stocks; kept for now.
- Saved returns are raw decimals, not excess returns.
- Saved as .npz, not the .parquet first planned.

## 2026-11-30: repo created
- Library refactored from exp 00 into `src/rptensor` (shape-general, tests incl.
  numerical checks of the RP objective identity and the Kronecker spike bound).
- Clean variance-only tensor baseline (PCA start only); exp 00's "Tensor" used an RP start.
- Next: Phase 1 data loaders (OSAP deciles first).

## 2026-11-30: data sources fixed
- All core data free: OSAP deciles (main), Ken French 5×5 double sorts (3D-PCA
  replication), JKP global (India). LSEG / Prowess only for optional India deciles.

## 2026-11-29: direction chosen
- Main paper = RP tensor factor model. Missing-data / robust tensor direction dropped
  (crowded: ACT-Tensor, Lettau 2023, Babii–Ghysels–Pan, robust TFA, tail-robust Tucker).
- Novelty: no tensor/matrix RP estimator found; gap flagged by Chen–Han–Yu and
  Babii–Ghysels–Pan, so move fast and post an arXiv/SSRN preprint early.
- Exp 00: works under iid noise; fails under decile-correlated noise → whitening needed.
