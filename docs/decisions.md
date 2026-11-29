# Decision log

Newest first. One entry per decision or result that changes direction.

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
