# Literature map

## Closest work (cite + differentiate)
| Paper | What it does | Gap we fill |
|---|---|---|
| Lettau & Pelger 2020 (JoE; RFS) | RP-PCA: $M_\gamma=\frac1TX^\top X+\gamma\bar x\bar x^\top$ on 370 flattened decile portfolios | ignores 10 × 37 structure; OOS fragile; no data-driven γ |
| Chen, Han & Yu (arXiv 2406.17278) | CP tensor factor model, ISO estimator, asymptotic normality | variance only; notes LP flatten the tensor |
| Babii, Ghysels & Pan, Tensor PCA | tensor PCA + factor-number test on sorted portfolios | variance only; WIP on conditional tensor asset pricing (competitor) |
| Lettau 2022 / 2023 / 3D-PCA (rev. 2026) | Tucker / restricted Tucker factor models; 3D-PCA beats RP-PCA OOS in short samples | no mean term |
| Bryzgalova, DeMiguel, Li & Pelger | economic targets (shape, RP) on vectorised loadings | soft targets, not multilinear structure |
| Pelger & Xiong (state-varying); Chen, Chen & Chen (time-varying matrix FM) | time-varying loadings | extension direction only |
| ACT-Tensor; Lettau 2023 missing data; robust TFA (Barigozzi et al.); tail-robust Tucker | missing data / heavy tails | crowded, not our direction |

## Theory tools
Spiked tensor / matrix models (Montanari–Richard; Perry–Wein–Bandeira), Gordon's
inequality for $\|E\|_{op}$ of Gaussian matrices, Onatski factor-number test.

## Other project reading (BTP-1)
Glau–Kressner–Statti 2020 (TT Chebyshev option pricing), Schaap 2025 (COS-TT),
Li et al. 2015 (AAAI tensor stock prediction), SpaTeD 2025 (Ethereum phishing),
Bisheh–Liao–Paynabar 2026 (low-rank + sparse anomaly detection), Cui et al. 2025 (PMTC).
