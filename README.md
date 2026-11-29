# rp-tensor-factors

**Risk-premium tensor factor models: detecting weak pricing factors in characteristic-sorted portfolios**

Characteristic-sorted portfolio returns form a tensor (deciles × characteristics × months).
Existing work either (i) uses the tensor structure but fits only variance (Lettau 2022–24,
Chen–Han–Yu, Babii–Ghysels–Pan), or (ii) targets mean returns (RP-PCA, Lettau–Pelger 2020)
but flattens the tensor. This project combines the two.

**Estimator.** For loadings $u_k=b_k\otimes a_k$, maximise $\sum_k u_k^\top M_\gamma u_k$ with
$$M_\gamma=\tfrac1T\textstyle\sum_t x_tx_t^\top+\gamma\,\bar x\bar x^\top .$$

**Mechanism.** The sample mean's noise creates a spurious eigen-spike of size
$\gamma\sigma_e^2\,p_1p_2/T$ for RP-PCA but only $\gamma\sigma_e^2(\sqrt{p_1}+\sqrt{p_2})^2/T$
under the Kronecker constraint. So the mean channel detects a weak factor when
$T\,SR^2\sigma^2\|u\|^2 > \sigma_e^2 d_{\text{eff}}$, with $d_{\text{eff}}$ about 4× smaller for the
tensor model on a 10 × 37 grid.

**Status.** Phase 0 done (novelty check + Monte Carlo, `experiments/00_sim_v0`).
Next: Phase 1, real-data problem detection (`docs/plan.md`).

| Weak-factor recovery (SR = 0.5, T = 600, iid noise) | PCA | RP-PCA | Tensor | **RP-Tensor** |
|---|---|---|---|---|
| corr(true factor, estimated space) | 0.10 | 0.28 | 0.07–0.26 | **0.45** |

Known risk: noise correlated across deciles removes the advantage (exp 00, panel D);
separable whitening is the planned fix.

## Setup
```bash
git clone <repo-url> && cd rp-tensor-factors
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

## Layout
```
src/rptensor/      estimators.py, simulate.py, metrics.py, data/
experiments/       00_sim_v0/ (Monte Carlo v0)
data/              raw/ and processed/ (git-ignored), see data/README.md
docs/              plan.md, decisions.md, literature.md
paper/             LaTeX draft
tests/             pytest
```
