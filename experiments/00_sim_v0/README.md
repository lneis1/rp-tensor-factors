# Exp 00: Monte Carlo v0 (29 Nov 2026)

**Question.** Does adding the RP mean term to a CP tensor factor model detect a weak,
high-Sharpe factor that PCA, RP-PCA and variance-only tensor models miss?

**Setup.** 10 × 37 grid; strong market factor (mean 0.5%, sd 4.5%) + weak factor
(sd 0.3%/month, decile slope × 5 of 37 characteristics), iid noise sd 2%, γ = 10,
K = 2, T = 600 unless varied. 40 reps (C, D: 30). Script `rp_tensor_sim.py`, figure
`rp_tensor_simulation.png`, results `res_*.json`.

**Results.**
- Recovery at SR = 0.5: RP-Tensor 0.45, RP-PCA 0.28, Tensor 0.26, PCA 0.10.
- OOS tangency SR at SR = 0.7: 0.36 vs 0.26 / 0.22 / 0.12 (infeasible 0.71).
- Largest gain at T = 240–480. At SR ≤ 0.2 RP slightly hurts (mean-noise spike).
- **Negative:** decile-correlated noise (ρ = 0.5) removes the advantage
  (SR 0.5: 0.15 vs RP-PCA 0.21). Feasible mode-1 whitening partially fixes it
  (`whiten_test.py`, 12 reps, wide CIs).
- `spike_check.py`: Kronecker-constrained mean-noise spike 4.95× smaller than
  vectorised (theory 4.3×).

**Caveat found during refactor (30 Nov).** In this script the "Tensor" baseline was
initialised from both PCA and RP-PCA eigenvectors, which leaks mean information into a
variance-only method. With the clean baseline (`rptensor.tensor_pca`, PCA start only)
Tensor recovery at SR = 0.5 is about 0.07 (12 reps), so RP-Tensor's gain over it is
larger than reported above. Redo in exp 02 with the package estimators.

**Takeaway.** The mechanism is real under iid noise; real-data noise structure decides
whether it survives → Phase 1 gate.
