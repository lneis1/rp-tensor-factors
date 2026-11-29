# CLAUDE.md: working instructions for this repo

## Project
Risk-premium (RP) tensor factor models. We add Lettau–Pelger's mean/pricing-error
penalty to CP/Tucker tensor factor models of characteristic-sorted portfolios
(deciles × characteristics × months) and show that the tensor structure lowers the
threshold for detecting weak, high-Sharpe pricing factors.
Owner: Samarth Barve (IIT Kharagpur, BTP/MTP under Prof Swanand Khare). Goal: a paper.

Read first: `docs/plan.md` (phases + gates), `docs/decisions.md` (log), `docs/literature.md`.

## Layout
- `src/rptensor/`: library code only (estimators, simulate, metrics, data loaders)
- `experiments/NN_name/`: one folder per experiment: script(s), results JSON, figures,
  and a README.md with question → setup → result → takeaway
- `data/raw/` (downloads, git-ignored), `data/processed/` (tensors, git-ignored)
- `notebooks/`: exploration only; anything that matters moves into `src/` or `experiments/`
- `paper/`: LaTeX draft
- `tests/`: pytest; every estimator change needs a test

## Conventions
- Data tensor shape `(T, p1, p2)`; `vec` is column-major (index i + p1*j), CP loading
  u = kron(b, a). Use `rptensor.vec/unvec`; never hand-roll reshapes.
- Monthly returns in decimals. Sharpe ratios are monthly unless labelled "annualised".
- Out-of-sample = rolling or expanding window; the identical protocol for every method.
- Fix random seeds; save raw results as JSON next to the figure that uses them.
- Python ≥ 3.10, numpy/pandas/matplotlib; format with `ruff`.
- Maths in docs/README: LaTeX ($...$).

## Figures (strict)
Every figure must answer one question per panel, label every line/marker (legend or
direct label, no unexplained lines), state units and sample in the title/caption, and
show uncertainty (±2 s.e. or CIs). If a figure doesn't convey a clear takeaway, don't make it.

## Workflow
- Work phase by phase from `docs/plan.md`; do not skip a GATE.
- After each experiment: update its README and append a dated entry to `docs/decisions.md`.
- Run `pytest -q` before committing. Small, descriptive commits.
- Negative results are kept and documented (e.g. correlated-noise failure in exp 00).

## Commands
```bash
pip install -e ".[dev]"
pytest -q
cd experiments/00_sim_v0 && python rp_tensor_sim.py SR 40 && python plot_sim.py   # writes res_*.json + figure here
```
