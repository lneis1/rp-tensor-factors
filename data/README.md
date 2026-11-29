# Data

Nothing in `raw/` or `processed/` is committed. Loaders in `src/rptensor/data/` download
and build tensors reproducibly.

| Tensor | Source | Access | Shape |
|---|---|---|---|
| US deciles (main) | Open Source Asset Pricing, Chen & Zimmermann (Oct 2025 release, data to Dec 2024); python: `openassetpricing` (github.com/mk0417/open-asset-pricing-download) | free | (T, 10, C), C ≈ 37–50 signals |
| US double sorts | Ken French Data Library: 5×5 size × {BM, OP, INV, MOM, ST_Rev, LT_Rev, AC, BETA, NI, VAR, RES_VAR} | free | (T, 5, 5, 11) |
| Global / India | JKP Global Factor Data (jkpfactors.com), "portfolios" = low/mid/high per factor | free | (T, 3, 153) per country |
| India deciles (optional) | LSEG Workspace/Datastream (Worldscope) or CMIE Prowess dx | IIT KGP library / VGSoM | (T, 10, C) |

Cite: Chen & Zimmermann (2022, CFR); Jensen, Kelly & Pedersen (2023, JF); Fama–French data library.

## Build

`python -m rptensor.data.osap` writes `processed/osap_deciles.npz`: `returns` (636, 10, 106) raw
monthly returns in decimals (not excess), `n_stocks` (same shape), `dates`, `signals`, `release`,
`excess_returns`. Subtract `rptensor.data.french.load_rf(dates)` for excess returns. The 106 signals are all those with full coverage; the C ≈ 37–50 subset is not yet chosen.
