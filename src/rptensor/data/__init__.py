"""Data loaders (Phase 1). osap.py is implemented; french.py has only the risk-free rate so far.

- osap.py   : Open Source Asset Pricing decile portfolios -> (T, 10, C) tensor
- french.py : Ken French 5x5 size double sorts -> (T, 5, 5, 11) tensor
- jkp.py    : JKP Global Factor Data low/mid/high portfolios (India) -> (T, 3, C)

Raw downloads go to data/raw/ (git-ignored); cleaned tensors to data/processed/.
"""
