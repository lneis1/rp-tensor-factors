"""Monthly risk-free rate from the Ken French Data Library."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .osap import RAW_DIR

URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
)


def download_ff_factors(raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Return the cached monthly three-factor zip, downloading it if absent."""
    path = Path(raw_dir) / "F-F_Research_Data_Factors_CSV.zip"
    if path.exists() and not force:
        return path
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(response.content)
    tmp.replace(path)
    return path


def parse_rf(text: str) -> pd.Series:
    """Monthly RF in decimals, indexed by month. Annual rows are ignored."""
    lines = text.splitlines()
    header = next(ln for ln in lines if ln.replace(" ", "").endswith(",RF"))
    col = [c.strip() for c in header.split(",")].index("RF")
    rows = [ln.split(",") for ln in lines if re.match(r"\s*\d{6}\s*,", ln)]
    months = pd.PeriodIndex([f"{r[0].strip()[:4]}-{r[0].strip()[4:]}" for r in rows], freq="M")
    return pd.Series([float(r[col]) / 100 for r in rows], index=months, name="RF")


def load_rf(dates: np.ndarray, path: Path | None = None) -> np.ndarray:
    """RF aligned to `dates` (datetime64[M]); raises if any month is missing."""
    path = download_ff_factors() if path is None else Path(path)
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as z:
        rf = parse_rf(z.read(z.namelist()[0]).decode("latin-1"))
    out = rf.reindex(
        pd.PeriodIndex(np.asarray(dates).astype("datetime64[M]").astype(str), freq="M")
    )
    if out.isna().any() or (out < -0.99).any():
        raise ValueError("risk-free rate missing for some requested months")
    return out.to_numpy()
