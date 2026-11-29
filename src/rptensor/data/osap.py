"""Open Source Asset Pricing value-weighted decile portfolios -> (T, 10, C) tensor.

Source: Chen & Zimmermann, via the ``openassetpricing`` package
(github.com/mk0417/open-asset-pricing-download). No login is needed.

Returns are converted from percent to decimals. They are RAW returns: the risk-free
rate is NOT subtracted. Decile 10 is OSAP's decile "10" (``X[:, 9, c]``).

Usage (from the repo root)::

    python -m rptensor.data.osap
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RELEASE = 202510  # Oct 2025 release, data to Dec 2024; pinned for reproducibility
START, END = "1972-01", "2024-12"
DECILES = [f"{i:02d}" for i in range(1, 11)]  # the extra "LS" portfolio is ignored

ROOT = Path(__file__).resolve().parents[3]  # assumes the editable (pip install -e) layout
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "data" / "processed" / "osap_deciles.npz"


def download_deciles(raw_dir: Path = RAW_DIR, release: int = RELEASE, force: bool = False) -> Path:
    """Return the cached raw VW-decile parquet (about 25 MB), downloading it if absent.

    The package resolves the file URL, but we fetch it with ``requests``: this caches the
    upstream file byte for byte, and ``OpenAP.dl_port`` uses Polars' HTTP client, whose
    TLS check fails in some sandboxed macOS environments.
    """
    path = Path(raw_dir) / f"osap_deciles_vw_{release}.parquet"
    if path.exists() and not force:
        return path

    from openassetpricing import urls
    from openassetpricing.hf_parse import _get_hf_name_id_map  # private: version is pinned

    revision = getattr(urls, f"release{release}_hf")
    files = _get_hf_name_id_map(urls.hf_url_prefix, urls.hf_api_prefix, revision)
    url = dict(zip(files["download_name"].to_list(), files["file_id"].to_list()))["deciles_vw"]

    response = requests.get(url, timeout=120)
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")  # so an interrupted write is never taken as the cache
    tmp.write_bytes(response.content)
    tmp.replace(path)
    return path


def build_tensor(raw: pd.DataFrame, start: str = START, end: str = END):
    """Build the (T, 10, C) tensor from OSAP long-format portfolio returns.

    A signal is kept only if all 10 deciles have a finite return in every month of
    ``start``..``end``. Nothing is imputed.

    Parameters
    ----------
    raw : DataFrame with columns signalname, port, date, ret (percent), Nlong.

    Returns
    -------
    data : dict with
        returns  (T, 10, C) raw monthly returns, decimals
        n_stocks (T, 10, C) number of stocks in each portfolio
        dates    (T,) datetime64[M]
        signals  (C,) signal names, alphabetical
    dropped : dict mapping each dropped signal name to the reason
    """
    months = pd.period_range(start, end, freq="M")
    df = raw[["signalname", "port", "date", "ret", "Nlong"]].copy()
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    all_signals = sorted(df["signalname"].unique())
    df = df[df["port"].isin(DECILES)]
    if df.duplicated(["signalname", "port", "month"]).any():
        raise ValueError("duplicate (signalname, port, month) rows in raw data")
    df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan
    by_signal = dict(tuple(df.groupby("signalname")))

    signals, returns, counts, dropped = [], [], [], {}
    for name in all_signals:
        g = by_signal.get(name, df.iloc[:0])
        n_ports = g["port"].nunique()
        if n_ports < 10:
            dropped[name] = f"only {n_ports} of 10 deciles in the release"
            continue
        wide = g.pivot(index="month", columns="port", values="ret")
        wide = wide.reindex(index=months, columns=DECILES)
        complete = wide.notna().all(axis=1)
        if not complete.all():
            if not complete.any():
                dropped[name] = "no complete month in sample"
            else:
                have = months[complete.to_numpy()]
                dropped[name] = (
                    f"{len(have)}/{len(months)} complete months (first {have[0]}, last {have[-1]})"
                )
            continue
        n = g.pivot(index="month", columns="port", values="Nlong")
        signals.append(name)
        returns.append(wide.to_numpy(float) / 100.0)
        counts.append(n.reindex(index=months, columns=DECILES).to_numpy(np.int32))

    if not signals:
        raise ValueError(f"no signal has full decile coverage over {start}..{end}")
    data = {
        "returns": np.stack(returns, axis=2),
        "n_stocks": np.stack(counts, axis=2),
        "dates": months.to_timestamp().to_numpy().astype("datetime64[M]"),
        "signals": np.array(signals, dtype=str),
    }
    return data, dropped


def save_tensor(data: dict, path: Path = OUT_PATH, release: int = RELEASE) -> Path:
    """Save the output of :func:`build_tensor` (loadable without pickle)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data, release=release, excess_returns=False)
    return path


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", default=START)
    p.add_argument("--end", default=END)
    p.add_argument("--force", action="store_true", help="re-download the raw file")
    args = p.parse_args(argv)

    raw_path = download_deciles(force=args.force)
    data, dropped = build_tensor(pd.read_parquet(raw_path), args.start, args.end)
    out = save_tensor(data)

    T, _, C = data["returns"].shape
    print(f"raw:   {raw_path}")
    print(f"saved: {out}")
    print(f"sample {data['dates'][0]}..{data['dates'][-1]}: T = {T}, C = {C}")
    print(f"\nDropped {len(dropped)} signals:")
    for name, reason in dropped.items():
        print(f"  {name:28s} {reason}")

    fewest = data["n_stocks"].min(axis=(0, 1))
    thin = [(s, int(n)) for s, n in zip(data["signals"], fewest) if n <= 10]
    print(f"\nKept signals with a decile-month of <= 10 stocks: {len(thin)}")
    for name, n in thin:
        print(f"  {name:28s} min {n}")


if __name__ == "__main__":
    main()
