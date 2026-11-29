"""OSAP loader tests on synthetic data (no network)."""

import numpy as np
import pandas as pd

from rptensor.data.osap import build_tensor, download_deciles, save_tensor


def _rows(name, months, ports):
    return [
        {
            "signalname": name,
            "port": p,
            "date": str(m.end_time.date()),
            # return in percent, encodes (decile, month) so axis mix-ups are caught
            "ret": 0.0 if p == "LS" else int(p) + m.month / 100,
            "Nlong": 20,
        }
        for m in months
        for p in ports
    ]


def test_build_tensor_coverage_units_and_axes(tmp_path):
    months = pd.period_range("1971-12", "2000-12", freq="M")
    ports = [f"{i:02d}" for i in range(1, 11)] + ["LS"]
    rows = _rows("B", months, ports) + _rows("A", months, ports)
    rows += _rows("Late", months[24:], ports)
    rows += _rows("Few", months, ports[:7])
    gap = _rows("Gap", months, ports)
    del gap[11 * 50 + 3]  # one decile-month inside the sample
    nan = _rows("NaNRet", months, ports)
    nan[11 * 60]["ret"] = np.nan
    raw = pd.DataFrame(rows + gap + nan).sample(frac=1, random_state=0)  # any row order

    data, dropped = build_tensor(raw, "1972-01", "2000-12")

    assert data["returns"].shape == (348, 10, 2)
    assert data["n_stocks"].shape == (348, 10, 2)
    assert list(data["signals"]) == ["A", "B"]
    assert set(dropped) == {"Late", "Few", "Gap", "NaNRet"}
    assert dropped["Few"].startswith("only 7 of 10")
    assert data["dates"][0] == np.datetime64("1972-01")
    assert data["dates"][-1] == np.datetime64("2000-12")
    # percent -> decimal; axis 0 = month, axis 1 = decile
    np.testing.assert_allclose(data["returns"][2, 9, 0], (10 + 3 / 100) / 100)
    assert np.isfinite(data["returns"]).all()

    with np.load(save_tensor(data, tmp_path / "x.npz"), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["returns"], data["returns"])
        assert list(z["signals"]) == ["A", "B"]


def test_download_uses_cache(tmp_path):
    cached = tmp_path / "osap_deciles_vw_202510.parquet"
    cached.write_bytes(b"cached")
    assert download_deciles(raw_dir=tmp_path) == cached
    assert cached.read_bytes() == b"cached"
