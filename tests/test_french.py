"""Risk-free parser (no network)."""

import numpy as np

from rptensor.data.french import parse_rf


def test_parse_rf_monthly_only():
    text = (
        "header text\n\n,Mkt-RF,SMB,HML,RF\n197201,  2.47,  5.84,  2.12,  0.29\n"
        "197202,  2.00,  1.00,  1.00,  0.25\n\n Annual Factors\n,Mkt-RF,SMB,HML,RF\n"
        "  1972,  1.00,  1.00,  1.00,  3.84\n"
    )
    rf = parse_rf(text)
    assert [str(m) for m in rf.index] == ["1972-01", "1972-02"]
    np.testing.assert_allclose(rf.to_numpy(), [0.0029, 0.0025])
