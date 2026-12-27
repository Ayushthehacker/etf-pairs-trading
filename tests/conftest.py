"""Generated paths are test fixtures only. No production provider imports them."""

import numpy as np
import pandas as pd
import pytest

from quantstat.config import Settings
from quantstat.data import Market, clean


@pytest.fixture
def cfg():
    return Settings(
        formation=180,
        validation=60,
        step=60,
        min_obs=150,
        lookback=20,
        hedge_window=60,
        entry=1.4,
        stop=4,
        require_i1=False,
        min_corr=-1,
        min_adv=1,
        min_volume=1,
        bootstrap=20,
        break_limit=0,
    )


@pytest.fixture
def market():
    rng = np.random.default_rng(7)
    n = 420
    dates = pd.bdate_range("2010-01-01", periods=n)
    b = 120 + np.cumsum(rng.normal(size=n))
    s = rng.normal(size=n)
    for i in range(1, n):
        s[i] += 0.45 * s[i - 1]
    a = 12 + 1.2 * b + s
    ref = 150 + rng.normal(size=n).cumsum()
    data = []
    for name, p in [("A", a), ("B", b), ("ETF", ref)]:
        data.append(
            pd.DataFrame(
                {
                    "Date": dates,
                    "Ticker": name,
                    "Open": p * 0.999,
                    "Close": p,
                    "Adj Close": p,
                    "High": p * 1.01,
                    "Low": p * 0.99,
                    "Volume": 1e7,
                }
            )
        )
    bars, quality = clean(pd.concat(data), ["A", "B", "ETF"])
    return Market(bars, quality, {"source": "Synthetic unit fixture"}, {"A": "X", "B": "X"}, "ETF")
