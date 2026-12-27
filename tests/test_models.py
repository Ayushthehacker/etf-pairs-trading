from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantstat.data import CSV, clean, load
from quantstat.models import discover, ou, path


def test_bad_data(market):
    raw = market.bars.iloc[:10].copy()
    raw.loc[2, "Open"] = -1
    raw.loc[3:8, "Adj Close"] = 25
    raw = pd.concat([raw, raw.iloc[-1:]])
    bars, q = clean(raw, ["A", "B"])
    assert q.loc["A", "duplicate"] == q.loc["A", "invalid"] == 1
    assert len(bars) == 9 and bars.stale.any() and bars.extreme.any()
    assert q.loc["B", "status"] == "unavailable"


def test_cache(tmp_path, market):
    f = tmp_path / "input.csv"
    raw = market.bars.copy()
    raw.drop(index=[10]).to_csv(f, index=False)

    def read():
        return load(CSV(f), market.groups, "2010-01-01", "2012-01-01", cache=tmp_path)

    m = read()
    assert pd.isna(m.prices.A.iloc[10]) and m.returns().A.iloc[10:12].isna().all()
    assert m.meta == read().meta
    snap = Path(m.meta["snapshot"])
    assert (snap / "clean.csv").exists() and (snap / "quality.csv").exists()
    (snap / "raw.csv").write_text("invalid")
    with pytest.raises(ValueError, match="integrity"):
        read()


def test_ou():
    assert np.isnan(ou([1, -1] * 100)["half_life"])
    assert np.isnan(ou(1.05 ** np.arange(50))["half_life"])
    series = [0.0]
    rng = np.random.default_rng(9)
    for innovation in rng.normal(size=20000):
        series.append(0.8 * series[-1] + innovation)
    assert ou(series)["half_life"] == pytest.approx(np.log(2) / -np.log(0.8), rel=0.06)


def test_fdr(market, cfg):
    gs = {**market.groups, "ETF": "X"}
    px = market.wide().iloc[:180]
    d, _ = discover(px, market.wide("Volume").iloc[:180], market.wide("ADV").iloc[:180], gs, cfg)
    assert len(d) == 3
    p = d.sort_values("p")
    expected = np.minimum.accumulate((p.p.to_numpy() * 3 / np.arange(1, 4))[::-1])[::-1].clip(max=1)
    np.testing.assert_allclose(p.q, expected)
    assert (d.loc[d.eligible, "q"] <= cfg.fdr).all()
    assert "johansen_rank5" in d and "chow" in d


@pytest.mark.parametrize("model", ["linear", "log", "kalman", "rolling"])
def test_causal_path(market, cfg, model):
    cfg = replace(cfg, model=model)
    px = market.prices
    d, _ = discover(
        px.iloc[:180],
        market.wide("Volume").iloc[:180],
        market.wide("ADV").iloc[:180],
        market.groups,
        cfg,
    )
    row = d.iloc[0]
    f = path(px, row, cfg)
    changed = px.copy()
    changed.iloc[250:, 0] *= 1.2
    later = path(changed, row, cfg)
    pd.testing.assert_frame_equal(f.iloc[:250], later.iloc[:250])
    assert f.beta.iloc[250] == later.beta.iloc[250]
    assert f["mean"].iloc[250] == pytest.approx(f.spread.iloc[230:250].mean())
    assert f.z.iloc[250] != later.z.iloc[250]
