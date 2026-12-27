from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quantstat.config import Costs, Settings, preset
from quantstat.data import Archive, load
from quantstat.engine import exit_reason, run
from quantstat.lab import fit_drift, sensitivity
from quantstat.report import bundle
from quantstat.risk import allocate, bootstrap, sizing


@pytest.mark.parametrize("model", ["linear", "log", "rolling", "kalman"])
def test_accounting_timing_signs(market, cfg, model):
    r = run(market, replace(cfg, model=model))
    assert len(r.trades) > 2
    t = r.trades
    assert (t.entry_z * t.qty_a < 0).all() and (t.qty_a * t.qty_b < 0).all()
    np.testing.assert_allclose(
        t.gross_pnl, t.qty_a * (t.exit_a - t.entry_a) + t.qty_b * (t.exit_b - t.entry_b)
    )
    np.testing.assert_allclose(t.net_pnl, t.gross_pnl - t.fees - t.borrow - t.financing)
    assert (t.borrow > 0).all() and (t.fees > 0).all()
    assert (t.holding <= cfg.max_hold).all()
    px = market.wide("Adj Open")
    for trade in t.itertuples():
        assert px.index[px.index.get_loc(trade.entry_signal) + 1] == trade.entry_date
        assert px.index[px.index.get_loc(trade.exit_signal) + 1] == trade.exit_date
        assert trade.entry_a == px.at[trade.entry_date, "A"]
        if model != "log":
            assert -trade.qty_b / trade.qty_a == pytest.approx(trade.beta)
    d = r.daily
    np.testing.assert_allclose(d.equity, cfg.capital + d.realized + d.unrealized)
    np.testing.assert_allclose(d.equity, d.cash + d.net * d.equity)
    np.testing.assert_allclose(
        d.equity.diff().dropna(), r.contributions.sum(axis=1).iloc[1:], atol=1e-7
    )
    assert t.net_pnl.sum() == pytest.approx(d.equity.iloc[-1] - cfg.capital)
    assert r.attribution.variance_share.sum() == pytest.approx(1)
    assert (r.folds.train_end < r.folds.fold).all() and not d.index.duplicated().any()
    assert not d.loc[r.folds.end].active.any()
    assert len(fit_drift(market, r))


def test_future_mutation(market, cfg):
    r = run(market, cfg)
    cut = r.daily.index[97]
    bars = market.bars.copy()
    bars.loc[bars.Date > cut, ["Adj Close", "Adj Open"]] *= 1.35
    later = replace(market, bars=bars)
    altered = run(later, cfg)
    pd.testing.assert_frame_equal(r.daily.loc[:cut], altered.daily.loc[:cut])
    pd.testing.assert_frame_equal(
        r.ranking[r.ranking.fold <= cut], altered.ranking[altered.ranking.fold <= cut]
    )
    axes = {"entry": [1.4, 2.0], "exit": [0.3, 0.5]}
    pd.testing.assert_frame_equal(sensitivity(market, cfg, axes), sensitivity(later, cfg, axes))


def test_limits(market, cfg):
    for custom in [
        {"shutdown": True},
        {"borrow_allowed": False},
        {"unavailable": ("A", "B")},
        {"sector_cap": 0.01},
    ]:
        r = run(market, replace(cfg, **custom))
        assert r.trades.empty and len(r.alerts) and not r.daily.ret.any()
        assert np.isnan(r.stats["sharpe"])


def test_shutdown_after_drawdown(market, cfg):
    r = run(market, replace(cfg, max_dd=1e-7))
    halt = r.alerts.loc[r.alerts.message.str.contains("Drawdown")].date.iloc[0]
    assert not (r.trades.entry_date > halt).any()
    assert "shutdown" in r.trades.reason.values


def test_missing_held_quote_fails_closed(market, cfg):
    t = run(market, cfg).trades.iloc[0]
    market.bars.loc[(market.bars.Date == t.exit_date) & (market.bars.Ticker == "A"), "Adj Open"] = (
        np.nan
    )
    with pytest.raises(ValueError, match="missing exit"):
        run(market, cfg)


def test_expenses():
    c = Costs(
        commission=1,
        brokerage=2,
        exchange=3,
        half_spread=1,
        slippage=2,
        gst=0.18,
        stt_buy=2,
        stamp_buy=3,
        stt_sell=4,
    )
    assert c.fee(10000) == pytest.approx(6 * 1.18 + 3 + 5)
    assert c.fee(-10000) == pytest.approx(6 * 1.18 + 3 + 4)
    with pytest.raises(ValueError):
        Costs(borrow=-0.1)
    with pytest.raises(ValueError):
        Settings(entry=4)


@pytest.mark.parametrize("overlay", ["beta", "dollar"])
def test_neutrality_at_signal(overlay, market, cfg):
    p = {"A": 80, "B": 120, "ETF": 100}
    betas = {"A": 1.4, "B": 0.7, "ETF": 1}
    row = SimpleNamespace(a="A", b="B")
    q = sizing(row, 0.5, 1, p, "linear", overlay, "ETF", betas)
    assert sum(q[k] * p[k] * (betas[k] if overlay == "beta" else 1) for k in q) == pytest.approx(
        0, abs=1e-12
    )
    r = run(market, replace(cfg, overlay=overlay))
    assert len(r.trades) > 0 and (r.trades.leg_hedge == "ETF").all()
    assert np.isfinite(r.stats["beta"])


def test_exit_logic(cfg):
    def why(z, **kw):
        args = {
            "side": -1,
            "z": z,
            "pnl": 0,
            "age": 1,
            "invalid": False,
            "halt": False,
            "boundary": False,
            "c": cfg,
        }
        return exit_reason(**(args | kw))

    assert why(4) == "z stop"
    assert why(-4) == "reversion"
    assert why(-4, side=1) == "z stop"
    assert why(2, pnl=-1) == "loss limit"
    assert why(2, invalid=True) == "invalidated"
    assert why(2, age=cfg.max_hold) == "time"
    assert why(2, boundary=True) == "rebalance"
    assert why(2) == ""


@pytest.mark.parametrize("mode", ["equal", "risk budget", "inverse vol"])
def test_disjoint(mode, market, cfg):
    train = market.wide().copy()
    train["C"] = train.A.pct_change().fillna(0).cumsum() + 10
    train["D"] = train.ETF
    rank = pd.DataFrame(
        [
            {"pair": a + "/" + b, "a": a, "b": b, "eligible": True, "beta": 1}
            for a, b in [("A", "B"), ("A", "C"), ("C", "D")]
        ]
    )
    weights = allocate(rank, train, replace(cfg, allocation=mode, pair_cap=1, max_corr=1))
    assert set(weights) == {"A/B", "C/D"}
    assert sum(weights.values()) == pytest.approx(1)


def test_bootstrap_report(market, cfg):
    r = run(market, cfg)
    pd.testing.assert_frame_equal(r.samples, bootstrap(r.daily.ret, cfg))
    with ZipFile(BytesIO(bundle(market, r))) as z:
        assert z.testzip() is None
        assert b"Why This Strategy Can Fail" in z.read("report.html")
        assert "test/trades.csv" in z.namelist()


def test_archived_data(tmp_path):
    p, g = preset("Archive")
    p.pop("market")
    m = load(Archive(), g, **p, cache=tmp_path)
    assert len(m.prices) == 2054
    r = run(m, Settings(bootstrap=0), "validation")
    assert len(r.folds) == 4 and len(r.trades) > 0


def test_historical_flags(market, cfg):
    r = run(market, cfg)
    first = r.trades.iloc[0]
    market.bars["Borrowable"] = 1
    market.bars.loc[market.bars.Date >= first.entry_date, "Borrowable"] = 0
    recalled = run(market, cfg)
    assert len(recalled.trades) == 1
    assert recalled.trades.reason.iloc[0] == "borrow recall"
    market.bars["Member"] = 0
    assert run(market, cfg).ranking.empty


def test_cost_free_and_timing(market, cfg):
    c = replace(cfg, costs=Costs(multiplier=0), execution="close", expanding=True)
    r = run(market, c)
    assert r.stats["costs"] == 0
    assert r.folds.train_start.nunique() == 1
    assert r.stats["net_pnl"] == pytest.approx(r.stats["gross_pnl"])
    for row in r.trades.itertuples():
        assert row.entry_b == market.wide().at[row.entry_date, "B"]
