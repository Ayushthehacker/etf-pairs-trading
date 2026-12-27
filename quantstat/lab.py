"""Chronological validation. Never use the test block in a search."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from .data import Market
from .engine import run


def validation_data(m, c):
    last = m.wide().index[c.formation + c.validation - 1]
    return replace(m, bars=m.bars.loc[m.bars.Date <= last].copy())


def summary(r):
    return {
        k: r.stats[k]
        for k in ["total_return", "sharpe", "max_drawdown", "gross_pnl", "costs", "trades"]
    } | {
        "positive_folds": (r.folds.net_return > 0).mean(),
        "active_folds": (r.folds.trades > 0).sum(),
        "worst_fold": r.folds.net_return.min(),
    }


def sensitivity(m, c, axes=None):
    data = validation_data(m, c)
    if axes is None:
        axes = {
            "entry": [1.75, 2, 2.25],
            "exit": [0.25, 0.5, 0.75],
            "stop": [3, 3.5],
            "lookback": [20, 30],
            "hedge_window": [60, 100] if c.model in ["rolling", "kalman"] else [c.hedge_window],
            "max_hold": [10, 20],
        }
    allowed = {"entry", "exit", "stop", "lookback", "hedge_window", "max_hold"}
    if not set(axes) <= allowed:
        raise ValueError("Invalid sensitivity axis")
    table = []
    cache: dict[tuple, dict] = {}
    for point in product(*axes.values()):
        params = dict(zip(axes, point))
        try:
            cfg = replace(c, bootstrap=0, **params)
        except ValueError:
            continue
        memo = cache.setdefault((cfg.lookback, cfg.hedge_window), {})
        r = run(data, cfg, "validation", memo=memo)
        table.append({name: getattr(cfg, name) for name in sorted(allowed)} | summary(r))
    return pd.DataFrame(table)


def stress(m, c):
    data = validation_data(m, c)
    c = replace(c, bootstrap=0)
    variants = {
        "Reference": c,
        "Zero costs": replace(c, costs=replace(c.costs, multiplier=0)),
        "Double costs": replace(c, costs=replace(c.costs, multiplier=2)),
        "No borrow": replace(c, borrow_allowed=False),
        "Unrestricted": replace(c, same_group=False),
        "No drift halt": replace(c, break_limit=0),
        "No OU gate": replace(c, ou_filter=False),
        "BY control": replace(c, correction="by"),
        "Expanding": replace(c, expanding=True),
    }
    for model in ["linear", "log", "kalman", "rolling"]:
        variants[model] = replace(c, model=model)
    for window in sorted({max(10, c.hedge_window // 2), c.hedge_window}):
        variants[f"Rolling {window}"] = replace(c, model="rolling", hedge_window=window)
    for mode in ["open", "close"]:
        variants["Next " + mode] = replace(c, execution=mode)
    for rank in ["evidence", "stability"]:
        variants[rank] = replace(c, ranking=rank)
    for alloc in ["equal", "inverse vol", "risk budget"]:
        variants[alloc] = replace(c, allocation=alloc)
    rows = [
        {"scenario": name} | summary(run(data, cfg, "validation")) for name, cfg in variants.items()
    ]
    for group in sorted(set(data.groups.values())):
        g = {k: v for k, v in data.groups.items() if v == group}
        if 2 <= len(g) < len(data.groups):
            sub = Market(data.bars, data.quality, data.meta, g, data.benchmark)
            rows.append({"scenario": "Only " + group} | summary(run(sub, c, "validation")))
    return pd.DataFrame(rows)


def regimes(m, r):
    # State for session t is based on returns through t-1 only.
    prices = m.wide()
    ref = (
        prices[m.benchmark].pct_change(fill_method=None)
        if m.benchmark in prices
        else m.returns().mean(axis=1)
    )
    trend = (1 + ref).rolling(63).apply(np.prod, raw=True).shift() - 1
    vol = ref.rolling(20).std().shift()
    threshold = vol.expanding(min_periods=60).median().shift()
    label = pd.DataFrame(
        {
            "trend": np.where(trend > 0, "Bull", "Bear"),
            "vol": np.where(vol > threshold, "High", "Low"),
        },
        index=trend.index,
    )
    label.loc[trend.isna() | threshold.isna() | vol.isna(), :] = "Unknown"
    return (
        r.daily.join(label)
        .groupby(["trend", "vol"])
        .ret.agg(
            sessions="size", mean="mean", volatility="std", compound=lambda x: (1 + x).prod() - 1
        )
    )


def fit_drift(m, r):
    px = m.prices
    out = []
    for fold in r.folds.itertuples():
        for row in r.ranking.loc[
            (r.ranking.fold == fold.fold) & (r.ranking.weight > 0)
        ].itertuples():
            data = px.loc[fold.fold : fold.end, [row.a, row.b]].dropna()
            if r.settings.model == "log":
                data = np.log(data)
            s = data[row.a] - row.alpha - row.beta * data[row.b]
            out.append(
                {
                    "fold": fold.fold,
                    "pair": row.pair,
                    "formation_sd": row.spread_sd,
                    "forward_sd": s.std(),
                    "sd_ratio": s.std() / row.spread_sd,
                    "forward_bias_sd": s.mean() / row.spread_sd,
                    "forward_n": len(s),
                }
            )
    return pd.DataFrame(out)


def monthly(r):
    g = (1 + r.daily.ret).groupby([r.daily.index.year, r.daily.index.month]).prod() - 1
    return g.unstack().reindex(columns=range(1, 13)).rename_axis(index="Year", columns="Month")
