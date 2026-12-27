"""Scheduled flat-to-flat folds. The fill loop only consumes queued orders."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Settings
from .models import discover, path
from .risk import allocate, attribution, bootstrap, exposures, metrics, sizing

log = logging.getLogger(__name__)
TRADE_COLS = [
    "id",
    "pair",
    "entry_signal",
    "entry_date",
    "exit_signal",
    "exit_date",
    "entry_z",
    "exit_z",
    "beta",
    "holding",
    "allocated",
    "gross_pnl",
    "fees",
    "borrow",
    "financing",
    "costs",
    "net_pnl",
    "roc",
    "reason",
    "leg_a",
    "qty_a",
    "entry_a",
    "exit_a",
    "leg_b",
    "qty_b",
    "entry_b",
    "exit_b",
    "leg_hedge",
    "qty_hedge",
    "entry_hedge",
    "exit_hedge",
]


@dataclass
class Result:
    settings: Settings
    phase: str
    daily: pd.DataFrame
    trades: pd.DataFrame
    folds: pd.DataFrame
    ranking: pd.DataFrame
    screens: pd.DataFrame
    alerts: pd.DataFrame
    signals: pd.DataFrame
    positions: pd.DataFrame
    sectors: pd.DataFrame
    contributions: pd.DataFrame
    stats: dict
    attribution: pd.DataFrame
    samples: pd.DataFrame
    benchmarks: pd.DataFrame


def bounds(c, n, phase):
    cut = c.formation + c.validation
    if n < cut + 5 and phase == "test" or n < cut:
        raise ValueError(f"Need {cut + 5} sessions for complete validation and test, found {n}.")
    return {"validation": (c.formation, cut), "test": (cut, n)}[phase]


def exit_reason(side, z, pnl, age, invalid, halt, boundary, c):
    if halt:
        return "shutdown"
    if invalid or not np.isfinite(z):
        return "invalidated"
    if pnl <= -c.max_loss:
        return "loss limit"
    if side * z <= -c.stop:
        return "z stop"
    if side * z >= -c.exit:
        return "reversion"
    if age >= c.max_hold:
        return "time"
    if boundary:
        return "rebalance"
    return ""


def pnl(pos, marks):
    return sum(q * (marks[s] - pos["entry"][s]) for s, q in pos["units"].items())


def carry(pos, prices, days, c):
    short = -sum(q * prices[s] for s, q in pos["units"].items() if q < 0)
    long = sum(q * prices[s] for s, q in pos["units"].items() if q > 0)
    # Segregated sleeve. Short proceeds cannot fund longs.
    borrow = short * c.costs.borrow * days / 365 * c.costs.multiplier
    financing = (
        max(long - pos["collateral"], 0) * c.costs.financing * days / 365 * c.costs.multiplier
    )
    pos["borrow"] += borrow
    pos["financing"] += financing
    return borrow + financing


def run(m, c: Settings | None = None, phase="test", memo=None) -> Result:
    c = c or Settings()
    px = m.wide().reindex(columns=list(m.groups) + ([m.benchmark] if m.benchmark else []))
    volume = m.wide("Volume").reindex_like(px)
    adv = m.wide("ADV").reindex_like(px)
    stale = m.wide("stale").reindex_like(px)
    membership = m.wide("Member").reindex_like(px).eq(1) if "Member" in m.bars else None
    borrow = m.wide("Borrowable").reindex_like(px).eq(1) if "Borrowable" in m.bars else None
    fills = m.wide("Adj Open").reindex_like(px) if c.execution == "open" else px
    if c.overlay != "none" and (not m.benchmark or m.benchmark.startswith("^")):
        raise ValueError("Overlay requires a separate tradable benchmark ETF")
    dates = px.index
    start, end = bounds(c, len(px), phase)
    stocks = list(m.groups)
    cash = equity = high = c.capital
    closed = 0.0
    halted = c.shutdown
    book: dict[str, dict] = {}
    ledger: list[dict] = []
    days = []
    folds = []
    ranks = []
    screens = []
    alerts = []
    orders = []
    holdings = []
    sectors = []
    flows = []

    def alert(day, pair, msg):
        alerts.append({"date": day, "pair": pair, "message": msg})

    if halted:
        alert(dates[start], "ALL", "Manual shutdown")
    last = px.iloc[start - 1].to_dict()
    for lo in range(start, end, c.step):
        hi = min(lo + c.step, end)
        left = 0 if c.expanding else lo - c.formation
        train = px.iloc[left:lo]
        stock_train = train[stocks]
        if membership is not None:
            current = [s for s in stocks if membership.iloc[lo - 1][s]]
            excluded = [s for s in stocks if s not in current]
            stock_train = stock_train.copy()
            stock_train[excluded] = np.nan
        fold = dates[lo]
        # Memo is local to one validation grid with identical discovery inputs.
        key = (left, lo)
        if memo is not None and phase != "validation":
            raise ValueError("Memoization is restricted to validation")
        if memo is not None and key in memo:
            rank, checks = memo[key]
        else:
            rank, checks = discover(
                stock_train, volume.iloc[left:lo], adv.iloc[left:lo], m.groups, c
            )
            if memo is not None:
                memo[key] = (rank, checks)
        weights = allocate(rank, stock_train, c)
        ranks.append(rank.assign(fold=fold, weight=rank.pair.map(weights).fillna(0)))
        screens.append(checks.reset_index().assign(fold=fold))
        candidates = {row.pair: row for row in rank.itertuples() if row.pair in weights}
        paths = {
            k: path(px.iloc[left:hi], v, c).loc[fold:].to_dict("index")
            for k, v in candidates.items()
        }
        betas = {}
        if c.overlay == "beta":
            r = train.pct_change(fill_method=None)
            for s in stocks:
                z = r[[s, m.benchmark]].dropna()
                betas[s] = (
                    z[s].cov(z[m.benchmark]) / z[m.benchmark].var()
                    if len(z) >= 60 and z[m.benchmark].var() > 0
                    else np.nan
                )
        queued: dict[str, dict] = {}
        blocked = set()
        begin = equity
        before = len(ledger)
        log.info("%s %s: %d candidates, %d sleeves", phase, fold.date(), len(rank), len(weights))
        for i in range(lo, hi):
            day = dates[i]
            marks = px.iloc[i].to_dict()
            fill = fills.iloc[i].to_dict()
            prev = equity
            turnover = 0.0
            change: dict[str, float] = {}

            def add(k, v, change=change):
                change[k] = change.get(k, 0.0) + v

            for k, pos in book.items():
                expense = carry(pos, last, (day - dates[i - 1]).days, c)
                cash -= expense
                add(k, -expense)
            # Exits have priority over entries.
            for k, order in sorted(queued.items(), key=lambda item: item[1]["action"] == "enter"):
                if order["action"] == "exit":
                    pos = book.pop(k)
                    if any(not np.isfinite(fill[s]) for s in pos["units"]):
                        raise ValueError(
                            f"{day.date()} missing exit price for {k}. Supply verified settlement data."
                        )
                    gross = pnl(pos, fill)
                    fee = sum(c.costs.fee(-q * fill[s]) for s, q in pos["units"].items())
                    cash += sum(q * fill[s] for s, q in pos["units"].items()) - fee
                    turnover += sum(abs(q * fill[s]) for s, q in pos["units"].items())
                    add(k, gross - pnl(pos, last) - fee)
                    fees = fee + pos["fee"]
                    cost = fees + pos["borrow"] + pos["financing"]
                    net = gross - cost
                    closed += net
                    trade = {
                        "id": len(ledger) + 1,
                        "pair": k,
                        "entry_signal": pos["signal"],
                        "entry_date": pos["date"],
                        "exit_signal": order["signal"],
                        "exit_date": day,
                        "entry_z": pos["z"],
                        "exit_z": order["z"],
                        "beta": pos["beta"],
                        "holding": i - pos["i"],
                        "allocated": pos["allocated"],
                        "gross_pnl": gross,
                        "fees": fees,
                        "borrow": pos["borrow"],
                        "financing": pos["financing"],
                        "costs": cost,
                        "net_pnl": net,
                        "roc": net / pos["allocated"],
                        "reason": order["reason"],
                    }
                    for leg, (s, q) in zip(["a", "b", "hedge"], pos["units"].items()):
                        trade.update(
                            {
                                f"leg_{leg}": s,
                                f"qty_{leg}": q,
                                f"entry_{leg}": pos["entry"][s],
                                f"exit_{leg}": fill[s],
                            }
                        )
                    ledger.append(trade)
                    continue
                units = order["units"]
                if any(not np.isfinite(fill[s]) for s in units):
                    alert(day, k, "Missing entry quote • cancelled")
                    continue
                _, net0, _ = exposures(book, fill, m.groups)
                capital = cash + net0
                gross, net, sector = exposures({**book, k: order}, fill, m.groups)
                allocated = sum(abs(q * fill[s]) for s, q in units.items())
                fee = sum(c.costs.fee(q * fill[s]) for s, q in units.items())
                cap = capital - fee
                if (
                    cap <= 0
                    or gross > cap * c.leverage
                    or abs(net) > cap * c.net_cap
                    or max(sector.values()) > cap * c.sector_cap
                    or allocated > cap * c.pair_cap
                    or len(book) >= c.max_pairs
                ):
                    alert(day, k, "Allocation limit • cancelled")
                    continue
                cash -= sum(q * fill[s] for s, q in units.items()) + fee
                turnover += allocated
                add(k, -fee)
                book[k] = dict(
                    **order,
                    entry=fill,
                    date=day,
                    i=i,
                    fee=fee,
                    allocated=allocated,
                    collateral=allocated / max(1, c.leverage),
                    borrow=0.0,
                    financing=0.0,
                )
            queued = {}
            gross, net, sector = exposures(book, marks, m.groups)
            equity = cash + net
            if equity <= 0:
                raise ValueError(f"Insolvency at {day.date()}")
            high = max(high, equity)
            dd = equity / high - 1
            if dd <= -c.max_dd and not halted:
                halted = True
                alert(day, "ALL", "Drawdown shutdown • no further entries")
            open_pnl = 0.0
            breach = (
                gross > equity * c.leverage
                or abs(net) > equity * c.net_cap
                or max(sector.values(), default=0) > equity * c.sector_cap
            )
            for k, pos in book.items():
                add(k, pnl(pos, marks) - pnl(pos, fill if pos["i"] == i else last))
                value = pnl(pos, marks) - pos["fee"] - pos["borrow"] - pos["financing"]
                open_pnl += value
                exposure = sum(abs(q * marks[s]) for s, q in pos["units"].items()) / equity
                # Pair cap controls new orders. Portfolio drift is checked at every close.
                holdings.append(
                    {
                        "date": day,
                        "pair": k,
                        "gross": exposure,
                        "net": sum(q * marks[s] for s, q in pos["units"].items()) / equity,
                        "pnl": value,
                    }
                )
                pos["roc"] = value / pos["allocated"]
            if breach:
                alert(day, "ALL", "Exposure breach • flatten next bar")
            for g, v in sector.items():
                sectors.append({"date": day, "sector": g, "exposure": v / equity})
            if not np.isclose(
                equity, c.capital + closed + open_pnl, atol=1e-6, rtol=1e-10
            ) or not np.isclose(equity - prev, sum(change.values()), atol=1e-6, rtol=1e-10):
                raise ArithmeticError(f"Unreconciled NAV on {day}")
            days.append(
                {
                    "date": day,
                    "fold": fold,
                    "equity": equity,
                    "cash": cash,
                    "ret": equity / prev - 1,
                    "realized": closed,
                    "unrealized": open_pnl,
                    "gross": gross / equity,
                    "net": net / equity,
                    "active": len(book),
                    "drawdown": dd,
                    "turnover": turnover / prev,
                    "largest_sector": max(sector.values(), default=0) / equity,
                    "sector_hhi": sum((v / gross) ** 2 for v in sector.values()) if gross else 0,
                }
            )
            flows.append(change)
            last = marks
            if i == hi - 1:
                continue
            for k, row in candidates.items():
                obs = paths[k][day]
                z = obs["z"]
                beta = obs["beta"]
                if c.break_limit and abs(obs["drift"]) >= c.break_limit and k not in blocked:
                    blocked.add(k)
                    alert(day, k, "Persistent spread displacement • suspended until refit")
                invalid = (
                    k in blocked
                    or not np.isfinite(beta)
                    or beta <= 0
                    or any(pd.isna(marks[s]) or stale.at[day, s] for s in [row.a, row.b])
                )
                if membership is not None and not all(
                    membership.at[day, s] for s in [row.a, row.b]
                ):
                    blocked.add(k)
                    invalid = True
                if k in book:
                    pos = book[k]
                    reason = exit_reason(
                        pos["side"],
                        z,
                        pos["roc"],
                        i - pos["i"] + 1,
                        invalid,
                        halted,
                        i == hi - 2,
                        c,
                    )
                    if borrow is not None and any(
                        q < 0 and not borrow.at[day, s] for s, q in pos["units"].items()
                    ):
                        reason = "borrow recall"
                        alert(day, k, reason)
                    if breach:
                        reason = "exposure limit"
                    if reason:
                        if reason in ("z stop", "loss limit", "invalidated"):
                            alert(day, k, reason)
                        queued[k] = {"action": "exit", "reason": reason, "z": z, "signal": day}
                elif (
                    not (invalid or breach or halted) and i < hi - 2 and c.entry <= abs(z) < c.stop
                ):
                    side = -1 if z > 0 else 1
                    if c.overlay != "none" and (
                        not np.isfinite(marks[m.benchmark])
                        or (
                            c.overlay == "beta"
                            and not all(np.isfinite(betas[s]) for s in [row.a, row.b])
                        )
                    ):
                        alert(day, k, "Overlay unavailable")
                        continue
                    ratios = sizing(row, beta, side, marks, c.model, c.overlay, m.benchmark, betas)
                    if not c.borrow_allowed or any(
                        q < 0
                        and (s in c.unavailable or (borrow is not None and not borrow.at[day, s]))
                        for s, q in ratios.items()
                    ):
                        alert(day, k, "No borrow")
                        continue
                    budget = equity * weights[k] * 0.98
                    for s, q in ratios.items():
                        limit = adv[s].iloc[max(0, i - 19) : i + 1].mean() * c.participation
                        if not np.isfinite(limit) or limit <= 0:
                            budget = 0
                            break
                        budget = min(budget, limit / abs(q * marks[s]))
                    if budget <= 0:
                        alert(day, k, "No liquidity")
                        continue
                    queued[k] = {
                        "action": "enter",
                        "signal": day,
                        "side": side,
                        "beta": beta,
                        "z": z,
                        "units": {s: q * budget for s, q in ratios.items()},
                    }
                if k in queued:
                    o = queued[k]
                    orders.append(
                        {
                            "date": day,
                            "pair": k,
                            "action": o["action"],
                            "z": z,
                            "beta": beta,
                            "reason": o.get("reason", "threshold"),
                        }
                    )
        if book:
            raise ArithmeticError("Scheduled liquidation failed")
        folds.append(
            {
                "fold": fold,
                "train_start": dates[left],
                "train_end": dates[lo - 1],
                "end": dates[hi - 1],
                "candidates": len(rank),
                "discoveries": int((rank.q <= c.fdr).sum()),
                "eligible": int(rank.eligible.sum()),
                "selected": len(weights),
                "trades": len(ledger) - before,
                "net_return": equity / begin - 1,
            }
        )
    daily = pd.DataFrame(days).set_index("date")
    trades = pd.DataFrame(ledger, columns=TRADE_COLS)
    contributions = pd.DataFrame(flows, index=daily.index).fillna(0.0)
    stats = metrics(daily, trades, c)
    bench_stocks = [s for s in stocks if membership is None or membership.iloc[start - 1][s]]
    bench = benchmarks(px.iloc[start - 1 : end], bench_stocks, m.benchmark, c)
    stats["beta"] = np.nan
    if "Market" in bench:
        r = bench.Market.pct_change(fill_method=None)
        r.iloc[0] = bench.Market.iloc[0] - 1
        if r.count() >= 30 and r.var() > 0:
            stats["beta"] = daily.ret.cov(r) / r.var()
    return Result(
        c,
        phase,
        daily,
        trades,
        pd.DataFrame(folds),
        pd.concat(ranks, ignore_index=True),
        pd.concat(screens, ignore_index=True),
        pd.DataFrame(alerts, columns=["date", "pair", "message"]),
        pd.DataFrame(orders, columns=["date", "pair", "action", "z", "beta", "reason"]),
        pd.DataFrame(holdings, columns=["date", "pair", "gross", "net", "pnl"]),
        pd.DataFrame(sectors, columns=["date", "sector", "exposure"]),
        contributions,
        stats,
        attribution(daily, contributions),
        bootstrap(daily.ret, c),
        bench,
    )


def benchmarks(px, stocks, market, c):
    rel = px.div(px.iloc[0]).iloc[1:]
    out = pd.DataFrame(index=rel.index)
    out["Cash"] = (1 + c.rf) ** (np.arange(1, len(out) + 1) / 252)
    if market and market in rel and rel[market].notna().any():
        out["Market"] = rel[market]
    available = [s for s in stocks if pd.notna(px[s].iloc[0])]
    if available:
        out["Hold " + available[0]] = rel[available[0]]
        out["Equal start"] = rel[available].mean(axis=1, skipna=False)
    return out
