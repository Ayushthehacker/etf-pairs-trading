import numpy as np
import pandas as pd
from scipy.optimize import minimize


def allocate(rank, train, c):
    """Greedy disjoint sleeves, then equal, inverse sigma or covariance risk budgets."""
    selected: dict[str, pd.Series] = {}
    used: set[str] = set()
    returns = train.pct_change(fill_method=None)
    for row in rank.loc[rank.eligible == True].itertuples():
        if used & {row.a, row.b}:
            continue
        ratio = (
            row.beta
            if c.model == "log"
            else row.beta * train[row.b].iloc[-1] / train[row.a].iloc[-1]
        )
        proxy = (returns[row.a] - ratio * returns[row.b]) / (1 + ratio)
        if not proxy.std() > 1e-10:
            continue
        if any(not abs(proxy.corr(s)) <= c.max_corr for s in selected.values()):
            continue
        selected[row.pair] = proxy
        used.update((row.a, row.b))
        if len(selected) >= c.max_pairs:
            break
    if not selected:
        return {}
    x = pd.DataFrame(selected).dropna()
    if len(x) < 20:
        return {}
    w = np.ones(len(selected))
    if c.allocation == "inverse vol":
        w = 1 / x.std().to_numpy()
    if c.allocation == "risk budget":
        bud = np.array([c.risk_budgets.get(k, 1.0) for k in x.columns])
        bud = bud / bud.sum()
        cov = x.cov().to_numpy()
        cov = cov / np.trace(cov) + np.eye(len(bud)) * 1e-7
        opt = minimize(
            lambda v: 0.5 * v @ cov @ v - bud @ np.log(v),
            w,
            jac=lambda v: cov @ v - bud / v,
            bounds=[(1e-9, None)] * len(bud),
            method="L-BFGS-B",
        )
        if not opt.success:
            raise ValueError("Risk budget optimization did not converge")
        w = opt.x
    return dict(zip(selected, np.minimum(w / w.sum() * c.leverage, c.pair_cap)))


def sizing(row, beta, side, marks, model, overlay, market, betas):
    # Units per gross currency at signal close. Fixed until exit.
    a, b = row.a, row.b
    legs = {a: side, b: -side * beta}
    if model == "log":
        legs = {s: q / marks[s] for s, q in legs.items()}
    if overlay != "none":
        amount = sum(q * marks[s] * (betas[s] if overlay == "beta" else 1) for s, q in legs.items())
        if abs(amount) > 1e-12:
            legs[market] = -amount / marks[market]
    total = sum(abs(q * marks[s]) for s, q in legs.items())
    return {s: q / total for s, q in legs.items()}


def exposures(book, prices, groups):
    sectors: dict[str, float] = {}
    gross = net = 0.0
    for pos in book.values():
        for s, q in pos["units"].items():
            v = q * prices[s]
            if not np.isfinite(v):
                raise ValueError(
                    f"Missing held mark for {s}. Obtain valid prices or a documented delisting settlement."
                )
            g = groups.get(s, "Overlay")
            sectors[g] = sectors.get(g, 0) + abs(v)
            gross += abs(v)
            net += v
    return gross, net, sectors


def metrics(daily, trades, c):
    r = daily.ret
    vol = r.std()
    excess = r - ((1 + c.rf) ** (1 / 252) - 1)
    down = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
    growth = daily.equity.iloc[-1] / c.capital
    ann = growth ** (252 / len(r)) - 1
    dd = daily.drawdown.min()
    tail = np.sort(r.to_numpy())[: max(1, int(np.ceil(0.05 * len(r))))]
    streak = worst = 0
    for v in trades.net_pnl:
        streak = streak + 1 if v < 0 else 0
        worst = max(streak, worst)
    return {
        "total_return": growth - 1,
        "cagr": ann,
        "vol_daily": vol,
        "vol_annual": vol * np.sqrt(252),
        "sharpe": excess.mean() / vol * np.sqrt(252) if vol > 1e-12 else np.nan,
        "sortino": excess.mean() / down * np.sqrt(252) if down > 1e-12 else np.nan,
        "max_drawdown": dd,
        "current_drawdown": daily.drawdown.iloc[-1],
        "calmar": ann / abs(dd) if dd < 0 else np.nan,
        "var95": -tail[-1],
        "cvar95": -np.mean(tail),
        "worst_day": r.min(),
        "losing_streak": worst,
        "trades": len(trades),
        "win_rate": (trades.net_pnl > 0).mean(),
        "mean_hold": trades.holding.mean(),
        "gross_pnl": trades.gross_pnl.sum(),
        "costs": trades.costs.sum(),
        "net_pnl": trades.net_pnl.sum(),
        "peak_gross": daily.gross.max(),
        "peak_abs_net": daily.net.abs().max(),
        "peak_sector": daily.largest_sector.max(),
        "turnover": daily.turnover.sum(),
        "active_days": (daily.active > 0).mean(),
    }


def bootstrap(r, c):
    if not c.bootstrap:
        return pd.DataFrame()
    rng = np.random.default_rng(c.seed)
    samples = []
    n = len(r)
    for _ in range(c.bootstrap):
        starts = rng.integers(n, size=(n + c.block - 1) // c.block)
        x = r.to_numpy()[((starts[:, None] + np.arange(c.block)) % n).ravel()[:n]]
        vol = x.std(ddof=1)
        samples.append(
            (
                (1 + x).prod() - 1,
                (x.mean() - ((1 + c.rf) ** (1 / 252) - 1)) / vol * np.sqrt(252)
                if vol > 1e-12
                else np.nan,
            )
        )
    return pd.DataFrame(samples, columns=["total_return", "sharpe"])


def attribution(daily, contributions):
    if contributions.empty:
        return pd.DataFrame()
    flows = contributions.reindex(daily.index, fill_value=0)
    r = flows.div(daily.equity / (1 + daily.ret), axis=0)
    variance = daily.ret.var()
    return pd.DataFrame(
        {
            "net_pnl": flows.sum(),
            "variance_share": r.apply(
                lambda x: x.cov(daily.ret) / variance if variance > 0 else np.nan
            ),
        }
    )
