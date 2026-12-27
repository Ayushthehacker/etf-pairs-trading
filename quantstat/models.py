"""Formation-only inference and causal spread paths."""

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from statsmodels.stats.multitest import fdrcorrection
from statsmodels.tools.sm_exceptions import CollinearityWarning, InterpolationWarning
from statsmodels.tsa.stattools import adfuller, coint, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen


def ols(y, x):
    if np.std(x) < 1e-12:
        raise ValueError("Constant regressor")
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def ou(spread):
    s = np.asarray(spread)
    a, rho = ols(s[1:], s[:-1])
    good = 0 < rho < 1
    k = -np.log(rho) if good else np.nan
    innov = np.std(s[1:] - a - rho * s[:-1], ddof=2)
    return {
        "rho": rho,
        "kappa": k,
        "half_life": np.log(2) / k if good else np.nan,
        "ou_mean": a / (1 - rho) if good else np.nan,
        "ou_sigma": innov * np.sqrt(2 * k / (1 - rho**2)) if good else np.nan,
    }


def adf(s):
    t, p, lag, _, cv, *_ = adfuller(
        s, maxlag=min(5, len(s) // 4), autolag="BIC", result_object=False
    )
    return {"adf": t, "adf_p": p, "adf_lag": lag, "adf_cv5": cv["5%"]}


def diagnostics(y, x, s):
    # A fixed midpoint Chow test is descriptive for integrated regressors.
    mid = len(y) // 2

    def rss(y, x):
        a, b = ols(y, x)
        return np.sum((y - a - b * x) ** 2)

    split = rss(y[:mid], x[:mid]) + rss(y[mid:], x[mid:])
    chow = (np.sum(s * s) - split) / 2 / (split / (len(s) - 4)) if split else np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        stat, p, _, cv = kpss(s, regression="c", nlags="auto", result_object=False)
        j = coint_johansen(np.column_stack([y, x]), 0, 1)
    rank = 0
    for t, c in zip(j.lr1, j.cvt[:, 1]):
        if t <= c:
            break
        rank += 1
    return {
        "kpss": stat,
        "kpss_p": p,
        "kpss_cv5": cv["5%"],
        "trace0": j.lr1[0],
        "trace1": j.lr1[1],
        "trace0_cv5": j.cvt[0, 1],
        "trace1_cv5": j.cvt[1, 1],
        "johansen_rank5": rank,
        "chow": chow,
        "chow_reference_p": f_dist.sf(chow, 2, len(s) - 4),
    }


def screen(prices, volume, adv, c):
    out = []
    for symbol, x in prices.items():
        v = volume[symbol]
        d = adv[symbol]
        bad = x.isna() | v.le(0) | x.diff().eq(0).rolling(4).sum().ge(4)
        vol = x.pct_change(fill_method=None).std() * np.sqrt(252)
        checks = {
            "history": (~bad).sum() >= c.min_obs,
            "missing": bad.mean() <= c.max_missing,
            "unavailable/stale": not bad.iloc[-1],
            "volume": v.mean() >= c.min_volume,
            "liquidity": d.mean() >= c.min_adv,
            "volatility": c.min_vol <= vol <= c.max_vol,
        }
        out.append(
            {
                "ticker": symbol,
                "n": (~bad).sum(),
                "missing": bad.mean(),
                "volume": v.mean(),
                "adv": d.mean(),
                "vol": vol,
                "reason": ", ".join(k for k, ok in checks.items() if not ok),
            }
        )
    return pd.DataFrame(out).set_index("ticker")


def discover(prices, volume, adv, groups, c):
    checks = screen(prices, volume, adv, c)
    names = sorted(checks.index[checks.reason == ""])
    cols = [
        "pair",
        "a",
        "b",
        "sector",
        "corr",
        "beta",
        "eg",
        "p",
        "q",
        "stationary",
        "half_life",
        "adv",
        "score",
        "eligible",
        "reason",
    ]
    rows = []
    for name in names:
        x = prices[name].dropna()
        x = np.log(x) if c.model == "log" else x
        try:
            checks.loc[name, ["level_p", "diff_p"]] = [
                adf(x)["adf_p"],
                adf(x.diff().dropna())["adf_p"],
            ]
        except (ValueError, np.linalg.LinAlgError):
            checks.loc[name, ["level_p", "diff_p"]] = np.nan
    for a, b in combinations(names, 2):
        same = groups[a] == groups[b] and groups[a] not in ("", "Unknown")
        if c.same_group and not same:
            continue
        raw = prices[[a, b]]
        r = raw.pct_change(fill_method=None).dropna()
        tab = raw.dropna()
        row = {
            "pair": f"{a}/{b}",
            "a": a,
            "b": b,
            "sector": groups[a] if same else "Cross-group",
            "n": len(tab),
            "adv": checks.loc[[a, b], "adv"].min(),
            "p": np.nan,
            "reason": "",
        }
        rows.append(row)
        if len(tab) < c.min_obs or len(tab) < c.lookback + c.hedge_window + 2:
            row["reason"] = "short overlap"
            continue
        y, x = (np.log(tab) if c.model == "log" else tab).to_numpy().T
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", CollinearityWarning)
                t, p, cv = coint(y, x, trend="c", maxlag=5, autolag="bic")
            if not np.isfinite(t + p):
                raise ValueError("degenerate EG")
            alpha, beta = ols(y, x)
            s = y - alpha - beta * x
            mid = len(s) // 2
            drift = abs(ols(y[:mid], x[:mid])[1] - ols(y[mid:], x[mid:])[1]) / max(abs(beta), 1e-9)
            i1 = (
                (checks.loc[[a, b], "level_p"] > 0.05) & (checks.loc[[a, b], "diff_p"] <= 0.05)
            ).all()
            row.update(
                corr=r[a].corr(r[b]),
                spearman=r[a].corr(r[b], method="spearman"),
                price_corr=tab[a].corr(tab[b]),
                price_spearman=tab[a].corr(tab[b], method="spearman"),
                rolling_corr=raw.pct_change(fill_method=None)[a]
                .rolling(c.lookback)
                .corr(raw.pct_change(fill_method=None)[b])
                .iloc[-1],
                eg=t,
                p=p,
                eg_cv1=cv[0],
                eg_cv5=cv[1],
                eg_cv10=cv[2],
                alpha=alpha,
                beta=beta,
                i1=i1,
                spread_mean=s.mean(),
                spread_sd=s.std(ddof=1),
                spread_vol=np.diff(s).std(ddof=1),
                drift=drift,
                **ou(s),
                **adf(s),
            )
            if c.diagnostics:
                try:
                    row.update(diagnostics(y, x, s))
                except (ValueError, np.linalg.LinAlgError):
                    row["diagnostic_error"] = True
        except (ValueError, CollinearityWarning, np.linalg.LinAlgError) as err:
            row.update(reason=str(err)[:100], p=np.nan)
    if not rows:
        return pd.DataFrame(columns=cols), checks
    d = pd.DataFrame(rows)
    d["fdr"] = c.fdr
    d["q"] = fdrcorrection(
        d.p.fillna(1).to_numpy(), alpha=c.fdr, method="indep" if c.correction == "bh" else "negcorr"
    )[1]
    d["eligible"] = False
    d["stationary"] = False
    d["score"] = np.nan
    for i, row in d.iterrows():
        if row.reason:
            continue
        d.loc[i, "stationary"] = row.adf_p <= 0.05
        rules = {
            "FDR": row.q <= c.fdr,
            "I(1) screen": row.i1 or not c.require_i1,
            "correlation": row["corr"] >= c.min_corr,
            "nonpositive hedge": row.beta > 0,
            "OU": not c.ou_filter or 0 < row.half_life <= c.half_max,
        }
        d.loc[i, "reason"] = ", ".join(k for k, ok in rules.items() if not ok)
        d.loc[i, "eligible"] = all(rules.values())
        scale = (1 + abs(row.beta)) if c.model == "log" else tab_scale(prices, row)
        roundtrip = c.costs.fee(1) + c.costs.fee(-1)
        factors = {
            "evidence": 1 - row.q,
            "stability": 1 / (1 + row.drift),
            "speed": 1 / (1 + row.half_life / 20) if np.isfinite(row.half_life) else 0,
            "liquidity": row.adv / (row.adv + max(1, c.min_adv)),
            "efficiency": row.spread_sd / (row.spread_sd + scale * roundtrip),
        }
        for k, v in factors.items():
            d.loc[i, "factor_" + k] = v
        d.loc[i, "score"] = 100 * (
            np.mean(list(factors.values())) if c.ranking == "balanced" else factors[c.ranking]
        )
    d = d.reindex(columns=cols + [k for k in d if k not in cols])
    return d.sort_values(["eligible", "score", "pair"], ascending=[False, False, True]).reset_index(
        drop=True
    ), checks


def tab_scale(prices, row):
    return prices[row.a].mean() + abs(row.beta) * prices[row.b].mean()


def kalman(y, x, n, noise):
    # Diffuse scale is avoided by seeding strictly on the first n observations.
    X = x.to_numpy()
    Y = y.to_numpy()
    a, b = ols(Y[:n], X[:n])
    theta = np.array([a, b])
    var = max(np.var(Y[:n] - a - b * X[:n]), 1e-12)
    basis = np.diag([1, 1 / max(np.mean(X[:n] ** 2), 1e-9)])
    P = basis * var
    out = np.full((len(X), 2), np.nan)
    for t in range(n, len(X)):
        out[t] = theta
        h = np.array([1, X[t]])
        P = P + noise * var * basis
        gain = P @ h / (h @ P @ h + var)
        theta = theta + gain * (Y[t] - h @ theta)
        M = np.eye(2) - np.outer(gain, h)
        P = M @ P @ M.T + var * np.outer(gain, gain)
    return out.T


def path(prices, row, c):
    raw = prices[[row.a, row.b]]
    t = raw.dropna()
    y, x = (np.log(t) if c.model == "log" else t).values.T
    y = pd.Series(y, index=t.index)
    x = pd.Series(x, index=t.index)
    n = c.hedge_window
    if c.model == "rolling":
        b = (x.rolling(n).cov(y) / x.rolling(n).var().replace(0, np.nan)).shift()
        a = y.rolling(n).mean().shift() - b * x.rolling(n).mean().shift()
    elif c.model == "kalman":
        a, b = kalman(y, x, n, c.process_noise)
    else:
        a, b = row.alpha, row.beta
    f = pd.DataFrame({"spread": y - a - b * x, "alpha": a, "beta": b}, index=t.index).reindex(
        raw.index
    )
    lag = f.spread.shift().rolling(c.lookback)
    f["mean"] = lag.mean()
    f["sd"] = lag.std()
    f["z"] = (f.spread - f["mean"]) / f.sd.where(f.sd > 1e-12)
    f["formation_z"] = (f.spread - row.spread_mean) / row.spread_sd
    r = raw.pct_change(fill_method=None)
    f["corr"] = r[row.a].rolling(c.lookback).corr(r[row.b])
    # Fixed relationship monitor remains independent of adaptive beta.
    f["drift"] = (
        ((y - row.alpha - row.beta * x - row.spread_mean) / row.spread_sd)
        .reindex(raw.index)
        .rolling(5)
        .mean()
    )
    return f
