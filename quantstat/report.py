"""Local, printable research note. No CDN or external scripts."""

import io
import json
import zipfile
from dataclasses import asdict
from html import escape

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .lab import fit_drift, monthly, regimes

FAILURES = [
    "An apparently stable price relationship can break after earnings, mergers, policy changes or divergent business models. Inspect out-of-sample spread bias and volatility.",
    "Many pairs share securities. Multiple tests, repeated searches and correlated folds can produce false discoveries. A small adjusted p-value is not an expected return.",
    "A spread can continue to widen. A close-based stop cannot cap overnight losses, and a dynamic hedge can mask a broken relationship.",
    "Turnover, half-spread, market impact, borrow fees and recalls can consume a small statistical edge. Quoted liquidity may vanish under stress.",
    "Short availability, settlement rules, financing and taxes vary by venue and date. Static lists and revised adjusted prices introduce historical selection and revision risk.",
    "Long and short legs may retain market, sector, currency and factor exposure. Sparse trades produce unstable ratios and uncertain tail estimates.",
]


def fmt(x, digits=2, pct=False):
    if pd.isna(x):
        return "—"
    return f"{x:.{digits}%}" if pct else f"{x:,.{digits}f}"


def chart(r):
    fig = Figure(figsize=(10, 3.6), facecolor="white")
    ax, b = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    t = r.daily
    for p, col, color in [
        (ax, t.equity / r.settings.capital - 1, "#087b72"),
        (b, t.drawdown, "#bf5458"),
    ]:
        p.plot(t.index, col, color=color, lw=1.4)
        p.fill_between(t.index, col, 0, color=color, alpha=0.09)
        p.yaxis.set_major_formatter(PercentFormatter(1))
        p.spines[:].set_visible(False)
        p.tick_params(length=0, labelsize=8, colors="#445a71")
        p.grid(axis="y", color="#e3eaf0")
    ax.set_ylabel("Net return", fontsize=9)
    b.set_ylabel("Drawdown", fontsize=9)
    fig.tight_layout()
    out = io.StringIO()
    fig.savefig(out, format="svg")
    return "<svg" + out.getvalue().split("<svg", 1)[1]


def table(x, index=False):
    if x.empty:
        return "<p>No observations.</p>"
    return x.to_html(
        index=index, border=0, na_rep="—", float_format=lambda v: f"{v:,.5f}", escape=True
    )


def html(m, r, validation=None, stress=None, grid=None):
    a = r.stats
    daily = r.daily
    title = "Walk-forward test" if r.phase == "test" else "Validation"
    stats = [
        ("Net return", fmt(a["total_return"], 2, True)),
        ("Max drawdown", fmt(a["max_drawdown"], 2, True)),
        ("Sharpe", fmt(a["sharpe"])),
        ("Round trips", str(a["trades"])),
    ]
    cards = "".join(f"<div><small>{k}</small><strong>{v}</strong></div>" for k, v in stats)
    if not a["trades"]:
        conclusion = "No trades were completed. Flat equity supplies no evidence of profitability."
    elif a["trades"] < 30:
        conclusion = "Fewer than 30 round trips. Treat the estimates as descriptive only."
    elif a["net_pnl"] <= 0:
        conclusion = "The tested specification failed to earn a positive net return."
    else:
        conclusion = "The historical result is positive. It does not establish a repeatable edge."
    comp = pd.DataFrame(
        [
            {
                "phase": x.phase,
                **{
                    k: x.stats[k]
                    for k in [
                        "total_return",
                        "vol_annual",
                        "sharpe",
                        "max_drawdown",
                        "trades",
                        "net_pnl",
                    ]
                },
            }
            for x in [validation, r]
            if x is not None
        ]
    )
    bench = pd.DataFrame(
        {"return": r.benchmarks.iloc[-1] - 1, "missing bars": r.benchmarks.isna().sum()}
    )
    ci = table(r.samples.quantile([0.025, 0.5, 0.975]), True) if not r.samples.empty else "Disabled"
    appendix = ""
    if stress is not None:
        appendix += "<h2>Validation stress tests</h2>" + table(stress)
    if grid is not None and not grid.empty and {"entry", "exit"} <= set(grid):
        appendix += (
            f"<h2>Validation sensitivity</h2><p>{int((grid.total_return > 0).sum())} of {len(grid)} configurations earned a positive net return. The table shows median returns across remaining settings, with entry thresholds down the left and exit thresholds across the top. These are correlated experiments on the same dates.</p>"
            + table(
                grid.pivot_table(
                    index="entry", columns="exit", values="total_return", aggfunc="median"
                ),
                True,
            )
        )
    turnover = a["turnover"]
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Quantstat | {title}</title>
<style>body{{max-width:1000px;margin:auto;padding:4vw;color:#162c42;font:15px/1.55 system-ui}}header{{background:#0c2135;color:#f3f9ff;padding:28px 32px;border-top:5px solid #19b19a}}small{{text-transform:uppercase;letter-spacing:1.7px;font-size:11px;font-weight:bold}}header small{{color:#67e8d4}}h1{{font-size:34px;margin:12px 0}}h2{{font-size:20px;border-top:1px solid #b6c9d7;padding-top:14px;margin-top:30px;break-after:avoid}}section{{display:flex;gap:10px;flex-wrap:wrap;margin:20px 0}}section div{{background:#ecf4f7;flex:1;padding:16px}}strong{{display:block;font-size:26px}}svg{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font:12px/1.5 ui-monospace,monospace;display:block;overflow:auto}}td,th{{padding:6px 10px;text-align:right;white-space:nowrap}}th{{background:#173750;color:white}}tr:nth-child(even){{background:#eff5f8}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px}}li{{margin:8px 0}}@media print{{body{{padding:0;font-size:11px}}table{{font-size:8px;display:table}}td,th{{padding:3px}}tr,svg,section{{break-inside:avoid}}*{{print-color-adjust:exact}}}}</style>
<header><small>QUANTSTAT &nbsp; / &nbsp; STATISTICAL ARBITRAGE &nbsp; / &nbsp; {escape(r.phase.upper())}</small>
<h1>{title} · Pairs portfolio</h1>{daily.index[0].date()} — {daily.index[-1].date()} &nbsp; · &nbsp; {len(daily):,} sessions &nbsp; · &nbsp; {len(m.groups)} symbols &nbsp; · &nbsp; {r.settings.model} hedge</header>
<section>{cards}</section><p><b>{conclusion}</b> Gross P&amp;L of {fmt(a["gross_pnl"])} less {fmt(a["costs"])} in modeled expenses left {fmt(a["net_pnl"])} in account currency. Cumulative one-way turnover was {turnover:.2f}× NAV. Positions were open at {a["active_days"]:.1%} of closes.</p>
{chart(r)}
<h2>Protocol and performance</h2>
<p>Out of {r.folds.candidates.sum()} candidate tests across {len(r.folds)} windows, {r.folds.discoveries.sum()} rejected no cointegration at {r.settings.fdr:.1%} per-window FDR ({r.settings.correction.upper()}). {r.folds.eligible.sum()} passed all eligibility screens. Repeated pairs count once per window. The ranking score is heuristic.</p>
<p>Every fold screens prior bars, freezes a disjoint book of eligible pairs and trades subsequent sessions. Signals execute at the next adjusted {r.settings.execution}. Scheduled fold-end exits incur fees. Each evaluation phase starts from cash. Annualization uses 252 sessions. Fractions are decimal unless marked as percentages.</p>
{table(comp)}
<h2>Reference portfolios</h2>{table(bench, True)}
<p>Benchmarks have different risk and capital usage. Equal start holds fixed initial weights without rebalancing. Cash is a hypothetical comparator. Estimated market beta was {fmt(a["beta"], 4)}. A missing estimate is shown as a dash.</p>
<h2>Uncertainty and regimes</h2><p>Circular block bootstrap percentiles for net return and Sharpe, conditional on the realized path. Undefined ratios are omitted from percentiles. This excludes model selection uncertainty.</p>{ci}
<p>Lagged 63-session direction and 20-session volatility versus its expanding median using {escape(m.benchmark or "the equal-weight return proxy")}.</p>{table(regimes(m, r), True)}
<h2>Pair contribution</h2>{table(r.attribution, True)}<p>Variance shares use covariance with daily portfolio returns. Negative shares can indicate offsets.</p>
<h2>Formation versus forward spread</h2>{table(fit_drift(m, r).head(12))}<p>First 12 selected sleeves. Estimates use the frozen formation regression as a reference even when trading adaptive models.</p>
{appendix}<h2>Walk-forward history</h2>{table(r.folds.drop(columns=["train_start", "selected"]))}
<h2>Execution audit</h2>{table(r.trades[["pair", "entry_date", "exit_date", "holding", "gross_pnl", "costs", "net_pnl", "reason"]].tail(15))}<p>Last 15 round trips. The export includes the complete ledger and daily exposures.</p>
<h2>Why This Strategy Can Fail</h2><ul>{"".join("<li>" + x + "</li>" for x in FAILURES)}</ul>
<h2>Data quality and reproducibility</h2>{table(m.quality, True)}
<p>Universe membership input {"uses dated Member flags" if "Member" in m.bars else "is static"}. No historical membership guarantee. Adjusted units approximate total-return exposure. No execution or regulatory certification. Research use only.</p>
<pre>{escape(json.dumps({"source": m.meta, "groups": m.groups, "settings": asdict(r.settings)}, indent=2))}</pre></html>"""


def bundle(m, r, v=None, stress=None, grid=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("report.html", html(m, r, v, stress, grid))
        z.writestr("settings.json", json.dumps(asdict(r.settings), indent=2))
        z.writestr(
            "provenance.json",
            json.dumps(dict(**m.meta, groups=m.groups, benchmark=m.benchmark), indent=2),
        )
        for name, x in [
            ("quality", m.quality),
            ("regimes", regimes(m, r)),
            ("monthly", monthly(r)),
            ("fit_drift", fit_drift(m, r)),
            ("stress", stress),
            ("grid", grid),
        ]:
            if x is not None:
                z.writestr(name + ".csv", x.to_csv())
        for result in [r, v]:
            if result is None:
                continue
            z.writestr(result.phase + "/metrics.csv", pd.Series(result.stats).to_csv())
            for name, val in vars(result).items():
                if isinstance(val, pd.DataFrame):
                    z.writestr(result.phase + "/" + name + ".csv", val.to_csv())
    return buf.getvalue()
