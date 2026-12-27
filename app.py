"""QUANTSTAT | Streamlit terminal. Run from the project root."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantstat.config import ROOT, Costs, Settings, preset
from quantstat.data import CSV, Archive, Yahoo, load
from quantstat.engine import run
from quantstat.lab import fit_drift, monthly, regimes, sensitivity, stress
from quantstat.models import path
from quantstat.report import FAILURES, bundle, fmt, html

st.set_page_config(page_title="QUANTSTAT • Research", page_icon="◫", layout="wide")
st.markdown(
    """<style>
.block-container{padding-top:2.3rem;padding-bottom:4rem;max-width:1610px}
header[data-testid=stHeader]{background:transparent;height:2rem}
[data-testid=stSidebar]{border-right:1px solid #233346;background:#0b1725}
[data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:1rem}
[data-testid=stSidebar] [role=radiogroup] label{margin:1px 0;padding:8px;border-radius:6px;width:100%}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked){background:#163c42;color:#68ebce}
[data-testid=stMetric]{background:#101e2e;border:1px solid #233447;border-radius:9px;padding:13px 16px}
[data-testid=stMetricValue]{font-size:1.62rem;font-weight:600;letter-spacing:-.6px}
[data-testid=stMetricLabel] p{color:#9baec2;font-size:.8rem}
h1{font-size:2.02rem;letter-spacing:-1px;padding:.35rem 0 .35rem}
h3{font-size:1.08rem;letter-spacing:-.2px;padding-top:.9rem}
.eyebrow,.wordmark{font:bold 11px ui-monospace,monospace;letter-spacing:2px;color:#54dac1}
.wordmark{font-size:21px;color:#edf6ff;letter-spacing:1px}
.wordmark span{color:#43dcc0}.caption{font:12px ui-monospace,monospace;color:#8da6bc;line-height:1.8}
</style>""",
    unsafe_allow_html=True,
)
COLORS = ["#46dfc3", "#79aaff", "#f8b767", "#d297ea", "#ff7f88", "#96ca70"]
PAGES = [
    "Executive overview",
    "Market data",
    "Pair discovery",
    "Pair analysis",
    "Strategy backtester",
    "Portfolio & risk",
    "Robustness lab",
]
PRESETS = list(json.loads((ROOT / "resources/universes.json").read_text()))


@st.cache_data(show_spinner=False)
def demo():
    p, g = preset("Archive")
    p.pop("market")
    m = load(Archive(), g, **p)
    return m, run(m), run(m, Settings(), "validation")


def tiles(values):
    for col, (key, val) in zip(st.columns(len(values)), values):
        col.metric(key, val)


def pct(v):
    return fmt(v, 2, True)


def chart(
    frame,
    title="",
    height=295,
    area=False,
    thresholds=(),
    colors=None,
    markers=None,
    kind="line",
    percent=False,
):
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    if title:
        st.subheader(title)
    if frame.empty or frame.dropna(how="all").empty:
        st.caption("No observations for this selection.")
        return
    colors = colors or COLORS
    fig = go.Figure()
    for j, col in enumerate(frame):
        color = colors[j % len(colors)]
        opts = {"x": frame.index, "y": frame[col], "name": str(col), "marker_color": color}
        if kind == "bar":
            fig.add_bar(**opts)
        else:
            fig.add_scatter(
                **opts,
                mode="lines",
                line={"width": 1.8, "color": color},
                fill="tozeroy" if area else None,
                fillcolor="rgba(68,202,189,.09)" if color == COLORS[0] else "rgba(240,95,115,.1)",
            )
    for val in thresholds:
        fig.add_hline(y=val, line_dash="dot", line_color="#a76e76" if abs(val) > 2 else "#52768b")
    if markers is not None:
        for j, (action, tab) in enumerate(markers.groupby("action")):
            fig.add_scatter(
                x=tab.date,
                y=tab.z,
                mode="markers",
                name=action,
                marker={
                    "symbol": "triangle-up" if action == "enter" else "x",
                    "size": 10,
                    "color": COLORS[j + 2],
                },
            )
    fig.update_layout(
        height=height,
        margin={
            "l": 70,
            "r": 22,
            "t": 46 if len(frame.columns) > 1 or markers is not None else 20,
            "b": 38,
        },
        paper_bgcolor="#0e1b2b",
        plot_bgcolor="#0e1b2b",
        font={"color": "#9fb3c9", "size": 11},
        hovermode="x unified",
        showlegend=len(frame.columns) > 1 or markers is not None,
        legend={"orientation": "h", "y": 1.04, "x": 0},
        xaxis={"showgrid": False, "automargin": True},
        yaxis={
            "automargin": True,
            "gridcolor": "#203247",
            "zerolinecolor": "#3b5065",
            "tickformat": ".2%" if percent else None,
        },
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def heat(data, title, pct_mode=False):
    st.subheader(title)
    if data.empty:
        st.caption("No observations.")
        return
    values = data.to_numpy(dtype=float)
    scale = max(np.nanmax(abs(values)), 1e-9) if np.isfinite(values).any() else 1
    fig = go.Figure(
        go.Heatmap(
            z=values,
            x=list(map(str, data.columns)),
            y=list(map(str, data.index)),
            zmin=-scale,
            zmax=scale,
            colorscale=[[0, "#973d57"], [0.5, "#152638"], [1, "#11796d"]],
            texttemplate="%{z:.2%}" if pct_mode else "%{z:.2f}",
            xgap=2,
            ygap=2,
            showscale=False,
        )
    )
    fig.update_layout(
        height=max(240, 42 * len(data) + 80),
        margin={"l": 78, "r": 16, "t": 20, "b": 46},
        paper_bgcolor="#0e1b2b",
        plot_bgcolor="#0e1b2b",
        font_color="#c5d3e3",
        xaxis_type="category",
        yaxis_type="category",
    )
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})


def table(d, hide=True):
    if d.empty:
        st.caption("No records for this selection.")
        return
    st.dataframe(d, width="stretch", hide_index=hide)


def download(m, r, v):
    with st.expander("Export research note & complete results"):
        st.caption(
            "The ZIP includes the HTML research note, model settings, provenance, diagnostics, daily NAV, risk attribution, orders and trade ledger."
        )
        if st.button("Prepare files"):
            grid = st.session_state.get("grid")
            stress_data = st.session_state.get("stress")
            st.download_button(
                "HTML research note",
                html(m, r, v, stress_data, grid),
                "quantstat.html",
                "text/html",
                on_click="ignore",
            )
            st.download_button(
                "All results · ZIP",
                bundle(m, r, v, stress_data, grid),
                "research.zip",
                "application/zip",
                on_click="ignore",
            )


def configure():
    name = st.selectbox("Universe preset", PRESETS)
    p, g = preset(name)
    source = st.radio(
        "Provider",
        ["Archive", "Yahoo Finance", "Local CSV"],
        horizontal=True,
        index=0 if name == "Archive" else 1,
        key="src" + name,
    )
    upload = (
        st.file_uploader("Long-format daily bars", type=["csv"]) if source == "Local CSV" else None
    )
    with st.form("settings" + name):
        st.caption(
            "One symbol and economic group per line, separated by a comma. Use a single currency and exchange calendar."
        )
        groups = st.text_area("Universe", "\n".join(f"{s},{v}" for s, v in g.items()), height=105)
        a, b, d = st.columns(3)
        start = a.date_input(
            "Start", pd.Timestamp(p["start"]), min_value=pd.Timestamp("1980-01-01")
        )
        end = b.date_input(
            "End · exclusive", pd.Timestamp(p["end"]), min_value=pd.Timestamp("1980-01-01")
        )
        ref = d.text_input("Benchmark", p["benchmark"])
        opts = {}

        def fields(spec, base):
            values = {}
            boxes = st.columns(3)
            for j, (key, label) in enumerate(spec.items()):
                box = boxes[j % 3]
                default = getattr(base, key)
                if isinstance(label, list):
                    values[key] = box.selectbox(
                        key.replace("_", " ").title(), label, index=label.index(default)
                    )
                elif isinstance(default, bool):
                    values[key] = box.checkbox(label, default)
                elif isinstance(default, int) and type(base).__annotations__[key] is int:
                    values[key] = box.number_input(label, value=default, step=1)
                else:
                    values[key] = box.number_input(
                        label, value=float(default), format="%.5f", step=0.01
                    )
            return values

        india = p["market"] == "IN" or ".NS" in groups
        base = Settings(borrow_allowed=not india)
        st.subheader("Signal & execution")
        opts.update(
            fields(
                {
                    "model": ["linear", "log", "rolling", "kalman"],
                    "execution": ["open", "close"],
                    "allocation": ["equal", "inverse vol", "risk budget"],
                    "entry": "Entry |z|",
                    "exit": "Exit |z|",
                    "stop": "Stop |z|",
                    "lookback": "Z window",
                    "hedge_window": "Hedge window",
                    "max_hold": "Max hold",
                    "capital": "Capital",
                    "formation": "Formation sessions",
                    "step": "Fold sessions",
                    "validation": "Validation sessions",
                    "expanding": "Expanding history",
                    "same_group": "Same group only",
                },
                base,
            )
        )
        with st.expander("Discovery & model assumptions"):
            opts.update(
                fields(
                    {
                        "ranking": ["balanced", "evidence", "stability"],
                        "correction": ["bh", "by"],
                        "fdr": "FDR level",
                        "min_obs": "Min bars",
                        "min_corr": "Min return correlation",
                        "half_max": "Max half-life",
                        "min_volume": "Min volume",
                        "min_adv": "Min turnover",
                        "max_missing": "Max missing fraction",
                        "min_vol": "Min annual vol",
                        "max_vol": "Max annual vol",
                        "process_noise": "Kalman process scale",
                        "require_i1": "Integration screen",
                        "ou_filter": "Require valid OU",
                        "diagnostics": "KPSS, Johansen & Chow",
                    },
                    base,
                )
            )
        with st.expander("Portfolio limits & borrowing", expanded=india):
            st.caption(
                "Limits and annual rates are fractions. A benchmark overlay needs a tradable ETF. For NSE research, leave borrow off unless you can justify the scenario and set all applicable costs."
            )
            opts.update(
                fields(
                    {
                        "overlay": ["none", "dollar", "beta"],
                        "max_pairs": "Concurrent pairs",
                        "max_corr": "Max sleeve correlation",
                        "leverage": "Gross cap",
                        "net_cap": "Absolute net cap",
                        "pair_cap": "Pair entry cap",
                        "sector_cap": "Sector cap",
                        "max_loss": "Trade loss trigger",
                        "max_dd": "Drawdown shutdown",
                        "participation": "ADV participation",
                        "break_limit": "Drift threshold · 0 off",
                        "rf": "Annual cash rate",
                        "borrow_allowed": "Assume borrow available",
                        "shutdown": "Emergency shutdown",
                    },
                    base,
                )
            )
            unavail = st.text_input("No borrow · comma-separated symbols")
            budgets = st.text_input("Relative risk budgets by pair · JSON", "{}")
        with st.expander("Trading costs & taxes", expanded=india):
            st.caption(
                "Per-side basis points except GST, annual borrow and financing (fractions), and the stress multiplier. Zero tax inputs are placeholders. Verify applicable schedules."
            )
            costs = fields({s: s.replace("_", " ").title() for s in asdict(Costs())}, Costs())
        refresh = st.checkbox("Refresh snapshot")
        validation_only = st.checkbox("Validation only · do not backtest final period", value=True)
        clicked = st.form_submit_button("Run backtest", type="primary")
    if clicked:
        try:
            names = {}
            for line in groups.splitlines():
                if not line.strip():
                    continue
                s, _, group = line.partition(",")
                names[s.strip().upper()] = group.strip() or "Unknown"
            if (
                any(s.endswith(".NS") for s in names)
                and p["market"] != "IN"
                and opts["borrow_allowed"]
            ):
                raise ValueError(
                    "Use the NSE preset for Indian short scenarios or turn borrowing off."
                )
            cfg = Settings(
                **opts,
                costs=Costs(**costs),
                unavailable=tuple(x.strip() for x in unavail.upper().split(",")),
                risk_budgets=json.loads(budgets),
            )
            if source == "Local CSV":
                import tempfile

                if upload is None:
                    raise ValueError("Select a CSV first")
                with tempfile.TemporaryDirectory() as td:
                    fp = Path(td) / "upload.csv"
                    fp.write_bytes(upload.getvalue())
                    new = load(CSV(fp), names, str(start), str(end), ref.strip(), refresh=refresh)
            else:
                new = load(
                    Archive() if source == "Archive" else Yahoo(),
                    names,
                    str(start),
                    str(end),
                    ref.strip(),
                    refresh=refresh,
                )
            with st.spinner("Fitting chronological windows and reconciling daily NAV…"):
                val = run(new, cfg, "validation")
                trial = val if validation_only else run(new, cfg)
            st.session_state.run_data = (new, trial, None if validation_only else val)
            for k in ["grid", "stress", "fold", "pair"]:
                st.session_state.pop(k, None)
            st.rerun()
        except Exception as err:  # noqa: BLE001 - isolate provider errors at the UI boundary
            st.error(f"Run failed. The previous result is unchanged. {err}")


def backtest(r):
    s = r.stats
    tiles(
        [
            ("Net return", pct(s["total_return"])),
            ("Gross P&L", fmt(s["gross_pnl"])),
            ("Expenses", fmt(s["costs"])),
            ("Net P&L", fmt(s["net_pnl"])),
            ("Trades", s["trades"]),
        ]
    )
    chart(r.daily.equity, "Net asset value")
    chart(r.daily.drawdown, "Underwater curve", 205, True, colors=[COLORS[4]], percent=True)
    heat(monthly(r), "Monthly returns", True)
    if len(r.trades):
        left, right = st.columns(2)
        with left:
            st.subheader("Trade P&L distribution")
            fig = go.Figure(go.Histogram(x=r.trades.net_pnl, marker_color=COLORS[0]))
            fig.update_layout(height=270, margin={"l": 10, "r": 10, "t": 10, "b": 20})
            st.plotly_chart(fig, width="stretch")
        with right:
            chart(r.attribution.net_pnl, "Net P&L by pair", 270, kind="bar")
    st.subheader("Trade ledger")
    table(r.trades)
    if len(r.trades):
        with st.expander("Inspect one trade"):
            ident = st.selectbox("Trade ID", r.trades.id)
            st.json(
                json.loads(
                    r.trades.loc[r.trades.id == ident].to_json(orient="records", date_format="iso")
                )[0]
            )
    st.download_button("Ledger · CSV", r.trades.to_csv(index=False), "trades.csv", "text/csv")
    with st.expander("Full performance statistics"):
        st.json(json.loads(pd.Series(s).to_json()))


if "run_data" not in st.session_state:
    with st.spinner("Loading real archived bars and running the walk-forward study…"):
        st.session_state.run_data = demo()
m, r, v = st.session_state.run_data
c = r.settings
d = r.daily
s = r.stats
with st.sidebar:
    st.markdown(
        '<div class="wordmark"><span>◫</span> QUANTSTAT</div><div class="caption">STATISTICAL ARBITRAGE &nbsp; / &nbsp; 01</div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Workspace", PAGES, label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="eyebrow">ACTIVE STUDY</div>', unsafe_allow_html=True)
    st.write(m.meta["source"].split(" · ")[0][:42])
    st.caption(
        f"{len(m.groups)} instruments &nbsp; • &nbsp; Daily bars  \n{c.model.title()} hedge &nbsp; • &nbsp; Next {c.execution}  \n{c.formation} train &nbsp; / &nbsp; {c.step} forward"
    )
    if st.button("Reset to offline study"):
        st.session_state.clear()
        st.rerun()
    st.caption("Research simulation only. No brokerage connection.")
st.markdown(
    f'<div class="eyebrow">RESEARCH &nbsp; / &nbsp; {r.phase.upper()} &nbsp; / &nbsp; {len(r.folds):02} WINDOWS</div>',
    unsafe_allow_html=True,
)
st.title(page)
st.caption(
    f"{d.index[0]:%d %b %Y} — {d.index[-1]:%d %b %Y}   ·   {len(d):,} sessions   ·   {m.benchmark or 'No index supplied'}   ·   {c.correction.upper()} at {c.fdr:.1%}"
)
if (m.quality.status != "ok").any():
    st.warning("Unavailable symbols • " + ", ".join(m.quality.index[m.quality.status != "ok"]))
if any(x.endswith(".NS") for x in m.groups) and c.borrow_allowed:
    st.warning(
        "NSE short scenario. Verify all borrow and tax assumptions before interpreting results."
    )
if not c.borrow_allowed:
    st.warning("Borrowing is disabled. New short positions are blocked.")
if page == PAGES[0]:
    tiles(
        [
            ("Cumulative return", pct(s["total_return"])),
            ("Annual volatility", pct(s["vol_annual"])),
            ("Sharpe ratio", fmt(s["sharpe"])),
            ("Max drawdown", pct(s["max_drawdown"])),
            ("Round trips", s["trades"]),
        ]
    )
    a, b = st.columns([2.2, 1])
    with a:
        st.subheader("Portfolio performance")
        refs = st.multiselect(
            "Compare with",
            r.benchmarks.columns.tolist(),
            placeholder="Add benchmarks",
            label_visibility="collapsed",
        )
        nav = (d.equity / c.capital - 1).rename("Strategy").to_frame().join(r.benchmarks[refs] - 1)
        chart(nav, height=320, area=not refs, percent=True)
    with b:
        st.subheader("Discovery across folds")
        st.caption("Counts include repeated pair tests.")
        totals = r.folds[["candidates", "discoveries", "eligible", "selected"]].sum()
        table(
            pd.DataFrame(
                {
                    "Stage": ["Candidates", "FDR rejects H₀", "Eligible", "Allocated"],
                    "Count": totals.values,
                }
            )
        )
        st.caption(
            f"{len(m.groups)} stocks or funds requested. {len(r.ranking.pair.unique())} distinct pairs screened."
        )
        st.caption(
            f"{s['active_days']:.1%} of closes invested. Scheduled exits leave the final close flat."
        )
    tiles(
        [
            ("Active at end", int(d.active.iloc[-1])),
            ("Gross now", pct(d.gross.iloc[-1])),
            ("Net now", pct(d.net.iloc[-1])),
            ("Peak gross", pct(s["peak_gross"])),
            ("Portfolio beta", fmt(s["beta"])),
        ]
    )
    st.subheader("Recent executions")
    table(
        r.trades[
            [
                "pair",
                "entry_date",
                "exit_date",
                "holding",
                "gross_pnl",
                "costs",
                "net_pnl",
                "reason",
            ]
        ]
        .tail(5)
        .iloc[::-1]
    )
    if len(r.trades) < 30:
        st.info("Sparse trade sample. Do not infer repeatability from the performance ratios.")
    download(m, r, v)
elif page == PAGES[1]:
    px = m.wide()
    a, b = st.columns([1, 2])
    sym = a.selectbox("Security", px.columns)
    compare = b.multiselect("Compare", px.columns.drop(sym).tolist())
    dates = st.slider(
        "Date range",
        px.index.min().date(),
        px.index.max().date(),
        (px.index.min().date(), px.index.max().date()),
    )
    t = px.loc[str(dates[0]) : str(dates[1]), [sym] + compare]
    chart(
        t.div(t.apply(lambda x: x.dropna().iloc[0] if x.notna().any() else np.nan)) * 100
        if compare
        else t,
        "Indexed to first available = 100" if compare else "Adjusted close",
    )
    a, b = st.columns(2)
    with a:
        chart(t[sym].pct_change(fill_method=None), "Daily return", 230, kind="bar", percent=True)
    with b:
        chart(m.wide("Volume")[sym].reindex(t.index), "Volume", 230, kind="bar", colors=[COLORS[1]])
    st.subheader("Quality audit · full snapshot")
    table(m.quality, False)
    with st.expander("Missing sessions & raw fields"):
        st.write(t.index[t[sym].isna()].strftime("%Y-%m-%d").tolist())
        table(m.bars[m.bars.Ticker == sym])
    with st.expander("Provenance"):
        st.json(m.meta)
    st.download_button("Clean bars · CSV", m.bars.to_csv(index=False), "clean.csv")
elif page in PAGES[2:4]:
    choices = r.folds.fold.tolist()
    best = r.folds.trades.to_numpy().argmax()
    fold = st.selectbox(
        "Forward window", choices, index=int(best), format_func=lambda x: str(x.date()), key="fold"
    )
    win = r.folds.loc[r.folds.fold == fold].iloc[0]
    ranked = r.ranking.loc[r.ranking.fold == fold]
    px = m.prices.loc[win.train_start : win.end]
    train = px.loc[: win.train_end]
    st.caption(
        f"Formation {win.train_start.date()} — {win.train_end.date()}   ·   Evaluation through {win.end.date()}"
    )
    if page == PAGES[2]:
        st.subheader("Candidate ranking")
        table(ranked)
        st.caption(
            "Heuristic score, not a probability. EG uses a fixed orientation. Adjusted p-values cover the entire tested family per fold."
        )
        with st.expander("Universe filters"):
            table(r.screens.loc[r.screens.fold == fold])
        heat(train.pct_change(fill_method=None).corr(), "Return correlation · formation")
        st.download_button("All fold tests · CSV", r.ranking.to_csv(index=False), "discovery.csv")
    if ranked.empty:
        st.info("No candidates in this fold. Review the symbol screens.")
        st.stop()
    pair = st.selectbox("Inspect a pair", ranked.pair.tolist(), key="pair")
    row = ranked.loc[ranked.pair == pair].iloc[0]
    if not np.isfinite(row.p):
        st.warning(str(row.reason))
        st.stop()
    tiles(
        [
            ("EG p-value", f"{row.p:.3g}"),
            ("Adjusted p", f"{row.q:.3g}"),
            ("Hedge β", fmt(row.beta, 4)),
            ("Half-life · bars", fmt(row.half_life)),
            ("Eligible", "Yes" if row.eligible else "No"),
        ]
    )
    with st.expander("Formation statistics & factor scores", expanded=page == PAGES[2]):
        st.json(json.loads(row.to_json(date_format="iso")))
    if page == PAGES[3]:
        pair_px = px[[row.a, row.b]]
        f = path(px, row, c)
        sig = r.signals.loc[(r.signals.pair == pair) & r.signals.date.between(fold, win.end)]
        st.caption(
            "Formation values are fitted diagnostics. Forward charts begin after the fit. Markers show queued signals, including orders later cancelled."
        )
        view = st.radio("Chart period", ["Forward", "Formation + forward"], horizontal=True)
        if view == "Forward":
            f = f.loc[fold:]
            pair_px = pair_px.loc[fold:]
        a, b = st.columns(2)
        with a:
            chart(pair_px, "Adjusted prices")
            chart(f[["spread", "mean"]], "Spread & prior mean")
        with b:
            chart(pair_px / pair_px.iloc[0] * 100, "Normalized prices")
            chart(
                f.z,
                "Rolling z-score",
                thresholds=[-c.stop, -c.entry, -c.exit, c.exit, c.entry, c.stop],
                markers=sig,
            )
        a, b = st.columns(2)
        with a:
            chart(f.beta, "Hedge ratio", 220)
            chart(f.drift, "Five-bar residual drift", 220)
        with b:
            chart(f["corr"], "Rolling return correlation", 220)
            chart(f.formation_z, "Formation-standardized spread", 220)
        st.subheader("Pair ledger · all windows")
        table(r.trades[r.trades.pair == pair])
elif page == PAGES[4]:
    with st.expander("Configure and run a new study", expanded=True):
        configure()
    st.subheader("Active study results")
    backtest(r)
    download(m, r, v)
elif page == PAGES[5]:
    tiles(
        [
            ("Historical VaR 95%", pct(s["var95"])),
            ("CVaR 95%", pct(s["cvar95"])),
            ("Worst day", pct(s["worst_day"])),
            ("Max losing streak", s["losing_streak"]),
            ("Beta", fmt(s["beta"])),
        ]
    )
    chart(d[["gross", "net", "largest_sector"]], "Exposure / NAV", percent=True)
    a, b = st.columns(2)
    with a:
        chart(d.drawdown, "Drawdown", 210, True, colors=[COLORS[4]], percent=True)
    with b:
        chart(
            d.ret.rolling(21).std() * np.sqrt(252),
            "21-session annualized volatility",
            210,
            percent=True,
        )
    if len(r.sectors):
        chart(
            r.sectors.pivot(index="date", columns="sector", values="exposure")
            .reindex(d.index)
            .fillna(0),
            "Gross by sector",
            230,
            percent=True,
        )
        chart(d.sector_hhi, "Sector concentration · HHI", 200)
    st.subheader("Realized risk contribution")
    table(r.attribution, False)
    with st.expander("Daily position weights"):
        table(r.positions)
    st.subheader("Risk alerts & order cancellations")
    table(r.alerts)
    st.caption(
        "Loss quantiles use the worst 5% of historical sessions. Idle cash and small samples can make measured risk appear low."
    )
else:
    st.subheader("Chronological evaluation")
    table(pd.DataFrame([dict(phase=x.phase, **x.stats) for x in [v, r] if x is not None]))
    chart(
        r.folds.set_index("fold").net_return,
        "Return by forward window",
        240,
        kind="bar",
        percent=True,
    )
    table(r.folds)
    with st.expander("In-sample versus forward residuals"):
        table(fit_drift(m, r))
    st.subheader("Market regimes")
    table(regimes(m, r), False)
    if not r.samples.empty:
        st.subheader("Circular block bootstrap · percentiles")
        table(r.samples.quantile([0.025, 0.5, 0.975]), False)
        st.caption(
            f"{c.bootstrap} draws of {c.block}-session blocks. Conditional on this realized strategy. Undefined Sharpe draws are excluded."
        )
    st.subheader("Validation sensitivity")
    st.caption(
        "Uses validation bars only. The heatmap aggregates across stop, holding period and window settings. Compare trading activity and worst folds before interpreting a region."
    )
    if st.button("Run parameter grid"):
        with st.spinner("Evaluating chronological validation folds…"):
            st.session_state.grid = sensitivity(m, c)
    if "grid" in st.session_state:
        grid = st.session_state.grid
        if not grid.empty:
            heat(
                grid.pivot_table(
                    index="entry", columns="exit", values="total_return", aggfunc="median"
                ),
                "Median return · entry rows / exit columns",
                True,
            )
            table(grid)
        else:
            st.warning("No valid parameter combinations for these formation settings.")
    if st.button("Run stress tests"):
        with st.spinner("Re-estimating validation scenarios…"):
            st.session_state.stress = stress(m, c)
    if "stress" in st.session_state:
        table(st.session_state.stress)
    st.subheader("Why This Strategy Can Fail")
    for x in FAILURES:
        st.markdown("- " + x)
    download(m, r, v)
