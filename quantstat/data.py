"""Daily provider boundary, immutable snapshots and conservative cleaning."""

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from .config import ROOT

FIELDS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
log = logging.getLogger(__name__)


class Provider(Protocol):
    name: str

    def fetch(self, tickers: list[str], start: str, end: str) -> pd.DataFrame: ...


class Yahoo:
    name = "Yahoo Finance via yfinance"

    def fetch(self, tickers, start, end):
        import yfinance as yf

        frame = yf.download(
            tickers,
            start=start,
            end=end,
            interval="1d",
            auto_adjust=False,
            actions=False,
            progress=False,
            threads=False,
            group_by="ticker",
            multi_level_index=True,
            timeout=15,
        )
        if frame.empty:
            raise ValueError(
                "Yahoo returned no bars. Check dates, connection or rate limits. Choose Archive or supply CSV explicitly."
            )
        pieces = []
        for s in tickers:
            if s in frame.columns.get_level_values(0):
                part = frame[s].dropna(how="all").copy()
                part.index = part.index.tz_localize(None)
                pieces.append(part.rename_axis("Date").reset_index().assign(Ticker=s))
        if not pieces:
            raise ValueError("Unexpected Yahoo response. Check symbols or import CSV.")
        return pd.concat(pieces, ignore_index=True)


class CSV:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.name = f"CSV {self.path.name} " + hashlib.sha256(self.path.read_bytes()).hexdigest()

    def fetch(self, tickers, start, end):
        raw = pd.read_csv(self.path)
        if not {"Ticker", "Date"} <= set(raw.columns):
            raise ValueError("CSV requires Ticker, Date and daily OHLCV with Adj Close")
        d = pd.to_datetime(raw.Date, errors="coerce")
        return raw[raw.Ticker.isin(tickers) & ((d.ge(start) & d.lt(end)) | d.isna())].copy()


class Archive(CSV):
    def __init__(self):
        super().__init__(ROOT / "resources/stocks.csv.gz")
        self.name = "Quandl WIKI / bokeh_sampledata 2026.3 · " + self.name


@dataclass
class Market:
    bars: pd.DataFrame
    quality: pd.DataFrame
    meta: dict
    groups: dict
    benchmark: str = ""

    def wide(self, field="Adj Close"):
        return self.bars.pivot(index="Date", columns="Ticker", values=field).sort_index()

    @property
    def prices(self):
        return self.wide().reindex(columns=list(self.groups))

    def returns(self):
        return self.prices.pct_change(fill_method=None)


def clean(raw, symbols):
    missing = set(FIELDS + ["Ticker", "Date"]) - set(raw)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    flags = [k for k in ["Member", "Borrowable"] if k in raw]
    for key in flags:
        if not raw[key].isin([0, 1]).all():
            raise ValueError(f"{key} must be 0 or 1 on every supplied bar")
    frames = []
    stats = []
    for s in symbols:
        f = raw.loc[raw.Ticker == s, ["Date", *FIELDS, *flags]].copy()
        f.Date = pd.to_datetime(f.Date, errors="coerce").dt.normalize()
        n = len(f)
        f = f.dropna(subset=["Date"]).sort_values("Date", kind="stable")
        dup = int(f.Date.duplicated().sum())
        f = (
            f.drop_duplicates("Date", keep="last")
            .set_index("Date")
            .apply(pd.to_numeric, errors="coerce")
        )
        ok = (
            np.isfinite(f).all(axis=1)
            & f[FIELDS[:-1]].gt(0).all(axis=1)
            & f.Volume.ge(0)
            & f.High.ge(f[["Open", "Close", "Low"]].max(axis=1))
            & f.Low.le(f[["Open", "Close"]].min(axis=1))
        )
        f = f[ok].copy()
        f["Adj Open"] = f.Open * f["Adj Close"] / f.Close
        f["ADV"] = f.Volume * f.Close
        f["stale"] = f["Adj Close"].diff().eq(0).rolling(4).sum().ge(4) | f.Volume.eq(0)
        f["extreme"] = f["Adj Close"].pct_change(fill_method=None).abs().gt(0.25)
        stats.append(
            {
                "ticker": s,
                "raw": n,
                "duplicate": dup,
                "invalid": n - dup - len(f),
                "valid": len(f),
                "stale": int(f.stale.sum()),
                "extreme": int(f.extreme.sum()),
                "status": "ok" if len(f) else "unavailable",
            }
        )
        if len(f):
            frames.append(f.reset_index().assign(Ticker=s))
    if not frames:
        raise ValueError("No valid observations. Check source, symbols, dates and OHLCV.")
    out = pd.concat(frames, ignore_index=True)
    quality = pd.DataFrame(stats).set_index("ticker")
    quality["missing"] = out.Date.nunique() - quality.valid
    quality["missing_pct"] = 100 * quality.missing / out.Date.nunique()
    return out, quality


def load(
    provider: Provider,
    groups: dict,
    start: str,
    end: str,
    benchmark: str = "",
    cache=Path(".cache"),
    refresh=False,
) -> Market:
    if pd.Timestamp(start) >= pd.Timestamp(end) or len(groups) < 2 or benchmark in groups:
        raise ValueError(
            "Select at least two stocks, a separate benchmark and an increasing date range"
        )
    tickers = list(groups) + ([benchmark] if benchmark else [])
    request = {"source": provider.name, "symbols": tickers, "start": start, "end_exclusive": end}
    base = Path(cache) / hashlib.sha256(json.dumps(request).encode()).hexdigest()[:20]
    existing = sorted(base.glob("*/metadata.json"))
    if existing and not refresh:
        folder = existing[-1].parent
        meta = json.loads(existing[-1].read_text())
        if hashlib.sha256((folder / "raw.csv").read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("Cache integrity error. Refresh the snapshot.")
    else:
        raw = provider.fetch(tickers, start, end)
        now = datetime.now(UTC)
        folder = base / now.strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir(parents=True)
        raw.to_csv(folder / "raw.csv", index=False)
        meta = dict(
            **request,
            retrieved_utc=now.isoformat(),
            sha256=hashlib.sha256((folder / "raw.csv").read_bytes()).hexdigest(),
        )
    bars, q = clean(pd.read_csv(folder / "raw.csv", float_precision="round_trip"), tickers)
    if not existing or refresh:
        bars.to_csv(folder / "clean.csv", index=False)
        q.to_csv(folder / "quality.csv")
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    if (q.status != "ok").any():
        log.warning("Unavailable symbols: %s", q.index[q.status != "ok"].tolist())
    return Market(bars, q, dict(**meta, snapshot=str(folder)), groups, benchmark)
