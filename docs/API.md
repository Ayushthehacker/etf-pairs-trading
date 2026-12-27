# Data contract and Python API

## Reproduce the offline study

```python
from dataclasses import replace
from pathlib import Path
from quantstat.config import Settings, preset
from quantstat.data import Archive, load
from quantstat.engine import run
from quantstat.lab import sensitivity, stress, regimes, fit_drift
from quantstat.report import bundle

source, groups = preset("Archive")
source.pop("market")
m = load(Archive(), groups, **source)
cfg = Settings()
v = run(m, cfg, phase="validation")
grid = sensitivity(m, cfg, {"entry": [1.75, 2, 2.25], "exit": [0.25, 0.5]})
# Review validation and freeze the design before opening a new test block.
test = run(m, cfg, phase="test")
Path("study.zip").write_bytes(bundle(m, test, v, grid=grid))
print(test.stats)
print(test.trades.head())
print(regimes(m, test))
print(fit_drift(m, test))
```

The bundled study has already been examined. It is a replication exercise. To develop a fresh idea, reserve later dates that you have not inspected, record the frozen configuration and retain the original download. A repeated test after seeing outcomes is exploratory.

## Market input

One record per ticker per exchange session. The CSV header is

```csv
Ticker,Date,Open,High,Low,Close,Adj Close,Volume
```

Use uppercase symbols, ISO local dates without time zones and numeric prices and volume. Keep raw prices internally consistent with the vendor adjustment convention. Do not mix calendars or currencies. Column names are case sensitive. A historical file may add the following columns.

| Optional field | Meaning at that session's close |
| --- | --- |
| Member | 1 if eligible for the universe and 0 otherwise. Membership at the final formation close controls the next screen. Subsequent removal blocks the pair until refit and triggers an exit. |
| Borrowable | 1 if short inventory can be assumed through the next fill and 0 if denied or recalled. A recall queues liquidation. The global borrow switch still takes precedence. |

Supply 0 or 1 for every row when either field is present. Include actual observations for delisted names, membership history as known on each date and any available final executable prices. Pre-membership public price history can enter a formation fit if the name is eligible at selection time. Date flags are close-time inputs. A known removal must have a subsequent executable bar for an exit. A surprise delisting without a verified liquidation value cannot be priced and stops a held-position simulation. No hypothetical settlement is inserted. Index membership alone says nothing about borrowability.

For a custom universe create a JSON object mapping symbols to business groups, for example

```json
{"KO":"Beverages","PEP":"Beverages","JPM":"Banks","BAC":"Banks"}
```

Then run

```bash
quantstat --csv prices.csv --groups symbols.json --start 2016-01-01 --end 2025-01-01 --benchmark SPY --out runs/custom
```

Include the separate benchmark in the input file. Use `--benchmark ''` to disable the preset reference. A separate ETF is necessary for a traded overlay. Price indices such as ^NSEI can be comparators only. For Yahoo, select a non-archive preset and omit `--csv`. The CLI and dashboard turn Indian borrowing off by default. When using the low-level Python API, set `Settings(borrow_allowed=False)` explicitly for a restricted market. A standalone `Settings()` uses the US research baseline.

## Provider boundary

Implement `Provider.name` and `fetch(tickers, start, end)`. Return a long pandas DataFrame following the same schema. The provider name should contain the feed, adjustment version and as-of vintage. For a licensed feed, normalize its exchange-local dates, permanent identifiers, historical membership, currency, adjustments and effective dates in the adapter. Never place secrets in the provider name or reports.

```python
class LicensedAdapter:
    def __init__(self, client, vintage):
        self.client = client
        self.name = f"Internal daily feed {vintage}"
        self.vintage = vintage

    def fetch(self, tickers, start, end):
        return self.client.daily_bars(tickers, start, end, as_of=self.vintage)
```

This example assumes a client returning normalized bars. No proprietary SDK is embedded. `load(provider, groups, start, end, benchmark="", cache=Path(".cache"), refresh=False)` returns a Market containing bars, quality, groups, benchmark and metadata. Each request is keyed by source, ordered tickers and dates. Each retrieval directory retains pre-cleaning provider rows in raw.csv, clean.csv, quality.csv and retrieval metadata. Raw here means the provider adapter's uncleaned long-form rows, not the HTTP payload. Cache reads verify the raw hash. Local CSV identity includes the source file's byte digest. The downloader never replaces a failed request with the archive.

Cleaning keeps the last duplicate, removes missing, nonfinite, nonpositive or inconsistent OHLC and negative volume, flags zero volume, four consecutive unchanged adjusted returns and absolute returns over 25%. Large moves are flagged for investigation and left intact. Missing counts use the union of supplied dates. A session absent across every symbol cannot be discovered without an independent exchange calendar. An invalid date is counted in the invalid row count. There is no price interpolation. Stale observations count against the availability screen. A missing observation in a rolling z window disables the signal until a full window returns.

`Market.wide(field)` pivots the cleaned table. `Market.prices` omits the reference. `Market.returns()` computes simple adjusted returns with no implicit filling. The volume filter uses the vendor's units and raw close times volume. A vendor may already adjust OHLC and volumes for splits. Check these conventions before comparing turnover across feeds.

## Research interfaces

| Call | Output |
| --- | --- |
| `discover(prices, volume, adv, groups, cfg)` | Ranked pairs and security screens. Pass formation slices only. ADV input is daily price times volume. |
| `path(prices, row, cfg)` | Spread, alpha, beta, prior moments, z, formation z, rolling correlation and drift. Supply one fitted rank row and its corresponding historical context. |
| `run(m, cfg, phase)` | Result for validation or test. Each run resets the initial balance. The internal memo argument is reserved for a single validation grid. |
| `sensitivity(m, cfg, axes)` | Cartesian product of valid entry, exit, stop, lookback, hedge_window and max_hold settings using validation only. Unspecified axes stay fixed. |
| `stress(m, cfg)` | Alternative models, costs, allocation, filters, sector universes, windows and execution in validation. |
| `bundle(m, test, validation, stress, grid)` | In-memory ZIP bytes with printable HTML, settings, provenance and tables. Optional inputs can be omitted. |

## Audit files

Each phase contains daily.csv, trades.csv, ranking.csv, screens.csv, folds.csv, signals.csv, positions.csv, sectors.csv, alerts.csv, metrics.csv, benchmarks.csv, samples.csv, contributions.csv and attribution.csv. Pair keys use alphabetically ordered symbols separated by a slash. The fold key is the first forward date. Signals refer to order creation and can include rejected entries. Match the pair and signal date to the ledger and inspect cancellations on the subsequent session.

Gross and net exposures are fractions of closing equity. P&L, fees, allocated gross notional and cash are in the input currency. Quantities are signed adjusted units. A negative quantity is short. Holding is the difference between execution session indices. Portfolio metrics and returns are decimals. Benchmarks are wealth indices initialized at 1 just before the first evaluation day. An empty trade table means no completed transactions. Missing ratios remain undefined.

## Data credits

The compressed historical archive is the public-domain Quandl WIKI sample in bokeh_sampledata 2026.3, distributed unchanged. See [Bokeh's stock dataset documentation](https://docs.bokeh.org/en/3.10.2/docs/reference/sampledata.html#stocks). GOOG represents the pre-2014 Google history in this archive. Its adjusted data can reflect events after the sample. The offline preset uses four of the five symbols with sufficient common history. Yahoo is accessed using [yfinance](https://ranaroussi.github.io/yfinance/reference/yfinance.functions.html). Check vendor terms and permissions before reuse.
