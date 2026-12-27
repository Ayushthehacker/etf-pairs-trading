# QUANTSTAT: pairs trading research on US ETFs

**Statistical arbitrage research on daily equities and ETFs** · Python 3.11+ · Streamlit · Statsmodels

Can a spread with statistically significant mean reversion pay for execution at the next open? QUANTSTAT tests that question with a chronological portfolio simulation. Follow any trade from a formation sample through the pair screen, close signal, subsequent fill, financing ledger and contribution to NAV.

## Run locally

From the repository folder on macOS or Linux, with Python 3.12 installed, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e '.[dev]'
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). On Windows use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`. Python 3.11 also fits the package requirements. Installation needs internet access. The initial study uses bundled historical observations and requires no network after installation. The package includes compiled numerical dependencies. Prefer a native arm64 Python on Apple Silicon.

**Start with the evidence.** Open [the ETF research note](examples/funds/report.html) locally in a browser or read [the findings](docs/FINDINGS.md). The [offline study](examples/offline/report.html) includes an inspectable ledger. An inactive strategy can be a valid research result.

1. **Executive overview** shows cumulative performance and a count of tests across time. Select a comparator above the chart.
2. **Market data** shows adjusted prices, volumes, returns, missing sessions, quality flags and snapshot provenance.
3. **Pair discovery** shows each window's formation tests, rejection reasons and score components. Counts include repeated tests of the same pair.
4. **Pair analysis** links fitted statistics to forward residuals, time-varying hedges, orders and trades. For convenience the first view shows the most active fold. That display choice never affects selection.
5. **Strategy backtester** accepts an editable universe, Yahoo or CSV source, models, borrowing and costs. New runs default to validation only. Uncheck this once the design is frozen to evaluate the chronological test. The raw-data explorer still exposes the full requested date range.
6. **Portfolio & risk** explains return contributions, concentrations and cancellations. Positions close before the next fold, so end exposure is normally zero.
7. **Robustness lab** runs the validation grid and scenarios on demand. Use the export panel to generate an offline HTML note and CSV archive.

## Command line

```bash
quantstat --out runs/archive
quantstat --preset 'US funds' --validation-only --lab --out runs/development
quantstat --preset 'US funds' --settings runs/development/settings.json --out runs/holdout
quantstat --preset 'US equities' --out runs/stocks
quantstat --preset 'NSE equities' --settings config/india.json --out runs/nse
quantstat --help
```

Use a new output directory per run. The CLI writes files under the requested directory and can replace prior outputs of the same name. Add `--lab` to include validation stress tests and a parameter grid in the same report. Each stress case refits historical windows. The unrestricted scenario scales quadratically with symbol count. Allow time on a laptop. Use `--verbose` to follow each fold.

The primary configuration is [baseline.json](config/baseline.json). The [NSE template](config/india.json) disables shorting. Zero tax fields are placeholders. Do not repurpose the US configuration for Indian trades. The [universe file](quantstat/resources/universes.json) defines illustrative economic groups, dates and benchmarks. All end dates are exclusive. Keep US and INR studies separate. No preset reconstructs historical index constituents.

**Data failures.** Examine the quality table. Yahoo can throttle, revise data or fail for individual symbols. A partial download is flagged and does not become synthetic history. Retry with `--refresh`, choose the offline archive explicitly, or import verified CSV bars. Refresh creates another timestamped snapshot. Repeated requests reuse the latest saved one. A missing held mark interrupts the run to prevent invented gains or losses.

## Architecture

```mermaid
flowchart TD
    A["Yahoo / CSV / archive"] --> B["Snapshot and quality checks"]
    B --> C["Historical formation window"]
    C --> D["Cointegration and FDR"]
    D --> E["Allocation and hedge model"]
    E --> F["Close signal"]
    F --> G["Next session orders"]
    G --> H["Cash, positions and costs"]
    H --> I["NAV and risk limits"]
    I -->|next close| F
    I -->|scheduled flat book| C
    I --> J["Report and dashboard"]
```

| Component | Responsibility |
| --- | --- |
| [data.py](quantstat/data.py) | Provider protocol, OHLCV validation, adjustments, cache and quality report |
| [models.py](quantstat/models.py) | Integration diagnostics, EG, FDR, ranking, OU, rolling OLS and Kalman state |
| [risk.py](quantstat/risk.py) | Covariance-aware sizing, limits, risk, attribution and bootstrap |
| [engine.py](quantstat/engine.py) | Fold boundaries, order queue, holdings, costs and daily accounting |
| [lab.py](quantstat/lab.py) | Validation-only sensitivity, stress cases, regime and fit comparisons |
| [report.py](quantstat/report.py) | Standalone printable note, tables, settings and ZIP export |
| [app.py](app.py) | Seven Streamlit workspaces |
| [tests](tests) | Artificial unit fixtures, historical smoke test and Streamlit integration test |

Read the [research specification](docs/METHODS.md), [API and data contract](docs/API.md) and [empirical results](docs/FINDINGS.md). No credential or API key is shipped. Inspect data licensing before distributing market snapshots.

## Reproduce and check

```bash
python -m pytest -q
ruff check .
ruff format --check .
mypy quantstat
python -m quantstat.cli --lab --out runs/reproduction
```

The constraints file pins direct packages used for the sample reports. Compare economic outputs within numerical tolerance. Timestamps, SVG identifiers and vendor revisions can change. For an identical data input, retain the snapshot and its SHA-256 digest. Yahoo raw snapshots are intentionally excluded from this distribution. A CI workflow runs the offline checks on Python 3.11 and 3.12 when configured on GitHub.

## Scope

This is a research implementation. It does not place orders. The price, liquidity, borrow and margin models are approximations. There is no exchange simulator, point-in-time commercial data entitlement, factor-neutrality guarantee, broker integration or independent production validation. Never interpret a historical result as a forecast.
