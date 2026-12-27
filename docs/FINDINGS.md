# Can cointegration survive next-open execution costs?

**Finding.** In this fixed ETF study the answer was no. The portfolio lost money even before expenses in the forward test. The validation results explain why an apparently promising frictionless strategy deserved skepticism.

## US funds study

The universe is ten US-listed funds across large-cap equities, broad equities, gold and technology, with SPY as the reference. The source is a Yahoo Finance snapshot retrieved via yfinance on 27 December 2026. It contains 2,262 daily sessions from 2017 through 2025. The first 252 sessions established the first formation window. The next 252 were validation. The last 1,758 were the chronological test from 4 January 2019 through 31 December 2025. Default settings were retained. No holdout-optimized thresholds are reported.

| Validation scenario | Return | Trades | Interpretation |
| --- | ---: | ---: | --- |
| Zero modeled costs | +0.144% | 31 | Frictionless gains are small |
| Reference | −0.323% | 31 | Fees and carry exceed the gross gain |
| Double costs | −0.789% | 31 | Performance deteriorates with trading friction |
| Next close | −0.512% | 31 | Waiting longer does not rescue this sample |
| Log hedge | −0.328% | 31 | Similar result after changing spread units |
| Rolling hedge | −0.313% | 25 | Lower activity, still negative |
| Kalman hedge | −0.289% | 27 | Adaptation does not remove losses |
| Risk budgets | −0.306% | 31 | Changing allocation does not fix the signal |
| No borrowing | 0.000% | 0 | The two-legged strategy cannot enter |

The [full stress matrix](../examples/funds/stress.csv) covers 26 cases. Experiments are correlated and some intentionally duplicate the baseline. Cost scenarios resimulate NAV, sizing and ranking. They are not a mechanical fee subtraction from fixed trades.

**Sensitivity.** All 72 fixed-OLS validation combinations lost money. The median return was −0.320%, spanning roughly −0.635% to −0.106%. A higher entry threshold reduced the median loss, but no positive region appeared. The grid varies entry, exit, stop, z lookback and maximum hold. The fixed OLS fit has no separate rolling hedge window. The stress matrix compares 50 and 100 observations, and the adaptive grid includes both hedge-window settings.

| Median validation return | Exit 0.25 | Exit 0.50 | Exit 0.75 |
| --- | ---: | ---: | ---: |
| Entry 1.75 | −0.577% | −0.544% | −0.582% |
| Entry 2.00 | −0.348% | −0.310% | −0.323% |
| Entry 2.25 | −0.232% | −0.203% | −0.201% |

## Walk-forward result

Across 28 test windows, 155 of 224 pair-window tests rejected the no-cointegration null after BH adjustment. Of those, 141 passed all configured gates. These counts include repeated pairs. They do not represent independent investment opportunities.

| Test result | Value |
| --- | ---: |
| Initial simulated capital | $1,000,000.00 |
| Round trips | 238 |
| Gross P&L | −$1,947.96 |
| Modeled expenses | $35,545.44 |
| Net P&L | −$37,493.40 |
| Cumulative return | −3.749% |
| Maximum drawdown | −3.753% |
| Annualized Sharpe, zero cash rate | −4.74 |
| Summed one-way turnover | 116.63× NAV |
| Average holding period | 2.10 sessions |
| Peak gross exposure | 74.25% |
| Closes invested | 24.86% |

The four headline questions are different. Cointegration measures a long-run statistical relationship. Entry timing determines whether a dislocation is still available. Sizing determines the size of the exposure. Execution determines how much the portfolio retains. This experiment found many statistical relationships and no profitable portfolio.

ITOT/VTI accounted for about 48.7% of realized portfolio variance and lost roughly $12,219. Disjoint symbols alone did not produce balanced risk. The circular block resampling interval for total return was approximately −4.45% to −3.12%. This quantifies dispersion conditional on the realized path. It cannot establish how a revised strategy or different market period will perform.

## Controls and limitations

- The offline four-stock study used 2,054 real sessions. It produced seven test trades, +0.039% cumulative net return and 0.018 Sharpe. Its bootstrap range includes zero. The sample is too small to support a profitability claim.
- The US equity preset produced about −1.09% net in the same 2019–2025 test window. Its default validation period produced no trades. A no-trade validation period cannot validate a parameter choice.
- The NSE data check retrieved 13 stocks after retrying a rate-limited symbol. The 13 equities each had 2,224 bars and the supplied index had 2,220. The restricted forward run found 15 eligible pair-windows and zero trades. This verifies the borrow gate and does not measure the profitability of Indian pairs.
- The fund universe and groupings were selected retrospectively. End-of-day adjusted data, static transaction-cost scenarios and no direct opening-auction observations limit interpretation. Results are exploratory historical simulations. No live trades or future profits are implied.

## Reproduction and next experiment

Run the US funds preset with the lab enabled. The derived [report](../examples/funds/report.html), [settings](../examples/funds/settings.json), [data identity](../examples/funds/provenance.json), [grid](../examples/funds/grid.csv) and [per-fold table](../examples/funds/folds.csv) are included. Provider revisions may change the exact results. Inspect the offline example for a fully reproducible historical execution ledger.

Before spending effort on another threshold sweep, obtain historical bid/ask quotes and borrow records. Measure the share of each close dislocation still available at the next executable price. Register a cost-aware entry rule and reserve new dates before testing it. This would distinguish a rapidly vanishing spread from a persistent spread that is simply too small to trade.
