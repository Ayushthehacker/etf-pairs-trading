# Research protocol

The experiment asks whether a spread formed with past information can earn positive net returns after delayed execution. The benchmark specification uses adjusted price levels, fixed OLS per fold, BH control at 5%, no external hedge, equal gross budgets, next-open execution and a 1,000,000-unit account. Thresholds are initial research assumptions. All are configurable.

## 1. Identify the information set

Session counts refer to the union of supplied local trading dates. The first 252 sessions initialize formation. The next 252 are validation. The remainder is a rolling-origin test. A 63-session forward fold uses the preceding 252 sessions, or all earlier sessions in expanding mode. No random splits occur. Training on earlier completed test observations at subsequent scheduled refits is allowed by this protocol. Only the fitted model changes. Hyperparameters remain fixed throughout the test.

| Time | Admissible work |
| --- | --- |
| Last formation close | Filter symbols, fit regressions, adjust p-values, rank, estimate risk, select sleeves |
| Forward close $t$ | Mark all positions and compute risk. Calculate signals using closes through $t$ with lagged reference moments. Size requested orders using current marks. |
| Session $t+1$ | Execute exits before entries at the configured open or close, cancelling entries that violate caps at fill prices. |
| Penultimate close | Queue liquidation for the known final session of the fold. No new trades. |
| Final session | Execute scheduled exits, charge expenses, reconcile NAV and reset the selection book. |

The first possible signal uses the first forward close. Folds are flat-to-flat, including an incomplete final fold using the prespecified study endpoint. This convention creates extra turnover and leaves very short terminal windows idle. Changing an endpoint changes the terminal liquidation schedule. Calendar availability is assumed known. A data outage is not an exchange holiday.

## 2. Screen and test

The default screen needs 180 usable observations, average volume of 100,000 units, mean daily traded value of 10 million local currency units, at most 3% bad or missing observations and annual volatility between 3% and 120%. Current prices must be present and tradable under the stale-data rule. The historical Member flag can restrict the names. Input business groups can represent sectors, related industries, common assets or other economic exposures. They are hypotheses supplied by the researcher. Unrestricted mode ignores them.

Pearson measures linear dependence. Spearman applies Pearson to ranks. Price levels can share a stochastic trend and appear highly correlated even when their difference wanders without bound. Return correlation captures contemporaneous co-movement. Neither establishes a stationary linear combination. Rolling return correlation highlights changing exposures. Price regressions use pairwise complete dates. Returns never bridge missing closes. A small number of skipped sessions can still distort half-life measured in bars.

The alphabetically first name is always the response. Choosing the more favorable direction after testing both would introduce another search. All economic candidates among screened symbols enter the fold's multiple-testing family, including poor-correlation candidates. A failed fit or insufficient overlap receives p=1 for adjustment and remains flagged. For individual securities the optional integration screen requires failure to reject a level unit root at 5% and rejection after differencing. This is a low-power diagnostic, not proof of integration order.

| Procedure | Null | Alternative | Implementation and limits |
| --- | --- | --- | --- |
| Engle–Granger | No cointegration | Stationary linear combination for I(1) inputs | Constant in first stage, BIC lag selection up to five, MacKinnon EG p-values and 1%, 5%, 10% critical values. This is the primary test. |
| Augmented Dickey–Fuller | Unit root | Stationarity around the chosen deterministic component | Constant, BIC up to five lags. The ordinary residual ADF p-value and stationary flag are descriptive because residuals were estimated. The EG distribution governs the pair decision. |
| KPSS | Level stationarity | Nonstationarity | Automatic lag choice. Published p-value bounds can be clipped at 0.01 or 0.10. Treat residual results as diagnostics. |
| Johansen trace | Rank at most $r$ | Rank greater than $r$ | Two variables, constant specification, one lag of differences, sequential 5% trace critical values. Rank one is compatible with one relation, rank two warrants revisiting the I(1) premise. Results depend on lag and trend assumptions. |
| Midpoint Chow diagnostic | Same intercept and slope in both halves | Coefficient change | Compares a pooled fit with two separate fits. The conventional F reference is unreliable under integrated regressors, serial dependence and heteroskedasticity. Use as a warning, never as a profitability test. |

For sorted p-values, the BH adjusted value is

$$q_{(i)}=\min\left(1,\min_{j\ge i}\frac{m p_{(j)}}{j}\right).$$

BH controls the expected false discovery proportion under appropriate assumptions including independence or certain positive dependence. BY multiplies the inner values by $\sum_{j=1}^{m}1/j$ for more general dependence. Overlapping names and data-dependent screens matter. Neither choice corrects the entire sequence of refits or repeated model development. Report the full family. Eligibility requires $q\le \alpha$, a positive hedge, the configured return correlation floor (0.20 initially), and the enabled integration and OU checks.

**Ranking.** Balanced mode averages five bounded terms and multiplies by 100. Evidence is $1-q$. Stability is $1/(1+d)$ where $d$ is the absolute difference of half-sample slopes divided by the absolute full slope with a small denominator floor. Speed is $1/(1+h/20)$ for valid half-life $h$ and zero otherwise. Liquidity is minimum leg turnover divided by that turnover plus the configured threshold (floor 1). Efficiency is spread standard deviation divided by the sum of itself and estimated round-trip execution cost in spread units. Cost scale is mean A plus absolute beta times mean B, or $1+|\beta|$ for logs. Efficiency excludes carry. Evidence-only and stability-only policies help isolate ranking effects. No score estimates a probability.

## 3. Model the relationship

**Level regression.** Estimate $A_t=\alpha+\beta B_t+s_t$ by least squares on formation. The intercept sets the reference price offset. The slope gives B units per A unit. A unit-long spread has holdings $(1,-\beta)$ and P&L $\Delta A-\beta\Delta B$ for a fixed fit. The intercept is not a security.

**Log regression.** Regress $\log A$ on $\log B$. The slope is an elasticity. Local spread changes are approximately $dA/A-\beta\,dB/B$. Request quantities proportional to $(1/A_t,-\beta/B_t)$ at the signal close. A large gap or move weakens this approximation.

**Rolling OLS.** Regress on the preceding hedge_window paired observations using covariance divided by regressor variance, with intercept from lagged means. The one-step residual uses coefficients estimated through yesterday. This can track gradual shifts but small windows increase noise. Count windows in joint observations.

**Kalman regression.** The state $\theta=(\alpha,\beta)'$ follows a random walk with covariance $Q$. The observation is $A_t=H_t\theta_t+\epsilon_t$, $H_t=[1,B_t]$, with variance $R$. Initialize with OLS on the first hedge window and estimate $R$ from that window with a positive floor. Use $D=\mathrm{diag}(1,1/\overline{B^2})$, initial covariance $RD$ and $Q=\mathrm{process\_noise}\,RD$. At each new observation

$$P^-=P+Q,\quad K=P^-H'/(HP^-H'+R),\quad \theta^+=\theta^-+K(A-H\theta^-).$$

The prior state generates the residual. The posterior informs the next session. A Joseph covariance update improves numerical stability. There is no backwards smoothing. A large process scale can absorb genuine breakdowns. A small scale resembles a frozen fit. Both adaptive modes use static level EG for discovery. Their evolving residuals do not inherit an EG guarantee. Holdings stay fixed at entry even if the monitoring hedge evolves.

**Standardization.** Store formation mean, sample standard deviation and volatility of first differences separately. On a forward close, use

$$z_t=\frac{s_t-\bar{s}_{t-L:t-1}}{\hat \sigma_{t-L:t-1}}.$$

A zero or missing prior standard deviation disables entry. The alternate formation z-score uses the fixed training moments. Training charts for fixed models are fitted retrospectively and never traded. The report compares fixed formation residual SD with forward SD and mean displacement on unseen bars. This compares model fit without trading a retrospectively selected book in the formation period.

**Ornstein–Uhlenbeck diagnostic.** For $dS=\kappa(\mu-S)dt+\sigma dW$, the one-session transition has the AR(1) form $S_t=a+\rho S_{t-1}+\eta_t$. If $0<\rho<1$,

$$\kappa=-\ln\rho,\quad h=\ln(2)/\kappa,\quad \mu=a/(1-\rho),\quad \sigma=\mathrm{sd}(\eta)\sqrt{2\kappa/(1-\rho^2)}.$$

Otherwise the continuous-time mapping is undefined and half-life is withheld. Negative AR coefficients can describe oscillating stationary behavior without this scalar OU interpretation. Near-unit-root bias, jumps, irregular intervals and changing variance distort these estimates. The optional screen rejects invalid estimates and half-lives over 60 sessions by default. Half-life is not a time guarantee.

**Break monitoring.** With $n$ observations and two coefficients the fixed midpoint statistic is $[(RSS_p-RSS_s)/2]/[RSS_s/(n-4)]$. The online safety rule separately checks the absolute five-session mean of fixed formation residuals in formation SD units. At four units, suspend entry until refit and close an existing trade at the next fill. Set break_limit to zero to disable. This rule can miss sudden breaks or halt a temporarily attractive spread.

## 4. Trade, allocate and audit

Enter for $2\le |z|<3.5$. For $z>0$ A is expensive relative to the fitted B relationship. Sell A and buy B. For $z<0$ buy A and sell B. Only positive slopes qualify. With direction $u=-\mathrm{sign}(z_{entry})$, take the ordinary exit when $u z\ge-0.5$, including a jump across zero. An adverse stop triggers at $u z\le-3.5$. Holding limits count sessions between fills. Further exits cover invalid data or hedges, excessive loss, risk shutdown, borrow recall or scheduled reconstitution.

**Portfolio.** Greedily take the highest-ranked disjoint candidates up to four. Reject a sleeve if absolute historical correlation with any selected spread-return proxy exceeds 0.8. The proxy is $(r_A-wr_B)/(1+w)$, where $w=\beta B_{end}/A_{end}$ for levels and $\beta$ for logs. The proxy uses only formation history. It ignores external hedges and adaptive position paths. At least 20 aligned proxy returns are required.

Equal allocation targets equal gross capital. Inverse volatility weights use $1/\sigma_i$. The risk-budget variant solves a positive convex problem with regularized formation covariance $C$ and normalized budgets $b_i$,

$$\min_{x_i>0} \tfrac12 x'Cx-\sum_i b_i\log(x_i).$$

The first-order condition gives $x_i(Cx)_i=b_i$. Normalize to the gross target and cap each sleeve. The solver scales covariance by its trace and adds a $10^{-7}$ diagonal ridge. Limits and inactive signals mean achieved risk fractions can differ. Unused budget stays in cash. Configured budgets use pair keys such as GLD/IAU.

**Neutrality.** A cointegrating slope hedges a historical relationship. Dollar neutrality requires signed notionals to sum to zero. Beta neutrality requires their estimated market-beta-weighted sum to vanish. Optional overlays add a separate ETF sized to offset either sum at the signal close. Betas use covariance divided by ETF variance with at least 60 paired formation returns. A missing or untradeable reference makes the overlay unavailable. The overlay is charged as another leg, counted gross by sleeve and grouped separately. No continuous rehedging occurs. Market neutrality is a broader empirical claim about exposure across factors and regimes. Gaps, time-varying betas, overlapping factors and stressed correlations can defeat either target.

**Execution.** Gross requested notional uses 98% of the budget as a buffer and is capped by 1% of each leg's trailing 20-session traded value. Fill at the next adjusted open, or next adjusted close for the execution comparison. Reject the full order if missing or over pair, sector, leverage, absolute net or count limits at fill. No partial fills. Caps checked on simultaneous bar prices approximate a basket order. The simulator assumes all legs transact together. Closing exposure breaches schedule a full unwind. The pair cap applies at entry. Trade loss triggers at 5% of allocated gross. At 12% drawdown the strategy liquidates next bar and disables subsequent entries in that phase. A manual shutdown prevents all entries. Thresholds are triggers, not guaranteed loss bounds.

**Price units.** The adjusted open is $O_t AdjClose_t/Close_t$. Adjusted shares approximate a reinvested total-return exposure. Fractional adjusted units and vendor-adjusted corporate actions replace explicit split processing, dividend cash flows, short dividend obligations and tax lots. No separate dividend payment is added. A vendor can revise history using later events. Unit-level hedge estimates and screens can therefore change across data vintages. Use point-in-time data and a corporate-action ledger before making any execution claim.

**Costs.** Charge signed transaction notional $v$ on each leg at each fill, including the overlay. Let $b$ be brokerage plus commission plus exchange charges. Execution cost is

$$|v|\,10^{-4}\,[b(1+GST)+halfSpread+slippage+STT_{side}+stamp_{buy}]\,M.$$

Stamp is buy-only. The multiplier $M$ also scales carry. Default commission is 0.5 bp per side, half-spread and slippage are 1 bp each. Short borrow is 3% annualized on previous close short value using actual calendar days over 365. Financing at 6% applies to previous long value exceeding entry gross divided by the greater of one and permitted leverage. This is a segregated collateral approximation. Short proceeds earn no rebate. Idle strategy cash earns zero. The annual cash setting only affects risk-adjusted measures and the comparator.

The Indian preset is a restricted scenario. It does not infer lending access from a listing. Specify symbol availability, dated borrow flags, borrowing rates, brokerage, exchange fees, STT, applicable GST base and stamp duty using the correct venue, instrument and effective date. The simple proportional formula omits caps, minimums, settlement penalties, auction dynamics and time-varying schedules. See [SEBI's trading framework](https://www.sebi.gov.in/sebi_data/commondocs/dec-2024/RE_Chapter%201%20-%20Trading%20-%20NEW_p.pdf) and verify current rules before changing assumptions.

**Accounting invariants.** At every close,

$$E_t=C_t+\sum_i q_iP_{i,t}=E_0+\mathrm{closedNet}+\mathrm{openNet}.$$

Cash changes by negative signed purchases, fees and carry. Open net includes incurred entry costs and carry. At exit, gross trade P&L is the signed quantity times price change summed across legs. Net subtracts all expenses. Return on allocated capital divides by entry gross. Independently, the sum of pair-level daily changes must match the day's change in NAV. A failure raises an exception.

## 5. Measure robustness

| Measure | Interpretation and limitation |
| --- | --- |
| Return and drawdown | Daily return is NAV change over prior NAV. Drawdown is NAV divided by peak including initial capital minus one. Annual growth compounds over 252 sessions. |
| Sharpe, Sortino, Calmar | Annualize mean daily excess return by square root of 252 over sample volatility or downside RMS of negative excess returns. Calmar uses annual growth over absolute maximum drawdown. Undefined denominators produce missing values. Serial dependence can invalidate square-root scaling. |
| Historical tail | Sort daily returns. VaR is the negative cutoff of the worst ceiling of 5% of observations. CVaR is the negative mean of that group. Sparse books often show zero VaR. Future tails may be worse. |
| Attribution | Daily pair contribution is net P&L change over prior NAV. Divide its covariance with the portfolio by portfolio variance to obtain realized variance share. Shares sum to one for nonzero variance and may be negative. Sector HHI sums squared fractions of invested gross. |
| Regimes | Label by sign of trailing 63-session return and trailing 20-session volatility above or below its prior expanding median. Lag both inputs. Use the benchmark or an equal-weight return proxy. Unknown covers insufficient history. Compounded returns group noncontiguous dates. These are descriptive labels. |
| Uncertainty | Circularly resample contiguous blocks of ten daily strategy returns to the original length, 500 times with seed 42. Report 2.5th, 50th and 97.5th percentiles. Blocks preserve some dependence but assume stability, join unrelated endpoints and omit model-selection uncertainty. |
| Comparators | Buy the first available configured name, equal-initial-weight buy-and-hold, the supplied market comparator and constant-rate cash. All start at the previous close. Missing marks leave gaps. Benchmarks exclude trading costs and can have much higher systematic exposure. |
| Cross-validation | Refitting at fixed chronological origins produces nonoverlapping forward blocks. Summarize the worst fold, positive-fold share, active folds and grid medians. Overlap of training windows induces dependence. Do not rank on final test outcomes. |

## Why This Strategy Can Fail

A statistical relation can dissolve after a product launch, merger, business-model shift or policy shock. The resulting spread can look increasingly attractive while losses grow. A Kalman model can adapt so quickly that it hides the break. A rigid model can trade an obsolete anchor. Higher frequency also increases implementation shortfall. At the open the expected correction may already be over. Trading, locate and financing costs can fully consume the remaining edge. Borrow recalls can force purchases during a squeeze. Cash-heavy books understate tail exposure, while many apparently distinct spreads may share one industry, macro or liquidity factor. Historical constituents, corporate-action revisions, searches across universes and repeated reporting of only the strongest settings can all overstate evidence.

## Statistical references

- [Statsmodels Engle–Granger and I(1) premise](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html)
- [Augmented Dickey–Fuller](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html) and [KPSS](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html)
- [Johansen specification](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.vecm.coint_johansen.html)
- [False discovery rate procedures](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.fdrcorrection.html)
