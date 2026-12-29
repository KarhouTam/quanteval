# QQQ / SPY Intraday Indicator & Strategy Library Handbook

This handbook is the research, engineering, and composition reference for QuantEval v2.0's composable US-equity intraday indicator and strategy library (`library/indicators/` and `library/strategies/`), designed primarily for `QQQ` and `SPY` across canonical US Regular Trading Hours (`09:30–16:00` ET) timeframes (`1m`, `5m`, `1h`, `4h`, `1d`).

Every Tier A indicator and strategy in the library is declared once as a strict Pydantic v2 YAML specification (`IndicatorSpec` / `StrategySpec`), auto-discovered by `DEFAULT_REGISTRY`, evaluated causally on `FastBacktestEngine`, verified trade-for-trade on real `PyneCoreBackend`, and compiled deterministically to TradingView Pine Script v6 (`//@version=6`).

---

## 1. First-Principles Intraday Framework for `QQQ` / `SPY`

Broad US index ETFs (`QQQ` and `SPY`) behave differently from single-name momentum stocks. They are tightly arbitraged against equity index futures (`NQ` / `ES`) and options markets (`0DTE` and weekly dealer flows), exhibit a pronounced **U-shaped intraday volume and volatility profile** (`09:30–10:30` ET price discovery, `11:30–13:30` ET lunch balance, `15:00–16:00` ET institutional close), and absorb idiosyncratic noise across 100–500 underlying constituents.

Effective intraday strategy construction follows a strict four-layer hierarchy:

```mermaid
flowchart TD
    L1["1. Location — VWAP, Prior-Day, ORB, Gap, Noise Area"]
    L2["2. Participation & Regime — TOD RVOL, Volume Pressure, EMA, ADX/CHOP/KER, MTF"]
    L3["3. Timing & Volatility — Max 1 Oscillator + Vol Regime or ADR Exhaustion"]
    L4["4. Session Clock & Risk — RTH Phase Gate + ATR Stops + EOD Flatten"]
    OUT["StrategySpec — FastBacktestEngine, PyneCoreBackend, TradingView Pine v6"]

    L1 --> L2 --> L3 --> L4 --> OUT
```

### 1.1 The Decision Hierarchy: `Location > Participation & Regime > Oscillators`

1. **Location (Structural Reference Anchor)**: Answers *where* asymmetric risk/reward and stop placement live. Institutional benchmarks (`vwap_stdev_bands`), prior-session liquidity boundaries (`prior_day_levels`, `overnight_gap`), and intraday breakout envelopes (`opening_range_levels`, `noise_area_bands`) anchor entries to meaningful market structure rather than arbitrary price levels.
2. **Participation & Regime (Market State & Conviction)**: Answers *whether* continuation or mean reversion has positive expectancy right now. Time-of-day normalized volume (`tod_rvol`) and bar-level buying pressure (`intraday_volume_pressure`) distinguish genuine institutional initiative from thin drifts; trend/chop metrics (`ema_pullback_trend`, `intraday_trend_regime`, `mtf_trend_alignment`) separate trend days from balanced range days.
3. **Oscillators & Volatility Conditioning (Entry Precision)**: Answers *when* to pull the trigger and whether enough intraday range remains. Bounded oscillators (`rsi_pullback`, `macd_atr_momentum`, `stoch_oscillator`) time pullbacks or extremes *inside* an established Location + Regime thesis, while `volatility_regime` and `intraday_range_exhaustion` suppress trades when volatility is dead or daily range is already spent.
4. **Session Clock & ATR Risk (Lifecycle Control)**: `intraday_session_phase` gates low-expectancy windows (especially `11:30–13:30` ET lunch chop) or isolates Open Drive / Power Hour, while `RiskConfig` ATR stops/targets and `SessionConfig(rth_only=True, flatten_eod=True)` prevent intraday strategies from absorbing unmodeled overnight gap risk.

### 1.2 The Collinearity Trap: Why Stacking Correlated Oscillators Creates False Confidence

`RSI`, `MACD`, and `Stochastic` are deterministic nonlinear transformations of the exact same short-horizon OHLC price vector. Requiring `RSI(14) > 50` **and** `MACD hist > 0` **and** `Stochastic K > D` does **not** supply three independent confirmations—it triple-counts one price swing while introducing three silent failure modes:

- **Sample-size collapse**: Redundant conjunctions cut trade frequency without improving per-trade edge, lowering statistical power in Stage 1/2 gates.
- **Parameter inflation & DSR penalty**: Adding 6–9 correlated oscillator parameters expands the hypothesis search space and monotonically raises the Bailey & Lopez de Prado Deflated Sharpe Ratio (`DSR`) hurdle in `ExperimentLedger`.
- **Illusory robustness**: Because all three oscillators fail simultaneously during regime flips (e.g., an opening trend day turning into midday chop), stacking them adds zero regime diversification.

**Rule of thumb**: Use **at most one** `oscillator` block per strategy, and only after specifying a `location` block and a `trend` or `participation` block.

### 1.3 Scale-Invariant Outputs for `QQQ` ↔ `SPY` Cross-Symbol Transfer

`QQQ` and `SPY` trade at different nominal share prices and exhibit distinct realized volatility (`QQQ` routinely realizes ~1.25×–1.40× the daily percentage volatility of `SPY`), and both ETFs drift substantially over multi-year histories. Fixed dollar thresholds (such as a `$0.75` pullback filter or `$1.50` stop) break immediately across symbols and across volatility regimes.

Every new indicator in `library/indicators/` therefore emits **dimensionless, scale-invariant** quantities:

- **Volatility-scaled distances & slopes**: `zscore` (volume-weighted VWAP standard deviations), `slope_atr`, `dist_pdh_atr`, `dist_pdl_atr`, `dist_pdc_atr`, `gap_atr`, `or_width_atr`, `spread_atr`, `dist_slow_atr`, `hist_atr`.
- **Normalized ratios & percentiles**: `adr_consumed`, `session_ibs`, `vol_ratio`, `atr_pct_rank`, `cum_rvol`, `bar_rvol`, `session_delta_ratio`, `chop`, `ker`.

Scale-invariant thresholds allow a strategy developed on `QQQ` to transfer directly to `SPY` (and vice versa) during Stage 3 sibling validation in `PromotionPipeline` without symbol-specific re-tuning.

### 1.4 Walk-Forward, 2× Cost-Stress & Anti-Overfitting Discipline

Intraday `1m` and `5m` edges are uniquely exposed to bid-ask spread, opening/closing slippage, and multiple-testing bias. Every candidate composed from this library should pass QuantEval's 3-stage `PromotionPipeline` (see [Agent RSI Workflow Playbook](AGENT_RSI_WORKFLOW.md)):

- **Zero look-ahead by construction**: Signals generated on bar `t` close fill at bar `t+1` open (`ExecutionConfig.process_orders_on_close = False`). Higher-timeframe (`MTFExpr`) values project strictly causally from completed HTF bars, and `tod_avg` reads strictly prior trading days before updating today's `session_minute` bucket.
- **Purged Walk-Forward & Sealed Holdout**: Keep `--no-holdout` active during iteration so the final `20%` chronological holdout remains sealed. Under the `intraday` preset, Stage 2 enforces 4 rolling purged walk-forward splits with `10` embargo bars and max `50%` IS→OOS degradation.
- **2× Slippage & Cost Stress**: Stage 2 re-simulates every candidate under `costs.scaled(2.0)` (double commissions and slippage bps, requiring Sharpe `>= 0.30` in `intraday`). Intraday strategies that collapse under 2× friction are microstructure noise rather than tradeable alpha.
- **Unmocked Dual-Backend Parity**: Verify 100% trade parity between `FastBacktestEngine` and `PyneCoreBackend` before exporting Pine Script v6 (`quanteval pine verify-parity`).
- **Realistic `$500+` ETF Option Sizing**: Because `QQQ` and `SPY` 14-DTE `0.60`-delta contracts often cost `$1,000–$2,000` per contract, use realistic option risk budgets (such as `--option-risk-pct 0.05`) and check `metadata['skipped_trades']` when evaluating `BlackScholesOptionOverlay`.

---

## 2. Complete 28-Indicator Audit + 7 Orthogonal Additions — Feasibility Matrix

### 2.1 Data & Architecture Feasibility Tiers

| Tier | Definition | QuantEval Status |
|---|---|---|
| **Tier A1** | Single-symbol US RTH OHLCV expressible with QuantEval's 38 baseline `ta.*` primitives, `SeriesField`s, and causal `mtf(...)`. | **Implemented** — 100% `FastBacktestEngine`, `PyneCoreBackend`, and Pine v6 parity. |
| **Tier A2** | Single-symbol US RTH OHLCV enabled by the 6 new orthogonal intraday primitives (`session_open`, `session_high`, `session_low`, `session_cumsum`, `opening_range`, `tod_avg`), unary `sqrt`, and daily-reset `is_first_bar` parity (44 primitives total). | **Implemented** — 100% `FastBacktestEngine`, `PyneCoreBackend`, and Pine v6 parity. |
| **Tier B** | Requires multi-symbol external series (`VIX1D`, `VXN`, NYSE breadth, futures, constituents) or Extended Trading Hours (`04:00–09:30` ET) bars outside single-symbol RTH OHLCV. | **Deferred Roadmap** — Documented here with endogenous OHLCV substitutes where viable. |
| **Tier C** | Requires tick-level trade-and-quote (`TAQ`) aggressor classification, Level-1 order-book updates, tick volume-at-price footprints, or live OPRA options chains. | **Out of Scope for OHLCV** — Clearly labeled OHLCV proxies provided only where structurally honest. |

### 2.2 Audit of the 28 Intraday `QQQ` / `SPY` Indicators

| # | Indicator | Category | Tier | QuantEval Primitives & Library Block | Quantitative Assessment & Critical Caveats |
|---|---|---|---|---|---|
| 1 | **Session VWAP** | Location | **A1** | `ta.vwap`; `vwap_stdev_bands`, `vwap_atr_bands` | Core institutional intraday fair-value benchmark; resets daily on `America/New_York` trading dates. High utility as directional bias filter (`close > vwap`) and dynamic exit. |
| 2 | **VWAP ±1σ / ±2σ Bands** | Location | **A2** | `session_cumsum`, `session_open`, `sqrt`; `vwap_stdev_bands` (plus `vwap_atr_bands` alternative) | Exact daily volume-weighted population standard deviation using shift-stabilized variance (`dx = hlc3 - session_open`) to avoid floating-point cancellation. ±1σ–2σ extremes work well on balanced days but get steamrolled on trend days unless gated by `intraday_trend_regime`. |
| 3 | **Anchored VWAP (AVWAP)** | Location | **A2 / B** | Session/open reset via `session_cumsum` (**A2**); arbitrary calendar-event anchors (FOMC, CPI, swing lows) require external event dates (**B**) | Daily-session AVWAP is covered by `vwap_stdev_bands`. Multi-day chart-click or macro-event AVWAPs are deferred to Tier B because they depend on external event-calendar timestamps. |
| 4 | **PDH / PDL / PDC** | Location | **A1** | `mtf('1d', high/low/close)`, `ta.atr`; `prior_day_levels` | Strictly causal prior-day High, Low, and Close projected from completed `1d` bars. High-value structural liquidity magnets and breakout/rejection zones. |
| 5 | **Pre-Market H/L + Overnight Gap** | Location | **B / A2** | **Pre-market H/L**: **Tier B** (needs ETH `04:00–09:30` ET bars). **Overnight Gap**: **Tier A2** (`session_open`, `mtf('1d', close/high/low/atr)`; `overnight_gap`) | Default QuantEval bars are US RTH (`09:30–16:00` ET), so ETH pre-market extremes are Tier B. Overnight gap size (`gap_pct`, `gap_atr`), `inside_prev_range`, and causal `gap_filled` are fully exact on RTH bars. |
| 6 | **Opening Range (5m / 15m / 30m ORB)** | Location | **A2** | `opening_range(minutes)`, `mtf('1d', atr)`; `opening_range_levels` | **Caveat (Stocks in Play vs. ETFs)**: Zarattini, Barbon & Aziz (2024) document strong 5m ORB alpha on high-RVOL *Stocks in Play* (earnings/news catalysts), **not** diversified index ETFs. On `QQQ`/`SPY`, raw 5m ORB suffers frequent fakeouts; use `15m`–`30m` ranges combined with `tod_rvol`, `vwap_stdev_bands`, and `intraday_range_exhaustion`. |
| 7 | **Volume Profile (POC / VAH / VAL)** | Location | **C** | None directly; causal OHLCV substitute: `vwap_stdev_bands` (`vwap`, `upper_1s`, `lower_1s`) | True Point of Control and 70% Value Area require tick-level volume-at-price footprints. Approximating histograms from `5m` OHLCV bars misallocates volume across wide candles. `vwap_stdev_bands` offers a clean, parameter-free volume-weighted central value proxy. |
| 8 | **EMA 9 / 20** | Trend | **A1** | `ta.ema`, `ta.atr`; `ema_pullback_trend` (plus 8/21/55 `ema_trend_ribbon`) | Standard intraday trend structure and pullback anchor on `5m` charts. Pine-exact SMA-seeded EMA (`alpha = 2 / (n + 1)`). Strongest when paired with VWAP and higher-timeframe bias rather than traded as a naked crossover. |
| 9 | **ADX / DMI** | Trend / Regime | **A1** | `ta.adx`; `intraday_trend_regime` | Wilder-smoothed trend strength (`adx`, `plus_di`, `minus_di`). Useful as a balanced-day cap (`adx < 25` for VWAP reversion) or trend confirmation, but double-Wilder smoothing lags intraday regime shifts—pair with `chop` and `ker`. |
| 10 | **Noise Area** | Location / Breakout | **A2** | `tod_avg`, `session_open`, `mtf('1d', close)`; `noise_area_bands` | Implements Zarattini, Aziz & Barbon (2024) time-of-day absolute return envelope anchored to `max/min(session_open, prev_close)`. **Caveat (Volatility-Regime OOS Decay)**: Out-of-sample replications (including Serpa's evaluation) show sharp decay during low-volatility, mean-reverting regimes. Gate breakouts with `volatility_regime.vol_ratio` and `intraday_volume_pressure`. |
| 11 | **First-30m Return** | Trend / Momentum | **A2** | `session_open`, `valuewhen`, `session_minute`; `intraday_momentum_returns.first_30m_ret` | Gao, Han, Li & Zhou (2018) intraday momentum predictor (`09:30–10:00` ET return predicting `15:30–16:00` ET return), gated by `first_30m_ready` to prevent prior-day leakage before `10:00` ET. **Caveat (`15:50` MOC Volatility)**: Late-day execution faces `15:50` ET NYSE/NASDAQ Market-on-Close imbalance spikes and closing spread widening; requires custom EOD session rules (`entry_start: '15:00'`, `entry_end: '15:40'`, `flatten_eod: true`, `flatten_minutes_before_close: 10`, triggering on the `15:50` bar close to fill flat at the `15:55` ET open under `process_orders_on_close=False`). |
| 12 | **Prior-Close-to-15:30 Return** | Trend / Momentum | **A2** | `mtf('1d', close)`, `close`; `intraday_momentum_returns.ret_from_prev_close` | Baltussen, Da, Lammers & Martens (2021) intraday return from prior RTH close (`ROD` / rest-of-day momentum). Often stronger than first-30m alone when overnight + intraday flow align. Shares the same `15:50` MOC imbalance and EOD flatten constraints as item #11. |
| 13 | **RSI (14 & Connors RSI 2)** | Oscillator | **A1** | `ta.rsi`; `rsi_pullback` | Pine-exact Wilder RMA smoothing. `RSI(2)` excels at timing shallow pullbacks inside an active trend (`ema_pullback_trend`) or VWAP band fades (`vwap_stdev_bands`); `RSI(14)` captures slower momentum extremes. Never use standalone without Location + Regime. |
| 14 | **MACD (12, 26, 9)** | Oscillator | **A1** | `ta.macd`, `ta.atr`; `macd_atr_momentum` | Pine-exact `hist = macd - signal` (not `2 * (macd - signal)`), normalized by ATR (`hist_atr`) for `QQQ` ↔ `SPY` invariance. Highly collinear with `RSI` and `Stochastic`—do not stack. |
| 15 | **Stochastic (14, 3, 3)** | Oscillator | **A1** | `ta.stoch`; `stoch_oscillator` | Bounded `[0, 100]` close-in-range oscillator useful on balanced range days. Carries explicit collinearity warning against combining with `rsi_pullback` or `macd_atr_momentum`. |
| 16 | **ATR (Wilder 14)** | Volatility | **A1** | `ta.atr`, `ta.tr`; `volatility_regime`, `intraday_range_exhaustion`, `RiskConfig` | Foundation of scale-invariant feature normalization and volatility-adjusted stops (`stop_loss_atr_mult`, `take_profit_atr_mult`, `trailing_stop_atr_mult`). |
| 17 | **Bollinger Bands (20, 2.0σ)** | Volatility | **A1** | `ta.bbands` (`ddof=0`); `volatility_regime` (`bb_width`, `bb_pct_b`) | Population standard deviation matching Pine `ta.bb`. Bandwidth contraction (`bb_width`) identifies compression; `%B` measures relative band position. |
| 18 | **Keltner Channels / TTM Squeeze** | Volatility | **A1** | `ta.keltner`, `ta.bbands`, `ta.linreg`; `volatility_regime.squeeze_on`, `muse_regime_squeeze` | Detects volatility compression (`BB` inside `KC`) preceding directional expansion. `muse_regime_squeeze` adds LinReg momentum, `CHOP`, and `KER` for breakout qualification. |
| 19 | **VIX1D / VXN** | Volatility (External) | **B** | Deferred for signal ASTs (note `OptionOverlayConfig(iv_mode='vix_series')` supports external VIX for option pricing). Endogenous substitute: `volatility_regime` | Forward-looking 1-day (`VIX1D`) and Nasdaq-100 (`VXN`) implied volatility require multi-symbol ingestion in `DSLEvaluator`. Use `volatility_regime` (`atr_pct`, `vol_ratio`, `atr_pct_rank`) as a single-symbol proxy until Tier B lands. |
| 20 | **Time-of-Day RVOL (TOD RVOL)** | Participation | **A2** | `session_cumsum`, `tod_avg`; `tod_rvol` (`cum_rvol`, `bar_rvol`) | **Caveat (Rolling RVOL U-Curve Distortion)**: Rolling `rel_vol(20)` compares `09:35` volume to midday or prior-close bars, inflating open/close signals and suppressing midday readings. `tod_avg` keys ring buffers by `session_minute` across strictly prior days, normalizing the U-curve and staying exact across US half-days (`09:30–13:00` ET). |
| 21 | **CVD (Cumulative Volume Delta)** | Participation / Microstructure | **C** *(Proxy: A2)* | True tick CVD is **Tier C**. Honest OHLCV proxy (**A2**): `intraday_volume_pressure` (`clv`, `session_delta_proxy`, `session_delta_ratio`, `cmf`, `mfi`) | **Caveat (Proxy ≠ Tick CVD)**: `CLV × Volume` infers buying/selling pressure strictly from bar close location within `[low, high]`. It is an OHLCV buying-pressure proxy, **not** true tick-level Lee-Ready or exchange-flagged aggressor CVD, and can diverge when passive limit orders absorb market orders intrabar. |
| 22 | **OFI (Order Flow Imbalance)** | Microstructure | **C** | Out of scope for OHLCV bars | **Caveat (Contemporaneous L1 Signal)**: OFI measures top-of-book bid/ask queue changes (Cont, Kukanov & Stoikov). Its predictive horizon is milliseconds to seconds and contemporaneous with price impact; it cannot be reconstructed from `1m`/`5m` bars or traded via next-bar-open bar fills. |
| 23 | **NYSE `$TICK`** | Market Breadth | **B** | Deferred (multi-symbol external breadth feed) | Net advancing minus declining NYSE issues tick-by-tick. Strong intraday exhaustion filter (`±800` / `±1000` fades) once external symbol series are supported in `DSLEvaluator`. |
| 24 | **NYSE `$ADD`** | Market Breadth | **B** | Deferred (multi-symbol external breadth feed) | Cumulative advancing minus declining issues. Distinguishes broad trend participation from narrow mega-cap index drift. |
| 25 | **NYSE `$VOLD`** | Market Breadth | **B** | Deferred (multi-symbol external breadth feed) | Net up-volume minus down-volume across NYSE. High signal-to-noise confirmation of institutional trend days when available alongside `SPY`/`QQQ`. |
| 26 | **NYSE `$TRIN` (Arms Index)** | Market Breadth | **B** | Deferred (multi-symbol external breadth feed) | Ratio of `(Adv/Dec) / (UpVol/DownVol)`. Inverse scale and nonlinear spikes near zero denominator require careful log transformation or percentile clipping when Tier B ships. |
| 27 | **Dealer GEX (Net Gamma Exposure)** | Options Microstructure | **C** | Out of scope for OHLCV bars (requires live OPRA chains + dealer positioning model) | **Caveat (0DTE Sign-Flip Risk)**: Unsigned or naive OI-based GEX assumes dealers are systematically long calls / short puts. On heavy 0DTE call-overwriting or directional retail flow days, true dealer gamma can **flip sign**, turning expected mean-reverting "gamma pin" sessions into violent trend accelerations. |
| 28 | **Mega-Cap / `ES`-`NQ` Breadth** | Cross-Asset Breadth | **B** | Deferred (multi-symbol constituent / futures feed) | Top-7 `QQQ`/`SPY` weights (`AAPL`, `MSFT`, `NVDA`, `AMZN`, `META`, `GOOGL`, `TSLA`) and `NQ`/`ES` futures divergence lead intraday index structure; planned for Tier B multi-symbol evaluation. |

### 2.3 Seven Orthogonal First-Principles Additions (Implemented in QuantEval v2.0)

Beyond the 28-item survey, seven structural OHLCV gaps materially improve intraday `QQQ`/`SPY` strategy design and cross-symbol generalization:

| # | Addition | Role | Tier | Library Block | Why It Adds Orthogonal Information |
|---|---|---|---|---|---|
| +1 | **Overnight Gap Context** | `location` | **A2** | `overnight_gap` | Quantifies gap size in `%` and daily ATR units (`gap_atr`), flags opens inside vs. outside prior-day range (`inside_prev_range`), and tracks causal `gap_filled` on RTH bars without requiring ETH feeds. |
| +2 | **Intraday Range / ADR Exhaustion + Session IBS** | `volatility` | **A2** | `intraday_range_exhaustion` | Measures how much of prior-day Daily ATR is already spent (`adr_consumed`) to block late breakout chasing, plus `session_ibs` (`(close - day_low) / day_range`) to gauge intraday close strength. |
| +3 | **Fast Regime CHOP + Kaufman ER** | `trend` / `volatility` | **A1** | `intraday_trend_regime`, `muse_regime_squeeze` | Reacts faster than double-Wilder `ADX(14)` to intraday transitions between directional expansion and lunch-hour chop. |
| +4 | **Endogenous Volatility Regime** | `volatility` | **A1** | `volatility_regime` | Single-symbol substitute for `VIX1D`/`VXN` using `atr_pct`, short/long ATR ratio (`vol_ratio`), rolling 1-day intraday `atr_pct_rank`, `bb_width`, and `squeeze_on`. |
| +5 | **Session Clock Phases** | `session` | **A1** | `intraday_session_phase` | Clean `0.0`/`1.0` phase flags (`is_open_drive`, `is_mid_morning`, `is_lunch_chop`, `is_afternoon`, `is_power_hour`) aligned to US RTH `session_minute`, eliminating brittle inline time checks. |
| +6 | **VWAP Z-Score / Slope & Prior-Day Pivots** | `location` | **A2 / A1** | `vwap_stdev_bands`, `prior_day_levels` | Converts raw price anchors into cross-symbol dimensionless signals (`zscore`, `slope_atr`, `pivot`, `mid`, `pd_range`, `dist_pdh_atr`, `dist_pdl_atr`, `dist_pdc_atr`). |
| +7 | **Causal MTF Trend Alignment** | `trend` | **A1** | `mtf_trend_alignment` | Strictly non-repainting `1h` + `1d` EMA regime score (`h1_bull`, `d1_bull`, `alignment_score` in `{+2, 0, -2}`) anchored to `09:30` ET bars across all three runtimes. |

### 2.4 Summary of the 6 New Intraday Primitives & AST Additions (38 → 44 Built-Ins)

All Tier A2 blocks are powered by six strictly causal, Pine v6 / PyneCore parity-verified primitives plus unary `sqrt` and the daily-reset `is_first_bar` fix (see [DSL & Pine Script v6 Parity Reference](DSL_AND_PINE_PARITY.md) for the complete 44-primitive reference):

| Primitive / Op | Signature & Defaults | Outputs | Causal Semantics & Parity Guarantees |
|---|---|---|---|
| `sqrt` *(unary op)* | `sqrt(operand)` | single | `NaN` for negative inputs; compiles to `math.sqrt(...)` in Pine v6 and `@pyne`. |
| `is_first_bar` *(fix)* | `SeriesExpr(field='is_first_bar')` | bool | True on the first bar of **every** `America/New_York` trading day (`barstate.isfirst or timeframe.change("D")` in Pine v6). |
| `session_open` | `session_open(source=open)` | single | Value of `source` on the first bar of the current ET session, held constant all day. |
| `session_high` | `session_high(source=high)` | single | Causal daily running maximum; resets on each new ET session. |
| `session_low` | `session_low(source=low)` | single | Causal daily running minimum; resets on each new ET session. |
| `session_cumsum` | `session_cumsum(source)` | single | Causal daily running sum (`NaN` treated as `0.0`); resets on each new ET session. |
| `opening_range` | `opening_range(minutes=15)` | `high`*, `low`, `mid`, `width`, `ready` | Captures `high`/`low` across `0 <= session_minute < minutes` (identical on `1m` and `5m`), freezes once `session_minute >= minutes`, and flips `ready` from `0.0` to `1.0`. |
| `tod_avg` | `tod_avg(source, days=14)` | single | Strictly prior-days rolling mean keyed by rounded `session_minute`. Returns `NaN` until `days` prior observations exist, appends today's value *after* emitting output (zero look-ahead), and keeps afternoon buckets uncorrupted across US half-days (`09:30–13:00` ET). |

\* Default output when `output` is omitted.

---

## 3. Orthogonal Combination Playbook

### 3.1 How to Assemble a Clean Intraday Strategy (4-Slot Rule)

Start every hypothesis by picking **one** clear market mechanism and filling at most four orthogonal slots:

| Slot | Role(s) | Guideline | Examples |
|---|---|---|---|
| **1. Location** | `location` | Pick **1** primary anchor (or 1 dynamic + 1 static, e.g., VWAP + PDH/PDL) | `vwap_stdev_bands`, `opening_range_levels`, `noise_area_bands`, `prior_day_levels`, `overnight_gap` |
| **2. Regime / Participation** | `trend` and/or `participation` | Pick **1–2** complementary filters that confirm directional flow or balance | `ema_pullback_trend`, `intraday_trend_regime`, `mtf_trend_alignment`, `tod_rvol`, `intraday_volume_pressure` |
| **3. Timing / Volatility** | `oscillator` or `volatility` | Pick **0–1** oscillator (never stack 2+) and optionally **1** vol/exhaustion guard | `rsi_pullback` **or** `macd_atr_momentum` **or** `stoch_oscillator`; `volatility_regime`, `intraday_range_exhaustion` |
| **4. Clock & Risk** | `session` + `RiskConfig` / `SessionConfig` | Always specify RTH phase gating, ATR stops/targets, and EOD flatten | `intraday_session_phase` (`is_lunch_chop < 0.5`), `stop_loss_atr_mult`, `flatten_eod: true` |

#### Proven Archetype Blueprints

| Hypothesis Family | Location | Regime / Participation | Timing / Volatility | Session & Exit Style |
|---|---|---|---|---|
| **Opening Range Breakout** | `opening_range_levels` + `vwap_stdev_bands` | `tod_rvol` (`cum_rvol`) | `intraday_range_exhaustion` (`adr_consumed`) | RTH `flatten_eod`, VWAP break + ATR SL/TP |
| **Balanced-Day VWAP Reversion** | `vwap_stdev_bands` (`zscore`) | `intraday_trend_regime` (`adx` cap) | `rsi_pullback` (`rsi_fast`) | Skip `is_open_drive`, exit at `zscore == 0.0` + ATR SL |
| **Trend Pullback (Starter)** | `vwap_stdev_bands` + `prior_day_levels` | `ema_pullback_trend` + `mtf_trend_alignment` | `rsi_pullback` (`rsi_fast`) | Block `is_lunch_chop`, EMA cross + ATR SL/TP |
| **Vol-Gated Noise Area Breakout** | `noise_area_bands` + `vwap_stdev_bands` | `intraday_volume_pressure` (`session_delta_ratio`) | `volatility_regime` (`vol_ratio`) | RTH `flatten_eod`, VWAP exit + ATR trailing stop |
| **Power-Hour Intraday Momentum** | `vwap_stdev_bands` | `intraday_momentum_returns` (`first_30m_ret` + `ret_from_prev_close`) | `volatility_regime` | `entry_start: '15:00'`, `entry_end: '15:40'`, `15:55` flatten |

#### Common Anti-Patterns to Avoid

- **Oscillator stacking**: Combining `rsi_pullback` + `macd_atr_momentum` + `stoch_oscillator` increases collinearity and DSR penalties without adding new information.
- **Unnormalized rolling volume at the open**: Using `rel_vol(20)` to qualify an Opening Range breakout instead of `tod_rvol` triggers on almost every `09:45` bar regardless of true participation.
- **Ungated breakouts in exhausted or dead-vol sessions**: Entering ORB breakouts when `adr_consumed >= 0.85` buys the session top; entering Noise Area breakouts when `vol_ratio < 1.0` chops in compressed ranges.
- **Invalid MTF nesting**: Calling an intraday daily-MTF indicator (`prior_day_levels`, `overnight_gap`, `opening_range_levels`, `noise_area_bands`, `intraday_range_exhaustion`, `mtf_trend_alignment`) from a `1d` strategy violates `mtf.timeframe.minutes > spec.timeframe.minutes` and fails fast with `DSLError` / `CompilationError`.

### 3.2 Discovering & Inspecting Blocks via CLI (`quanteval library`)

`DEFAULT_REGISTRY` lazily auto-loads `library/indicators/*.yaml` and `library/strategies/*.yaml` (overrideable via `QUANTEVAL_LIBRARY_DIR`), so strategies reference any library indicator directly by name without embedding copies of its AST.

```bash
# Browse the full catalog (indicators + strategies)
quanteval library list

# Filter indicators by orthogonal role, tag, or timeframe (strict JSON for agents)
quanteval library list --kind indicator --role location --json
quanteval library list --kind indicator --tag vwap --json
quanteval library list --kind strategy --tf 5m --json

# Inspect full parameters, outputs, pair_with guidance, and copy-ready YAML + Python snippets
quanteval library show vwap_stdev_bands
quanteval library show vwap_stdev_bands --json
quanteval library show qqq_5m_orb_rvol_regime

# Validate, backtest, verify real PyneCore parity, and screen with sealed holdout locked
quanteval validate library/strategies/qqq_5m_ema_pullback_pd_levels.yaml --json
quanteval backtest library/strategies/qqq_5m_ema_pullback_pd_levels.yaml --symbol QQQ --tf 5m --json
quanteval pine verify-parity library/strategies/qqq_5m_ema_pullback_pd_levels.yaml --symbol QQQ --json
quanteval evaluate library/strategies/qqq_5m_ema_pullback_pd_levels.yaml \
  --symbol QQQ --sibling SPY --preset intraday --parity --no-holdout --ledger runs/ledger --json
```

### 3.3 Copy-Ready YAML Composition Example

This compact `5m` strategy combines 4 orthogonal roles (`location`: `vwap_stdev_bands`, `trend`: `ema_pullback_trend`, `oscillator`: `rsi_pullback`, `session`: `intraday_session_phase`). Notice that pulling multiple outputs from the same indicator (`vwap` and `zscore`, or `trend_dir` and `dist_slow_atr`) is automatically deduplicated at top-level global scope via common-subexpression elimination (CSE) in both `PineV6Compiler` and `PyneCoreCompiler`.

```yaml
schema_version: '2.0'
kind: strategy
name: qqq_5m_vwap_ema_pullback_demo
description: Orthogonal 5m pullback combining VWAP location, EMA 9/20 trend, RSI(2) timing, and session phase gating.
symbols: [QQQ, SPY]
timeframe: 5m
params:
  rsi_os: {type: float, default: 20.0, min: 5.0, max: 35.0, step: 5.0, description: Fast RSI oversold threshold}
  pullback_atr: {type: float, default: 0.75, min: 0.25, max: 1.5, step: 0.25, description: Max ATR distance above slow EMA}
lets:
  vwap_val:
    kind: indicator
    name: vwap_stdev_bands
    output: vwap
    args: {slope_bars: 5, atr_len: 14}
  vwap_z:
    kind: indicator
    name: vwap_stdev_bands
    output: zscore
    args: {slope_bars: 5, atr_len: 14}
  trend_dir:
    kind: indicator
    name: ema_pullback_trend
    output: trend_dir
    args: {fast_len: 9, slow_len: 20, slope_bars: 3, atr_len: 14}
  dist_slow_atr:
    kind: indicator
    name: ema_pullback_trend
    output: dist_slow_atr
    args: {fast_len: 9, slow_len: 20, slope_bars: 3, atr_len: 14}
  rsi_fast:
    kind: indicator
    name: rsi_pullback
    output: rsi_fast
    args: {fast_len: 2, slow_len: 14}
  lunch_chop:
    kind: indicator
    name: intraday_session_phase
    output: is_lunch_chop
    args: {}
long_entry:
  kind: binary
  op: and
  left:
    kind: binary
    op: and
    left:
      kind: binary
      op: and
      left: {kind: binary, op: '>', left: {kind: ref, name: trend_dir}, right: {kind: literal, value: 0.0}}
      right: {kind: binary, op: '>', left: {kind: series, field: close}, right: {kind: ref, name: vwap_val}}
    right:
      kind: binary
      op: and
      left: {kind: binary, op: '<=', left: {kind: ref, name: dist_slow_atr}, right: {kind: param, name: pullback_atr}}
      right: {kind: binary, op: '<', left: {kind: ref, name: rsi_fast}, right: {kind: param, name: rsi_os}}
  right: {kind: binary, op: '<', left: {kind: ref, name: lunch_chop}, right: {kind: literal, value: 0.5}}
long_exit:
  kind: binary
  op: or
  left: {kind: binary, op: '<', left: {kind: ref, name: trend_dir}, right: {kind: literal, value: 0.0}}
  right: {kind: binary, op: '>=', left: {kind: ref, name: vwap_z}, right: {kind: literal, value: 2.0}}
plots:
  VWAP: {kind: ref, name: vwap_val}
risk:
  stop_loss_atr_mult: 1.5
  take_profit_atr_mult: 3.0
  atr_length: 14
  position_size_pct: 1.0
  allow_short: false
  reverse_on_opposite: true
  intrabar_fill_policy: conservative
session:
  timezone: America/New_York
  rth_only: true
  rth_start: '09:30'
  rth_end: '16:00'
  entry_start: '09:40'
  entry_end: '15:30'
  flatten_eod: true
  flatten_minutes_before_close: 5
costs:
  commission_per_share: 0.0
  commission_bps: 0.0
  slippage_bps: 1.0
  min_commission: 0.0
metadata:
  archetype: ema_pullback_demo
  uses_indicators: [vwap_stdev_bands, ema_pullback_trend, rsi_pullback, intraday_session_phase]
  roles_combined: [location, trend, oscillator, session]
```

### 3.4 Copy-Ready Python Builder Example (`indicator_call`)

Use `indicator_call(name, output=..., **kwargs)` from `quanteval.dsl` to compose any library indicator programmatically with full type safety and zero inline formula duplication:

```python
from quanteval.data import DataCatalog
from quanteval.dsl import ParamSpec, StrategySpec, close, indicator_call, param, ref
from quanteval.engine import FastBacktestEngine
from quanteval.pine import PineV6Compiler, PineV6Validator, TradingViewParityChecker
from quanteval.types import CostConfig, RiskConfig, SessionConfig, Timeframe

spec = StrategySpec(
    name='qqq_5m_orb_rvol_custom',
    description='15m ORB gated by VWAP location, TOD cumulative RVOL, and ADR exhaustion.',
    symbols=['QQQ', 'SPY'],
    timeframe=Timeframe.M5,
    params={
        'or_minutes': ParamSpec(type='int', default=15, min=5, max=30, step=5),
        'rvol_min': ParamSpec(type='float', default=1.1, min=0.8, max=2.0, step=0.1),
        'max_adr': ParamSpec(type='float', default=0.80, min=0.5, max=1.2, step=0.05),
    },
    lets={
        'or_high': indicator_call(
            'opening_range_levels',
            output='or_high',
            or_minutes=param('or_minutes'),
            daily_atr_len=10,
        ).build(),
        'or_low': indicator_call(
            'opening_range_levels',
            output='or_low',
            or_minutes=param('or_minutes'),
            daily_atr_len=10,
        ).build(),
        'or_ready': indicator_call(
            'opening_range_levels',
            output='ready',
            or_minutes=param('or_minutes'),
            daily_atr_len=10,
        ).build(),
        'vwap_val': indicator_call('vwap_stdev_bands', output='vwap').build(),
        'cum_rvol': indicator_call('tod_rvol', output='cum_rvol', lookback_days=10).build(),
        'adr_used': indicator_call(
            'intraday_range_exhaustion', output='adr_consumed', daily_atr_len=10
        ).build(),
    },
    long_entry=(
        (ref('or_ready') > 0.5)
        & (close > ref('or_high'))
        & (close > ref('vwap_val'))
        & (ref('cum_rvol') >= param('rvol_min'))
        & (ref('adr_used') < param('max_adr'))
    ).build(),
    long_exit=(close < ref('vwap_val')).build(),
    short_entry=(
        (ref('or_ready') > 0.5)
        & (close < ref('or_low'))
        & (close < ref('vwap_val'))
        & (ref('cum_rvol') >= param('rvol_min'))
        & (ref('adr_used') < param('max_adr'))
    ).build(),
    short_exit=(close > ref('vwap_val')).build(),
    plots={
        'OR High': ref('or_high').build(),
        'OR Low': ref('or_low').build(),
        'VWAP': ref('vwap_val').build(),
    },
    risk=RiskConfig(stop_loss_atr_mult=1.5, take_profit_atr_mult=3.0, allow_short=True),
    session=SessionConfig(rth_only=True, entry_start='09:45', entry_end='15:15', flatten_eod=True),
    costs=CostConfig.retail_zero_commission(slippage_bps=1.0),
    metadata={
        'archetype': 'opening_range_breakout',
        'uses_indicators': [
            'opening_range_levels',
            'vwap_stdev_bands',
            'tod_rvol',
            'intraday_range_exhaustion',
        ],
        'roles_combined': ['location', 'participation', 'volatility'],
    },
)

bars = DataCatalog().load_bars('QQQ', Timeframe.M5, provider='alpaca')
fast_result = FastBacktestEngine().run(spec, bars, symbol='QQQ')
parity = TradingViewParityChecker().verify_against_pynecore(spec, bars, fast_result, symbol='QQQ')
pine_code = PineV6Compiler().compile_strategy(spec, mode='strategy')
assert parity.passed and PineV6Validator.validate(pine_code).valid
```

> **Note on transitive MTF discovery**: Because `opening_range_levels` and `intraday_range_exhaustion` internally reference `mtf('1d', ...)`, calling `spec.referenced_timeframes()` automatically detects `[Timeframe.D1]`, instructs `PyneCoreBackend` to generate the `1D` security feed, and rejects invalid combinations if the indicator is mistakenly called from a `1d` strategy.

---

## 4. Catalog Reference Tables

### 4.1 Curated `library/indicators/*.yaml` Catalog (20 Blocks Across 6 Orthogonal Roles)

All 20 indicators live in `library/indicators/<name>.yaml` and expose standardized `metadata` (`role`, `timeframes`, `outputs`, `pair_with`, `notes`).

#### Role 1: Location (`role: location`) — 6 Indicators

| Name | Parameters (Defaults) | Outputs | Supported TFs | `pair_with` | Role & Implementation Notes |
|---|---|---|---|---|---|
| `vwap_stdev_bands` | `slope_bars=5`, `atr_len=14` | `vwap`, `stdev`, `upper_1s`, `lower_1s`, `upper_2s`, `lower_2s`, `zscore`, `slope_atr` | `1m`, `5m` | `trend`, `participation`, `oscillator`, `session` | Daily-resetting volume-weighted VWAP ±1σ/±2σ bands using shift-stabilized variance (`dx = hlc3 - session_open`) via `session_cumsum` and `sqrt`. |
| `vwap_atr_bands` | `atr_len=14`, `band_mult=1.5` | `basis`, `upper`, `lower` | `1m`, `5m` | `trend`, `participation`, `oscillator`, `session` | Existing starter indicator (metadata enriched): session VWAP with symmetric Wilder ATR envelope. |
| `prior_day_levels` | `atr_len=14` | `pdh`, `pdl`, `pdc`, `mid`, `pivot`, `pd_range`, `dist_pdh_atr`, `dist_pdl_atr`, `dist_pdc_atr` | `1m`, `5m`, `1h`, `4h` | `trend`, `participation`, `oscillator`, `session` | Strictly causal prior-day levels via `mtf('1d', high/low/close)` plus classic floor pivot and ATR-normalized distances. |
| `overnight_gap` | `daily_atr_len=14` | `day_open`, `prev_close`, `gap_pct`, `gap_atr`, `inside_prev_range`, `gap_filled` | `1m`, `5m`, `1h`, `4h` | `trend`, `participation`, `volatility`, `session` | Quantifies overnight gap in `%` and daily ATR units, prior-range open location, and strictly causal intraday gap fill status. |
| `opening_range_levels` | `or_minutes=15`, `daily_atr_len=14` | `or_high`, `or_low`, `or_mid`, `or_width`, `or_width_atr`, `ready`, `breakout_dir` | `1m`, `5m` | `participation`, `volatility`, `session` | Timeframe-agnostic Opening Range (`5m`/`15m`/`30m`) via `opening_range(minutes)` with daily-ATR width normalization and `+1`/`0`/`-1` breakout flag. |
| `noise_area_bands` | `lookback_days=14`, `band_mult=1.0` | `upper`, `lower`, `sigma`, `breakout_dir` | `1m`, `5m` | `volatility`, `participation`, `session` | Zarattini, Aziz & Barbon (2024) intraday Noise Area via `tod_avg(abs(close / session_open - 1.0), days)` anchored to `max/min(session_open, prev_close)`. Gate with `volatility_regime`. |

#### Role 2: Trend & Regime (`role: trend`) — 5 Indicators

| Name | Parameters (Defaults) | Outputs | Supported TFs | `pair_with` | Role & Implementation Notes |
|---|---|---|---|---|---|
| `ema_pullback_trend` | `fast_len=9`, `slow_len=20`, `slope_bars=3`, `atr_len=14` | `ema_fast`, `ema_slow`, `trend_dir`, `spread_atr`, `slope_atr`, `dist_slow_atr` | `1m`, `5m`, `1h`, `4h`, `1d` | `location`, `oscillator`, `volatility`, `session` | Intraday EMA 9/20 directional stack (`trend_dir` in `{+1, -1}`) with ATR-normalized spread, slope, and pullback distance from slow EMA. |
| `ema_trend_ribbon` | `fast_len=8`, `mid_len=21`, `slow_len=55` | `fast`, `mid`, `slow`, `spread` | `1m`, `5m`, `1h`, `4h`, `1d` | `location`, `oscillator`, `volatility`, `session` | Existing starter indicator (metadata enriched): three-tier 8/21/55 EMA ribbon and raw fast–slow spread. |
| `intraday_trend_regime` | `adx_len=14`, `chop_len=14`, `er_len=10` | `adx`, `plus_di`, `minus_di`, `di_spread`, `chop`, `ker`, `trend_bias` | `1m`, `5m`, `1h`, `4h`, `1d` | `location`, `volatility`, `oscillator`, `session` | Combines Wilder `ADX`/`DMI` with faster-reacting Choppiness Index (`chop`) and Kaufman Efficiency Ratio (`ker`) to detect trend vs. lunch chop. |
| `intraday_momentum_returns` | `early_minute=25` | `ret_from_prev_close`, `ret_from_open`, `first_30m_ret`, `first_30m_ready` | `1m`, `5m` | `location`, `volatility`, `session` | Gao et al. (2018) first-30m return (`early_minute=25` for `5m`, `29` for `1m`, strictly gated by `first_30m_ready`) and Baltussen et al. (2021) prior-close return. |
| `mtf_trend_alignment` | `htf_1h_ema=10`, `htf_1d_ema=10` | `h1_bull`, `d1_bull`, `alignment_score` | `1m`, `5m` | `location`, `oscillator`, `participation`, `session` | Strictly causal `1h` and `1d` EMA trend regime alignment (`alignment_score` in `{+2, 0, -2}`) anchored to `09:30` ET bars. |

#### Role 3: Volatility & Exhaustion (`role: volatility`) — 3 Indicators

| Name | Parameters (Defaults) | Outputs | Supported TFs | `pair_with` | Role & Implementation Notes |
|---|---|---|---|---|---|
| `volatility_regime` | `atr_len=14`, `short_atr_len=5`, `long_atr_len=20`, `rank_len=78`, `bb_len=20`, `bb_mult=2.0`, `kc_mult=1.5` | `atr`, `atr_pct`, `vol_ratio`, `atr_pct_rank`, `bb_width`, `bb_pct_b`, `squeeze_on` | `1m`, `5m`, `1h`, `4h`, `1d` | `location`, `trend`, `participation` | Endogenous OHLCV volatility regime filter substituting for `VIX1D`/`VXN` (`vol_ratio` expansion, 1-day rolling `atr_pct_rank`, BB/KC squeeze flag). |
| `intraday_range_exhaustion` | `daily_atr_len=14` | `day_high`, `day_low`, `day_range`, `daily_atr`, `adr_consumed`, `session_ibs` | `1m`, `5m`, `1h`, `4h` | `location`, `participation`, `session` | Fraction of prior-day Daily ATR already consumed today (`adr_consumed`) plus Session Internal Bar Strength (`session_ibs`). |
| `muse_regime_squeeze` | `sqz_len=20`, `bb_mult=2.0`, `kc_mult=1.5`, `chop_len=14`, `er_len=10` | `sqz_on`, `mom`, `mom_norm`, `chop`, `er` | `5m`, `1h`, `4h`, `1d` | `location`, `trend` | Existing composite indicator (metadata enriched): TTM Squeeze (BB/KC) + LinReg momentum (`mom`, `mom_norm`) + `CHOP` + `KER`. |

#### Role 4: Participation (`role: participation`) — 2 Indicators

| Name | Parameters (Defaults) | Outputs | Supported TFs | `pair_with` | Role & Implementation Notes |
|---|---|---|---|---|---|
| `tod_rvol` | `lookback_days=14` | `cum_vol`, `avg_cum_vol`, `cum_rvol`, `bar_rvol` | `1m`, `5m` | `location`, `trend`, `volatility`, `session` | Half-day-safe time-of-day normalized cumulative RVOL (`V_cum / tod_avg(V_cum)`) and bar-level TOD RVOL (`V_bar / tod_avg(V_bar)`). Eliminates U-curve bias. |
| `intraday_volume_pressure` | `cmf_len=20`, `mfi_len=14` | `clv`, `session_delta_proxy`, `session_delta_ratio`, `cmf`, `mfi` | `1m`, `5m` | `location`, `trend`, `volatility`, `session` | Bar-level `CLV × Volume` session accumulation proxy (`session_delta_ratio` in `[-1, +1]`), `CMF`, and `MFI`. **Proxy warning**: OHLCV buying-pressure proxy, *not* true tick-level Lee-Ready CVD. |

#### Role 5: Oscillators / Entry Timing (`role: oscillator`) — 3 Indicators

| Name | Parameters (Defaults) | Outputs | Supported TFs | `pair_with` | Role & Implementation Notes |
|---|---|---|---|---|---|
| `rsi_pullback` | `fast_len=2`, `slow_len=14`, `os_thresh=15.0`, `ob_thresh=85.0` | `rsi_fast`, `rsi_slow`, `oversold_pullback`, `overbought_pullback` | `1m`, `5m`, `1h`, `4h`, `1d` | `location`, `trend`, `session` | Dual-horizon Connors `RSI(2)` + standard `RSI(14)` pullback timing triggers. Use inside an established Location + Regime filter; do not stack with MACD/Stochastic. |
| `macd_atr_momentum` | `fast=12`, `slow=26`, `signal=9`, `atr_len=14` | `macd`, `signal`, `hist`, `hist_atr`, `hist_rising` | `1m`, `5m`, `1h`, `4h`, `1d` | `location`, `trend`, `volatility` | Pine-exact MACD `(12, 26, 9)` plus scale-invariant `hist_atr = hist / atr(14)` and `hist_rising`. Collinear with RSI/Stochastic. |
| `stoch_oscillator` | `k_length=14`, `d_length=3`, `smooth_k=3` | `k`, `d`, `spread` | `1m`, `5m`, `1h`, `4h`, `1d` | `location`, `trend`, `session` | Classic smoothed Stochastic `(14, 3, 3)` for range-bound timing. Explicitly avoid stacking with `rsi_pullback` or `macd_atr_momentum`. |

#### Role 6: Session Clock (`role: session`) — 1 Indicator

| Name | Parameters (Defaults) | Outputs | Supported TFs | `pair_with` | Role & Implementation Notes |
|---|---|---|---|---|---|
| `intraday_session_phase` | *(none)* | `session_minute`, `is_open_drive`, `is_mid_morning`, `is_lunch_chop`, `is_afternoon`, `is_power_hour` | `1m`, `5m` | `location`, `trend`, `volatility`, `participation`, `oscillator` | Decomposes US RTH `session_minute` (`0` = `09:30` ET) into 5 clean `0.0`/`1.0` phase flags: Open Drive (`0–59`), Mid-Morning (`60–119`), Lunch Chop (`120–239`), Afternoon (`240–329`), Power Hour (`>= 330`). |

---

### 4.2 Curated `library/strategies/*.yaml` Catalog (9 Archetypes: 5 New + 4 Existing)

All 9 strategies validate cleanly against `StrategySpec` v2.0, compile to validated TradingView Pine Script v6 (`strategy` and `indicator` modes), execute on `FastBacktestEngine` and `BlackScholesOptionOverlay`, and pass 100% real `PyneCoreBackend` trade parity.

#### New Composable `5m` Intraday Archetypes (5)

All 5 new `5m` strategies set `rth_only: true`, `flatten_eod: true`, `flatten_minutes_before_close: 10` (under next-bar-open fills `process_orders_on_close=False`, triggering at `15:50` bar close flattens cleanly at the `15:55` ET open with zero overnight carry), and `slippage_bps: 1.0`.

| Strategy Name | Archetype & TF | Symbols | Composed Indicators (`uses_indicators`) | Orthogonal Roles (`roles_combined`) | Default Parameters, Entry/Exit Logic & Risk/Session Rules |
|---|---|---|---|---|---|
| `qqq_5m_orb_rvol_regime` | `opening_range_breakout` (`5m`) | `QQQ`, `SPY` | `opening_range_levels`, `vwap_stdev_bands`, `tod_rvol`, `intraday_range_exhaustion` | `location`, `participation`, `volatility` | Defaults: `or_minutes=15`, `rvol_days=10`, `daily_atr_len=10`, `rvol_min=1.0`, `max_adr=0.85`. Long when `ready > 0.5`, `close > or_high`, `close > vwap`, `cum_rvol >= rvol_min`, and `adr_consumed < max_adr` (symmetric Short); exits on VWAP cross, ATR SL `2.0` / TP `3.5`, or EOD flatten (`09:45–15:30`). |
| `spy_5m_vwap_reversion_bands` | `vwap_mean_reversion` (`5m`) | `SPY`, `QQQ` | `vwap_stdev_bands`, `intraday_trend_regime`, `rsi_pullback`, `intraday_session_phase` | `location`, `trend`, `oscillator`, `session` | Defaults: `adx_len=14`, `max_adx=35.0`, `entry_z=1.5`, `rsi_fast_len=2`, `rsi_os=20.0`, `rsi_ob=80.0`. Active outside Open Drive (`is_open_drive < 0.5`) when `adx < max_adx`; Long when `zscore <= -entry_z` and `rsi_fast < rsi_os` (symmetric Short); exits on VWAP reversion (`zscore >= 0.0` / `<= 0.0`), ATR SL `2.0`, or EOD flatten (`09:35–15:30`). |
| `qqq_5m_ema_pullback_pd_levels` | `ema_pullback_trend` (`5m`) | `QQQ`, `SPY` | `vwap_stdev_bands`, `prior_day_levels`, `ema_pullback_trend`, `mtf_trend_alignment`, `rsi_pullback`, `intraday_session_phase` | `location`, `trend`, `oscillator`, `session` | Defaults: `fast_ema_len=9`, `slow_ema_len=20`, `htf_1h_ema=10`, `rsi_fast_len=2`, `rsi_os=30.0`, `rsi_ob=70.0`, `pullback_atr=1.0`. Blocks lunch chop (`is_lunch_chop < 0.5`); Long in aligned uptrend (`trend_dir > 0`, `close > vwap`, `h1_bull > 0.5`, `close > pdl`) on `rsi_fast` pullback near `ema_slow` (`dist_slow_atr <= pullback_atr`) (symmetric Short); exits on EMA cross, ATR SL `2.0` / TP `3.0`, or EOD flatten (`09:35–15:30`). |
| `spy_5m_noise_area_breakout` | `noise_area_breakout` (`5m`) | `SPY`, `QQQ` | `noise_area_bands`, `vwap_stdev_bands`, `intraday_volume_pressure`, `volatility_regime` | `location`, `participation`, `volatility` | Defaults: `lookback_days=10`, `band_mult=1.0`, `min_vol_ratio=0.95`. Long on Noise Area `upper` breakout gated by `vol_ratio >= min_vol_ratio` and `session_delta_ratio > 0` (mitigating low-vol mean-reversion decay; symmetric Short); exits on VWAP cross, ATR trailing stop `3.0`, or EOD flatten (`09:40–15:30`). |
| `qqq_5m_late_day_momentum` | `late_day_momentum` (`5m`) | `QQQ`, `SPY` | `intraday_momentum_returns`, `vwap_stdev_bands`, `volatility_regime` | `trend`, `location`, `volatility` | Defaults: `early_minute=25`, `min_ret=0.001`, `min_vol_ratio=0.75`. Gao / Baltussen Power-Hour momentum (`entry_start: '15:00'`, `entry_end: '15:40'`, `flatten_minutes_before_close: 10`). Long when `first_30m_ready > 0.5`, `first_30m_ret > min_ret`, `ret_from_prev_close > min_ret`, `vol_ratio >= min_vol_ratio`, and `close > vwap` (symmetric Short); exits on VWAP break, ATR SL `2.0`, or `15:55` open EOD flatten. |

#### Existing Starter Strategies (4)

| Strategy Name | Timeframe | Symbols | Core Signals & Timeframe Alignment | Session & Risk Profile |
|---|---|---|---|---|
| `qqq_5m_vwap_ema_mtf` | `5m` | `QQQ`, `SPY` | 5m EMA `8`/`21` crossover aligned with Session VWAP and causal `1h` EMA(`10`) trend filter. | RTH `09:35–15:30`, `flatten_eod: true` (`5m`), ATR SL `2.0` / TP `3.5`, long & short. |
| `spy_1h_supertrend_rsi` | `1h` | `SPY`, `QQQ` | 1h Supertrend `(2.5, 10)` flip confirmed by `RSI(14)` (`> 45` / `< 55`) and causal `4h` EMA(`10`) MTF trend filter. | RTH (`flatten_eod: false`), fixed SL `1.5%` / TP `3.0%`, long & short. |
| `qqq_1d_dual_ema_regime` | `1d` | `QQQ`, `SPY` | Daily EMA `8`/`21` crossover filtered by 50-day EMA trend regime. | Daily swing (`rth_only: false`, `flatten_eod: false`), `8%` trailing stop, long & short. |
| `muse_1d_regime_squeeze_atr` | `1d` | `QQQ`, `SPY` | RSI-promoted daily TTM Squeeze release (`not sqz_on`) + rising positive LinReg momentum + `CHOP < 55` + `KER >= 0.20` + `close > EMA(40)`. | Daily long-only (`allow_short: false`, `rth_only: false`), `2.5` ATR stop-loss, EMA(40) exit. |

---

## 5. Related Documentation

- [DSL & Pine Script v6 Parity Reference](DSL_AND_PINE_PARITY.md) — Core Pydantic v2 schemas, all 44 `ta.*` primitives, Pine v6 math exactness, non-repainting MTF compilation, and TradingView CSV parity verification.
- [Agent RSI Workflow Playbook](AGENT_RSI_WORKFLOW.md) — 6-step autonomous research loop, evolutionary AST mutation, 3-stage purged promotion gates, ledger diagnostics, and anti-overfitting rules.
- [Architecture & Protocols](ARCHITECTURE.md) — Dual-Backend Hybrid engine design, `contracts.py` Protocols, and `BlackScholesOptionOverlay` modeling.
