# Strategy Lab (Interactive Brokers)

A local web app to pick one of the strategies from this repo, choose a US stock, pull bars from Interactive Brokers,
backtest it, replay it bar by bar, and run it live against an Interactive Brokers **paper** account.

This is the `ib` branch. The Alpaca version is on `main`.

## Run

```
pip install -r strategy_app/requirements.txt
strategy_app\run_app.bat            (or, from the repo root: python -m streamlit run strategy_app/app.py)
```

It opens at http://localhost:8502 (the Alpaca version uses 8501, so both can run at once) and is only reachable from
this computer (`.streamlit/config.toml`). To try it without a connection, pick **Demo (synthetic)** as the data source.

## Connecting to Interactive Brokers: `settings.toml`

The app talks to **TWS** or **IB Gateway** running on this computer, through the `ib_async` library.

1. Start TWS or IB Gateway and log in with your **paper trading** login.
2. Turn on the API: *Configure > API > Settings*, tick **Enable ActiveX and Socket Clients**. Note the **Socket port**
   (paper: 7497 for TWS, 4002 for IB Gateway). Add 127.0.0.1 to *Trusted IPs* to skip the confirmation prompt.
3. Put the connection in `strategy_app/settings.toml` (created on first run from `settings.example.toml`):
   `host`, `port`, `client_id` and your paper `account` number (DU...). The file is git-ignored, so it is never committed.
   The app picks up edits within a few seconds. You can also fill in the sidebar and press **💾 Save**, and check it
   with **🔌 Test**. Blank values fall back to the `IB_HOST` / `IB_PORT` / `IB_CLIENT_ID` / `IB_ACCOUNT` environment variables.

Historical bars need market data permissions on your IB account (paper accounts share the live account's subscriptions).
Without them IB answers with error 162 or 354.
Every input has a tooltip (the ⓘ next to it) explaining what it does.

## Tabs

| Tab | What it does |
|---|---|
| Backtest | Metrics, price chart with indicator overlays, buy / sell / short / cover markers, stop and target lines, indicator panels, equity vs buy & hold, trade list (CSV download). |
| Replay | Steps through the history bar by bar (play, pause, or drag the slider). Each step only uses bars up to that point, so you see what the strategy knew at the time. |
| Live paper | Polls Interactive Brokers, evaluates the strategy on each **closed** bar and, if you switch it on, sends orders to your paper account when the target position changes. Shows paper equity, position, event log and recent orders. |
| Orders | Place your own orders on the IB paper account: market, limit, stop or stop limit, for today or until cancelled. Shows the order in words and warns about delayed prices, far-off prices, too little buying power and opening a short; Send stays locked until you tick that you have checked it. Lists working orders (with Cancel), positions and recent orders. Orders on any account that is not a paper account are refused. |
| Data | The raw bars, with a CSV download. |

## Sidebar

- **Category / Strategy**: 50 strategies in 13 families. The caption under each says what it does and which scripts it came from.
- **Preset**: parameter sets taken from the original scripts, where a family had several.
- **Combine with a second strategy**: trades only when two strategies agree, either by signalling within a few bars of each
  other or by both holding the same side. You choose whose exit closes the trade and whose stops are used. The Backtest
  tab compares the pair with each one alone. Works in replay and live paper too.
- **Direction**: long only, short only, or long & short (reversing). Strategies with their own short rules use them;
  the rest open a short on their exit signal and cover on their entry signal ("mirrored" below).
- **Use the strategy's exit rules**: on = the original script's stop / target / time exit / sizing, summarised under
  the checkbox; off = set your own under **Risk & exits**.

## Saved strategy settings

Every choice is saved automatically and comes back when you switch strategies or restart the app. Each strategy, and each
combined pair, has its own file in `strategy_app/strategy_settings/` (git-ignored). A file holds the inputs, preset, symbol,
timeframe, dates, direction, risk and exits, replay speed and live order size. `last_used.json` remembers which strategy was
open. A strategy you have not opened before starts with the symbol and dates on screen. Dates you have not changed follow
today. You can edit a file while the app is running: it picks the change up about 2 seconds after you save. A value that can't
be used is ignored and shown as a warning. **↺ Reset this strategy's settings** goes back to the defaults.

Never saved here: the IB connection (it stays in `settings.toml`), and the **Place orders** and **Sync position** switches, which
always start off.

Live trading also takes in new settings without a restart. They start when the next bar closes, so half-finished edits never
trade. A change of settings alone never opens a trade. If the new settings would not hold the current trade, it is closed. Order
size and check interval change at once. Changing the symbol, timeframe, strategy, model or IB connection pauses live trading until
you press Restart. Edits to the connection in `settings.toml` are picked up the same way.

## How trades are simulated

- Signals are evaluated at a bar's close and filled at the **next bar's open**, plus slippage (bps per side).
  Stop-entry strategies (Heikin-Ashi pullback, the bearish-breakdown patterns) fill on the next bar if price trades
  through their level.
- Stops: none, the strategy's own level (e.g. opening-range low, Supertrend line), fixed or trailing ATR, or fixed %.
  Targets: none, %, or an ATR multiple. A bar that gaps through a stop or target fills at the open. If one bar touches
  both, the stop is assumed to come first.
- Optional time exit after N bars, and flat-at-end-of-day for intraday backtests.
- Position size is a % of equity or a % of equity risked to the stop, never more than equity (no leverage).
- A position still open at the end is shown separately, not counted as a closed trade.

## Stored market data (DuckDB + Parquet)

Downloaded bars are kept in `strategy_app/market_data/`, one Parquet file per symbol and timeframe (names end in `_ib`), so
each bar is downloaded once. There is nothing to install or start beyond `requirements.txt`. If the files can't be used, the
app still works and downloads from Interactive Brokers each time. Live paper trading always reads straight from IB.

Intraday bars are IB's TRADES bars: all US exchanges, adjusted for splits but not dividends. Daily bars are ADJUSTED_LAST
(splits and dividends); weekly bars are built from them, labelled on Monday. Long intraday histories take a while the first
time, because IB sends at most a week of 5-minute bars per request. Old prices are replaced automatically when a split
changes them. The Data tab shows what is stored.

Query the files yourself: `duckdb.sql("SELECT * FROM 'strategy_app/market_data/*.parquet'")`. Times (`ts`) are UTC. To move the
folder or turn this off, edit `[storage]` in `settings.toml`.

## Live paper mode: what to know

- Orders are only sent to a **paper** account (number starting with D, e.g. DU1234567). Any other account is refused,
  even if TWS is logged in to it.
- Orders are off until you turn on the toggle. By default it only acts on signals that appear *after* you press Start.
  **Sync position on start** makes it take the strategy's current position immediately.
- A reversal takes two polls: close the old position, then open the new one once the close has filled.
- Exits close the entire position it finds for the symbol, including shares you traded by hand.
- Stops and targets are checked on closed bars and acted on with market orders, not left as resting orders at IB.
  Stop-entry strategies get a real stop order for the next bar, cancelled if it has not filled by then.
- Short selling needs a margin paper account and shares IB can borrow.
- The loop runs only while the browser tab is open, and rebuilds the strategy state each poll from the last
  *N* bars (**Bars of history**).
- The app uses one API connection (the client ID in settings). Training uses the next client ID, so both can run.

## Strategies

The original scripts are in the repo's `strategies/` folder. These are re-implementations of each script's entry and exit rules on a shared engine, not the original scripts run
as they are. Results will not match the originals' own backtests exactly (different fill model, costs and sizing).
NSE point-based settings (candle sizes, stops in points) were converted to % of price. Where an original booked profit
in parts (e.g. 40% / 40% / 20%), the app exits the whole position at one target.

| Category | Strategy | Shorts | Ported from |
|---|---|---|---|
| Adaptive | Kalman trend | mirrored | kalman_strategy.py, Adaptive_indicators.py |
| Adaptive | Physics market state | mirrored | Physics_Market_State_VectorBT.py |
| Adaptive | Regime-adaptive (trend / sideways) | mirrored | regime_strategy.py, Adaptive_indicators.py |
| Adaptive | Volatility-adaptive EMA (VEMA) | mirrored | vema_backtester.py, Adaptive_indicators.py |
| Bands & levels | Golden Ratio bands | mirrored | Golden Ratio Bands strategy.py |
| Bands & levels | Golden Ratio midpoint levels | own rules | GoldenRatio1.py |
| Breakouts | 52-week high breakout | mirrored | 52-Week_High_Breakout.py, BOH Filter.py (the BOH filter is an option here) |
| Breakouts | Volatility-adjusted ATR breakout (VATR) | mirrored | vatr_strategy.py, Adaptive_indicators.py |
| Breakouts | ZigZag breakout | mirrored | zigzag_strategy.py (non-repainting; entry bug fixed), ZigZag_Strategy_HA.py, ZigZag_Strategy_Buy.py, zigzag_labeler.py |
| Combined | Bollinger + RSI + Golden Cross | own rules | New: combines Bollinger Band breakout, RSI overbought/oversold (RSI_Analysis.py) and Golden Cross (GoldenCrossStrategy.py) |
| Intraday | Golden number breakout (intraday only) | own rules | GoldenRatio3.py |
| Intraday | Opening range breakout (intraday only) | own rules | BankNIFTY_ORB.py |
| Intraday | Prior-day Fibonacci levels | own rules | GoldenRatio2.py |
| Kernel regression | Multi Kernel Regression (MKR) | own rules | Multi_Kernel_Regression.py, 60min_MKR.py, 2_timeframe_MKR.py, 3_timeframe_MKR.py |
| Kernel regression | Nadaraya-Watson + Supertrend | own rules | Nadaraya-Watson-Supertrend.py, Nadaraya_Watson_Live_Realistic_Backtest.py |
| Kernel regression | Supertrend + kernel regression | own rules | Signal_Supertrend_Gaussian.py, Two_Supertrend_Gaussian_Enhanced.py, Two_Supertrend_Improved.py |
| Kernel regression | UT Bot | own rules | LinReg_UT_Bot.py, Options_UT_Bot.py and Options_ST.py (underlying index signal; option legs not ported) |
| Machine learning | LSTM high/low (intraday only) | own rules | Old LTSM/Summer23QuantProduct (common/model.py, features.py, strategy.py and saved models); percent models are new |
| Machine learning | ML classifier (walk-forward) | own rules | KNN_Hour_Min.py, KNN_ST_Hour_Min.py, MACD_KNN.py, ML_Ensemble_15.py, ML_Ensemble_D.py, ensemble_daily.py, ensemble_intraday.py, stacking_rf_xgb.py, stacking_supertrend_full.py, walkforward_stacked_*.py |
| Moving averages | 3-EMA crossover | own rules | 3-EMA-Crossover.py |
| Moving averages | DMI + EMA trend | own rules | DMI_EMA_Strategy.py |
| Moving averages | EMA two-timeframe | own rules | EMA_Day_Min.py, EMA_Day_Min_BnF.py, EMA_Min_Day_Nifty_Options.py (underlying signal) |
| Moving averages | Golden Cross | mirrored | GoldenCrossStrategy.py, Double Golden Cross strategy.py, ma_cross_optimizer.py |
| Moving averages | Hull Suite | own rules | Regime_Adaptive_Hull_Suite_Strategy.py, Hull_Suite_Rolling_Walk_Forward.py (single parameter set) |
| Moving averages | MACD crossover | own rules | MACD_KNN.py (MACD part; the KNN filter is in 'ML classifier') |
| Moving averages | VIDYA bands | own rules | VIDYA_Trading_Strategy.py |
| Patterns | Big bearish candle breakdown | short-side only | ClosingBelowLow_15Mins_1Candle.py |
| Patterns | Buy after down bars | mirrored | buy_after_down_day.py |
| Patterns | Two-bar bearish breakdown (45_5) | short-side only | 45_5.py |
| RSI & oscillators | Adaptive RSI | mirrored | adaptive_rsi_strategy.py, Adaptive_indicators.py |
| RSI & oscillators | RSI + MACD + Stochastic | mirrored | momentum_trading.py |
| RSI & oscillators | RSI multi-timeframe | mirrored | RSI_60_D_W_Buy_Only.py, RSI_D_W_H.py, rsi_crossover_optimizer.py |
| RSI & oscillators | RSI threshold | own rules | 60Mins_RSI_Optimize.py, RSI_Analysis.py |
| RSI & oscillators | Squeeze Momentum | own rules | Squeeze_Momentum_Strategy_v1.py, squeeze_momentum_strategy_v2.py ... v7.py, TV_SqzMom_5Mins.py (LazyBear) |
| RSI & oscillators | StochRSI cross | own rules | ADX_StochRSI.py, StochRSI_DMI.py |
| RSI & oscillators | StochRSI daily + DMI | own rules | STRSI_ADX_New.py, DI_STOCH_Min_Day_Nifty_Options.py (underlying signal) |
| Renko | Renko bricks | own rules | renko_brick.py, renko_heikinashi_strategy.py, Renko_HA_Supertrend_Swing_Exit_Experiment.py |
| Statistical | Brownian motion | trailing volatility stop, optional time limit | New, not in the original scripts |
| Statistical | Brownian day trader (long & short) | locks in small daily gains, daily loss limit, VWAP exits, flat by the close. Lost money on 5 of 6 symbols in testing | New, not in the original scripts |
| Supertrend | Heikin-Ashi Supertrend pullback | own rules | HA_Supertrend_Pullback_Swing_Strategy.py |
| Supertrend | Kernel-ATR Supertrend | own rules | Kernel_Smoothed_Supertrend_Original.py, Adaptive_Bandwidth_Supertrend.py |
| Supertrend | ML Adaptive Supertrend (k-means) | own rules | Algoalpha_Adaptive_Supertrend.py, MLAdaptiveSuperTrend.py, adaptive_supertrend_Algo.py, adaptive_supertrend_Algo_improved.py, adaptive_supertrend_Algo_stoploss.py, adaptive_supertrend_backtest.py, adaptive_supertrend_possize_full.py |
| Supertrend | McGinley Dynamic Supertrend | mirrored | McGinley_Dynamic_Supertrend_Strategy.py, McGinley_Dynamic_Supertrend_Optimizer.py |
| Supertrend | Supertrend (single) | own rules | One_Supertrend.py, Single_Supertrend_Strategy.py, TV_SuperTrend_5Mins.py, OHLC_Supertrend.py, OHLC_Supertrend_Position_Sizing.py, supertrend_backtest_enhanced.py, supertrend_baseline_yearly_metrics.py, supertrend_heikin_ashi_strategy_30.py, supertrend_optimization_with_risk.py, benchmark_supertrend.py, 6_2_Options.py, 6_2_Options_Intraday.py, 6_2_Options_Positional.py (underlying index signal) |
| Supertrend | Supertrend (three) | own rules | Three_Supertrend.py, TripleSupertrend.py |
| Supertrend | Supertrend (two) | own rules | Two_Supertrend.py, Two_Supertrend_Optimizer.py, Supertrend_Source_ATR_SL_Original.py, Supertrend_Source_ATR_SL_Refactor.py, Supertrend_Source_Fix_SL.py |
| Supertrend | Supertrend + EMA re-entry | mirrored | weekly_supertrend_ema10_backtest.py |
| Supertrend | Supertrend multi-timeframe | own rules | Multitime_Supertrend.py, supertrend_strategy_day_week.py |
| Supertrend | Supertrend with filters | own rules | supertrend_heikin_ashi_with_filters.py |
| Supertrend | ZigZag + Supertrend | own rules | Zigzag_Supertrend_Optimizer.py, Zigzag_Supertrend_Optimizer_New.py |

### LSTM high/low

Use a 5, 15 or 30 minute chart of the stock the model was trained on. The app builds the hourly bars itself.
Models are in `models/lstm/`:

- **Percent models** (NVDA, SPY; new): predict moves in %, so they work at any price. On new data their tuned rules
  **lost money**: NVDA -28.0% (holding: -18.8%), SPY -2.1% (holding: +1.1%). Treat them as an experiment.
- **Old models** (NVDA, SPY): copied from `Old LTSM/Summer23QuantProduct`. They predict exact prices, are stuck at old
  price levels, and made no trades on new data. Copy retrained ones with `import_lstm.py`.

**Any symbol:** type it in the sidebar, then use the **Train** tab (or `python strategy_app/train_lstm.py AAPL MSFT`).
It needs about 2 years of history. Results on unseen dates are shown after training. No restart is needed.

**Backtest:** by default it only trades dates the model has never seen.

**Live paper:** use a 5, 15 or 30 minute chart with regular hours on. The page must stay open: the stop is not an order at
Interactive Brokers. After a restart turn on "Sync position on start".

### Fixed while porting

- **zigzag_strategy.py** (non-repainting ZigZag): the entry required the latest pivot to be a high at the moment price broke above it, but a
  new low pivot almost always replaced it first, so it almost never entered.
- **vatr_strategy.py**: the breakout level included the current bar's own high, so the close could never exceed it.
- **Look-ahead in the originals**: the multi-timeframe scripts (the MKR scripts, Multitime_Supertrend,
  supertrend_strategy_day_week) mapped each higher-timeframe bar onto the base bars from its start, using data that was
  not known yet. kalman_strategy used the whole sample's volatility, and supertrend_heikin_ashi_with_filters the whole
  sample's mean ATR. Here higher timeframes use only their last completed bar, and those statistics are trailing.

### Not ported

| Files | Why |
|---|---|
| 60Mins_Range_IronCondor_BnF.py, 60Mins_Range_IronCondor_BnF_NoSL.py, 60Mins_Range_Strangle_BnF.py, 60Mins_Range_Strangle_BnF_EQ.py, 60Mins_Range_Strangle_NFT.py, Intraday_Straddle_BnF.py, Straddle_backtext_with_CSV_Output.py | Option-selling strategies on BankNifty / Nifty option premiums. They need historical option-chain data, which this app's stock bars don't provide. |
| The option legs of 6_2_Options*.py, Options_ST.py, Options_UT_Bot.py, DI_STOCH_Min_Day_Nifty_Options.py, EMA_Min_Day_Nifty_Options.py | The index signal is ported (see the table); the option trades it drove are not. |
| GARP_and_variations_screener.py, MCAPShopScreenerPackaged.py, MCap50ShopPackagedLIFO.py, ETFShop2025 Packaged.py | Multi-stock screeners and portfolio rotations; the app trades one symbol at a time. |
| ETF_SIP.py, ETF_SIP_With_Profit_Booking.py, ETF_Dip_Percent.py, Claude_Analysis.py, trailing_stop_loss_day_optimization.py, swing_strategy_backtest_uptrend_trailing_stop_with_initial_sl.py | Periodic or dip investing that adds to a position in chunks; the engine holds one position at a time. |
| RL1.py, pro_trader_rl.py | Reinforcement-learning agents that need their own training loop. |
| auto_supertrend_prototype.py | A parameter-mapping optimiser (learns which Supertrend settings to use per regime), not a fixed strategy. |
| Breakout_Probability.py, buy_trades_simulator.py | Analysis and simulation utilities rather than entry/exit strategies. |

### Adding a strategy

Create a module in `strategy_app/strategies/` with a `Strategy` subclass decorated with `@register`. It is picked up
automatically. Give every `Param` a `help` text; it becomes the input's tooltip.

```python
from indicators import crossed_above, crossed_below, sma
from strategies.base import Param, Signals, Strategy, register

@register
class MyStrategy(Strategy):
    name = "My strategy"
    category = "Moving averages"
    source = "My_Script.py"
    description = "Buy when close crosses above SMA; sell when it crosses below."
    params = [Param("length", 20, "SMA length", 2, 400, 1, help="Bars in the moving average.")]
    default_exits = {"stop": "percent", "stop_pct": 2.0}      # optional: the script's own stop / target / time exit

    def generate(self, df, length):
        m = sma(df.close, length)
        return Signals(entry=crossed_above(df.close, m), exit=crossed_below(df.close, m), overlays={"SMA": m})
```

`Signals` can also carry `short_entry` / `short_exit`, stop-entry prices (`entry_stop`, `short_entry_stop`), and
per-bar stop / target levels (`long_stop`, `short_stop`, `long_target`, `short_target`).
Only use data up to bar *t* for the value at bar *t*. `tests/test_core.py` checks this for every strategy and preset.

## Tests

```
python strategy_app/tests/test_core.py
```
