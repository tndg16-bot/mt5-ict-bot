"""
ICT Strategy Backtest
MT5からヒストリカルデータを取得してバックテスト実行
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime
from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
)

# --- Config (v0-C MaxRR) ---
SYMBOL = "XAUUSDm"
UPPER_TF = mt5.TIMEFRAME_H1
ENTRY_TF = mt5.TIMEFRAME_M1   # M1 precision entry
LOOKBACK_UPPER = 100
SWING_PERIOD = 3
SL_BUFFER = 2.0               # Tighter SL
MAX_SL = 20.0                 # Max 20pt SL
MIN_RR = 3.0                  # RR >= 3.0
CANDLE_RATIO = 0.50           # Strong candle threshold
REQUIRE_OTE = True            # OTE zone filter
REQUIRE_MSS = True            # MSS filter
LOT = 0.01
INITIAL_BALANCE = 100.0


def run_backtest(start: datetime, end: datetime):
    if not mt5.initialize():
        print(f"MT5 init failed: {mt5.last_error()}")
        return

    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        print(f"Symbol {SYMBOL} not found")
        mt5.shutdown()
        return

    print(f"=== ICT Backtest (v0-C MaxRR) ===")
    print(f"Symbol: {SYMBOL} | Period: {start.date()} to {end.date()}")
    print(f"Lot: {LOT} | RR>={MIN_RR} | SL Buf:{SL_BUFFER} | MaxSL:{MAX_SL}")
    print(f"OTE:{REQUIRE_OTE} | MSS:{REQUIRE_MSS} | Candle:{CANDLE_RATIO}")
    print(f"Upper: H1 | Entry: M1")
    print()

    # Get entry TF data for the full period
    entry_rates = mt5.copy_rates_range(SYMBOL, ENTRY_TF, start, end)
    if entry_rates is None or len(entry_rates) == 0:
        print("No entry TF data")
        mt5.shutdown()
        return

    entry_df = pd.DataFrame(entry_rates)
    entry_df["time"] = pd.to_datetime(entry_df["time"], unit="s")
    print(f"Entry TF bars: {len(entry_df)}")

    # Get upper TF data (wider range for lookback)
    upper_start = start - pd.Timedelta(days=30)
    upper_rates = mt5.copy_rates_range(SYMBOL, UPPER_TF, upper_start, end)
    if upper_rates is None or len(upper_rates) == 0:
        print("No upper TF data")
        mt5.shutdown()
        return

    upper_df = pd.DataFrame(upper_rates)
    upper_df["time"] = pd.to_datetime(upper_df["time"], unit="s")
    print(f"Upper TF bars: {len(upper_df)}")
    print()

    # Simulation
    balance = INITIAL_BALANCE
    trades = []
    in_trade = False
    trade_entry = 0
    trade_sl = 0
    trade_tp = 0
    trade_dir = 0
    trade_time = None

    last_upper_idx = 0
    direction = 0  # from upper TF

    point_value = LOT * sym.trade_contract_size  # Value per point move

    for i in range(LOOKBACK_UPPER, len(entry_df)):
        bar = entry_df.iloc[i]
        bar_time = bar["time"]

        # Update upper TF analysis when H1 bar changes (BOS/MSS)
        upper_slice = upper_df[upper_df["time"] <= bar_time].tail(LOOKBACK_UPPER)
        if len(upper_slice) >= 10:
            upper_reset = upper_slice.reset_index(drop=True)
            upper_swings = detect_swings(upper_reset, SWING_PERIOD)
            trend = detect_bos_and_mss(upper_swings)
            if trend.direction != 0 and trend.mss_level > 0:
                # Check if MSS is broken (candle body close)
                if check_mss_broken(upper_reset, trend.mss_level, trend.direction):
                    direction = 0  # MSS broken → wait for new structure
                else:
                    direction = trend.direction

        # Check if in trade - check SL/TP hit
        if in_trade:
            if trade_dir > 0:  # BUY
                if bar["low"] <= trade_sl:
                    # SL hit
                    pnl = (trade_sl - trade_entry) * point_value
                    balance += pnl
                    trades.append({
                        "open_time": trade_time, "close_time": bar_time,
                        "type": "BUY", "entry": trade_entry,
                        "exit": trade_sl, "sl": trade_sl, "tp": trade_tp,
                        "pnl": round(pnl, 2), "result": "SL",
                    })
                    in_trade = False
                elif bar["high"] >= trade_tp:
                    # TP hit
                    pnl = (trade_tp - trade_entry) * point_value
                    balance += pnl
                    trades.append({
                        "open_time": trade_time, "close_time": bar_time,
                        "type": "BUY", "entry": trade_entry,
                        "exit": trade_tp, "sl": trade_sl, "tp": trade_tp,
                        "pnl": round(pnl, 2), "result": "TP",
                    })
                    in_trade = False
            else:  # SELL
                if bar["high"] >= trade_sl:
                    pnl = (trade_entry - trade_sl) * point_value
                    balance += pnl
                    trades.append({
                        "open_time": trade_time, "close_time": bar_time,
                        "type": "SELL", "entry": trade_entry,
                        "exit": trade_sl, "sl": trade_sl, "tp": trade_tp,
                        "pnl": round(pnl, 2), "result": "SL",
                    })
                    in_trade = False
                elif bar["low"] <= trade_tp:
                    pnl = (trade_entry - trade_tp) * point_value
                    balance += pnl
                    trades.append({
                        "open_time": trade_time, "close_time": bar_time,
                        "type": "SELL", "entry": trade_entry,
                        "exit": trade_tp, "sl": trade_sl, "tp": trade_tp,
                        "pnl": round(pnl, 2), "result": "TP",
                    })
                    in_trade = False
            continue

        # No trade open - check for entry
        if direction == 0:
            continue

        # Need enough bars for swing detection
        window_start = max(0, i - 60)
        window = entry_df.iloc[window_start:i + 1].reset_index(drop=True)
        if len(window) < 20:
            continue

        entry_swings = detect_swings(window, SWING_PERIOD)
        if len(entry_swings) < 2:
            continue

        # Entry TF MSS: confirm pullback reversal
        if REQUIRE_MSS and not detect_entry_mss(entry_swings, window, direction):
            continue

        sw_high, sw_low = get_recent_swing_range(entry_swings)
        if sw_high <= sw_low:
            continue

        rng = sw_high - sw_low
        mid50 = sw_low + rng * 0.5
        price = bar["close"]
        prev_bar = entry_df.iloc[i - 1]

        # L.01: Wick rejection / liquidity sweep check
        has_wr = check_wick_rejection(window, entry_swings, direction)

        if direction > 0 and price < mid50:
            # OTE zone check
            if REQUIRE_OTE and not check_in_ote_zone(price, sw_high, sw_low, True):
                continue
            # BUY check: strong candle OR wick rejection + bullish close
            effective_ratio = CANDLE_RATIO * 0.7 if has_wr else CANDLE_RATIO
            if not check_strong_candle(prev_bar, 1, effective_ratio):
                continue

            sl = sw_low - SL_BUFFER
            risk = price - sl
            if risk <= 0 or risk > MAX_SL:
                continue
            tp = sw_high
            reward = tp - price
            rr = reward / risk
            if rr < MIN_RR:
                tp = price + risk * (MIN_RR + 0.5)
                rr = (tp - price) / risk

            in_trade = True
            trade_entry = price
            trade_sl = sl
            trade_tp = tp
            trade_dir = 1
            trade_time = bar_time

        elif direction < 0 and price > mid50:
            # OTE zone check
            if REQUIRE_OTE and not check_in_ote_zone(price, sw_high, sw_low, False):
                continue
            # SELL check: strong candle OR wick rejection + bearish close
            effective_ratio = CANDLE_RATIO * 0.7 if has_wr else CANDLE_RATIO
            if not check_strong_candle(prev_bar, -1, effective_ratio):
                continue

            sl = sw_high + SL_BUFFER
            risk = sl - price
            if risk <= 0 or risk > MAX_SL:
                continue
            tp = sw_low
            reward = price - tp
            rr = reward / risk
            if rr < MIN_RR:
                tp = price - risk * (MIN_RR + 0.5)
                rr = (price - tp) / risk

            in_trade = True
            trade_entry = price
            trade_sl = sl
            trade_tp = tp
            trade_dir = -1
            trade_time = bar_time

    # Results
    mt5.shutdown()

    if not trades:
        print("No trades executed!")
        return

    df_trades = pd.DataFrame(trades)
    wins = df_trades[df_trades["pnl"] > 0]
    losses = df_trades[df_trades["pnl"] <= 0]

    print("=" * 60)
    print(f"BACKTEST RESULTS")
    print("=" * 60)
    print(f"Period:          {start.date()} to {end.date()}")
    print(f"Initial Balance: ${INITIAL_BALANCE:.2f}")
    print(f"Final Balance:   ${balance:.2f}")
    print(f"Net P/L:         ${balance - INITIAL_BALANCE:.2f}")
    print(f"Return:          {((balance / INITIAL_BALANCE) - 1) * 100:.1f}%")
    print()
    print(f"Total Trades:    {len(trades)}")
    print(f"Wins:            {len(wins)} ({len(wins)/len(trades)*100:.0f}%)")
    print(f"Losses:          {len(losses)} ({len(losses)/len(trades)*100:.0f}%)")
    print()
    if len(wins) > 0:
        print(f"Avg Win:         ${wins['pnl'].mean():.2f}")
    if len(losses) > 0:
        print(f"Avg Loss:        ${losses['pnl'].mean():.2f}")
    print(f"Total P/L:       ${df_trades['pnl'].sum():.2f}")
    print()

    # Equity curve
    df_trades["balance"] = INITIAL_BALANCE + df_trades["pnl"].cumsum()
    peak = df_trades["balance"].expanding().max()
    drawdown = df_trades["balance"] - peak
    print(f"Max Drawdown:    ${drawdown.min():.2f}")
    print()

    # Trade list
    print("--- Trade List ---")
    for _, t in df_trades.iterrows():
        emoji = "+" if t["pnl"] > 0 else "-"
        print(
            f"  {emoji} {t['type']:4s} {t['open_time']} "
            f"Entry:{t['entry']:.2f} Exit:{t['exit']:.2f} "
            f"PnL:{t['pnl']:+.2f} [{t['result']}]"
        )

    print()
    print("=" * 60)

    return df_trades


if __name__ == "__main__":
    # 3 months backtest
    start = datetime(2026, 1, 1)
    end = datetime(2026, 3, 31)
    run_backtest(start, end)
