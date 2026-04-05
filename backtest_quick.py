"""
Quick Backtest - M1 data from copy_rates_from_pos (latest ~5 days)
L.01: + Wick Rejection / Liquidity Sweep
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
    detect_order_blocks, detect_fvg, check_price_at_ob_or_fvg,
    get_bsl_ssl_targets, check_liquidity_swept,
)

SYMBOL = "XAUUSDm"
UPPER_TF = mt5.TIMEFRAME_H1
ENTRY_TF = mt5.TIMEFRAME_M1
LOOKBACK_UPPER = 100
SWING_PERIOD = 3
SL_BUFFER = 2.0
MAX_SL = 20.0
MIN_RR = 3.0
CANDLE_RATIO = 0.50
REQUIRE_OTE = True
REQUIRE_MSS = True
LOT = 0.01
INITIAL_BALANCE = 100.0
# 利確動画: 分割利確設定
PARTIAL_CLOSE_PCT = 0.50   # 50% close at TP1 (first target)
TRAIL_AFTER_PARTIAL = True  # Trail SL to entry after partial close


def run():
    if not mt5.initialize():
        print(f"MT5 init failed: {mt5.last_error()}")
        return

    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        print(f"Symbol {SYMBOL} not found")
        mt5.shutdown()
        return

    # M1 data (max ~7200 bars = 5 days)
    entry_rates = mt5.copy_rates_from_pos(SYMBOL, ENTRY_TF, 0, 7200)
    if entry_rates is None or len(entry_rates) == 0:
        print("No M1 data")
        mt5.shutdown()
        return

    entry_df = pd.DataFrame(entry_rates)
    entry_df["time"] = pd.to_datetime(entry_df["time"], unit="s")
    print(f"M1 bars: {len(entry_df)} ({entry_df.iloc[0]['time']} to {entry_df.iloc[-1]['time']})")

    # H1 data
    upper_rates = mt5.copy_rates_from_pos(SYMBOL, UPPER_TF, 0, 500)
    if upper_rates is None:
        print("No H1 data")
        mt5.shutdown()
        return

    upper_df = pd.DataFrame(upper_rates)
    upper_df["time"] = pd.to_datetime(upper_df["time"], unit="s")
    print(f"H1 bars: {len(upper_df)} ({upper_df.iloc[0]['time']} to {upper_df.iloc[-1]['time']})")

    # Sim
    balance = INITIAL_BALANCE
    trades = []
    in_trade = False
    trade_entry = trade_sl = trade_tp = trade_dir = 0
    trade_time = None
    direction = 0
    point_value = LOT * sym.trade_contract_size
    cached_upper_swings = []  # L.03: cache for BSL/SSL targets
    # 利確動画: partial close state
    partial_closed = False   # True if TP1 partial already taken
    remaining_pct = 1.0      # Remaining position percentage
    trade_tp2 = 0            # Extended TP after partial

    for i in range(LOOKBACK_UPPER, len(entry_df)):
        bar = entry_df.iloc[i]
        bar_time = bar["time"]

        # Update H1 trend
        upper_slice = upper_df[upper_df["time"] <= bar_time].tail(LOOKBACK_UPPER)
        if len(upper_slice) >= 10:
            upper_reset = upper_slice.reset_index(drop=True)
            upper_swings = detect_swings(upper_reset, SWING_PERIOD)
            cached_upper_swings = upper_swings  # L.03
            trend = detect_bos_and_mss(upper_swings)
            if trend.direction != 0 and trend.mss_level > 0:
                if check_mss_broken(upper_reset, trend.mss_level, trend.direction):
                    direction = 0
                else:
                    direction = trend.direction

        # Check open trade (with partial close logic from 利確動画)
        if in_trade:
            if trade_dir > 0:
                if bar["low"] <= trade_sl:
                    pnl = (trade_sl - trade_entry) * point_value * remaining_pct
                    balance += pnl
                    result_tag = "SL" if not partial_closed else "SL2"
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "BUY", "entry": trade_entry, "exit": trade_sl, "pnl": round(pnl, 2), "result": result_tag})
                    in_trade = False
                    partial_closed = False
                    remaining_pct = 1.0
                elif bar["high"] >= trade_tp and not partial_closed:
                    # TP1 hit: partial close
                    partial_pnl = (trade_tp - trade_entry) * point_value * PARTIAL_CLOSE_PCT
                    balance += partial_pnl
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "BUY", "entry": trade_entry, "exit": trade_tp, "pnl": round(partial_pnl, 2), "result": "TP1"})
                    partial_closed = True
                    remaining_pct = 1.0 - PARTIAL_CLOSE_PCT
                    if TRAIL_AFTER_PARTIAL:
                        trade_sl = trade_entry  # Move SL to breakeven
                    # Set extended TP2 (1.5x original distance)
                    orig_dist = trade_tp - trade_entry
                    trade_tp2 = trade_tp + orig_dist * 0.5
                    trade_tp = trade_tp2  # Update TP to extended target
                elif partial_closed and bar["high"] >= trade_tp:
                    # TP2 hit: close remaining
                    pnl = (trade_tp - trade_entry) * point_value * remaining_pct
                    balance += pnl
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "BUY", "entry": trade_entry, "exit": trade_tp, "pnl": round(pnl, 2), "result": "TP2"})
                    in_trade = False
                    partial_closed = False
                    remaining_pct = 1.0
            else:
                if bar["high"] >= trade_sl:
                    pnl = (trade_entry - trade_sl) * point_value * remaining_pct
                    balance += pnl
                    result_tag = "SL" if not partial_closed else "SL2"
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "SELL", "entry": trade_entry, "exit": trade_sl, "pnl": round(pnl, 2), "result": result_tag})
                    in_trade = False
                    partial_closed = False
                    remaining_pct = 1.0
                elif bar["low"] <= trade_tp and not partial_closed:
                    # TP1 hit: partial close
                    partial_pnl = (trade_entry - trade_tp) * point_value * PARTIAL_CLOSE_PCT
                    balance += partial_pnl
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "SELL", "entry": trade_entry, "exit": trade_tp, "pnl": round(partial_pnl, 2), "result": "TP1"})
                    partial_closed = True
                    remaining_pct = 1.0 - PARTIAL_CLOSE_PCT
                    if TRAIL_AFTER_PARTIAL:
                        trade_sl = trade_entry  # Move SL to breakeven
                    orig_dist = trade_entry - trade_tp
                    trade_tp2 = trade_tp - orig_dist * 0.5
                    trade_tp = trade_tp2
                elif partial_closed and bar["low"] <= trade_tp:
                    pnl = (trade_entry - trade_tp) * point_value * remaining_pct
                    balance += pnl
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "SELL", "entry": trade_entry, "exit": trade_tp, "pnl": round(pnl, 2), "result": "TP2"})
                    in_trade = False
                    partial_closed = False
                    remaining_pct = 1.0
            continue

        if direction == 0:
            continue

        window_start = max(0, i - 60)
        window = entry_df.iloc[window_start:i + 1].reset_index(drop=True)
        if len(window) < 20:
            continue

        entry_swings = detect_swings(window, SWING_PERIOD)
        if len(entry_swings) < 2:
            continue

        if REQUIRE_MSS and not detect_entry_mss(entry_swings, window, direction):
            continue

        sw_high, sw_low = get_recent_swing_range(entry_swings)
        if sw_high <= sw_low:
            continue

        rng = sw_high - sw_low
        mid50 = sw_low + rng * 0.5
        price = bar["close"]
        prev_bar = entry_df.iloc[i - 1]

        # L.01: Wick rejection / liquidity sweep
        has_wr = check_wick_rejection(window, entry_swings, direction)

        # L.02: OB / FVG confluence
        entry_obs = detect_order_blocks(window)
        entry_fvgs = detect_fvg(window)
        at_zone, zone_type = check_price_at_ob_or_fvg(
            price, entry_obs, entry_fvgs, direction, tolerance=2.0
        )

        if direction > 0 and price < mid50:
            if REQUIRE_OTE and not check_in_ote_zone(price, sw_high, sw_low, True):
                continue
            effective_ratio = CANDLE_RATIO
            if has_wr:
                effective_ratio *= 0.7
            if at_zone:
                effective_ratio *= 0.8
            if not check_strong_candle(prev_bar, 1, effective_ratio):
                continue

            sl = sw_low - SL_BUFFER
            risk = price - sl
            if risk <= 0 or risk > MAX_SL:
                continue
            # L.03: BSL target for BUY TP
            bsl_tp, _ = get_bsl_ssl_targets(cached_upper_swings, price, 1)
            tp = bsl_tp if bsl_tp > sw_high else sw_high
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
            if REQUIRE_OTE and not check_in_ote_zone(price, sw_high, sw_low, False):
                continue
            effective_ratio = CANDLE_RATIO
            if has_wr:
                effective_ratio *= 0.7
            if at_zone:
                effective_ratio *= 0.8
            if not check_strong_candle(prev_bar, -1, effective_ratio):
                continue

            sl = sw_high + SL_BUFFER
            risk = sl - price
            if risk <= 0 or risk > MAX_SL:
                continue
            # L.03: SSL target for SELL TP
            ssl_tp, _ = get_bsl_ssl_targets(cached_upper_swings, price, -1)
            tp = ssl_tp if ssl_tp > 0 and ssl_tp < sw_low else sw_low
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

    mt5.shutdown()

    if not trades:
        print("\nNo trades executed!")
        return

    df_trades = pd.DataFrame(trades)
    wins = df_trades[df_trades["pnl"] > 0]
    losses = df_trades[df_trades["pnl"] <= 0]

    print()
    print("=" * 60)
    print("BACKTEST RESULTS (L.01-06+利確: Full weinkya ICT)")
    print("=" * 60)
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

    if len(wins) > 0 and len(losses) > 0 and losses["pnl"].sum() != 0:
        pf = abs(wins["pnl"].sum() / losses["pnl"].sum())
        print(f"Profit Factor:   {pf:.2f}")

    df_trades["balance"] = INITIAL_BALANCE + df_trades["pnl"].cumsum()
    peak = df_trades["balance"].expanding().max()
    drawdown = df_trades["balance"] - peak
    print(f"Max Drawdown:    ${drawdown.min():.2f}")
    print()
    print("--- Trade List ---")
    for _, t in df_trades.iterrows():
        emoji = "+" if t["pnl"] > 0 else "-"
        print(f"  {emoji} {t['type']:4s} {t['open_time']} Entry:{t['entry']:.2f} Exit:{t['exit']:.2f} PnL:{t['pnl']:+.2f} [{t['result']}]")
    print()


if __name__ == "__main__":
    run()
