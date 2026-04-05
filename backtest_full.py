"""
Full Backtest - M1 data, maximum available period (~50 days)
L.01-L.03 + 利確: Full weinkya ICT with Partial Close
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
PARTIAL_CLOSE_PCT = 0.50
TRAIL_AFTER_PARTIAL = True

# Maximum M1 bars (50000 = ~50 days)
M1_BARS = 50000


def run():
    if not mt5.initialize():
        print(f"MT5 init failed: {mt5.last_error()}")
        return

    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        print(f"Symbol {SYMBOL} not found")
        mt5.shutdown()
        return

    # M1 data - maximum available
    entry_rates = mt5.copy_rates_from_pos(SYMBOL, ENTRY_TF, 0, M1_BARS)
    if entry_rates is None or len(entry_rates) == 0:
        print("No M1 data")
        mt5.shutdown()
        return

    entry_df = pd.DataFrame(entry_rates)
    entry_df["time"] = pd.to_datetime(entry_df["time"], unit="s")
    total_days = (entry_df.iloc[-1]["time"] - entry_df.iloc[0]["time"]).days
    print(f"M1 bars: {len(entry_df)} ({entry_df.iloc[0]['time']} to {entry_df.iloc[-1]['time']}) = {total_days} days")

    # H1 data - enough to cover the entire M1 period
    upper_rates = mt5.copy_rates_from_pos(SYMBOL, UPPER_TF, 0, 5000)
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
    cached_upper_swings = []
    partial_closed = False
    remaining_pct = 1.0
    trade_tp2 = 0

    # Track balance history for stats
    balance_history = [INITIAL_BALANCE]

    total_bars = len(entry_df)
    progress_step = total_bars // 10

    for i in range(LOOKBACK_UPPER, total_bars):
        bar = entry_df.iloc[i]
        bar_time = bar["time"]

        # Progress indicator
        if i % progress_step == 0:
            pct = i / total_bars * 100
            print(f"  Progress: {pct:.0f}% ({i}/{total_bars}) Balance: ${balance:.2f}")

        # Update H1 trend
        upper_slice = upper_df[upper_df["time"] <= bar_time].tail(LOOKBACK_UPPER)
        if len(upper_slice) >= 10:
            upper_reset = upper_slice.reset_index(drop=True)
            upper_swings = detect_swings(upper_reset, SWING_PERIOD)
            cached_upper_swings = upper_swings
            trend = detect_bos_and_mss(upper_swings)
            if trend.direction != 0 and trend.mss_level > 0:
                if check_mss_broken(upper_reset, trend.mss_level, trend.direction):
                    direction = 0
                else:
                    direction = trend.direction

        # Check open trade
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
                    balance_history.append(balance)
                elif bar["high"] >= trade_tp and not partial_closed:
                    partial_pnl = (trade_tp - trade_entry) * point_value * PARTIAL_CLOSE_PCT
                    balance += partial_pnl
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "BUY", "entry": trade_entry, "exit": trade_tp, "pnl": round(partial_pnl, 2), "result": "TP1"})
                    partial_closed = True
                    remaining_pct = 1.0 - PARTIAL_CLOSE_PCT
                    if TRAIL_AFTER_PARTIAL:
                        trade_sl = trade_entry
                    orig_dist = trade_tp - trade_entry
                    trade_tp2 = trade_tp + orig_dist * 0.5
                    trade_tp = trade_tp2
                    balance_history.append(balance)
                elif partial_closed and bar["high"] >= trade_tp:
                    pnl = (trade_tp - trade_entry) * point_value * remaining_pct
                    balance += pnl
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "BUY", "entry": trade_entry, "exit": trade_tp, "pnl": round(pnl, 2), "result": "TP2"})
                    in_trade = False
                    partial_closed = False
                    remaining_pct = 1.0
                    balance_history.append(balance)
            else:
                if bar["high"] >= trade_sl:
                    pnl = (trade_entry - trade_sl) * point_value * remaining_pct
                    balance += pnl
                    result_tag = "SL" if not partial_closed else "SL2"
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "SELL", "entry": trade_entry, "exit": trade_sl, "pnl": round(pnl, 2), "result": result_tag})
                    in_trade = False
                    partial_closed = False
                    remaining_pct = 1.0
                    balance_history.append(balance)
                elif bar["low"] <= trade_tp and not partial_closed:
                    partial_pnl = (trade_entry - trade_tp) * point_value * PARTIAL_CLOSE_PCT
                    balance += partial_pnl
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "SELL", "entry": trade_entry, "exit": trade_tp, "pnl": round(partial_pnl, 2), "result": "TP1"})
                    partial_closed = True
                    remaining_pct = 1.0 - PARTIAL_CLOSE_PCT
                    if TRAIL_AFTER_PARTIAL:
                        trade_sl = trade_entry
                    orig_dist = trade_entry - trade_tp
                    trade_tp2 = trade_tp - orig_dist * 0.5
                    trade_tp = trade_tp2
                    balance_history.append(balance)
                elif partial_closed and bar["low"] <= trade_tp:
                    pnl = (trade_entry - trade_tp) * point_value * remaining_pct
                    balance += pnl
                    trades.append({"open_time": trade_time, "close_time": bar_time, "type": "SELL", "entry": trade_entry, "exit": trade_tp, "pnl": round(pnl, 2), "result": "TP2"})
                    in_trade = False
                    partial_closed = False
                    remaining_pct = 1.0
                    balance_history.append(balance)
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

        has_wr = check_wick_rejection(window, entry_swings, direction)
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

    # Categorize results
    tp1_trades = df_trades[df_trades["result"] == "TP1"]
    tp2_trades = df_trades[df_trades["result"] == "TP2"]
    sl_trades = df_trades[df_trades["result"] == "SL"]
    sl2_trades = df_trades[df_trades["result"] == "SL2"]

    wins = df_trades[df_trades["pnl"] > 0]
    losses = df_trades[df_trades["pnl"] < 0]
    breakeven = df_trades[df_trades["pnl"] == 0]

    # Unique trade cycles (TP1+TP2 or TP1+SL2 count as 1 cycle)
    # Count entry events (SL, TP1 are first events of each trade)
    entry_events = df_trades[df_trades["result"].isin(["SL", "TP1"])]
    total_cycles = len(entry_events)

    # Full win = TP1+TP2 pair
    full_wins = len(tp2_trades)
    # Partial win = TP1+SL2 (hit TP1 but SL2=BE on remainder)
    partial_wins = len(sl2_trades)
    # Full loss = SL only
    full_losses = len(sl_trades)

    print()
    print("=" * 70)
    print(f"BACKTEST RESULTS - FULL PERIOD ({total_days} days, M1)")
    print(f"Full weinkya ICT (L.01-L.03 + 利確 Partial Close)")
    print("=" * 70)
    print(f"Period:          {entry_df.iloc[0]['time']} to {entry_df.iloc[-1]['time']}")
    print(f"Initial Balance: ${INITIAL_BALANCE:.2f}")
    print(f"Final Balance:   ${balance:.2f}")
    print(f"Net P/L:         ${balance - INITIAL_BALANCE:.2f}")
    print(f"Return:          {((balance / INITIAL_BALANCE) - 1) * 100:.1f}%")
    print()
    print(f"--- Trade Summary (by cycle) ---")
    print(f"Total Cycles:    {total_cycles}")
    print(f"Full Win (TP2):  {full_wins} ({full_wins/total_cycles*100:.0f}%)" if total_cycles > 0 else "")
    print(f"Partial Win:     {partial_wins} ({partial_wins/total_cycles*100:.0f}%)" if total_cycles > 0 else "")
    print(f"Full Loss (SL):  {full_losses} ({full_losses/total_cycles*100:.0f}%)" if total_cycles > 0 else "")
    print()
    print(f"--- P/L Breakdown ---")
    print(f"Total Events:    {len(df_trades)}")
    print(f"TP1 events:      {len(tp1_trades)} (${tp1_trades['pnl'].sum():.2f})")
    print(f"TP2 events:      {len(tp2_trades)} (${tp2_trades['pnl'].sum():.2f})")
    print(f"SL events:       {len(sl_trades)} (${sl_trades['pnl'].sum():.2f})")
    print(f"SL2 (BE) events: {len(sl2_trades)} (${sl2_trades['pnl'].sum():.2f})")
    print()
    if len(wins) > 0:
        print(f"Avg Win:         ${wins['pnl'].mean():.2f}")
    if len(losses) > 0:
        print(f"Avg Loss:        ${losses['pnl'].mean():.2f}")
    print(f"Total P/L:       ${df_trades['pnl'].sum():.2f}")

    if len(wins) > 0 and len(losses) > 0 and losses["pnl"].sum() != 0:
        pf = abs(wins["pnl"].sum() / losses["pnl"].sum())
        print(f"Profit Factor:   {pf:.2f}")

    # Drawdown analysis
    df_trades["balance"] = INITIAL_BALANCE + df_trades["pnl"].cumsum()
    peak = df_trades["balance"].expanding().max()
    drawdown = df_trades["balance"] - peak
    max_dd = drawdown.min()
    max_dd_pct = (max_dd / peak[drawdown.idxmin()]) * 100 if max_dd < 0 else 0

    print(f"Max Drawdown:    ${max_dd:.2f} ({max_dd_pct:.1f}%)")

    # Monthly breakdown
    print()
    print("--- Monthly Breakdown ---")
    df_trades["month"] = pd.to_datetime(df_trades["close_time"]).dt.to_period("M")
    for month, group in df_trades.groupby("month"):
        month_pnl = group["pnl"].sum()
        month_trades = len(group[group["result"].isin(["SL", "TP1"])])
        month_wins = len(group[group["pnl"] > 0])
        month_losses = len(group[group["pnl"] < 0])
        print(f"  {month}: ${month_pnl:+.2f} ({month_trades} cycles, W:{month_wins} L:{month_losses})")

    # Weekly breakdown
    print()
    print("--- Weekly Breakdown ---")
    df_trades["week"] = pd.to_datetime(df_trades["close_time"]).dt.isocalendar().week.astype(int)
    df_trades["year_week"] = pd.to_datetime(df_trades["close_time"]).dt.strftime("%Y-W%U")
    for yw, group in df_trades.groupby("year_week"):
        week_pnl = group["pnl"].sum()
        week_cycles = len(group[group["result"].isin(["SL", "TP1"])])
        print(f"  {yw}: ${week_pnl:+.2f} ({week_cycles} cycles)")

    # Streak analysis
    print()
    print("--- Streak Analysis ---")
    cycle_results = []
    for _, row in entry_events.iterrows():
        cycle_results.append(1 if row["pnl"] > 0 else -1 if row["pnl"] < 0 else 0)

    # Check TP1 entries - if TP1, it's a win cycle
    for idx, row in df_trades.iterrows():
        if row["result"] == "TP1":
            # Find corresponding entry in cycle_results
            pass

    max_win_streak = max_loss_streak = cur_win = cur_loss = 0
    for r in cycle_results:
        if r > 0:
            cur_win += 1
            cur_loss = 0
        elif r < 0:
            cur_loss += 1
            cur_win = 0
        else:
            cur_win = 0
            cur_loss = 0
        max_win_streak = max(max_win_streak, cur_win)
        max_loss_streak = max(max_loss_streak, cur_loss)

    print(f"Max Win Streak:  {max_win_streak}")
    print(f"Max Loss Streak: {max_loss_streak}")

    # Print last 20 trades
    print()
    print("--- Last 20 Trades ---")
    for _, t in df_trades.tail(20).iterrows():
        emoji = "+" if t["pnl"] > 0 else ("-" if t["pnl"] < 0 else "=")
        print(f"  {emoji} {t['type']:4s} {t['open_time']} Entry:{t['entry']:.2f} Exit:{t['exit']:.2f} PnL:{t['pnl']:+.2f} [{t['result']}]")
    print()


if __name__ == "__main__":
    run()
