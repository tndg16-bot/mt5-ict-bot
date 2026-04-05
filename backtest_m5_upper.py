"""
OTE 3-Split Backtest - M5 Upper + M1 Entry
環境認識をH1→M5に変更してトレード頻度とパフォーマンスを比較
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
    detect_order_blocks, detect_fvg, check_price_at_ob_or_fvg,
    get_bsl_ssl_targets, check_liquidity_swept,
)

SYMBOL = "XAUUSDm"
UPPER_TF = mt5.TIMEFRAME_M5   # ← Changed from H1 to M5
ENTRY_TF = mt5.TIMEFRAME_M1
LOOKBACK_UPPER = 200           # ← More bars for M5 (200*5min = ~16h lookback)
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

NUM_SPLITS = 3
FIB_LEVELS = [0.618, 0.702, 0.786]
BE_TRIGGER_PTS = 0.5

M1_BARS = 50000


@dataclass
class SubEntry:
    level: float
    filled: bool = False
    fill_price: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    tp2: float = 0.0
    be_moved: bool = False
    partial_done: bool = False
    closed: bool = False
    pnl: float = 0.0


@dataclass
class TradeGroup:
    direction: int = 0
    sub_entries: list = field(default_factory=list)
    open_time: object = None
    original_sl: float = 0.0
    original_tp: float = 0.0
    active: bool = False


def calc_ote_levels(sw_high, sw_low, direction):
    rng = sw_high - sw_low
    levels = []
    if direction > 0:
        for fib in FIB_LEVELS:
            levels.append(sw_high - rng * fib)
    else:
        for fib in FIB_LEVELS:
            levels.append(sw_low + rng * fib)
    return levels


def run():
    if not mt5.initialize():
        print(f"MT5 init failed: {mt5.last_error()}")
        return

    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        print(f"Symbol {SYMBOL} not found")
        mt5.shutdown()
        return

    entry_rates = mt5.copy_rates_from_pos(SYMBOL, ENTRY_TF, 0, M1_BARS)
    if entry_rates is None or len(entry_rates) == 0:
        print("No M1 data")
        mt5.shutdown()
        return

    entry_df = pd.DataFrame(entry_rates)
    entry_df["time"] = pd.to_datetime(entry_df["time"], unit="s")
    total_days = (entry_df.iloc[-1]["time"] - entry_df.iloc[0]["time"]).days
    print(f"M1 bars: {len(entry_df)} ({entry_df.iloc[0]['time']} to {entry_df.iloc[-1]['time']}) = {total_days} days")

    upper_rates = mt5.copy_rates_from_pos(SYMBOL, UPPER_TF, 0, 50000)
    if upper_rates is None:
        print("No M5 data")
        mt5.shutdown()
        return
    upper_df = pd.DataFrame(upper_rates)
    upper_df["time"] = pd.to_datetime(upper_df["time"], unit="s")
    print(f"M5 bars: {len(upper_df)} ({upper_df.iloc[0]['time']} to {upper_df.iloc[-1]['time']})")

    sub_point_value = (LOT / NUM_SPLITS) * sym.trade_contract_size

    balance = INITIAL_BALANCE
    trades = []
    groups_opened = 0
    direction = 0
    cached_upper_swings = []
    trade_group = TradeGroup()

    total_bars = len(entry_df)
    progress_step = total_bars // 10

    for i in range(LOOKBACK_UPPER, total_bars):
        bar = entry_df.iloc[i]
        bar_time = bar["time"]
        bar_high = bar["high"]
        bar_low = bar["low"]
        bar_close = bar["close"]

        if i % progress_step == 0:
            pct = i / total_bars * 100
            print(f"  {pct:.0f}% Balance: ${balance:.2f}")

        # Update M5 trend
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

        # === Manage active trade group ===
        if trade_group.active:
            all_closed = True
            for se in trade_group.sub_entries:
                if se.closed:
                    continue
                if not se.filled:
                    if trade_group.direction > 0:
                        if bar_low <= se.level:
                            se.filled = True
                            se.fill_price = se.level
                    else:
                        if bar_high >= se.level:
                            se.filled = True
                            se.fill_price = se.level
                    if not se.filled:
                        all_closed = False
                        continue

                if trade_group.direction > 0:
                    if bar_low <= se.sl:
                        pnl = (se.sl - se.fill_price) * sub_point_value
                        if se.partial_done:
                            pnl *= (1.0 - PARTIAL_CLOSE_PCT)
                        balance += pnl
                        tag = "SL2" if se.be_moved else "SL"
                        trades.append({"time": bar_time, "type": "BUY", "entry": se.fill_price, "exit": se.sl, "pnl": round(pnl, 2), "result": tag})
                        se.closed = True
                        continue

                    if not se.partial_done and bar_high >= se.tp:
                        partial_pnl = (se.tp - se.fill_price) * sub_point_value * PARTIAL_CLOSE_PCT
                        balance += partial_pnl
                        trades.append({"time": bar_time, "type": "BUY", "entry": se.fill_price, "exit": se.tp, "pnl": round(partial_pnl, 2), "result": "TP1"})
                        se.partial_done = True
                        se.sl = se.fill_price
                        se.be_moved = True
                        orig_dist = se.tp - se.fill_price
                        se.tp2 = se.tp + orig_dist * 0.5
                        se.tp = se.tp2
                        continue

                    if se.partial_done and bar_high >= se.tp:
                        pnl = (se.tp - se.fill_price) * sub_point_value * (1.0 - PARTIAL_CLOSE_PCT)
                        balance += pnl
                        trades.append({"time": bar_time, "type": "BUY", "entry": se.fill_price, "exit": se.tp, "pnl": round(pnl, 2), "result": "TP2"})
                        se.closed = True
                        continue

                    if not se.be_moved and (bar_high - se.fill_price) >= BE_TRIGGER_PTS:
                        se.sl = se.fill_price
                        se.be_moved = True

                else:
                    if bar_high >= se.sl:
                        pnl = (se.fill_price - se.sl) * sub_point_value
                        if se.partial_done:
                            pnl *= (1.0 - PARTIAL_CLOSE_PCT)
                        balance += pnl
                        tag = "SL2" if se.be_moved else "SL"
                        trades.append({"time": bar_time, "type": "SELL", "entry": se.fill_price, "exit": se.sl, "pnl": round(pnl, 2), "result": tag})
                        se.closed = True
                        continue

                    if not se.partial_done and bar_low <= se.tp:
                        partial_pnl = (se.fill_price - se.tp) * sub_point_value * PARTIAL_CLOSE_PCT
                        balance += partial_pnl
                        trades.append({"time": bar_time, "type": "SELL", "entry": se.fill_price, "exit": se.tp, "pnl": round(partial_pnl, 2), "result": "TP1"})
                        se.partial_done = True
                        se.sl = se.fill_price
                        se.be_moved = True
                        orig_dist = se.fill_price - se.tp
                        se.tp2 = se.tp - orig_dist * 0.5
                        se.tp = se.tp2
                        continue

                    if se.partial_done and bar_low <= se.tp:
                        pnl = (se.fill_price - se.tp) * sub_point_value * (1.0 - PARTIAL_CLOSE_PCT)
                        balance += pnl
                        trades.append({"time": bar_time, "type": "SELL", "entry": se.fill_price, "exit": se.tp, "pnl": round(pnl, 2), "result": "TP2"})
                        se.closed = True
                        continue

                    if not se.be_moved and (se.fill_price - bar_low) >= BE_TRIGGER_PTS:
                        se.sl = se.fill_price
                        se.be_moved = True

                all_closed = False

            filled_any = any(se.filled for se in trade_group.sub_entries)
            all_filled_closed = all(se.closed for se in trade_group.sub_entries if se.filled)

            if filled_any and all_filled_closed:
                for se in trade_group.sub_entries:
                    if not se.filled:
                        se.closed = True
                trade_group.active = False

            if all(se.closed for se in trade_group.sub_entries):
                trade_group.active = False

            continue

        # === Signal Generation ===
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
        price = bar_close
        prev_bar = entry_df.iloc[i - 1]

        has_wr = check_wick_rejection(window, entry_swings, direction)
        entry_obs = detect_order_blocks(window)
        entry_fvgs = detect_fvg(window)
        at_zone, zone_type = check_price_at_ob_or_fvg(price, entry_obs, entry_fvgs, direction, tolerance=2.0)

        if direction > 0 and price < mid50:
            if REQUIRE_OTE and not check_in_ote_zone(price, sw_high, sw_low, True):
                continue
            effective_ratio = CANDLE_RATIO
            if has_wr: effective_ratio *= 0.7
            if at_zone: effective_ratio *= 0.8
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

            ote_levels = calc_ote_levels(sw_high, sw_low, 1)
            trade_group = TradeGroup(direction=1, open_time=bar_time, original_sl=sl, original_tp=tp, active=True)
            groups_opened += 1
            for lvl in ote_levels:
                se = SubEntry(level=lvl, sl=sl, tp=tp)
                if price <= lvl:
                    se.filled = True
                    se.fill_price = price
                trade_group.sub_entries.append(se)

        elif direction < 0 and price > mid50:
            if REQUIRE_OTE and not check_in_ote_zone(price, sw_high, sw_low, False):
                continue
            effective_ratio = CANDLE_RATIO
            if has_wr: effective_ratio *= 0.7
            if at_zone: effective_ratio *= 0.8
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

            ote_levels = calc_ote_levels(sw_high, sw_low, -1)
            trade_group = TradeGroup(direction=-1, open_time=bar_time, original_sl=sl, original_tp=tp, active=True)
            groups_opened += 1
            for lvl in ote_levels:
                se = SubEntry(level=lvl, sl=sl, tp=tp)
                if price >= lvl:
                    se.filled = True
                    se.fill_price = price
                trade_group.sub_entries.append(se)

    mt5.shutdown()

    if not trades:
        print("\nNo trades executed!")
        return

    df_t = pd.DataFrame(trades)
    tp1 = df_t[df_t["result"] == "TP1"]
    tp2 = df_t[df_t["result"] == "TP2"]
    sl = df_t[df_t["result"] == "SL"]
    sl2 = df_t[df_t["result"] == "SL2"]
    wins = df_t[df_t["pnl"] > 0]
    losses = df_t[df_t["pnl"] < 0]

    print()
    print("=" * 70)
    print(f"M5 UPPER + M1 ENTRY — OTE 3-SPLIT BACKTEST ({total_days} days)")
    print("=" * 70)
    print(f"Period:     {entry_df.iloc[0]['time']} to {entry_df.iloc[-1]['time']}")
    print(f"Balance:    ${INITIAL_BALANCE:.2f} -> ${balance:.2f} ({((balance/INITIAL_BALANCE)-1)*100:+.1f}%)")
    print()
    print(f"--- Trade Groups ---")
    print(f"Total Groups:   {groups_opened}")
    print(f"Avg/day:        {groups_opened/max(total_days,1):.1f} signals/day")
    print()
    print(f"--- Sub-Entry Events ---")
    print(f"Total Events:   {len(df_t)}")
    print(f"TP1:            {len(tp1):>4d}  ${tp1['pnl'].sum():+.2f}")
    print(f"TP2:            {len(tp2):>4d}  ${tp2['pnl'].sum():+.2f}")
    print(f"SL (full):      {len(sl):>4d}  ${sl['pnl'].sum():+.2f}")
    print(f"SL2 (=BE):      {len(sl2):>4d}  ${sl2['pnl'].sum():+.2f}")
    print()

    total_wins = wins["pnl"].sum()
    total_losses_val = abs(losses["pnl"].sum()) if len(losses) > 0 else 0
    pf = total_wins / total_losses_val if total_losses_val > 0 else float("inf")
    print(f"Profit Factor:  {pf:.2f}")
    print(f"Total P/L:      ${df_t['pnl'].sum():+.2f}")
    if len(wins) > 0:
        print(f"Avg Win:        ${wins['pnl'].mean():.2f}")
    if len(losses) > 0:
        print(f"Avg Loss:       ${losses['pnl'].mean():.2f}")

    cum_pnl = df_t["pnl"].cumsum()
    running_bal = INITIAL_BALANCE + cum_pnl
    peak = running_bal.expanding().max()
    dd = running_bal - peak
    max_dd = dd.min()
    max_dd_pct = (max_dd / peak[dd.idxmin()]) * 100 if max_dd < 0 else 0
    print(f"Max Drawdown:   ${max_dd:.2f} ({max_dd_pct:.1f}%)")

    total_sl_events = len(sl) + len(sl2)
    if total_sl_events > 0:
        be_ratio = len(sl2) / total_sl_events * 100
        print(f"BE Rate:        {be_ratio:.0f}% of stop-outs -> zero loss")

    # Weekly
    print()
    print("--- Weekly Breakdown ---")
    df_t["week"] = pd.to_datetime(df_t["time"]).dt.strftime("%Y-W%U")
    for yw, group in df_t.groupby("week"):
        w_pnl = group["pnl"].sum()
        print(f"  {yw}: ${w_pnl:+7.2f}")

    # Session breakdown (JST = UTC+9)
    print()
    print("--- Session Breakdown (JST) ---")
    sessions = {
        "Tokyo     09-16 JST": (0, 7),    # UTC 0-7
        "London    16-22 JST": (7, 13),   # UTC 7-13
        "London-NY 22-01 JST": (13, 16),  # UTC 13-16
        "NY        01-07 JST": (16, 22),  # UTC 16-22
        "Off-hours 07-09 JST": (22, 24),  # UTC 22-24
    }
    df_t["hour_utc"] = pd.to_datetime(df_t["time"]).dt.hour
    for sname, (h_start, h_end) in sessions.items():
        if h_start < h_end:
            mask = (df_t["hour_utc"] >= h_start) & (df_t["hour_utc"] < h_end)
        else:
            mask = (df_t["hour_utc"] >= h_start) | (df_t["hour_utc"] < h_end)
        s_df = df_t[mask]
        s_pnl = s_df["pnl"].sum()
        s_wins = s_df[s_df["pnl"] > 0]["pnl"].sum()
        s_losses = abs(s_df[s_df["pnl"] < 0]["pnl"].sum())
        s_pf = s_wins / s_losses if s_losses > 0 else float("inf")
        print(f"  {sname}: {len(s_df):>4d} events  ${s_pnl:+8.2f}  PF={s_pf:.2f}")

    # Comparison header
    print()
    print("=" * 70)
    print("COMPARISON: H1 Upper vs M5 Upper")
    print("=" * 70)
    print(f"{'Metric':<25s} {'H1 (baseline)':>15s} {'M5 (this)':>15s}")
    print(f"{'-'*25} {'-'*15} {'-'*15}")
    print(f"{'Groups':<25s} {'386':>15s} {f'{groups_opened}':>15s}")
    print(f"{'Groups/day':<25s} {'7.7':>15s} {f'{groups_opened/max(total_days,1):.1f}':>15s}")
    print(f"{'Net P/L':<25s} {'$+219.60':>15s} {f'${balance-INITIAL_BALANCE:+.2f}':>15s}")
    print(f"{'Profit Factor':<25s} {'2.21':>15s} {f'{pf:.2f}':>15s}")
    print(f"{'Max Drawdown':<25s} {'$-40.03':>15s} {f'${max_dd:.2f}':>15s}")
    if total_sl_events > 0:
        print(f"{'BE Rate':<25s} {'89%':>15s} {f'{be_ratio:.0f}%':>15s}")
    print()


if __name__ == "__main__":
    run()
