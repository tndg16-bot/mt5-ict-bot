"""
OTE 3-Split Backtest - London-NY Overlap Session Filter
H1+M1のまま、ロンドン-NYオーバーラップ時間帯のみトレード
JST 22:00-01:00 = UTC 13:00-16:00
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

NUM_SPLITS = 3
FIB_LEVELS = [0.618, 0.702, 0.786]
BE_TRIGGER_PTS = 0.5

M1_BARS = 50000

# Session filter: London-NY overlap = UTC 13:00-16:00 (JST 22:00-01:00)
# Also include wider London+NY: UTC 07:00-22:00 (JST 16:00-07:00) for comparison run
SESSION_FILTERS = {
    "London-NY Only (22-01 JST)": (13, 16),
    "London+LondonNY (16-01 JST)": (7, 16),
    "London+NY Full (16-07 JST)": (7, 22),
}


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


def run_with_filter(filter_name, utc_start, utc_end, entry_df, upper_df, sym, total_days):
    sub_point_value = (LOT / NUM_SPLITS) * sym.trade_contract_size
    balance = INITIAL_BALANCE
    trades = []
    groups_opened = 0
    direction = 0
    cached_upper_swings = []
    trade_group = TradeGroup()

    total_bars = len(entry_df)

    for i in range(LOOKBACK_UPPER, total_bars):
        bar = entry_df.iloc[i]
        bar_time = bar["time"]
        bar_high = bar["high"]
        bar_low = bar["low"]
        bar_close = bar["close"]
        bar_hour_utc = bar_time.hour

        # Update H1 trend (always, even outside session - we want direction ready)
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

        # === Manage active trade group (always, even outside session) ===
        if trade_group.active:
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
                        continue

                if trade_group.direction > 0:
                    if bar_low <= se.sl:
                        pnl = (se.sl - se.fill_price) * sub_point_value
                        if se.partial_done:
                            pnl *= (1.0 - PARTIAL_CLOSE_PCT)
                        balance += pnl
                        tag = "SL2" if se.be_moved else "SL"
                        trades.append({"time": bar_time, "type": "BUY", "pnl": round(pnl, 2), "result": tag})
                        se.closed = True
                        continue

                    if not se.partial_done and bar_high >= se.tp:
                        partial_pnl = (se.tp - se.fill_price) * sub_point_value * PARTIAL_CLOSE_PCT
                        balance += partial_pnl
                        trades.append({"time": bar_time, "type": "BUY", "pnl": round(partial_pnl, 2), "result": "TP1"})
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
                        trades.append({"time": bar_time, "type": "BUY", "pnl": round(pnl, 2), "result": "TP2"})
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
                        trades.append({"time": bar_time, "type": "SELL", "pnl": round(pnl, 2), "result": tag})
                        se.closed = True
                        continue

                    if not se.partial_done and bar_low <= se.tp:
                        partial_pnl = (se.fill_price - se.tp) * sub_point_value * PARTIAL_CLOSE_PCT
                        balance += partial_pnl
                        trades.append({"time": bar_time, "type": "SELL", "pnl": round(partial_pnl, 2), "result": "TP1"})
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
                        trades.append({"time": bar_time, "type": "SELL", "pnl": round(pnl, 2), "result": "TP2"})
                        se.closed = True
                        continue

                    if not se.be_moved and (se.fill_price - bar_low) >= BE_TRIGGER_PTS:
                        se.sl = se.fill_price
                        se.be_moved = True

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

        # === SESSION FILTER: Only generate new signals during session ===
        if utc_start < utc_end:
            if not (utc_start <= bar_hour_utc < utc_end):
                continue
        else:
            if not (bar_hour_utc >= utc_start or bar_hour_utc < utc_end):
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

    # Results
    if not trades:
        print(f"\n  {filter_name}: No trades!")
        return

    df_t = pd.DataFrame(trades)
    tp1 = df_t[df_t["result"] == "TP1"]
    tp2 = df_t[df_t["result"] == "TP2"]
    sl = df_t[df_t["result"] == "SL"]
    sl2 = df_t[df_t["result"] == "SL2"]
    wins = df_t[df_t["pnl"] > 0]
    losses = df_t[df_t["pnl"] < 0]

    total_wins = wins["pnl"].sum()
    total_losses_val = abs(losses["pnl"].sum()) if len(losses) > 0 else 0
    pf = total_wins / total_losses_val if total_losses_val > 0 else float("inf")

    cum_pnl = df_t["pnl"].cumsum()
    running_bal = INITIAL_BALANCE + cum_pnl
    peak = running_bal.expanding().max()
    dd = running_bal - peak
    max_dd = dd.min()
    max_dd_pct = (max_dd / peak[dd.idxmin()]) * 100 if max_dd < 0 else 0

    total_sl_events = len(sl) + len(sl2)
    be_ratio = len(sl2) / total_sl_events * 100 if total_sl_events > 0 else 0

    return {
        "name": filter_name,
        "groups": groups_opened,
        "groups_per_day": groups_opened / max(total_days, 1),
        "balance": balance,
        "pnl": balance - INITIAL_BALANCE,
        "pf": pf,
        "max_dd": max_dd,
        "max_dd_pct": max_dd_pct,
        "be_ratio": be_ratio,
        "tp1": len(tp1),
        "tp2": len(tp2),
        "sl": len(sl),
        "sl2": len(sl2),
        "events": len(df_t),
    }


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

    upper_rates = mt5.copy_rates_from_pos(SYMBOL, UPPER_TF, 0, 5000)
    if upper_rates is None:
        print("No H1 data")
        mt5.shutdown()
        return
    upper_df = pd.DataFrame(upper_rates)
    upper_df["time"] = pd.to_datetime(upper_df["time"], unit="s")
    print(f"H1 bars: {len(upper_df)}")

    mt5.shutdown()

    print()
    print("=" * 70)
    print("SESSION FILTER COMPARISON (50 days)")
    print("=" * 70)

    results = []
    for fname, (h_start, h_end) in SESSION_FILTERS.items():
        print(f"\nRunning: {fname} (UTC {h_start}:00-{h_end}:00)...")
        r = run_with_filter(fname, h_start, h_end, entry_df, upper_df, sym, total_days)
        if r:
            results.append(r)

    # Comparison table
    print()
    print("=" * 70)
    print("SESSION FILTER RESULTS vs BASELINE (All Sessions)")
    print("=" * 70)
    print(f"{'Filter':<32s} {'Groups':>7s} {'/day':>5s} {'P/L':>10s} {'PF':>6s} {'DD':>10s} {'BE%':>5s}")
    print("-" * 70)
    # Baseline
    print(f"{'Baseline (all sessions, H1)':.<32s} {'386':>7s} {'7.7':>5s} {'$+219.60':>10s} {'2.21':>6s} {'$-40.03':>10s} {'89%':>5s}")
    for r in results:
        pnl_str = f"${r['pnl']:+.2f}"
        dd_str = f"${r['max_dd']:.2f}"
        be_str = f"{r['be_ratio']:.0f}%"
        print(f"{r['name']:.<32s} {r['groups']:>7d} {r['groups_per_day']:>5.1f} {pnl_str:>10s} {r['pf']:>6.2f} {dd_str:>10s} {be_str:>5s}")

    print()
    for r in results:
        print(f"\n--- {r['name']} ---")
        print(f"  Groups: {r['groups']} | Events: {r['events']}")
        print(f"  TP1: {r['tp1']} | TP2: {r['tp2']} | SL: {r['sl']} | SL2(BE): {r['sl2']}")
        print(f"  Balance: ${INITIAL_BALANCE:.2f} -> ${r['balance']:.2f}")


if __name__ == "__main__":
    run()
