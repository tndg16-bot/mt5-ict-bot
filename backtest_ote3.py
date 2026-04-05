"""
OTE 3-Split Entry Backtest
- OTE zone (0.618-0.786) を3分割してエントリー
- 少しでもプラスになったら即BEにSL移動
- Partial Close (TP1: 50%, TP2: 1.5x延長) も適用

Entry Levels (BUY example):
  E1 = 0.618 retracement (浅い = 最初に約定)
  E2 = 0.702 retracement (中間)
  E3 = 0.786 retracement (深い = 最良価格)

SL: 全サブエントリー共通 (swing low - buffer)
TP: 全サブエントリー共通 (BSL/SSL target)
BE: 各サブエントリーが +0.5pt以上で即BEに移動
"""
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
    check_m5_pullback_complete,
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

# OTE 3-Split Config
NUM_SPLITS = 3
FIB_LEVELS = [0.618, 0.702, 0.786]  # 3 entry points across OTE
BE_TRIGGER_PTS = 0.5  # Move SL to BE when +0.5 points in profit

# Data
M1_BARS = 50000  # ~50 days


@dataclass
class SubEntry:
    """One of the 3 split entries."""
    level: float        # Entry price level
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
    """Group of 3 split entries."""
    direction: int = 0  # +1 BUY, -1 SELL
    sub_entries: list = field(default_factory=list)
    open_time: object = None
    original_sl: float = 0.0
    original_tp: float = 0.0
    active: bool = False


def calc_ote_levels(sw_high: float, sw_low: float, direction: int) -> list[float]:
    """Calculate 3 entry levels across OTE zone."""
    rng = sw_high - sw_low
    levels = []
    if direction > 0:  # BUY: OTE is discount zone (retracement from high)
        for fib in FIB_LEVELS:
            levels.append(sw_high - rng * fib)
    else:  # SELL: OTE is premium zone (retracement from low)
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

    upper_rates = mt5.copy_rates_from_pos(SYMBOL, UPPER_TF, 0, 5000)
    if upper_rates is None:
        print("No H1 data")
        mt5.shutdown()
        return
    upper_df = pd.DataFrame(upper_rates)
    upper_df["time"] = pd.to_datetime(upper_df["time"], unit="s")
    print(f"H1 bars: {len(upper_df)} ({upper_df.iloc[0]['time']} to {upper_df.iloc[-1]['time']})")

    # L.05/L.06: Resample M1 → M5 for mid TF alignment check
    m5_df = entry_df.set_index("time").resample("5min").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "tick_volume": "sum",
    }).dropna().reset_index()
    print(f"M5 bars: {len(m5_df)} (resampled from M1)")

    # Point value per sub-entry (1/3 of full lot)
    sub_point_value = (LOT / NUM_SPLITS) * sym.trade_contract_size
    full_point_value = LOT * sym.trade_contract_size

    balance = INITIAL_BALANCE
    trades = []  # Individual sub-entry results
    trade_cycles = []  # Trade group summaries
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

        # === Manage active trade group ===
        if trade_group.active:
            all_closed = True
            for se in trade_group.sub_entries:
                if se.closed:
                    continue
                if not se.filled:
                    # Check if this pending level gets filled
                    if trade_group.direction > 0:  # BUY: fills when price drops to level
                        if bar_low <= se.level:
                            se.filled = True
                            se.fill_price = se.level
                    else:  # SELL: fills when price rises to level
                        if bar_high >= se.level:
                            se.filled = True
                            se.fill_price = se.level
                    if not se.filled:
                        all_closed = False
                        continue

                # --- Filled position management ---

                if trade_group.direction > 0:  # BUY
                    # Check SL first
                    if bar_low <= se.sl:
                        pnl = (se.sl - se.fill_price) * sub_point_value
                        if se.partial_done:
                            pnl *= (1.0 - PARTIAL_CLOSE_PCT)
                        balance += pnl
                        tag = "SL2" if se.be_moved else "SL"
                        trades.append({
                            "time": bar_time, "type": "BUY",
                            "entry": se.fill_price, "exit": se.sl,
                            "pnl": round(pnl, 2), "result": tag,
                            "sub": True
                        })
                        se.closed = True
                        continue

                    # Check TP1 (partial close)
                    if not se.partial_done and bar_high >= se.tp:
                        partial_pnl = (se.tp - se.fill_price) * sub_point_value * PARTIAL_CLOSE_PCT
                        balance += partial_pnl
                        trades.append({
                            "time": bar_time, "type": "BUY",
                            "entry": se.fill_price, "exit": se.tp,
                            "pnl": round(partial_pnl, 2), "result": "TP1",
                            "sub": True
                        })
                        se.partial_done = True
                        # Move SL to BE for remaining
                        se.sl = se.fill_price
                        se.be_moved = True
                        # Set TP2
                        orig_dist = se.tp - se.fill_price
                        se.tp2 = se.tp + orig_dist * 0.5
                        se.tp = se.tp2
                        continue

                    # Check TP2 (after partial)
                    if se.partial_done and bar_high >= se.tp:
                        pnl = (se.tp - se.fill_price) * sub_point_value * (1.0 - PARTIAL_CLOSE_PCT)
                        balance += pnl
                        trades.append({
                            "time": bar_time, "type": "BUY",
                            "entry": se.fill_price, "exit": se.tp,
                            "pnl": round(pnl, 2), "result": "TP2",
                            "sub": True
                        })
                        se.closed = True
                        continue

                    # Aggressive BE: move SL to entry if even slightly in profit
                    if not se.be_moved and (bar_high - se.fill_price) >= BE_TRIGGER_PTS:
                        se.sl = se.fill_price
                        se.be_moved = True

                else:  # SELL
                    # Check SL
                    if bar_high >= se.sl:
                        pnl = (se.fill_price - se.sl) * sub_point_value
                        if se.partial_done:
                            pnl *= (1.0 - PARTIAL_CLOSE_PCT)
                        balance += pnl
                        tag = "SL2" if se.be_moved else "SL"
                        trades.append({
                            "time": bar_time, "type": "SELL",
                            "entry": se.fill_price, "exit": se.sl,
                            "pnl": round(pnl, 2), "result": tag,
                            "sub": True
                        })
                        se.closed = True
                        continue

                    # Check TP1
                    if not se.partial_done and bar_low <= se.tp:
                        partial_pnl = (se.fill_price - se.tp) * sub_point_value * PARTIAL_CLOSE_PCT
                        balance += partial_pnl
                        trades.append({
                            "time": bar_time, "type": "SELL",
                            "entry": se.fill_price, "exit": se.tp,
                            "pnl": round(partial_pnl, 2), "result": "TP1",
                            "sub": True
                        })
                        se.partial_done = True
                        se.sl = se.fill_price
                        se.be_moved = True
                        orig_dist = se.fill_price - se.tp
                        se.tp2 = se.tp - orig_dist * 0.5
                        se.tp = se.tp2
                        continue

                    # Check TP2
                    if se.partial_done and bar_low <= se.tp:
                        pnl = (se.fill_price - se.tp) * sub_point_value * (1.0 - PARTIAL_CLOSE_PCT)
                        balance += pnl
                        trades.append({
                            "time": bar_time, "type": "SELL",
                            "entry": se.fill_price, "exit": se.tp,
                            "pnl": round(pnl, 2), "result": "TP2",
                            "sub": True
                        })
                        se.closed = True
                        continue

                    # Aggressive BE
                    if not se.be_moved and (se.fill_price - bar_low) >= BE_TRIGGER_PTS:
                        se.sl = se.fill_price
                        se.be_moved = True

                all_closed = False

            # Check if all sub-entries are closed or expired (unfilled ones after 60 bars)
            filled_any = any(se.filled for se in trade_group.sub_entries)
            all_filled_closed = all(se.closed for se in trade_group.sub_entries if se.filled)
            unfilled_count = sum(1 for se in trade_group.sub_entries if not se.filled and not se.closed)

            if filled_any and all_filled_closed:
                # Cancel remaining unfilled entries
                for se in trade_group.sub_entries:
                    if not se.filled:
                        se.closed = True
                trade_group.active = False

                # Summarize this cycle
                cycle_pnl = sum(t["pnl"] for t in trades if t.get("_cycle_id") == id(trade_group))
                trade_cycles.append({
                    "time": trade_group.open_time,
                    "direction": trade_group.direction,
                    "entries_filled": sum(1 for se in trade_group.sub_entries if se.filled),
                    "pnl": cycle_pnl
                })

            # Timeout: cancel unfilled after 120 bars (~2 hours on M1)
            elif unfilled_count > 0:
                bars_since_open = i - (trade_group.sub_entries[0].level if hasattr(trade_group, '_open_bar') else i)
                # Simple timeout: if first entry was 120+ bars ago
                pass  # Let them stay pending until all filled close or SL hits

            # If ALL (including unfilled) are done
            if all(se.closed for se in trade_group.sub_entries):
                trade_group.active = False

            continue  # Don't open new trades while active

        # === Signal Generation ===
        if direction == 0:
            continue

        # L.05/L.06: M5 mid TF alignment check
        m5_slice = m5_df[m5_df["time"] <= bar_time].tail(60)
        if len(m5_slice) >= 20:
            m5_reset = m5_slice.reset_index(drop=True)
            if not check_m5_pullback_complete(m5_reset, direction, SWING_PERIOD):
                continue  # M5 counter-trend → skip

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

            bsl_internal, bsl_external = get_bsl_ssl_targets(cached_upper_swings, price, 1)
            tp = bsl_internal if bsl_internal > sw_high else sw_high
            reward = tp - price
            rr = reward / risk
            if rr < MIN_RR:
                tp = price + risk * (MIN_RR + 0.5)

            # Create 3 split entries
            ote_levels = calc_ote_levels(sw_high, sw_low, 1)
            trade_group = TradeGroup(
                direction=1,
                open_time=bar_time,
                original_sl=sl,
                original_tp=tp,
                active=True,
            )
            for lvl in ote_levels:
                se = SubEntry(level=lvl, sl=sl, tp=tp)
                # If current price is already at or below this level, fill immediately
                if price <= lvl:
                    se.filled = True
                    se.fill_price = price  # Fill at current price (better or equal)
                trade_group.sub_entries.append(se)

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

            ssl_internal, ssl_external = get_bsl_ssl_targets(cached_upper_swings, price, -1)
            tp = ssl_internal if ssl_internal > 0 and ssl_internal < sw_low else sw_low
            reward = price - tp
            rr = reward / risk
            if rr < MIN_RR:
                tp = price - risk * (MIN_RR + 0.5)

            ote_levels = calc_ote_levels(sw_high, sw_low, -1)
            trade_group = TradeGroup(
                direction=-1,
                open_time=bar_time,
                original_sl=sl,
                original_tp=tp,
                active=True,
            )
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

    # Stats
    tp1 = df_t[df_t["result"] == "TP1"]
    tp2 = df_t[df_t["result"] == "TP2"]
    sl = df_t[df_t["result"] == "SL"]
    sl2 = df_t[df_t["result"] == "SL2"]
    wins = df_t[df_t["pnl"] > 0]
    losses = df_t[df_t["pnl"] < 0]
    be_trades = df_t[df_t["pnl"] == 0]

    print()
    print("=" * 70)
    print(f"OTE 3-SPLIT ENTRY BACKTEST ({total_days} days, M1)")
    print(f"Full weinkya ICT + 3-Split OTE + Aggressive BE ({BE_TRIGGER_PTS}pt)")
    print("=" * 70)
    print(f"Period:          {entry_df.iloc[0]['time']} to {entry_df.iloc[-1]['time']}")
    print(f"Initial Balance: ${INITIAL_BALANCE:.2f}")
    print(f"Final Balance:   ${balance:.2f}")
    print(f"Net P/L:         ${balance - INITIAL_BALANCE:+.2f}")
    print(f"Return:          {((balance / INITIAL_BALANCE) - 1) * 100:.1f}%")
    print()
    print(f"--- Event Breakdown ---")
    print(f"Total Events:    {len(df_t)}")
    print(f"TP1 (partial):   {len(tp1):>4d}  ${tp1['pnl'].sum():+.2f}")
    print(f"TP2 (full):      {len(tp2):>4d}  ${tp2['pnl'].sum():+.2f}")
    print(f"SL (full loss):  {len(sl):>4d}  ${sl['pnl'].sum():+.2f}")
    print(f"SL2 (=BE):       {len(sl2):>4d}  ${sl2['pnl'].sum():+.2f}")
    print(f"Breakeven ($0):  {len(be_trades):>4d}")
    print()
    if len(wins) > 0:
        print(f"Avg Win:         ${wins['pnl'].mean():.2f}")
    if len(losses) > 0:
        print(f"Avg Loss:        ${losses['pnl'].mean():.2f}")

    total_pnl = df_t["pnl"].sum()
    total_wins = wins["pnl"].sum()
    total_losses = abs(losses["pnl"].sum()) if len(losses) > 0 else 0
    pf = total_wins / total_losses if total_losses > 0 else float("inf")
    print(f"Total P/L:       ${total_pnl:+.2f}")
    print(f"Profit Factor:   {pf:.2f}")

    # Drawdown
    cum_pnl = df_t["pnl"].cumsum()
    running_bal = INITIAL_BALANCE + cum_pnl
    peak = running_bal.expanding().max()
    dd = running_bal - peak
    max_dd = dd.min()
    max_dd_pct = (max_dd / peak[dd.idxmin()]) * 100 if max_dd < 0 else 0
    print(f"Max Drawdown:    ${max_dd:.2f} ({max_dd_pct:.1f}%)")

    # Compare: how many sub-entries filled per signal?
    fill_counts = [0, 0, 0, 0]  # 0, 1, 2, 3 fills
    # This would need cycle tracking - skip for now

    # Weekly
    print()
    print("--- Weekly Breakdown ---")
    df_t["week"] = pd.to_datetime(df_t["time"]).dt.strftime("%Y-W%U")
    for yw, group in df_t.groupby("week"):
        w_pnl = group["pnl"].sum()
        w_sl = len(group[group["result"] == "SL"])
        w_sl2 = len(group[group["result"] == "SL2"])
        w_tp1 = len(group[group["result"] == "TP1"])
        w_tp2 = len(group[group["result"] == "TP2"])
        print(f"  {yw}: ${w_pnl:+7.2f}  (SL:{w_sl} SL2:{w_sl2} TP1:{w_tp1} TP2:{w_tp2})")

    # SL2 (BE) ratio - key metric for this strategy
    total_sl_events = len(sl) + len(sl2)
    if total_sl_events > 0:
        be_ratio = len(sl2) / total_sl_events * 100
        print(f"\n--- Key Metric: BE Success Rate ---")
        print(f"SL events total: {total_sl_events}")
        print(f"SL2 (=BE):       {len(sl2)} ({be_ratio:.0f}%)")
        print(f"SL (full loss):  {len(sl)} ({100-be_ratio:.0f}%)")
        print(f"→ {be_ratio:.0f}% of stop-outs were at breakeven (zero loss)")

    # Show last 30 events
    print()
    print("--- Last 30 Events ---")
    for _, t in df_t.tail(30).iterrows():
        emoji = "+" if t["pnl"] > 0 else ("-" if t["pnl"] < 0 else "=")
        print(f"  {emoji} {t['type']:4s} {t['time']} E:{t['entry']:.2f} X:{t['exit']:.2f} {t['pnl']:+.2f} [{t['result']}]")

    # === COMPARISON vs single entry ===
    print()
    print("=" * 70)
    print("COMPARISON: OTE 3-Split vs Single Entry (previous backtest)")
    print("=" * 70)
    print(f"{'Metric':<25s} {'Single Entry':>15s} {'OTE 3-Split':>15s}")
    print(f"{'-'*25} {'-'*15} {'-'*15}")
    print(f"{'Net P/L':<25s} {'$+44.72':>15s} {'$'+f'{balance-INITIAL_BALANCE:+.2f}':>14s}")
    print(f"{'Profit Factor':<25s} {'1.04':>15s} {f'{pf:.2f}':>15s}")
    print(f"{'Max Drawdown':<25s} {'$-267.14':>15s} {'$'+f'{max_dd:.2f}':>14s}")
    print(f"{'SL2 (BE) rate':<25s} {'6%':>15s} {f'{be_ratio:.0f}%':>15s}")
    print()


if __name__ == "__main__":
    run()
