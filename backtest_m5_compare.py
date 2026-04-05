"""
Phase 0 Comparison: M5 MSS転換フィルター効果測定

3モード比較:
  A: M5フィルターなし (v2.1ベースライン)
  B: M5 MSS転換必須 (厳格版) — check_m5_pullback_complete()
  C: M5フィルターなし + M5情報をタグ付け (分析用)

セッションフィルター: --session で指定可能
"""
import MetaTrader5 as mt5
import pandas as pd
import argparse
import sys
from dataclasses import dataclass, field
from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
    detect_order_blocks, detect_fvg, check_price_at_ob_or_fvg,
    get_bsl_ssl_targets, check_m5_pullback_complete,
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

# Session presets (JST)
SESSION_PRESETS = {
    "all": (0, 24),
    "london": (16, 25),       # 16:00-01:00 JST
    "ny": (22, 31),           # 22:00-07:00 JST
    "london-ny": (22, 25),    # 22:00-01:00 JST
    "london+ny": (16, 31),    # 16:00-07:00 JST
    "tokyo": (9, 15),         # 09:00-15:00 JST
}


@dataclass
class SubEntry:
    level: float
    filled: bool = False
    fill_price: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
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
    m5_status: str = ""  # "aligned" / "mss_break" / "counter"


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


def in_session(bar_time, start_jst, end_jst):
    """Check if bar is within session window (JST)."""
    from datetime import timedelta, timezone
    JST = timezone(timedelta(hours=9))
    t = bar_time.tz_localize("UTC").astimezone(JST) if bar_time.tzinfo is None else bar_time.astimezone(JST)
    hour = t.hour
    if end_jst > 24:
        return hour >= start_jst or hour < (end_jst - 24)
    return start_jst <= hour < end_jst


def run_backtest(entry_df, upper_df, m5_df, sub_point_value, mode="baseline",
                 session_start=0, session_end=24):
    """
    Run one backtest pass.
    mode:
      "baseline" — M5フィルターなし
      "m5_strict" — M5 MSS転換必須
    """
    balance = INITIAL_BALANCE
    trades = []
    direction = 0
    cached_upper_swings = []
    trade_group = TradeGroup()
    total_bars = len(entry_df)

    m5_blocked = 0  # M5フィルターでブロックされた数
    m5_passed = 0   # M5フィルターを通過した数

    for i in range(LOOKBACK_UPPER, total_bars):
        bar = entry_df.iloc[i]
        bar_time = bar["time"]
        bar_high = bar["high"]
        bar_low = bar["low"]
        bar_close = bar["close"]

        # Session filter
        if session_start != 0 or session_end != 24:
            if not in_session(bar_time, session_start, session_end):
                # Still manage open trades
                if trade_group.active:
                    _manage_trade(trade_group, bar, sub_point_value, trades, balance)
                    balance = INITIAL_BALANCE + sum(t["pnl"] for t in trades)
                    if all(se.closed for se in trade_group.sub_entries):
                        trade_group.active = False
                continue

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

        # Manage active trade
        if trade_group.active:
            _manage_trade(trade_group, bar, sub_point_value, trades, balance)
            balance = INITIAL_BALANCE + sum(t["pnl"] for t in trades)
            if all(se.closed for se in trade_group.sub_entries):
                trade_group.active = False
            continue

        if direction == 0:
            continue

        # === M5 Filter ===
        m5_status = "no_data"
        if mode == "m5_strict":
            m5_slice = m5_df[m5_df["time"] <= bar_time].tail(60)
            if len(m5_slice) >= 20:
                m5_reset = m5_slice.reset_index(drop=True)
                if not check_m5_pullback_complete(m5_reset, direction, SWING_PERIOD):
                    m5_blocked += 1
                    continue
                else:
                    m5_passed += 1
                    m5_status = "passed"
        elif mode == "baseline":
            # Baselineでもm5情報を記録（分析用）
            m5_slice = m5_df[m5_df["time"] <= bar_time].tail(60)
            if len(m5_slice) >= 20:
                m5_reset = m5_slice.reset_index(drop=True)
                if check_m5_pullback_complete(m5_reset, direction, SWING_PERIOD):
                    m5_status = "would_pass"
                else:
                    m5_status = "would_block"

        # === Signal Generation ===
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
            price, entry_obs, entry_fvgs, direction, tolerance=2.0,
            min_ob_quality=1.5, use_breaker_obs=False,
        )

        signal_opened = False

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

            bsl_int, _ = get_bsl_ssl_targets(cached_upper_swings, price, 1)
            tp = bsl_int if bsl_int > sw_high else sw_high
            reward = tp - price
            rr = reward / risk
            if rr < MIN_RR:
                tp = price + risk * (MIN_RR + 0.5)

            ote_levels = calc_ote_levels(sw_high, sw_low, 1)
            trade_group = TradeGroup(
                direction=1, open_time=bar_time,
                original_sl=sl, original_tp=tp,
                active=True, m5_status=m5_status,
            )
            for lvl in ote_levels:
                se = SubEntry(level=lvl, sl=sl, tp=tp)
                if price <= lvl:
                    se.filled = True
                    se.fill_price = price
                trade_group.sub_entries.append(se)
            signal_opened = True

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

            ssl_int, _ = get_bsl_ssl_targets(cached_upper_swings, price, -1)
            tp = ssl_int if ssl_int > 0 and ssl_int < sw_low else sw_low
            reward = price - tp
            rr = reward / risk
            if rr < MIN_RR:
                tp = price - risk * (MIN_RR + 0.5)

            ote_levels = calc_ote_levels(sw_high, sw_low, -1)
            trade_group = TradeGroup(
                direction=-1, open_time=bar_time,
                original_sl=sl, original_tp=tp,
                active=True, m5_status=m5_status,
            )
            for lvl in ote_levels:
                se = SubEntry(level=lvl, sl=sl, tp=tp)
                if price >= lvl:
                    se.filled = True
                    se.fill_price = price
                trade_group.sub_entries.append(se)
            signal_opened = True

    # Summarize
    return {
        "mode": mode,
        "trades": trades,
        "balance": INITIAL_BALANCE + sum(t["pnl"] for t in trades),
        "m5_blocked": m5_blocked,
        "m5_passed": m5_passed,
    }


def _manage_trade(tg, bar, sub_pv, trades, balance):
    """Manage an active trade group for one bar."""
    bar_high = bar["high"]
    bar_low = bar["low"]
    bar_time = bar["time"]

    for se in tg.sub_entries:
        if se.closed:
            continue
        if not se.filled:
            if tg.direction > 0:
                if bar_low <= se.level:
                    se.filled = True
                    se.fill_price = se.level
            else:
                if bar_high >= se.level:
                    se.filled = True
                    se.fill_price = se.level
            if not se.filled:
                continue

        if tg.direction > 0:
            if bar_low <= se.sl:
                pnl = (se.sl - se.fill_price) * sub_pv
                if se.partial_done:
                    pnl *= (1.0 - PARTIAL_CLOSE_PCT)
                tag = "SL2" if se.be_moved else "SL"
                trades.append({"time": bar_time, "type": "BUY", "entry": se.fill_price,
                               "exit": se.sl, "pnl": round(pnl, 2), "result": tag,
                               "m5": tg.m5_status})
                se.closed = True
                continue
            if not se.partial_done and bar_high >= se.tp:
                pnl = (se.tp - se.fill_price) * sub_pv * PARTIAL_CLOSE_PCT
                trades.append({"time": bar_time, "type": "BUY", "entry": se.fill_price,
                               "exit": se.tp, "pnl": round(pnl, 2), "result": "TP1",
                               "m5": tg.m5_status})
                se.partial_done = True
                se.sl = se.fill_price
                se.be_moved = True
                orig_dist = se.tp - se.fill_price
                se.tp = se.tp + orig_dist * 0.5
                continue
            if se.partial_done and bar_high >= se.tp:
                pnl = (se.tp - se.fill_price) * sub_pv * (1.0 - PARTIAL_CLOSE_PCT)
                trades.append({"time": bar_time, "type": "BUY", "entry": se.fill_price,
                               "exit": se.tp, "pnl": round(pnl, 2), "result": "TP2",
                               "m5": tg.m5_status})
                se.closed = True
                continue
            if not se.be_moved and (bar_high - se.fill_price) >= BE_TRIGGER_PTS:
                se.sl = se.fill_price
                se.be_moved = True
        else:
            if bar_high >= se.sl:
                pnl = (se.fill_price - se.sl) * sub_pv
                if se.partial_done:
                    pnl *= (1.0 - PARTIAL_CLOSE_PCT)
                tag = "SL2" if se.be_moved else "SL"
                trades.append({"time": bar_time, "type": "SELL", "entry": se.fill_price,
                               "exit": se.sl, "pnl": round(pnl, 2), "result": tag,
                               "m5": tg.m5_status})
                se.closed = True
                continue
            if not se.partial_done and bar_low <= se.tp:
                pnl = (se.fill_price - se.tp) * sub_pv * PARTIAL_CLOSE_PCT
                trades.append({"time": bar_time, "type": "SELL", "entry": se.fill_price,
                               "exit": se.tp, "pnl": round(pnl, 2), "result": "TP1",
                               "m5": tg.m5_status})
                se.partial_done = True
                se.sl = se.fill_price
                se.be_moved = True
                orig_dist = se.fill_price - se.tp
                se.tp = se.tp - orig_dist * 0.5
                continue
            if se.partial_done and bar_low <= se.tp:
                pnl = (se.fill_price - se.tp) * sub_pv * (1.0 - PARTIAL_CLOSE_PCT)
                trades.append({"time": bar_time, "type": "SELL", "entry": se.fill_price,
                               "exit": se.tp, "pnl": round(pnl, 2), "result": "TP2",
                               "m5": tg.m5_status})
                se.closed = True
                continue
            if not se.be_moved and (se.fill_price - bar_low) >= BE_TRIGGER_PTS:
                se.sl = se.fill_price
                se.be_moved = True


def print_stats(result, total_days):
    """Print formatted stats for one backtest mode."""
    trades = result["trades"]
    balance = result["balance"]
    mode = result["mode"]

    if not trades:
        print(f"\n  [{mode}] No trades!")
        return {}

    df_t = pd.DataFrame(trades)
    tp1 = df_t[df_t["result"] == "TP1"]
    tp2 = df_t[df_t["result"] == "TP2"]
    sl = df_t[df_t["result"] == "SL"]
    sl2 = df_t[df_t["result"] == "SL2"]
    wins = df_t[df_t["pnl"] > 0]
    losses = df_t[df_t["pnl"] < 0]

    total_wins = wins["pnl"].sum() if len(wins) > 0 else 0
    total_losses = abs(losses["pnl"].sum()) if len(losses) > 0 else 0
    pf = total_wins / total_losses if total_losses > 0 else float("inf")
    net = balance - INITIAL_BALANCE

    cum_pnl = df_t["pnl"].cumsum()
    running_bal = INITIAL_BALANCE + cum_pnl
    peak = running_bal.expanding().max()
    dd = running_bal - peak
    max_dd = dd.min()

    total_sl_events = len(sl) + len(sl2)
    be_ratio = len(sl2) / total_sl_events * 100 if total_sl_events > 0 else 0

    # Trade count (groups, not sub-entries)
    trade_groups = len(df_t[df_t["result"].isin(["TP1", "SL"])].groupby(
        df_t["time"].dt.floor("1h")
    )) if len(df_t) > 0 else 0

    winrate = len(wins) / len(df_t) * 100 if len(df_t) > 0 else 0
    avg_rr = (wins["pnl"].mean() / abs(losses["pnl"].mean())) if len(wins) > 0 and len(losses) > 0 else 0

    stats = {
        "mode": mode,
        "net": net,
        "pf": pf,
        "max_dd": max_dd,
        "be_ratio": be_ratio,
        "events": len(df_t),
        "tp1": len(tp1),
        "tp2": len(tp2),
        "sl": len(sl),
        "sl2": len(sl2),
        "winrate": winrate,
        "avg_rr": avg_rr,
        "m5_blocked": result.get("m5_blocked", 0),
        "m5_passed": result.get("m5_passed", 0),
    }

    mode_name = {
        "baseline": "A: Baseline (M5フィルターなし)",
        "m5_strict": "B: M5 MSS転換必須 (厳格版)",
    }.get(mode, mode)

    print(f"\n{'='*60}")
    print(f"  {mode_name}")
    print(f"{'='*60}")
    print(f"  Net P/L:       ${net:+.2f}")
    print(f"  Profit Factor: {pf:.2f}")
    print(f"  Max Drawdown:  ${max_dd:.2f}")
    print(f"  Events:        {len(df_t)} (TP1:{len(tp1)} TP2:{len(tp2)} SL:{len(sl)} SL2/BE:{len(sl2)})")
    print(f"  Win Rate:      {winrate:.1f}%")
    print(f"  BE Rate:       {be_ratio:.0f}%")
    if result.get("m5_blocked", 0) > 0:
        print(f"  M5 Blocked:    {result['m5_blocked']} signals")
        print(f"  M5 Passed:     {result['m5_passed']} signals")

    # M5 status breakdown (for baseline mode)
    if "m5" in df_t.columns and mode == "baseline":
        print(f"\n  --- M5 Status Breakdown (Baseline) ---")
        for status, group in df_t.groupby("m5"):
            g_wins = group[group["pnl"] > 0]["pnl"].sum()
            g_losses = abs(group[group["pnl"] < 0]["pnl"].sum())
            g_pf = g_wins / g_losses if g_losses > 0 else float("inf")
            g_net = group["pnl"].sum()
            print(f"    {status:>12s}: {len(group):>3d} events, ${g_net:+.2f}, PF {g_pf:.2f}")

    return stats


def main():
    parser = argparse.ArgumentParser(description="Phase 0: M5 Filter Comparison Backtest")
    parser.add_argument("--days", type=int, default=50)
    parser.add_argument("--session", type=str, default="all",
                       choices=list(SESSION_PRESETS.keys()))
    args = parser.parse_args()

    if not mt5.initialize():
        print(f"MT5 init failed: {mt5.last_error()}")
        return

    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        print(f"Symbol {SYMBOL} not found")
        mt5.shutdown()
        return

    bars_needed = args.days * 1440  # M1 bars per day
    entry_rates = mt5.copy_rates_from_pos(SYMBOL, ENTRY_TF, 0, bars_needed)
    if entry_rates is None or len(entry_rates) == 0:
        print("No M1 data")
        mt5.shutdown()
        return

    entry_df = pd.DataFrame(entry_rates)
    entry_df["time"] = pd.to_datetime(entry_df["time"], unit="s")
    total_days = (entry_df.iloc[-1]["time"] - entry_df.iloc[0]["time"]).days

    upper_rates = mt5.copy_rates_from_pos(SYMBOL, UPPER_TF, 0, 5000)
    if upper_rates is None:
        print("No H1 data")
        mt5.shutdown()
        return
    upper_df = pd.DataFrame(upper_rates)
    upper_df["time"] = pd.to_datetime(upper_df["time"], unit="s")

    # Resample M1 → M5
    m5_df = entry_df.set_index("time").resample("5min").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "tick_volume": "sum",
    }).dropna().reset_index()

    sub_pv = (LOT / NUM_SPLITS) * sym.trade_contract_size

    session_start, session_end = SESSION_PRESETS[args.session]

    print(f"Phase 0 Comparison: M5 MSS転換フィルター")
    print(f"Period: {entry_df.iloc[0]['time']} to {entry_df.iloc[-1]['time']} ({total_days} days)")
    print(f"Session: {args.session} (JST {session_start}:00-{session_end % 24}:00)")
    print(f"M1: {len(entry_df)} bars, H1: {len(upper_df)} bars, M5: {len(m5_df)} bars")
    print(f"Settings: LOT={LOT}, MIN_RR={MIN_RR}, BE_TRIGGER={BE_TRIGGER_PTS}pt")

    mt5.shutdown()

    # Run both modes
    print("\n--- Running A: Baseline (M5フィルターなし) ---")
    result_a = run_backtest(entry_df, upper_df, m5_df, sub_pv,
                            mode="baseline",
                            session_start=session_start, session_end=session_end)

    print("--- Running B: M5 MSS転換必須 (厳格版) ---")
    result_b = run_backtest(entry_df, upper_df, m5_df, sub_pv,
                            mode="m5_strict",
                            session_start=session_start, session_end=session_end)

    # Print results
    stats_a = print_stats(result_a, total_days)
    stats_b = print_stats(result_b, total_days)

    # Comparison table
    print(f"\n{'='*70}")
    print(f"  COMPARISON TABLE")
    print(f"{'='*70}")
    print(f"  {'Metric':<20s} {'A: Baseline':>15s} {'B: M5 MSS':>15s} {'Diff':>12s}")
    print(f"  {'-'*20} {'-'*15} {'-'*15} {'-'*12}")

    if stats_a and stats_b:
        metrics = [
            ("Net P/L", "net", "$", ".2f"),
            ("Profit Factor", "pf", "", ".2f"),
            ("Max Drawdown", "max_dd", "$", ".2f"),
            ("Events", "events", "", "d"),
            ("Win Rate", "winrate", "", ".1f"),
            ("BE Rate", "be_ratio", "", ".0f"),
        ]
        for label, key, prefix, fmt in metrics:
            a_val = stats_a.get(key, 0)
            b_val = stats_b.get(key, 0)
            diff = b_val - a_val
            a_str = f"{prefix}{a_val:{fmt}}"
            b_str = f"{prefix}{b_val:{fmt}}"
            diff_str = f"{'+' if diff > 0 else ''}{diff:{fmt}}"
            print(f"  {label:<20s} {a_str:>15s} {b_str:>15s} {diff_str:>12s}")

    print()


if __name__ == "__main__":
    main()
