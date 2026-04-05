"""
ICT BOT v3 Phase別バックテスト

Phase 0: M5 MSS転換フィルター（採用済み）
Phase 1: コンフルエンススコア（動的RR）
Phase 2: LL-LL-LH Breakパターン
Phase 3: FVG ATRフィルター
Phase 4: BOS Count（Phase 1に内包）
Phase 5: 急落クールダウン

累積的に有効化: 各Phaseは前のPhaseに積み重ねる
"""
import MetaTrader5 as mt5
import pandas as pd
import argparse
from dataclasses import dataclass, field
from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
    detect_order_blocks, detect_fvg, check_price_at_ob_or_fvg,
    get_bsl_ssl_targets, check_m5_pullback_complete,
    detect_ll_ll_lh_break, check_sharp_move_cooldown,
    calc_confluence_score, score_to_min_rr, check_liquidity_swept,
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

LOT = 0.01
INITIAL_BALANCE = 100.0
PARTIAL_CLOSE_PCT = 0.50
NUM_SPLITS = 3
FIB_LEVELS = [0.618, 0.702, 0.786]
BE_TRIGGER_PTS = 0.5

SESSION_PRESETS = {
    "all": (0, 24),
    "london": (16, 25),
    "ny": (22, 31),
    "london-ny": (22, 25),
    "london+ny": (16, 31),
    "tokyo": (9, 15),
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
    score: int = 0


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
    from datetime import timedelta, timezone
    JST = timezone(timedelta(hours=9))
    t = bar_time.tz_localize("UTC").astimezone(JST) if bar_time.tzinfo is None else bar_time.astimezone(JST)
    hour = t.hour
    if end_jst > 24:
        return hour >= start_jst or hour < (end_jst - 24)
    return start_jst <= hour < end_jst


def manage_trade(tg, bar, sub_pv, trades):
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
                trades.append({"time": bar_time, "pnl": round(pnl, 2), "result": tag, "score": tg.score})
                se.closed = True
                continue
            if not se.partial_done and bar_high >= se.tp:
                pnl = (se.tp - se.fill_price) * sub_pv * PARTIAL_CLOSE_PCT
                trades.append({"time": bar_time, "pnl": round(pnl, 2), "result": "TP1", "score": tg.score})
                se.partial_done = True
                se.sl = se.fill_price
                se.be_moved = True
                orig_dist = se.tp - se.fill_price
                se.tp = se.tp + orig_dist * 0.5
                continue
            if se.partial_done and bar_high >= se.tp:
                pnl = (se.tp - se.fill_price) * sub_pv * (1.0 - PARTIAL_CLOSE_PCT)
                trades.append({"time": bar_time, "pnl": round(pnl, 2), "result": "TP2", "score": tg.score})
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
                trades.append({"time": bar_time, "pnl": round(pnl, 2), "result": tag, "score": tg.score})
                se.closed = True
                continue
            if not se.partial_done and bar_low <= se.tp:
                pnl = (se.fill_price - se.tp) * sub_pv * PARTIAL_CLOSE_PCT
                trades.append({"time": bar_time, "pnl": round(pnl, 2), "result": "TP1", "score": tg.score})
                se.partial_done = True
                se.sl = se.fill_price
                se.be_moved = True
                orig_dist = se.fill_price - se.tp
                se.tp = se.tp - orig_dist * 0.5
                continue
            if se.partial_done and bar_low <= se.tp:
                pnl = (se.fill_price - se.tp) * sub_pv * (1.0 - PARTIAL_CLOSE_PCT)
                trades.append({"time": bar_time, "pnl": round(pnl, 2), "result": "TP2", "score": tg.score})
                se.closed = True
                continue
            if not se.be_moved and (se.fill_price - bar_low) >= BE_TRIGGER_PTS:
                se.sl = se.fill_price
                se.be_moved = True


def run_phase(entry_df, upper_df, m5_df, sub_pv, phase_config, session_start, session_end):
    """
    Run backtest with specified phase config.

    phase_config dict keys:
    - use_m5: bool
    - use_confluence: bool
    - use_ll_pattern: bool
    - use_fvg_atr: bool
    - use_sharp_cd: bool
    """
    use_m5 = phase_config.get("use_m5", False)
    use_confluence = phase_config.get("use_confluence", False)
    use_ll = phase_config.get("use_ll_pattern", False)
    use_fvg_atr = phase_config.get("use_fvg_atr", False)
    use_sharp_cd = phase_config.get("use_sharp_cd", False)

    trades = []
    direction = 0
    cached_upper_swings = []
    cached_bos_count = 0
    trade_group = TradeGroup()
    total_bars = len(entry_df)

    # Pre-compute time arrays for fast index tracking
    entry_times = entry_df["time"].values
    upper_times = upper_df["time"].values
    m5_times = m5_df["time"].values
    upper_idx = 0  # Running index into upper_df
    m5_idx = 0     # Running index into m5_df

    for i in range(LOOKBACK_UPPER, total_bars):
        bar = entry_df.iloc[i]
        bar_time = bar["time"]
        bar_close = bar["close"]

        # Session filter
        if session_start != 0 or session_end != 24:
            if not in_session(bar_time, session_start, session_end):
                if trade_group.active:
                    manage_trade(trade_group, bar, sub_pv, trades)
                    if all(se.closed for se in trade_group.sub_entries):
                        trade_group.active = False
                continue

        # Advance H1 running index
        while upper_idx < len(upper_times) - 1 and upper_times[upper_idx + 1] <= bar_time:
            upper_idx += 1

        # Update H1 trend (use running index instead of DataFrame filter)
        u_start = max(0, upper_idx - LOOKBACK_UPPER + 1)
        u_end = upper_idx + 1
        if u_end - u_start >= 10:
            upper_slice = upper_df.iloc[u_start:u_end].reset_index(drop=True)
            upper_swings = detect_swings(upper_slice, SWING_PERIOD)
            cached_upper_swings = upper_swings
            trend = detect_bos_and_mss(upper_swings)
            cached_bos_count = trend.bos_count
            if trend.direction != 0 and trend.mss_level > 0:
                if check_mss_broken(upper_slice, trend.mss_level, trend.direction):
                    direction = 0
                else:
                    direction = trend.direction

        # Manage active trade
        if trade_group.active:
            manage_trade(trade_group, bar, sub_pv, trades)
            if all(se.closed for se in trade_group.sub_entries):
                trade_group.active = False
            continue

        if direction == 0:
            continue

        # Advance M5 running index
        while m5_idx < len(m5_times) - 1 and m5_times[m5_idx + 1] <= bar_time:
            m5_idx += 1

        # Phase 0: M5 filter (use running index)
        m5_ok = True
        if use_m5:
            m5_start = max(0, m5_idx - 59)
            m5_end = m5_idx + 1
            if m5_end - m5_start >= 20:
                m5_slice = m5_df.iloc[m5_start:m5_end].reset_index(drop=True)
                m5_ok = check_m5_pullback_complete(m5_slice, direction, SWING_PERIOD)
                if not m5_ok:
                    continue

        # Phase 5: Sharp cooldown
        if use_sharp_cd:
            window_cd = entry_df.iloc[max(0, i - 30):i + 1].reset_index(drop=True)
            if check_sharp_move_cooldown(window_cd, direction, 3.0, 10):
                continue

        # Entry TF window
        window_start = max(0, i - 60)
        window = entry_df.iloc[window_start:i + 1].reset_index(drop=True)
        if len(window) < 20:
            continue

        entry_swings = detect_swings(window, SWING_PERIOD)
        if len(entry_swings) < 2:
            continue

        # Phase 2: LL-LL-LH break or legacy MSS
        if use_ll:
            if not detect_ll_ll_lh_break(entry_swings, window, direction):
                continue
        else:
            if not detect_entry_mss(entry_swings, window, direction):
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
        if use_fvg_atr:
            entry_fvgs = detect_fvg(window, min_body_atr_ratio=1.0)
        else:
            entry_fvgs = detect_fvg(window)
        at_zone, zone_type = check_price_at_ob_or_fvg(
            price, entry_obs, entry_fvgs, direction, tolerance=2.0,
            min_ob_quality=1.5, use_breaker_obs=False,
        )
        liq_swept = check_liquidity_swept(window, entry_swings, direction)

        # OB quality
        ob_quality = 0.0
        if at_zone and zone_type == "OB":
            for ob in reversed(entry_obs):
                matched = (ob.is_bullish if direction > 0 else not ob.is_bullish)
                if matched and not ob.broken:
                    ob_quality = ob.quality
                    break

        # Phase 1+4: Confluence score
        in_ote_zone = check_in_ote_zone(price, sw_high, sw_low, direction > 0)
        if use_confluence:
            conf_score = calc_confluence_score(
                in_ote=in_ote_zone,
                at_ob=(at_zone and zone_type == "OB"),
                ob_quality=ob_quality,
                at_fvg=(at_zone and zone_type == "FVG"),
                has_wick_rejection=has_wr,
                liq_swept=liq_swept,
                m5_confirmed=m5_ok,
                bos_count=cached_bos_count,
            )
            eff_min_rr = score_to_min_rr(conf_score, MIN_RR)
        else:
            conf_score = 0
            eff_min_rr = MIN_RR

        # BUY signal
        if direction > 0 and price < mid50:
            if not in_ote_zone:
                continue
            eff_ratio = CANDLE_RATIO
            if has_wr:
                eff_ratio *= 0.7
            if at_zone:
                eff_ratio *= 0.8
            if not check_strong_candle(prev_bar, 1, eff_ratio):
                continue

            sl = sw_low - SL_BUFFER
            risk = price - sl
            if risk <= 0 or risk > MAX_SL:
                continue

            bsl_int, _ = get_bsl_ssl_targets(cached_upper_swings, price, 1)
            tp = bsl_int if bsl_int > sw_high else sw_high
            reward = tp - price
            rr = reward / risk
            if rr < eff_min_rr:
                tp = price + risk * (eff_min_rr + 0.5)

            ote_levels = calc_ote_levels(sw_high, sw_low, 1)
            trade_group = TradeGroup(
                direction=1, open_time=bar_time,
                original_sl=sl, original_tp=tp,
                active=True, score=conf_score,
            )
            for lvl in ote_levels:
                se = SubEntry(level=lvl, sl=sl, tp=tp)
                if price <= lvl:
                    se.filled = True
                    se.fill_price = price
                trade_group.sub_entries.append(se)

        elif direction < 0 and price > mid50:
            if not check_in_ote_zone(price, sw_high, sw_low, False):
                continue
            eff_ratio = CANDLE_RATIO
            if has_wr:
                eff_ratio *= 0.7
            if at_zone:
                eff_ratio *= 0.8
            if not check_strong_candle(prev_bar, -1, eff_ratio):
                continue

            sl = sw_high + SL_BUFFER
            risk = sl - price
            if risk <= 0 or risk > MAX_SL:
                continue

            ssl_int, _ = get_bsl_ssl_targets(cached_upper_swings, price, -1)
            tp = ssl_int if ssl_int > 0 and ssl_int < sw_low else sw_low
            reward = price - tp
            rr = reward / risk
            if rr < eff_min_rr:
                tp = price - risk * (eff_min_rr + 0.5)

            ote_levels = calc_ote_levels(sw_high, sw_low, -1)
            trade_group = TradeGroup(
                direction=-1, open_time=bar_time,
                original_sl=sl, original_tp=tp,
                active=True, score=conf_score,
            )
            for lvl in ote_levels:
                se = SubEntry(level=lvl, sl=sl, tp=tp)
                if price >= lvl:
                    se.filled = True
                    se.fill_price = price
                trade_group.sub_entries.append(se)

    return trades


def calc_stats(trades_list, label):
    if not trades_list:
        return {"label": label, "net": 0, "pf": 0, "dd": 0, "events": 0,
                "winrate": 0, "be_rate": 0, "tp1": 0, "tp2": 0, "sl": 0, "sl2": 0}

    df = pd.DataFrame(trades_list)
    wins = df[df["pnl"] > 0]
    losses = df[df["pnl"] < 0]
    tp1 = df[df["result"] == "TP1"]
    tp2 = df[df["result"] == "TP2"]
    sl = df[df["result"] == "SL"]
    sl2 = df[df["result"] == "SL2"]

    total_w = wins["pnl"].sum() if len(wins) > 0 else 0
    total_l = abs(losses["pnl"].sum()) if len(losses) > 0 else 0
    pf = total_w / total_l if total_l > 0 else float("inf")
    net = df["pnl"].sum()

    cum = df["pnl"].cumsum()
    running = INITIAL_BALANCE + cum
    peak = running.expanding().max()
    dd = (running - peak).min()

    total_sl = len(sl) + len(sl2)
    be_rate = len(sl2) / total_sl * 100 if total_sl > 0 else 0
    winrate = len(wins) / len(df) * 100 if len(df) > 0 else 0

    return {
        "label": label,
        "net": round(net, 2),
        "pf": round(pf, 2),
        "dd": round(dd, 2),
        "events": len(df),
        "winrate": round(winrate, 1),
        "be_rate": round(be_rate, 0),
        "tp1": len(tp1),
        "tp2": len(tp2),
        "sl": len(sl),
        "sl2": len(sl2),
    }


def main():
    parser = argparse.ArgumentParser(description="v3 Phase Comparison")
    parser.add_argument("--days", type=int, default=50)
    parser.add_argument("--session", type=str, default="london",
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

    bars_needed = args.days * 1440
    entry_rates = mt5.copy_rates_from_pos(SYMBOL, ENTRY_TF, 0, bars_needed)
    if entry_rates is None or len(entry_rates) == 0:
        print("No M1 data")
        mt5.shutdown()
        return

    entry_df = pd.DataFrame(entry_rates)
    entry_df["time"] = pd.to_datetime(entry_df["time"], unit="s")
    total_days = (entry_df.iloc[-1]["time"] - entry_df.iloc[0]["time"]).days

    upper_rates = mt5.copy_rates_from_pos(SYMBOL, UPPER_TF, 0, 5000)
    upper_df = pd.DataFrame(upper_rates)
    upper_df["time"] = pd.to_datetime(upper_df["time"], unit="s")

    m5_df = entry_df.set_index("time").resample("5min").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "tick_volume": "sum",
    }).dropna().reset_index()

    sub_pv = (LOT / NUM_SPLITS) * sym.trade_contract_size
    session_start, session_end = SESSION_PRESETS[args.session]

    mt5.shutdown()

    print(f"ICT BOT v3 Phase Comparison Backtest")
    print(f"Period: {total_days} days | Session: {args.session} | LOT: {LOT}")
    print(f"M1: {len(entry_df)} | H1: {len(upper_df)} | M5: {len(m5_df)}")
    print()

    # Define phase configs (cumulative)
    phases = [
        ("v2.1 Baseline", {}),
        ("P0: +M5 MSS", {"use_m5": True}),
        ("P0+1: +Confluence", {"use_m5": True, "use_confluence": True}),
        ("P0+1+2: +LL Pattern", {"use_m5": True, "use_confluence": True, "use_ll_pattern": True}),
        ("P0+1+3: +FVG ATR", {"use_m5": True, "use_confluence": True, "use_fvg_atr": True}),
        ("P0+1+5: +Sharp CD", {"use_m5": True, "use_confluence": True, "use_sharp_cd": True}),
        ("ALL: P0+1+3+5", {"use_m5": True, "use_confluence": True, "use_fvg_atr": True, "use_sharp_cd": True}),
    ]

    all_stats = []
    for label, config in phases:
        print(f"  Running: {label}...", end="", flush=True)
        trades = run_phase(entry_df, upper_df, m5_df, sub_pv, config, session_start, session_end)
        stats = calc_stats(trades, label)
        all_stats.append(stats)
        print(f" done ({stats['events']} events)")

    # Print comparison table
    print()
    print("=" * 100)
    print(f"  PHASE COMPARISON ({total_days} days, {args.session} session)")
    print("=" * 100)
    header = f"  {'Phase':<25s} {'Net P/L':>10s} {'PF':>7s} {'MaxDD':>10s} {'Events':>7s} {'WinR%':>7s} {'BE%':>5s} {'TP1':>5s} {'TP2':>5s} {'SL':>5s} {'SL2':>5s}"
    print(header)
    print(f"  {'-'*25} {'-'*10} {'-'*7} {'-'*10} {'-'*7} {'-'*7} {'-'*5} {'-'*5} {'-'*5} {'-'*5} {'-'*5}")

    for s in all_stats:
        line = (
            f"  {s['label']:<25s} "
            f"${s['net']:>+8.2f} "
            f"{s['pf']:>7.2f} "
            f"${s['dd']:>8.2f} "
            f"{s['events']:>7d} "
            f"{s['winrate']:>6.1f}% "
            f"{s['be_rate']:>4.0f}% "
            f"{s['tp1']:>5d} "
            f"{s['tp2']:>5d} "
            f"{s['sl']:>5d} "
            f"{s['sl2']:>5d}"
        )
        print(line)

    # Delta from baseline
    if len(all_stats) > 1:
        base = all_stats[0]
        print()
        print(f"  {'--- Delta from Baseline ---':}")
        print(f"  {'Phase':<25s} {'dNet':>10s} {'dPF':>7s} {'dDD':>10s} {'dEvents':>7s}")
        print(f"  {'-'*25} {'-'*10} {'-'*7} {'-'*10} {'-'*7}")
        for s in all_stats[1:]:
            print(
                f"  {s['label']:<25s} "
                f"${s['net'] - base['net']:>+8.2f} "
                f"{s['pf'] - base['pf']:>+7.2f} "
                f"${s['dd'] - base['dd']:>+8.2f} "
                f"{s['events'] - base['events']:>+7d}"
            )

    print()


if __name__ == "__main__":
    main()
