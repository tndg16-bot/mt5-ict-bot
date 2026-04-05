"""
OTE 3-Split Backtest - Detailed Analysis
時間帯別・資金推移・エントリー回数の完全分析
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


# Session definitions (server time = UTC+0 for Exness)
# Tokyo:  00:00 - 06:00 UTC  (09:00-15:00 JST)
# London: 07:00 - 15:00 UTC  (16:00-24:00 JST)
# NY:     13:00 - 21:00 UTC  (22:00-06:00 JST)
def get_session(hour_utc):
    """Classify UTC hour into trading session."""
    if 0 <= hour_utc < 7:
        return "Tokyo"
    elif 7 <= hour_utc < 13:
        return "London"
    elif 13 <= hour_utc < 16:
        return "London-NY"
    elif 16 <= hour_utc < 22:
        return "NY"
    else:
        return "Off-hours"


def get_session_jst(hour_utc):
    """Return JST time range for display."""
    sessions = {
        "Tokyo": "09:00-16:00 JST",
        "London": "16:00-22:00 JST",
        "London-NY": "22:00-01:00 JST",
        "NY": "01:00-07:00 JST",
        "Off-hours": "07:00-09:00 JST",
    }
    return sessions.get(get_session(hour_utc), "")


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


def calc_ote_levels(sw_high, sw_low, direction):
    rng = sw_high - sw_low
    if direction > 0:
        return [sw_high - rng * f for f in FIB_LEVELS]
    else:
        return [sw_low + rng * f for f in FIB_LEVELS]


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
    if entry_rates is None:
        print("No M1 data")
        mt5.shutdown()
        return

    entry_df = pd.DataFrame(entry_rates)
    entry_df["time"] = pd.to_datetime(entry_df["time"], unit="s")
    total_days = (entry_df.iloc[-1]["time"] - entry_df.iloc[0]["time"]).days
    print(f"M1 bars: {len(entry_df)} ({entry_df.iloc[0]['time']} to {entry_df.iloc[-1]['time']}) = {total_days} days")

    upper_rates = mt5.copy_rates_from_pos(SYMBOL, UPPER_TF, 0, 5000)
    upper_df = pd.DataFrame(upper_rates)
    upper_df["time"] = pd.to_datetime(upper_df["time"], unit="s")
    print(f"H1 bars: {len(upper_df)}")

    sub_pv = (LOT / NUM_SPLITS) * sym.trade_contract_size
    balance = INITIAL_BALANCE
    trades = []
    trade_groups = []  # Summary per trade group
    balance_curve = [(entry_df.iloc[LOOKBACK_UPPER]["time"], INITIAL_BALANCE)]
    direction = 0
    cached_upper_swings = []

    # Trade group state
    in_group = False
    group_entries = []
    group_dir = 0
    group_tp = 0.0
    group_sl = 0.0
    group_tp2 = 0.0
    group_open_time = None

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

        # H1 trend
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

        # Manage active group
        if in_group:
            all_closed = True
            for se in group_entries:
                if se.closed:
                    continue
                if not se.filled:
                    # Check fill
                    if group_dir > 0 and bar_low <= se.level:
                        se.filled = True
                        se.fill_price = se.level
                    elif group_dir < 0 and bar_high >= se.level:
                        se.filled = True
                        se.fill_price = se.level
                    if not se.filled:
                        all_closed = False
                        continue

                # Position management
                if group_dir > 0:  # BUY
                    if bar_low <= se.sl:
                        pnl = (se.sl - se.fill_price) * sub_pv
                        if se.partial_done:
                            pnl *= 0.5
                        balance += pnl
                        tag = "SL2" if se.be_moved else "SL"
                        trades.append({"time": bar_time, "open_time": group_open_time,
                                       "type": "BUY", "entry": se.fill_price,
                                       "exit": se.sl, "pnl": round(pnl, 2), "result": tag})
                        se.closed = True
                        balance_curve.append((bar_time, balance))
                        continue

                    if not se.partial_done and bar_high >= se.tp:
                        ppnl = (se.tp - se.fill_price) * sub_pv * PARTIAL_CLOSE_PCT
                        balance += ppnl
                        trades.append({"time": bar_time, "open_time": group_open_time,
                                       "type": "BUY", "entry": se.fill_price,
                                       "exit": se.tp, "pnl": round(ppnl, 2), "result": "TP1"})
                        se.partial_done = True
                        se.sl = se.fill_price
                        se.be_moved = True
                        orig_dist = se.tp - se.fill_price
                        se.tp = se.tp + orig_dist * 0.5
                        balance_curve.append((bar_time, balance))
                        continue

                    if se.partial_done and bar_high >= se.tp:
                        pnl = (se.tp - se.fill_price) * sub_pv * 0.5
                        balance += pnl
                        trades.append({"time": bar_time, "open_time": group_open_time,
                                       "type": "BUY", "entry": se.fill_price,
                                       "exit": se.tp, "pnl": round(pnl, 2), "result": "TP2"})
                        se.closed = True
                        balance_curve.append((bar_time, balance))
                        continue

                    if not se.be_moved and (bar_high - se.fill_price) >= BE_TRIGGER_PTS:
                        se.sl = se.fill_price
                        se.be_moved = True

                else:  # SELL
                    if bar_high >= se.sl:
                        pnl = (se.fill_price - se.sl) * sub_pv
                        if se.partial_done:
                            pnl *= 0.5
                        balance += pnl
                        tag = "SL2" if se.be_moved else "SL"
                        trades.append({"time": bar_time, "open_time": group_open_time,
                                       "type": "SELL", "entry": se.fill_price,
                                       "exit": se.sl, "pnl": round(pnl, 2), "result": tag})
                        se.closed = True
                        balance_curve.append((bar_time, balance))
                        continue

                    if not se.partial_done and bar_low <= se.tp:
                        ppnl = (se.fill_price - se.tp) * sub_pv * PARTIAL_CLOSE_PCT
                        balance += ppnl
                        trades.append({"time": bar_time, "open_time": group_open_time,
                                       "type": "SELL", "entry": se.fill_price,
                                       "exit": se.tp, "pnl": round(ppnl, 2), "result": "TP1"})
                        se.partial_done = True
                        se.sl = se.fill_price
                        se.be_moved = True
                        orig_dist = se.fill_price - se.tp
                        se.tp = se.tp - orig_dist * 0.5
                        balance_curve.append((bar_time, balance))
                        continue

                    if se.partial_done and bar_low <= se.tp:
                        pnl = (se.fill_price - se.tp) * sub_pv * 0.5
                        balance += pnl
                        trades.append({"time": bar_time, "open_time": group_open_time,
                                       "type": "SELL", "entry": se.fill_price,
                                       "exit": se.tp, "pnl": round(pnl, 2), "result": "TP2"})
                        se.closed = True
                        balance_curve.append((bar_time, balance))
                        continue

                    if not se.be_moved and (se.fill_price - bar_low) >= BE_TRIGGER_PTS:
                        se.sl = se.fill_price
                        se.be_moved = True

                all_closed = False

            filled_any = any(se.filled for se in group_entries)
            all_filled_closed = all(se.closed for se in group_entries if se.filled)
            if filled_any and all_filled_closed:
                for se in group_entries:
                    if not se.filled:
                        se.closed = True
                in_group = False
                group_pnl = sum(t["pnl"] for t in trades if t.get("open_time") == group_open_time)
                filled_count = sum(1 for se in group_entries if se.filled)
                trade_groups.append({
                    "time": group_open_time,
                    "direction": group_dir,
                    "pnl": group_pnl,
                    "filled": filled_count,
                    "hour": group_open_time.hour,
                })
            if all(se.closed for se in group_entries):
                in_group = False
            continue

        # Signal
        if direction == 0 or in_group:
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
        at_zone, zone_type = check_price_at_ob_or_fvg(price, entry_obs, entry_fvgs, direction, 2.0)

        signal_ok = False
        if direction > 0 and price < mid50:
            if REQUIRE_OTE and not check_in_ote_zone(price, sw_high, sw_low, True):
                continue
            eff = CANDLE_RATIO
            if has_wr: eff *= 0.7
            if at_zone: eff *= 0.8
            if not check_strong_candle(prev_bar, 1, eff):
                continue
            sl = sw_low - SL_BUFFER
            risk = price - sl
            if risk <= 0 or risk > MAX_SL:
                continue
            bsl, _ = get_bsl_ssl_targets(cached_upper_swings, price, 1)
            tp = bsl if bsl > sw_high else sw_high
            if (tp - price) / risk < MIN_RR:
                tp = price + risk * (MIN_RR + 0.5)
            signal_ok = True

        elif direction < 0 and price > mid50:
            if REQUIRE_OTE and not check_in_ote_zone(price, sw_high, sw_low, False):
                continue
            eff = CANDLE_RATIO
            if has_wr: eff *= 0.7
            if at_zone: eff *= 0.8
            if not check_strong_candle(prev_bar, -1, eff):
                continue
            sl = sw_high + SL_BUFFER
            risk = sl - price
            if risk <= 0 or risk > MAX_SL:
                continue
            ssl, _ = get_bsl_ssl_targets(cached_upper_swings, price, -1)
            tp = ssl if ssl > 0 and ssl < sw_low else sw_low
            if (price - tp) / risk < MIN_RR:
                tp = price - risk * (MIN_RR + 0.5)
            signal_ok = True

        if signal_ok:
            ote_levels = calc_ote_levels(sw_high, sw_low, direction)
            group_entries = []
            for lvl in ote_levels:
                se = SubEntry(level=lvl, sl=sl, tp=tp)
                if direction > 0 and price <= lvl + 0.5:
                    se.filled = True
                    se.fill_price = price
                elif direction < 0 and price >= lvl - 0.5:
                    se.filled = True
                    se.fill_price = price
                group_entries.append(se)
            in_group = True
            group_dir = direction
            group_tp = tp
            group_sl = sl
            group_open_time = bar_time

    mt5.shutdown()

    if not trades:
        print("No trades!")
        return

    df_t = pd.DataFrame(trades)
    df_g = pd.DataFrame(trade_groups)

    # === RESULTS ===
    tp1 = df_t[df_t["result"] == "TP1"]
    tp2 = df_t[df_t["result"] == "TP2"]
    sl = df_t[df_t["result"] == "SL"]
    sl2 = df_t[df_t["result"] == "SL2"]
    wins = df_t[df_t["pnl"] > 0]
    losses = df_t[df_t["pnl"] < 0]

    print()
    print("=" * 70)
    print(f"OTE 3-SPLIT BACKTEST — DETAILED ANALYSIS ({total_days} days)")
    print("=" * 70)
    print(f"Period:     {entry_df.iloc[0]['time']} to {entry_df.iloc[-1]['time']}")
    print(f"Balance:    ${INITIAL_BALANCE:.0f} → ${balance:.2f} ({(balance/INITIAL_BALANCE-1)*100:+.1f}%)")
    print()

    # P/L
    tot_win = wins["pnl"].sum() if len(wins) > 0 else 0
    tot_loss = abs(losses["pnl"].sum()) if len(losses) > 0 else 0
    pf = tot_win / tot_loss if tot_loss > 0 else float("inf")
    print(f"--- P/L Summary ---")
    print(f"Profit Factor:  {pf:.2f}")
    print(f"Total P/L:      ${df_t['pnl'].sum():+.2f}")
    print(f"Gross Profit:   ${tot_win:+.2f}")
    print(f"Gross Loss:     ${-tot_loss:+.2f}")
    if len(wins) > 0:
        print(f"Avg Win:        ${wins['pnl'].mean():.2f}")
    if len(losses) > 0:
        print(f"Avg Loss:       ${losses['pnl'].mean():.2f}")

    # Drawdown
    cum = df_t["pnl"].cumsum()
    rb = INITIAL_BALANCE + cum
    peak = rb.expanding().max()
    dd = rb - peak
    max_dd = dd.min()
    max_dd_pct = (max_dd / peak[dd.idxmin()]) * 100 if max_dd < 0 else 0
    print(f"Max Drawdown:   ${max_dd:.2f} ({max_dd_pct:.1f}%)")

    # Trade counts
    print()
    print(f"--- Trade Groups (Signals) ---")
    print(f"Total Groups:   {len(df_g)}")
    print(f"BUY signals:    {len(df_g[df_g['direction'] > 0])}")
    print(f"SELL signals:   {len(df_g[df_g['direction'] < 0])}")
    print(f"Avg/day:        {len(df_g)/total_days:.1f} signals/day")

    winning_groups = df_g[df_g["pnl"] > 0]
    losing_groups = df_g[df_g["pnl"] < 0]
    be_groups = df_g[df_g["pnl"] == 0]
    print(f"Win groups:     {len(winning_groups)} ({len(winning_groups)/len(df_g)*100:.0f}%)")
    print(f"Loss groups:    {len(losing_groups)} ({len(losing_groups)/len(df_g)*100:.0f}%)")
    print(f"BE groups:      {len(be_groups)} ({len(be_groups)/len(df_g)*100:.0f}%)")

    # Sub-entry stats
    print()
    print(f"--- Sub-Entry Events ---")
    print(f"Total Events:   {len(df_t)}")
    print(f"TP1:            {len(tp1):>4d}  ${tp1['pnl'].sum():+.2f}")
    print(f"TP2:            {len(tp2):>4d}  ${tp2['pnl'].sum():+.2f}")
    print(f"SL (full):      {len(sl):>4d}  ${sl['pnl'].sum():+.2f}")
    print(f"SL2 (=BE):      {len(sl2):>4d}  $0.00")

    total_sl = len(sl) + len(sl2)
    if total_sl > 0:
        be_rate = len(sl2) / total_sl * 100
        print(f"BE Success:     {be_rate:.0f}% of stop-outs → zero loss")

    # === SESSION ANALYSIS ===
    print()
    print(f"{'=' * 70}")
    print(f"SESSION ANALYSIS (UTC → JST)")
    print(f"{'=' * 70}")

    df_g["session"] = df_g["hour"].apply(get_session)

    session_order = ["Tokyo", "London", "London-NY", "NY", "Off-hours"]
    session_jst = {
        "Tokyo": "09:00-16:00 JST",
        "London": "16:00-22:00 JST",
        "London-NY": "22:00-01:00 JST",
        "NY": "01:00-07:00 JST",
        "Off-hours": "07:00-09:00 JST",
    }

    print(f"\n{'Session':<14s} {'JST Time':<18s} {'Groups':>7s} {'Win%':>6s} {'P/L':>10s} {'PF':>6s} {'Avg P/L':>8s}")
    print("-" * 70)

    for sess in session_order:
        sg = df_g[df_g["session"] == sess]
        if len(sg) == 0:
            continue
        s_wins = len(sg[sg["pnl"] > 0])
        s_pnl = sg["pnl"].sum()
        s_winpct = s_wins / len(sg) * 100
        s_w = sg[sg["pnl"] > 0]["pnl"].sum()
        s_l = abs(sg[sg["pnl"] < 0]["pnl"].sum())
        s_pf = s_w / s_l if s_l > 0 else float("inf")
        s_avg = s_pnl / len(sg)
        print(f"{sess:<14s} {session_jst[sess]:<18s} {len(sg):>7d} {s_winpct:>5.0f}% ${s_pnl:>+8.2f} {s_pf:>5.2f} ${s_avg:>+6.2f}")

    # === HOURLY ANALYSIS ===
    print()
    print(f"--- Hourly Breakdown (UTC / JST) ---")
    print(f"{'UTC':>4s} {'JST':>5s} {'Groups':>7s} {'Win%':>6s} {'P/L':>10s}")
    print("-" * 40)

    for h in range(24):
        hg = df_g[df_g["hour"] == h]
        if len(hg) == 0:
            continue
        h_wins = len(hg[hg["pnl"] > 0])
        h_pnl = hg["pnl"].sum()
        h_winpct = h_wins / len(hg) * 100
        jst_h = (h + 9) % 24
        print(f"{h:>4d} {jst_h:>4d}h {len(hg):>7d} {h_winpct:>5.0f}% ${h_pnl:>+8.2f}")

    # === WEEKLY ===
    print()
    print(f"--- Weekly Breakdown ---")
    df_g["week"] = pd.to_datetime(df_g["time"]).dt.strftime("%m/%d")
    # Group by actual week
    df_g["week_num"] = pd.to_datetime(df_g["time"]).dt.isocalendar().week.astype(int)
    df_g["year_week"] = pd.to_datetime(df_g["time"]).dt.strftime("%Y-W%U")

    print(f"{'Week':<12s} {'Groups':>7s} {'Win':>5s} {'Loss':>5s} {'BE':>5s} {'P/L':>10s} {'Balance':>10s}")
    print("-" * 60)

    running_bal = INITIAL_BALANCE
    for yw, wg in df_g.groupby("year_week", sort=True):
        w_pnl = wg["pnl"].sum()
        running_bal += w_pnl
        w_wins = len(wg[wg["pnl"] > 0])
        w_losses = len(wg[wg["pnl"] < 0])
        w_be = len(wg[wg["pnl"] == 0])
        print(f"{yw:<12s} {len(wg):>7d} {w_wins:>5d} {w_losses:>5d} {w_be:>5d} ${w_pnl:>+8.2f} ${running_bal:>8.2f}")

    # === DAILY ===
    print()
    print(f"--- Daily P/L ---")
    df_g["date"] = pd.to_datetime(df_g["time"]).dt.date

    print(f"{'Date':<12s} {'Groups':>7s} {'P/L':>10s} {'Balance':>10s}")
    print("-" * 45)

    running_bal = INITIAL_BALANCE
    daily_pnls = []
    for d, dg in df_g.groupby("date", sort=True):
        d_pnl = dg["pnl"].sum()
        running_bal += d_pnl
        daily_pnls.append(d_pnl)
        marker = "***" if d_pnl > 10 else "---" if d_pnl < -10 else ""
        print(f"{str(d):<12s} {len(dg):>7d} ${d_pnl:>+8.2f} ${running_bal:>8.2f} {marker}")

    winning_days = sum(1 for p in daily_pnls if p > 0)
    losing_days = sum(1 for p in daily_pnls if p < 0)
    print(f"\nWinning days: {winning_days}/{len(daily_pnls)} ({winning_days/len(daily_pnls)*100:.0f}%)")
    print(f"Losing days:  {losing_days}/{len(daily_pnls)} ({losing_days/len(daily_pnls)*100:.0f}%)")
    print(f"Best day:     ${max(daily_pnls):+.2f}")
    print(f"Worst day:    ${min(daily_pnls):+.2f}")

    # === BALANCE CURVE (ASCII) ===
    print()
    print(f"--- Balance Curve ---")
    bc_df = pd.DataFrame(balance_curve, columns=["time", "balance"])
    # Sample to ~40 points
    step = max(1, len(bc_df) // 40)
    sampled = bc_df.iloc[::step]

    min_b = sampled["balance"].min()
    max_b = sampled["balance"].max()
    chart_width = 50

    for _, row in sampled.iterrows():
        b = row["balance"]
        if max_b - min_b > 0:
            pos = int((b - min_b) / (max_b - min_b) * chart_width)
        else:
            pos = chart_width // 2
        bar_char = "█" * pos
        date_str = row["time"].strftime("%m/%d")
        print(f"  {date_str} |{bar_char} ${b:.0f}")

    print()
    print(f"{'=' * 70}")
    print(f"SUMMARY: ${INITIAL_BALANCE:.0f} → ${balance:.2f} | PF {pf:.2f} | "
          f"DD {max_dd_pct:.1f}% | {len(df_g)} groups | BE rate {be_rate:.0f}%")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    run()
