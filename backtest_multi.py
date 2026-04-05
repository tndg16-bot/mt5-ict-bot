"""
Multi-Symbol ICT + Scalp Backtest
Runs both ICT OTE 3-Split and Scalp re-entry simulation on any symbol.
Usage:
  python backtest_multi.py                  # All 3 symbols
  python backtest_multi.py --symbol USDJPYm # Single symbol
  python backtest_multi.py --symbol EURUSDm --days 30
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import argparse
import time as time_mod
from dataclasses import dataclass, field
from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
    detect_order_blocks, detect_fvg, check_price_at_ob_or_fvg,
    get_bsl_ssl_targets, check_liquidity_swept,
)

# ============================================================
# Symbol-specific parameter profiles
# ============================================================
SYMBOL_PROFILES = {
    "XAUUSDm": {
        "sl_buffer": 2.0,
        "max_sl": 20.0,
        "be_trigger": 2.0,
        "min_rr": 3.0,
        "candle_ratio": 0.50,
        "scalp_tp_mult": 1.2,   # ATR multiplier for scalp TP
        "swing_tp_mult": 2.5,
        "scalp_be_trigger_ratio": 0.4,  # BE = ATR * this
        "scalp_be_min": 1.5,
        "scalp_be_max": 5.0,
        "min_atr": 2.5,          # M1 ATR floor (matches live bot MIN_ATR_FILTER)
    },
    "USDJPYm": {
        "sl_buffer": 0.050,      # 5 pips
        "max_sl": 0.500,         # 50 pips
        "be_trigger": 0.020,     # 2 pips
        "min_rr": 2.5,
        "candle_ratio": 0.50,
        "scalp_tp_mult": 1.2,
        "swing_tp_mult": 2.5,
        "scalp_be_trigger_ratio": 0.4,
        "scalp_be_min": 0.010,   # 1 pip
        "scalp_be_max": 0.080,   # 8 pips
        "min_atr": 0.003,        # ~0.3 pips, low floor for M1
    },
    "EURUSDm": {
        "sl_buffer": 0.00050,    # 5 pips
        "max_sl": 0.00500,       # 50 pips
        "be_trigger": 0.00020,   # 2 pips
        "min_rr": 2.5,
        "candle_ratio": 0.50,
        "scalp_tp_mult": 1.2,
        "swing_tp_mult": 2.5,
        "scalp_be_trigger_ratio": 0.4,
        "scalp_be_min": 0.00010,  # 1 pip
        "scalp_be_max": 0.00080,  # 8 pips
        "min_atr": 0.00004,      # ~0.4 pips, low floor for M1
    },
}

# Common config
NUM_SPLITS = 3
FIB_LEVELS = [0.618, 0.702, 0.786]
LOT = 0.01
INITIAL_BALANCE = 100.0
PARTIAL_CLOSE_PCT = 0.50
SWING_PERIOD = 3
REQUIRE_OTE = True
REQUIRE_MSS = True
LOOKBACK_UPPER = 100

# Scalp config
SCALP_REENTRY_RR_MIN = 0.5
SCALP_MAX_POS = 2
SCALP_COOLDOWN_BARS = 30      # ~30 minutes on M1
SCALP_MAX_LOSSES_HOUR = 4
SCALP_RATIO = 3               # scalp:swing = 3:1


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


@dataclass
class ScalpPosition:
    direction: int = 0       # +1 BUY, -1 SELL
    entry: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    be_moved: bool = False
    open_bar: int = 0
    is_scalp: bool = True    # vs swing
    pnl: float = 0.0
    closed: bool = False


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


def calc_m1_atr(entry_df, i, period=10):
    """Calculate M1 ATR at bar i."""
    start = max(0, i - period)
    bars = entry_df.iloc[start:i]
    if len(bars) < 3:
        return 0
    return (bars["high"] - bars["low"]).mean()


def detect_m1_direction(entry_df, i):
    """Simple M1 direction: 3-bar trend."""
    if i < 5:
        return 0
    closes = [entry_df.iloc[i-j]["close"] for j in range(3)]
    if closes[0] > closes[1] > closes[2]:
        return 1   # BUY
    elif closes[0] < closes[1] < closes[2]:
        return -1  # SELL
    return 0


def run_backtest(symbol, days=50):
    """Run ICT + Scalp backtest for a single symbol."""
    prof = SYMBOL_PROFILES[symbol]
    sym = mt5.symbol_info(symbol)
    if sym is None:
        print(f"  {symbol}: NOT FOUND on this broker")
        return None

    bars_needed = days * 1440  # M1 bars per day
    entry_rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, bars_needed)
    if entry_rates is None or len(entry_rates) == 0:
        print(f"  {symbol}: No M1 data")
        return None

    entry_df = pd.DataFrame(entry_rates)
    entry_df["time"] = pd.to_datetime(entry_df["time"], unit="s")
    total_days = (entry_df.iloc[-1]["time"] - entry_df.iloc[0]["time"]).days

    upper_rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, 5000)
    if upper_rates is None:
        print(f"  {symbol}: No H1 data")
        return None
    upper_df = pd.DataFrame(upper_rates)
    upper_df["time"] = pd.to_datetime(upper_df["time"], unit="s")

    # Point value calculation
    sub_point_value = (LOT / NUM_SPLITS) * sym.trade_contract_size * sym.trade_tick_value / sym.point
    # Actually: pnl = price_diff * contract_size * lot * tick_value/point
    # For gold: 1pt move on 0.01 lot = 0.01 * 100 * 1pt = $1
    # Simpler: use trade_tick_value * (price_diff / tick_size)
    tick_size = sym.trade_tick_size if sym.trade_tick_size > 0 else sym.point

    def calc_pnl(price_diff, lot):
        """Calculate P&L for a price difference."""
        ticks = price_diff / tick_size
        return ticks * sym.trade_tick_value * lot

    # Spread: use typical session spread, not current (early-morning is inflated)
    # Exness Standard typical spreads during active hours:
    _typical_spreads = {
        "XAUUSDm": 250,    # ~2.5pt (gold, usually 200-350)
        "USDJPYm": 15,     # ~1.5 pips (active hours 10-20, early morning 100+)
        "EURUSDm": 12,     # ~1.2 pips (active hours 8-15, early morning 100+)
    }
    typical_spread = _typical_spreads.get(symbol, sym.spread)
    spread_price = typical_spread * sym.point

    print(f"\n{'='*70}")
    print(f"  {symbol} BACKTEST ({total_days} days)")
    print(f"  Digits: {sym.digits} | Spread: {sym.spread} ({spread_price:.5f})")
    print(f"  Contract: {sym.trade_contract_size} | TickVal: {sym.trade_tick_value}")
    print(f"  SL_Buffer: {prof['sl_buffer']} | MAX_SL: {prof['max_sl']} | BE: {prof['be_trigger']}")
    print(f"{'='*70}")

    # ========== ICT BACKTEST ==========
    ict_balance = INITIAL_BALANCE
    ict_trades = []
    direction = 0
    cached_upper_swings = []
    trade_group = TradeGroup()

    total_bars = len(entry_df)
    progress_step = max(total_bars // 5, 1)

    for i in range(LOOKBACK_UPPER, total_bars):
        bar = entry_df.iloc[i]
        bar_time = bar["time"]
        bar_high = bar["high"]
        bar_low = bar["low"]
        bar_close = bar["close"]

        if i % progress_step == 0:
            pct = i / total_bars * 100
            print(f"  ICT {pct:.0f}% bal=${ict_balance:.2f}")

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

        # Manage active trade group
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

                sub_lot = LOT / NUM_SPLITS

                if trade_group.direction > 0:  # BUY
                    if bar_low <= se.sl:
                        pnl = calc_pnl(se.sl - se.fill_price, sub_lot)
                        if se.partial_done:
                            pnl *= (1.0 - PARTIAL_CLOSE_PCT)
                        ict_balance += pnl
                        tag = "SL2" if se.be_moved else "SL"
                        ict_trades.append({"time": bar_time, "type": "BUY",
                            "entry": se.fill_price, "exit": se.sl,
                            "pnl": round(pnl, 4), "result": tag})
                        se.closed = True
                        continue

                    if not se.partial_done and bar_high >= se.tp:
                        partial_pnl = calc_pnl(se.tp - se.fill_price, sub_lot) * PARTIAL_CLOSE_PCT
                        ict_balance += partial_pnl
                        ict_trades.append({"time": bar_time, "type": "BUY",
                            "entry": se.fill_price, "exit": se.tp,
                            "pnl": round(partial_pnl, 4), "result": "TP1"})
                        se.partial_done = True
                        se.sl = se.fill_price + spread_price  # Spread-adjusted BE
                        se.be_moved = True
                        orig_dist = se.tp - se.fill_price
                        se.tp = se.tp + orig_dist * 0.5
                        continue

                    if se.partial_done and bar_high >= se.tp:
                        pnl = calc_pnl(se.tp - se.fill_price, sub_lot) * (1.0 - PARTIAL_CLOSE_PCT)
                        ict_balance += pnl
                        ict_trades.append({"time": bar_time, "type": "BUY",
                            "entry": se.fill_price, "exit": se.tp,
                            "pnl": round(pnl, 4), "result": "TP2"})
                        se.closed = True
                        continue

                    if not se.be_moved and (bar_high - se.fill_price) >= prof["be_trigger"]:
                        se.sl = se.fill_price + spread_price
                        se.be_moved = True

                else:  # SELL
                    if bar_high >= se.sl:
                        pnl = calc_pnl(se.fill_price - se.sl, sub_lot)
                        if se.partial_done:
                            pnl *= (1.0 - PARTIAL_CLOSE_PCT)
                        ict_balance += pnl
                        tag = "SL2" if se.be_moved else "SL"
                        ict_trades.append({"time": bar_time, "type": "SELL",
                            "entry": se.fill_price, "exit": se.sl,
                            "pnl": round(pnl, 4), "result": tag})
                        se.closed = True
                        continue

                    if not se.partial_done and bar_low <= se.tp:
                        partial_pnl = calc_pnl(se.fill_price - se.tp, sub_lot) * PARTIAL_CLOSE_PCT
                        ict_balance += partial_pnl
                        ict_trades.append({"time": bar_time, "type": "SELL",
                            "entry": se.fill_price, "exit": se.tp,
                            "pnl": round(partial_pnl, 4), "result": "TP1"})
                        se.partial_done = True
                        se.sl = se.fill_price - spread_price
                        se.be_moved = True
                        orig_dist = se.fill_price - se.tp
                        se.tp = se.tp - orig_dist * 0.5
                        continue

                    if se.partial_done and bar_low <= se.tp:
                        pnl = calc_pnl(se.fill_price - se.tp, sub_lot) * (1.0 - PARTIAL_CLOSE_PCT)
                        ict_balance += pnl
                        ict_trades.append({"time": bar_time, "type": "SELL",
                            "entry": se.fill_price, "exit": se.tp,
                            "pnl": round(pnl, 4), "result": "TP2"})
                        se.closed = True
                        continue

                    if not se.be_moved and (se.fill_price - bar_low) >= prof["be_trigger"]:
                        se.sl = se.fill_price - spread_price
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
            if trade_group.active:
                continue

        # Signal generation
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
        at_zone, zone_type = check_price_at_ob_or_fvg(
            price, entry_obs, entry_fvgs, direction, tolerance=prof["sl_buffer"]
        )

        if direction > 0 and price < mid50:
            if REQUIRE_OTE and not check_in_ote_zone(price, sw_high, sw_low, True):
                continue
            effective_ratio = prof["candle_ratio"]
            if has_wr: effective_ratio *= 0.7
            if at_zone: effective_ratio *= 0.8
            if not check_strong_candle(prev_bar, 1, effective_ratio):
                continue

            sl = sw_low - prof["sl_buffer"]
            risk = price - sl
            if risk <= 0 or risk > prof["max_sl"]:
                continue

            bsl_tp, _ = get_bsl_ssl_targets(cached_upper_swings, price, 1)
            tp = bsl_tp if bsl_tp > sw_high else sw_high
            reward = tp - price
            rr = reward / risk
            if rr < prof["min_rr"]:
                tp = price + risk * (prof["min_rr"] + 0.5)

            ote_levels = calc_ote_levels(sw_high, sw_low, 1)
            trade_group = TradeGroup(direction=1, open_time=bar_time,
                                     original_sl=sl, original_tp=tp, active=True)
            for lvl in ote_levels:
                se = SubEntry(level=lvl, sl=sl, tp=tp)
                if price <= lvl:
                    se.filled = True
                    se.fill_price = price
                trade_group.sub_entries.append(se)

        elif direction < 0 and price > mid50:
            if REQUIRE_OTE and not check_in_ote_zone(price, sw_high, sw_low, False):
                continue
            effective_ratio = prof["candle_ratio"]
            if has_wr: effective_ratio *= 0.7
            if at_zone: effective_ratio *= 0.8
            if not check_strong_candle(prev_bar, -1, effective_ratio):
                continue

            sl = sw_high + prof["sl_buffer"]
            risk = sl - price
            if risk <= 0 or risk > prof["max_sl"]:
                continue

            ssl_tp, _ = get_bsl_ssl_targets(cached_upper_swings, price, -1)
            tp = ssl_tp if ssl_tp > 0 and ssl_tp < sw_low else sw_low
            reward = price - tp
            rr = reward / risk
            if rr < prof["min_rr"]:
                tp = price - risk * (prof["min_rr"] + 0.5)

            ote_levels = calc_ote_levels(sw_high, sw_low, -1)
            trade_group = TradeGroup(direction=-1, open_time=bar_time,
                                     original_sl=sl, original_tp=tp, active=True)
            for lvl in ote_levels:
                se = SubEntry(level=lvl, sl=sl, tp=tp)
                if price >= lvl:
                    se.filled = True
                    se.fill_price = price
                trade_group.sub_entries.append(se)

    # ========== SCALP BACKTEST (simplified simulation) ==========
    scalp_balance = INITIAL_BALANCE
    scalp_trades = []
    scalp_positions = []
    scalp_loss_count_hour = []
    last_reentry_bar = -999
    h1_direction = 0

    print(f"  Running Scalp simulation...")

    for i in range(LOOKBACK_UPPER, total_bars):
        bar = entry_df.iloc[i]
        bar_time = bar["time"]
        bar_high = bar["high"]
        bar_low = bar["low"]
        bar_close = bar["close"]
        bar_open = bar["open"]

        m1_atr = calc_m1_atr(entry_df, i, 10)
        if m1_atr <= 0:
            continue

        # Update H1 direction (reuse same logic)
        upper_slice = upper_df[upper_df["time"] <= bar_time].tail(LOOKBACK_UPPER)
        if len(upper_slice) >= 10:
            upper_reset = upper_slice.reset_index(drop=True)
            upper_swings = detect_swings(upper_reset, SWING_PERIOD)
            trend = detect_bos_and_mss(upper_swings)
            if trend.direction != 0:
                h1_direction = trend.direction

        # Manage open scalp positions
        new_positions = []
        for sp in scalp_positions:
            if sp.closed:
                continue

            if sp.direction == 1:  # BUY
                # SL check
                if bar_low <= sp.sl:
                    pnl = calc_pnl(sp.sl - sp.entry, LOT)
                    scalp_balance += pnl
                    outcome = "BE" if sp.be_moved else "SL"
                    scalp_trades.append({"time": bar_time, "type": "BUY",
                        "entry": sp.entry, "exit": sp.sl,
                        "pnl": round(pnl, 4), "result": outcome})
                    if pnl < -0.01:
                        scalp_loss_count_hour.append(i)
                    sp.closed = True
                    continue
                # TP check
                if bar_high >= sp.tp:
                    pnl = calc_pnl(sp.tp - sp.entry, LOT)
                    scalp_balance += pnl
                    label = "scalp-TP" if sp.is_scalp else "swing-TP"
                    scalp_trades.append({"time": bar_time, "type": "BUY",
                        "entry": sp.entry, "exit": sp.tp,
                        "pnl": round(pnl, 4), "result": label})
                    sp.closed = True
                    continue
                # BE
                be_trig = max(prof["scalp_be_min"],
                             min(prof["scalp_be_max"], m1_atr * prof["scalp_be_trigger_ratio"]))
                if not sp.be_moved and (bar_high - sp.entry) >= be_trig:
                    sp.sl = sp.entry + spread_price
                    sp.be_moved = True

            else:  # SELL
                if bar_high >= sp.sl:
                    pnl = calc_pnl(sp.entry - sp.sl, LOT)
                    scalp_balance += pnl
                    outcome = "BE" if sp.be_moved else "SL"
                    scalp_trades.append({"time": bar_time, "type": "SELL",
                        "entry": sp.entry, "exit": sp.sl,
                        "pnl": round(pnl, 4), "result": outcome})
                    if pnl < -0.01:
                        scalp_loss_count_hour.append(i)
                    sp.closed = True
                    continue
                if bar_low <= sp.tp:
                    pnl = calc_pnl(sp.entry - sp.tp, LOT)
                    scalp_balance += pnl
                    label = "scalp-TP" if sp.is_scalp else "swing-TP"
                    scalp_trades.append({"time": bar_time, "type": "SELL",
                        "entry": sp.entry, "exit": sp.tp,
                        "pnl": round(pnl, 4), "result": label})
                    sp.closed = True
                    continue
                be_trig = max(prof["scalp_be_min"],
                             min(prof["scalp_be_max"], m1_atr * prof["scalp_be_trigger_ratio"]))
                if not sp.be_moved and (sp.entry - bar_low) >= be_trig:
                    sp.sl = sp.entry - spread_price
                    sp.be_moved = True

            if not sp.closed:
                new_positions.append(sp)
        scalp_positions = new_positions

        # --- Scalp Re-entry logic ---
        # Debug counters
        if i == LOOKBACK_UPPER:
            _skip = {"cooldown": 0, "pos_cap": 0, "atr": 0, "loss_cap": 0,
                     "dir": 0, "candle": 0, "rr": 0, "risk": 0, "entered": 0}

        # Cooldown
        if i - last_reentry_bar < SCALP_COOLDOWN_BARS:
            _skip["cooldown"] += 1
            continue
        # Position cap
        if len(scalp_positions) >= SCALP_MAX_POS:
            _skip["pos_cap"] += 1
            continue
        # ATR minimum filter (per-symbol calibrated floor)
        atr_min = prof["min_atr"]
        if m1_atr < atr_min:
            _skip["atr"] += 1
            continue
        # Hourly loss cap (60 bars = 1 hour on M1)
        recent_losses = [b for b in scalp_loss_count_hour if i - b < 60]
        scalp_loss_count_hour = recent_losses
        if len(recent_losses) >= SCALP_MAX_LOSSES_HOUR:
            _skip["loss_cap"] += 1
            continue

        # Direction detection (M1 momentum — FX pairs often range on H1)
        m1_dir = detect_m1_direction(entry_df, i)
        if m1_dir == 0:
            _skip["dir"] += 1
            continue

        # M1 structure: simple — need bullish/bearish candle
        if m1_dir == 1 and bar_close <= bar_open:
            _skip["candle"] += 1
            continue
        if m1_dir == -1 and bar_close >= bar_open:
            _skip["candle"] += 1
            continue

        # TP and SL calculation
        n_scalp = len(scalp_trades)
        is_scalp_tp = (n_scalp % 4) < SCALP_RATIO
        if is_scalp_tp:
            tp_dist = max(spread_price * 2 + m1_atr, m1_atr * prof["scalp_tp_mult"] * 1.5)
        else:
            tp_dist = max(spread_price * 2 + m1_atr * 1.5, m1_atr * prof["swing_tp_mult"] * 1.5)

        if m1_dir == 1:  # BUY
            entry_price = bar_close + spread_price  # Simulate ask
            # SL = recent 5-bar low - small buffer
            recent_low = entry_df.iloc[max(0,i-5):i+1]["low"].min()
            sl = recent_low - m1_atr * 0.3
            risk = entry_price - sl
            tp = entry_price + tp_dist
        else:  # SELL
            entry_price = bar_close  # Simulate bid
            recent_high = entry_df.iloc[max(0,i-5):i+1]["high"].max()
            sl = recent_high + m1_atr * 0.3
            risk = sl - entry_price
            tp = entry_price - tp_dist

        if risk <= 0:
            _skip["risk"] += 1
            continue
        net_reward = tp_dist - spread_price
        rr = net_reward / risk
        # Debug first few
        if _skip["entered"] == 0 and _skip["rr"] < 3:
            print(f"    DBG: atr={m1_atr:.5f} spread={spread_price:.5f} tp_dist={tp_dist:.5f} "
                  f"risk={risk:.5f} net_rw={net_reward:.5f} rr={rr:.2f}")
        if rr < SCALP_REENTRY_RR_MIN:
            _skip["rr"] += 1
            continue

        # Open position
        _skip["entered"] += 1
        sp = ScalpPosition(
            direction=m1_dir, entry=entry_price, sl=sl, tp=tp,
            open_bar=i, is_scalp=is_scalp_tp
        )
        scalp_positions.append(sp)
        last_reentry_bar = i

    # Debug: scalp filter stats
    print(f"  Scalp filter stats: {_skip}")

    # ========== RESULTS ==========
    results = {
        "symbol": symbol,
        "days": total_days,
        "spread": spread_price,
        "spread_pips": sym.spread,
    }

    # ICT Results
    if ict_trades:
        df_ict = pd.DataFrame(ict_trades)
        wins = df_ict[df_ict["pnl"] > 0]
        losses = df_ict[df_ict["pnl"] < 0]
        total_wins = wins["pnl"].sum() if len(wins) > 0 else 0
        total_losses = abs(losses["pnl"].sum()) if len(losses) > 0 else 0
        pf = total_wins / total_losses if total_losses > 0 else float("inf")
        cum = df_ict["pnl"].cumsum()
        peak = (INITIAL_BALANCE + cum).expanding().max()
        dd = (INITIAL_BALANCE + cum) - peak
        max_dd = dd.min()
        sl2_count = len(df_ict[df_ict["result"] == "SL2"])
        sl_count = len(df_ict[df_ict["result"] == "SL"])
        be_rate = sl2_count / (sl2_count + sl_count) * 100 if (sl2_count + sl_count) > 0 else 0

        results["ict"] = {
            "trades": len(df_ict),
            "net_pnl": round(ict_balance - INITIAL_BALANCE, 2),
            "pf": round(pf, 2),
            "win_rate": round(len(wins) / len(df_ict) * 100, 1) if len(df_ict) > 0 else 0,
            "be_rate": round(be_rate, 0),
            "max_dd": round(max_dd, 2),
            "avg_win": round(wins["pnl"].mean(), 4) if len(wins) > 0 else 0,
            "avg_loss": round(losses["pnl"].mean(), 4) if len(losses) > 0 else 0,
        }
    else:
        results["ict"] = {"trades": 0, "net_pnl": 0, "pf": 0, "win_rate": 0,
                          "be_rate": 0, "max_dd": 0, "avg_win": 0, "avg_loss": 0}

    # Scalp Results
    if scalp_trades:
        df_sc = pd.DataFrame(scalp_trades)
        wins = df_sc[df_sc["pnl"] > 0]
        losses = df_sc[df_sc["pnl"] < 0]
        total_wins = wins["pnl"].sum() if len(wins) > 0 else 0
        total_losses = abs(losses["pnl"].sum()) if len(losses) > 0 else 0
        pf = total_wins / total_losses if total_losses > 0 else float("inf")
        cum = df_sc["pnl"].cumsum()
        peak = (INITIAL_BALANCE + cum).expanding().max()
        dd = (INITIAL_BALANCE + cum) - peak
        max_dd = dd.min()
        be_count = len(df_sc[df_sc["result"] == "BE"])
        sl_count = len(df_sc[df_sc["result"] == "SL"])
        be_rate = be_count / (be_count + sl_count) * 100 if (be_count + sl_count) > 0 else 0

        results["scalp"] = {
            "trades": len(df_sc),
            "net_pnl": round(scalp_balance - INITIAL_BALANCE, 2),
            "pf": round(pf, 2),
            "win_rate": round(len(wins) / len(df_sc) * 100, 1) if len(df_sc) > 0 else 0,
            "be_rate": round(be_rate, 0),
            "max_dd": round(max_dd, 2),
            "avg_win": round(wins["pnl"].mean(), 4) if len(wins) > 0 else 0,
            "avg_loss": round(losses["pnl"].mean(), 4) if len(losses) > 0 else 0,
        }
    else:
        results["scalp"] = {"trades": 0, "net_pnl": 0, "pf": 0, "win_rate": 0,
                           "be_rate": 0, "max_dd": 0, "avg_win": 0, "avg_loss": 0}

    # Combined
    results["combined_pnl"] = round(
        results["ict"]["net_pnl"] + results["scalp"]["net_pnl"], 2)

    return results


def print_results(all_results):
    """Print comparison table."""
    print("\n" + "=" * 80)
    print("  MULTI-SYMBOL BACKTEST RESULTS COMPARISON")
    print("=" * 80)

    # Header
    symbols = [r["symbol"] for r in all_results]
    header = f"{'Metric':<22s}"
    for s in symbols:
        header += f" {s:>18s}"
    print(header)
    print("-" * (22 + 19 * len(symbols)))

    # ICT section
    print("\n--- ICT OTE 3-Split ---")
    metrics = [
        ("Trades", "ict", "trades", "d"),
        ("Net P/L", "ict", "net_pnl", "+.2f"),
        ("Profit Factor", "ict", "pf", ".2f"),
        ("Win Rate", "ict", "win_rate", ".1f"),
        ("BE Rate", "ict", "be_rate", ".0f"),
        ("Max Drawdown", "ict", "max_dd", ".2f"),
        ("Avg Win", "ict", "avg_win", ".4f"),
        ("Avg Loss", "ict", "avg_loss", ".4f"),
    ]
    for label, system, key, fmt in metrics:
        row = f"  {label:<20s}"
        for r in all_results:
            val = r[system][key]
            if fmt.endswith("f"):
                if "pnl" in key.lower() or "dd" in key.lower() or "win" in key.lower() or "loss" in key.lower():
                    row += f" {'$' + format(val, fmt):>17s}"
                elif "rate" in key.lower():
                    row += f" {format(val, fmt) + '%':>17s}"
                else:
                    row += f" {format(val, fmt):>18s}"
            else:
                row += f" {format(val, fmt):>18s}"
        print(row)

    # Scalp section
    print("\n--- Scalp Re-entry ---")
    scalp_metrics = [
        ("Trades", "scalp", "trades", "d"),
        ("Net P/L", "scalp", "net_pnl", "+.2f"),
        ("Profit Factor", "scalp", "pf", ".2f"),
        ("Win Rate", "scalp", "win_rate", ".1f"),
        ("BE Rate", "scalp", "be_rate", ".0f"),
        ("Max Drawdown", "scalp", "max_dd", ".2f"),
    ]
    for label, system, key, fmt in scalp_metrics:
        row = f"  {label:<20s}"
        for r in all_results:
            val = r[system][key]
            if fmt.endswith("f"):
                if "pnl" in key.lower() or "dd" in key.lower():
                    row += f" {'$' + format(val, fmt):>17s}"
                elif "rate" in key.lower():
                    row += f" {format(val, fmt) + '%':>17s}"
                else:
                    row += f" {format(val, fmt):>18s}"
            else:
                row += f" {format(val, fmt):>18s}"
        print(row)

    # Combined
    print("\n--- Combined (ICT + Scalp) ---")
    row = f"  {'Total P/L':<20s}"
    for r in all_results:
        row += f" {'$' + format(r['combined_pnl'], '+.2f'):>17s}"
    print(row)

    row = f"  {'Spread (pts)':<20s}"
    for r in all_results:
        row += f" {format(r['spread_pips'], 'd'):>18s}"
    print(row)

    # Recommendation
    print("\n" + "=" * 80)
    best = max(all_results, key=lambda r: r["combined_pnl"])
    best_ict = max(all_results, key=lambda r: r["ict"]["pf"] if r["ict"]["trades"] > 0 else 0)
    best_scalp = max(all_results, key=lambda r: r["scalp"]["pf"] if r["scalp"]["trades"] > 0 else 0)

    print(f"  RECOMMENDATION:")
    print(f"    Best Combined P/L:    {best['symbol']} (${best['combined_pnl']:+.2f})")
    if best_ict["ict"]["trades"] > 0:
        print(f"    Best ICT PF:          {best_ict['symbol']} (PF {best_ict['ict']['pf']:.2f})")
    if best_scalp["scalp"]["trades"] > 0:
        print(f"    Best Scalp PF:        {best_scalp['symbol']} (PF {best_scalp['scalp']['pf']:.2f})")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Multi-Symbol ICT+Scalp Backtest")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Single symbol to test (e.g. USDJPYm)")
    parser.add_argument("--days", type=int, default=30,
                        help="Lookback days (default: 30)")
    args = parser.parse_args()

    if not mt5.initialize():
        print(f"MT5 init failed: {mt5.last_error()}")
        return

    if args.symbol:
        symbols = [args.symbol]
    else:
        symbols = ["USDJPYm", "EURUSDm"]

    print(f"Running backtest: {', '.join(symbols)} | {args.days} days")
    start = time_mod.time()

    all_results = []
    for sym in symbols:
        if sym not in SYMBOL_PROFILES:
            print(f"  {sym}: No profile defined, skipping")
            continue
        result = run_backtest(sym, args.days)
        if result:
            all_results.append(result)

    mt5.shutdown()

    if all_results:
        print_results(all_results)

    elapsed = time_mod.time() - start
    print(f"\nCompleted in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
