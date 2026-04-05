"""
ICT BOT v3 Visual Trade Report Generator
Generates interactive HTML report with candlestick charts + trade annotations

Usage:
    python trade_report.py                     # Default: v3, london session
    python trade_report.py --session london-ny  # Different session
    python trade_report.py --baseline           # Run v2.1 baseline instead
    python trade_report.py --fib-tp            # Fib Extension TPs (1.0 / 1.618 / 2.618)
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import json
import webbrowser
import argparse
from dataclasses import dataclass, field
from datetime import timedelta, timezone
from pathlib import Path
from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
    detect_order_blocks, detect_fvg, check_price_at_ob_or_fvg,
    get_bsl_ssl_targets, check_m5_pullback_complete,
    get_m5_pullback_result, M5PullbackResult,
    check_sharp_move_cooldown, check_liquidity_swept,
    calc_confluence_score, score_to_min_rr,
    compute_crt_targets, CRTTargets,
    calc_ema, check_ema200_confluence, check_m15_body_confirm,
)

# ── Constants ──
SYMBOL = "XAUUSDm"
SWING_PERIOD = 3
SL_BUFFER = 2.0
MAX_SL = 20.0
MIN_RR = 3.0
CANDLE_RATIO = 0.50
LOT = 0.01
NUM_SPLITS = 3
FIB_LEVELS = [0.618, 0.702, 0.786]
BE_TRIGGER_PTS = 0.5
LOOKBACK_UPPER = 100
PARTIAL_CLOSE_PCT = 0.50
INITIAL_BALANCE = 100.0
JST = timezone(timedelta(hours=9))

# Fib Extension TP levels
FIB_EXT_TP1 = 1.0    # Swing extreme (起点)
FIB_EXT_TP2 = 1.618  # -0.618 extension
FIB_EXT_TP3 = 2.618  # -1.618 extension


def compute_fib_extension_tps(direction, h1_sh, h1_sl):
    """Compute 3 TPs from Fibonacci extensions of H1 swing."""
    rng = h1_sh - h1_sl
    if rng <= 0:
        return None
    if direction > 0:
        return [h1_sh, h1_sl + rng * FIB_EXT_TP2, h1_sl + rng * FIB_EXT_TP3]
    else:
        return [h1_sl, h1_sh - rng * FIB_EXT_TP2, h1_sh - rng * FIB_EXT_TP3]


# ── Data Classes ──
@dataclass
class SubEntry:
    level: float
    filled: bool = False
    fill_price: float = 0.0
    fill_idx: int = -1
    sl: float = 0.0
    tp: float = 0.0
    be_moved: bool = False
    partial_done: bool = False
    closed: bool = False
    close_idx: int = -1
    pnl: float = 0.0
    events: list = field(default_factory=list)


@dataclass
class TradeGroup:
    direction: int = 0
    sub_entries: list = field(default_factory=list)
    open_time: object = None
    open_idx: int = -1
    original_sl: float = 0.0
    original_tp: float = 0.0
    active: bool = False
    swing_high: float = 0.0
    swing_low: float = 0.0
    entry_price: float = 0.0
    h1_bos: int = 0
    m5_ok: bool = True
    conf_score: int = 0
    conf_detail: dict = field(default_factory=dict)
    eff_rr: float = 3.0
    tp_levels: list = field(default_factory=list)  # [TP1, TP2, TP3] for Fib mode
    h1_sh: float = 0.0
    h1_sl: float = 0.0


# ── Utility ──
def calc_ote_levels(sw_high, sw_low, direction):
    rng = sw_high - sw_low
    if direction > 0:
        return [sw_high - rng * f for f in FIB_LEVELS]
    return [sw_low + rng * f for f in FIB_LEVELS]


SESSION_PRESETS = {
    "all":        (0, 0),
    "tokyo-lnny": (9, 7),      # Tokyo→London+NY: JST 09:00-07:00
    "london-ny":  (22, 1),
    "london+ny":  (16, 7),
    "london":     (16, 1),
    "tokyo":      (9, 16),
    "ny":         (1, 7),
}

def in_session(bar_time, session="tokyo-lnny"):
    t = bar_time.tz_localize("UTC").astimezone(JST) if bar_time.tzinfo is None else bar_time.astimezone(JST)
    h = t.hour
    preset = SESSION_PRESETS.get(session)
    if preset is None or preset == (0, 0):
        return True
    start, end = preset
    if start < end:
        return start <= h < end
    else:
        return h >= start or h < end


def to_jst_str(ts):
    """Convert timestamp to JST string"""
    if hasattr(ts, 'tz_localize'):
        t = ts.tz_localize("UTC").astimezone(JST)
    elif hasattr(ts, 'astimezone'):
        t = ts.astimezone(JST)
    else:
        t = pd.Timestamp(ts, tz="UTC").astimezone(JST)
    return t.strftime("%m/%d %H:%M")


# ── Trade Management ──
def manage_trade(tg, bar, sub_pv, bar_idx):
    for se in tg.sub_entries:
        if se.closed:
            continue
        if not se.filled:
            if tg.direction > 0 and bar["low"] <= se.level:
                se.filled, se.fill_price, se.fill_idx = True, se.level, bar_idx
            elif tg.direction < 0 and bar["high"] >= se.level:
                se.filled, se.fill_price, se.fill_idx = True, se.level, bar_idx
            if not se.filled:
                continue
        d = tg.direction
        if d > 0:
            if bar["low"] <= se.sl:
                lot_m = (1 - PARTIAL_CLOSE_PCT) if se.partial_done else 1
                pnl = round((se.sl - se.fill_price) * sub_pv * lot_m, 2)
                r = "SL2" if se.be_moved else "SL"
                se.events.append((bar_idx, r, se.sl, pnl))
                se.closed, se.close_idx, se.pnl = True, bar_idx, pnl
            elif not se.partial_done and bar["high"] >= se.tp:
                pnl = round((se.tp - se.fill_price) * sub_pv * PARTIAL_CLOSE_PCT, 2)
                se.events.append((bar_idx, "TP1", se.tp, pnl))
                se.partial_done = True
                se.sl, se.be_moved = se.fill_price, True
                se.tp += (se.tp - se.fill_price) * 0.5
            elif se.partial_done and bar["high"] >= se.tp:
                pnl = round((se.tp - se.fill_price) * sub_pv * (1 - PARTIAL_CLOSE_PCT), 2)
                se.events.append((bar_idx, "TP2", se.tp, pnl))
                se.closed, se.close_idx, se.pnl = True, bar_idx, pnl
            elif not se.be_moved and (bar["high"] - se.fill_price) >= BE_TRIGGER_PTS:
                se.sl, se.be_moved = se.fill_price, True
        else:
            if bar["high"] >= se.sl:
                lot_m = (1 - PARTIAL_CLOSE_PCT) if se.partial_done else 1
                pnl = round((se.fill_price - se.sl) * sub_pv * lot_m, 2)
                r = "SL2" if se.be_moved else "SL"
                se.events.append((bar_idx, r, se.sl, pnl))
                se.closed, se.close_idx, se.pnl = True, bar_idx, pnl
            elif not se.partial_done and bar["low"] <= se.tp:
                pnl = round((se.fill_price - se.tp) * sub_pv * PARTIAL_CLOSE_PCT, 2)
                se.events.append((bar_idx, "TP1", se.tp, pnl))
                se.partial_done = True
                se.sl, se.be_moved = se.fill_price, True
                se.tp -= (se.fill_price - se.tp) * 0.5
            elif se.partial_done and bar["low"] <= se.tp:
                pnl = round((se.fill_price - se.tp) * sub_pv * (1 - PARTIAL_CLOSE_PCT), 2)
                se.events.append((bar_idx, "TP2", se.tp, pnl))
                se.closed, se.close_idx, se.pnl = True, bar_idx, pnl
            elif not se.be_moved and (se.fill_price - bar["low"]) >= BE_TRIGGER_PTS:
                se.sl, se.be_moved = se.fill_price, True


def manage_trade_structure(tg, bar, sub_pv, bar_idx, entry_df, swing_period):
    """Structure-based SL trailing — weinkya V4 style.

    Instead of aggressive BE, trail SL to structure levels:
    - BUY: trail to higher lows as they form
    - SELL: trail to lower highs as they form
    After TP1 partial close, trail to last structure (not just BE).
    """
    # Get recent swing points for trailing
    ws = max(0, bar_idx - 40)
    w = entry_df.iloc[ws:bar_idx + 1].reset_index(drop=True)
    if len(w) >= 10:
        trail_swings = detect_swings(w, swing_period)
    else:
        trail_swings = []

    for se in tg.sub_entries:
        if se.closed:
            continue
        if not se.filled:
            if tg.direction > 0 and bar["low"] <= se.level:
                se.filled, se.fill_price, se.fill_idx = True, se.level, bar_idx
            elif tg.direction < 0 and bar["high"] >= se.level:
                se.filled, se.fill_price, se.fill_idx = True, se.level, bar_idx
            if not se.filled:
                continue
        d = tg.direction
        if d > 0:
            if bar["low"] <= se.sl:
                lot_m = (1 - PARTIAL_CLOSE_PCT) if se.partial_done else 1
                pnl = round((se.sl - se.fill_price) * sub_pv * lot_m, 2)
                r = "SL2" if se.be_moved else "SL"
                se.events.append((bar_idx, r, se.sl, pnl))
                se.closed, se.close_idx, se.pnl = True, bar_idx, pnl
            elif not se.partial_done and bar["high"] >= se.tp:
                pnl = round((se.tp - se.fill_price) * sub_pv * PARTIAL_CLOSE_PCT, 2)
                se.events.append((bar_idx, "TP1", se.tp, pnl))
                se.partial_done = True
                # Structure trail: find last swing low instead of just BE
                new_sl = se.fill_price  # default = BE
                for sp in reversed(trail_swings):
                    if not sp.is_high and sp.price > se.sl and sp.price < se.fill_price:
                        new_sl = sp.price - 1.0  # 1pt buffer below structure
                        break
                se.sl = max(new_sl, se.fill_price)
                se.be_moved = True
                se.tp += (se.tp - se.fill_price) * 0.5
            elif se.partial_done and bar["high"] >= se.tp:
                pnl = round((se.tp - se.fill_price) * sub_pv * (1 - PARTIAL_CLOSE_PCT), 2)
                se.events.append((bar_idx, "TP2", se.tp, pnl))
                se.closed, se.close_idx, se.pnl = True, bar_idx, pnl
            elif se.partial_done:
                # Progressive structure trail on running position
                for sp in reversed(trail_swings):
                    if not sp.is_high and sp.price > se.sl and sp.price < bar["close"]:
                        se.sl = sp.price - 1.0
                        break
            elif not se.be_moved and (bar["high"] - se.fill_price) >= BE_TRIGGER_PTS:
                se.sl, se.be_moved = se.fill_price, True
        else:
            if bar["high"] >= se.sl:
                lot_m = (1 - PARTIAL_CLOSE_PCT) if se.partial_done else 1
                pnl = round((se.fill_price - se.sl) * sub_pv * lot_m, 2)
                r = "SL2" if se.be_moved else "SL"
                se.events.append((bar_idx, r, se.sl, pnl))
                se.closed, se.close_idx, se.pnl = True, bar_idx, pnl
            elif not se.partial_done and bar["low"] <= se.tp:
                pnl = round((se.fill_price - se.tp) * sub_pv * PARTIAL_CLOSE_PCT, 2)
                se.events.append((bar_idx, "TP1", se.tp, pnl))
                se.partial_done = True
                # Structure trail: find last swing high instead of just BE
                new_sl = se.fill_price
                for sp in reversed(trail_swings):
                    if sp.is_high and sp.price < se.sl and sp.price > se.fill_price:
                        new_sl = sp.price + 1.0
                        break
                se.sl = min(new_sl, se.fill_price)
                se.be_moved = True
                se.tp -= (se.fill_price - se.tp) * 0.5
            elif se.partial_done and bar["low"] <= se.tp:
                pnl = round((se.fill_price - se.tp) * sub_pv * (1 - PARTIAL_CLOSE_PCT), 2)
                se.events.append((bar_idx, "TP2", se.tp, pnl))
                se.closed, se.close_idx, se.pnl = True, bar_idx, pnl
            elif se.partial_done:
                # Progressive structure trail
                for sp in reversed(trail_swings):
                    if sp.is_high and sp.price < se.sl and sp.price > bar["close"]:
                        se.sl = sp.price + 1.0
                        break
            elif not se.be_moved and (se.fill_price - bar["low"]) >= BE_TRIGGER_PTS:
                se.sl, se.be_moved = se.fill_price, True


# ── Record Finalization ──
def finalize_record(tg, trade_id, entry_df):
    events = []
    total_pnl = 0.0
    last_idx = tg.open_idx
    best = "NONE"
    priority = {"TP2": 4, "TP1": 3, "SL": 2, "SL2": 1, "NONE": 0}

    for j, se in enumerate(tg.sub_entries):
        for evt in se.events:
            idx, result, price, pnl = evt
            events.append({
                "sub": j, "idx": idx,
                "time": str(entry_df.iloc[min(idx, len(entry_df) - 1)]["time"]),
                "type": result, "price": round(float(price), 2), "pnl": float(pnl),
            })
            total_pnl += pnl
            last_idx = max(last_idx, idx)
            if priority.get(result, 0) > priority.get(best, 0):
                best = result

    return {
        "id": trade_id,
        "time": str(tg.open_time),
        "time_jst": to_jst_str(tg.open_time),
        "idx": tg.open_idx,
        "dir": tg.direction,
        "dir_str": "BUY" if tg.direction > 0 else "SELL",
        "swing_high": round(float(tg.swing_high), 2),
        "swing_low": round(float(tg.swing_low), 2),
        "entry": round(float(tg.entry_price), 2),
        "sl": round(float(tg.original_sl), 2),
        "tp": round(float(tg.original_tp), 2),
        "tp_levels": [round(float(t), 2) for t in tg.tp_levels] if tg.tp_levels else [],
        "h1_sh": round(float(tg.h1_sh), 2),
        "h1_sl": round(float(tg.h1_sl), 2),
        "ote_levels": [round(float(lv), 2) for lv in calc_ote_levels(tg.swing_high, tg.swing_low, tg.direction)],
        "h1_bos": tg.h1_bos,
        "m5_ok": tg.m5_ok,
        "score": tg.conf_score,
        "detail": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v) for k, v in tg.conf_detail.items()},
        "eff_rr": round(float(tg.eff_rr), 1),
        "events": events,
        "pnl": round(float(total_pnl), 2),
        "result": best,
        "last_idx": last_idx,
    }


# ── Backtest Engine with Recording ──
def run_with_recording(entry_df, upper_df, m5_df, sub_pv, session="london",
                       use_v3=True, use_fib_tp=False,
                       d1_df=None, use_crt_tp=False,
                       use_ema200=False, use_m15_confirm=False,
                       use_pyramiding=False, use_structure_trail=False):
    records = []
    trade_id = 0
    direction = 0
    cached_swings = []
    cached_bos = 0
    tg = TradeGroup()
    n = len(entry_df)
    upper_times = upper_df["time"].values
    m5_times = m5_df["time"].values
    ui = mi = 0
    progress_step = max(1, n // 10)
    h1_sh = 0.0
    h1_sl = 999999.0
    # D1 index for CRT
    d1_times = d1_df["time"].values if d1_df is not None else None
    d1_i = 0
    # 200EMA pre-calculate on M1
    ema200_vals = None
    if use_ema200 and len(entry_df) >= 200:
        ema200_vals = calc_ema(entry_df["close"], 200).values
    # Pyramiding: track last entry index to allow re-entry
    pyramid_cooldown = 30  # min bars between pyramid entries
    last_pyramid_idx = -9999

    for i in range(LOOKBACK_UPPER, n):
        bar = entry_df.iloc[i]
        bt = bar["time"]

        if i % progress_step == 0:
            print(f"  {i * 100 // n}%", end=" ", flush=True)

        if not in_session(bt, session):
            if tg.active:
                manage_trade(tg, bar, sub_pv, i)
                if all(s.closed for s in tg.sub_entries):
                    records.append(finalize_record(tg, trade_id, entry_df))
                    trade_id += 1
                    tg.active = False
            continue

        # Upper TF
        while ui < len(upper_times) - 1 and upper_times[ui + 1] <= bt:
            ui += 1
        us = max(0, ui - LOOKBACK_UPPER + 1)
        if ui + 1 - us >= 10:
            usl = upper_df.iloc[us:ui + 1].reset_index(drop=True)
            usw = detect_swings(usl, SWING_PERIOD)
            cached_swings = usw
            tr = detect_bos_and_mss(usw)
            cached_bos = tr.bos_count
            if tr.direction != 0 and tr.mss_level > 0:
                direction = 0 if check_mss_broken(usl, tr.mss_level, tr.direction) else tr.direction
            # Track H1 swing range for Fib TP
            _sh, _sl = get_recent_swing_range(usw)
            if _sh > 0 and _sl < 999999:
                h1_sh, h1_sl = _sh, _sl

        if tg.active:
            if use_structure_trail:
                manage_trade_structure(tg, bar, sub_pv, i, entry_df, SWING_PERIOD)
            else:
                manage_trade(tg, bar, sub_pv, i)
            if all(s.closed for s in tg.sub_entries):
                records.append(finalize_record(tg, trade_id, entry_df))
                trade_id += 1
                tg.active = False
            elif not use_pyramiding:
                continue
            else:
                # Pyramiding: allow scanning for new entries if cooldown passed
                if i - last_pyramid_idx < pyramid_cooldown:
                    continue
                # Fall through to entry logic for pyramid

        if direction == 0:
            continue

        # M5 check + impulse swing for OTE
        m5_ok = True
        m5_impulse_high = 0.0
        m5_impulse_low = 0.0
        if use_v3:
            while mi < len(m5_times) - 1 and m5_times[mi + 1] <= bt:
                mi += 1
            ms = max(0, mi - 59)
            if mi + 1 - ms >= 20:
                msl = m5_df.iloc[ms:mi + 1].reset_index(drop=True)
                m5_result = get_m5_pullback_result(msl, direction, SWING_PERIOD)
                m5_ok = m5_result.confirmed
                m5_impulse_high = m5_result.impulse_high
                m5_impulse_low = m5_result.impulse_low
                if not m5_ok:
                    continue

        # Sharp cooldown
        if use_v3:
            wcd = entry_df.iloc[max(0, i - 30):i + 1].reset_index(drop=True)
            if check_sharp_move_cooldown(wcd, direction, 3.0, 10):
                continue

        ws = max(0, i - 60)
        w = entry_df.iloc[ws:i + 1].reset_index(drop=True)
        if len(w) < 20:
            continue

        esw = detect_swings(w, SWING_PERIOD)
        if len(esw) < 2:
            continue
        if not detect_entry_mss(esw, w, direction):
            continue

        m1_sh, m1_sl = get_recent_swing_range(esw)
        if m1_sh <= m1_sl:
            continue

        # ★ OTE swing: M5インパルス波を優先、なければM1フォールバック ★
        if m5_impulse_high > 0 and m5_impulse_low > 0 and m5_impulse_high > m5_impulse_low:
            sh, sl_ = m5_impulse_high, m5_impulse_low
        else:
            sh, sl_ = m1_sh, m1_sl

        rng = sh - sl_
        mid = sl_ + rng * 0.5
        p = bar["close"]
        pb = entry_df.iloc[i - 1]

        wr = check_wick_rejection(w, esw, direction)
        obs = detect_order_blocks(w)
        fvgs = detect_fvg(w, min_body_atr_ratio=1.0 if use_v3 else 0.0)
        az, zt = check_price_at_ob_or_fvg(p, obs, fvgs, direction, 2.0, 1.5, True)
        lq = check_liquidity_swept(w, esw, direction)

        oq = 0.0
        if az and zt == "OB":
            for ob in reversed(obs):
                if (ob.is_bullish if direction > 0 else not ob.is_bullish) and not ob.broken:
                    oq = ob.quality
                    break

        ote_ok = check_in_ote_zone(p, sh, sl_, direction > 0)

        # 200EMA confluence
        ema200_near = False
        if use_ema200 and ema200_vals is not None and i < len(ema200_vals):
            ema_val = ema200_vals[i]
            ema200_near = abs(p - ema_val) <= 5.0 or (
                (direction > 0 and p > ema_val and abs(p - ema_val) <= 10.0) or
                (direction < 0 and p < ema_val and abs(p - ema_val) <= 10.0)
            )

        conf_detail = {
            "ote": bool(ote_ok), "ob": bool(az and zt == "OB"),
            "ob_quality": round(float(oq), 2),
            "fvg": bool(az and zt == "FVG"), "wr": bool(wr),
            "lq": bool(lq), "m5": bool(m5_ok), "bos": int(cached_bos),
            "ema200": bool(ema200_near),
        }

        if use_v3:
            score = calc_confluence_score(ote_ok, az and zt == "OB", oq, az and zt == "FVG", wr, lq, m5_ok, cached_bos)
            if ema200_near:
                score += 1
            eff_rr = score_to_min_rr(score, MIN_RR)
        else:
            score = 0
            eff_rr = MIN_RR

        # M15 body confirmation — score boost (NOT hard filter)
        # weinkya: "60点くらいの確定" = quality boost, not absolute requirement
        m15_ok = False
        if use_m15_confirm and len(w) >= 30:
            m15_ok = check_m15_body_confirm(w, direction)
            if m15_ok:
                score += 1

        # Minimum structural confluence (weinkya V4: OTE alone → stopped out)
        has_confluence = az or wr or lq
        if not has_confluence:
            continue

        # Pyramiding: only if existing trade is same direction AND TP1 already hit
        is_pyramid = False
        if use_pyramiding and tg.active and tg.direction == direction:
            any_tp1 = any(se.partial_done for se in tg.sub_entries if se.filled)
            if any_tp1 and score >= 5:  # Require higher score for pyramid
                is_pyramid = True

        # D1 data for CRT TP
        cur_d1 = None
        if use_crt_tp and d1_df is not None and d1_times is not None:
            while d1_i < len(d1_times) - 1 and d1_times[d1_i + 1] <= bt:
                d1_i += 1
            if d1_i >= 1:
                cur_d1 = d1_df.iloc[max(0, d1_i - 5):d1_i + 1].reset_index(drop=True)

        if direction > 0 and p < mid:
            if not ote_ok:
                continue
            er = CANDLE_RATIO * (0.7 if wr else 1) * (0.8 if az else 1)
            if not check_strong_candle(pb, 1, er):
                continue
            sl_p = sl_ - SL_BUFFER
            risk = p - sl_p
            if risk <= 0 or risk > MAX_SL:
                continue

            tp_levels_buy = []
            if use_crt_tp and cur_d1 is not None and len(cur_d1) >= 2:
                crt = compute_crt_targets(1, p, cur_d1, cached_swings)
                if crt.valid and crt.tp1 > p:
                    tp = crt.tp1
                    tp_levels_buy = [crt.tp1, crt.tp2, crt.tp3]
                    rr = (tp - p) / risk
                    if rr < eff_rr:
                        continue
                else:
                    continue
            elif use_fib_tp:
                fib_tps = compute_fib_extension_tps(1, h1_sh, h1_sl)
                if fib_tps is None or fib_tps[0] <= p:
                    continue
                rr = (fib_tps[0] - p) / risk
                if rr < eff_rr:
                    continue
                tp = fib_tps[0]
                tp_levels_buy = fib_tps
            else:
                bi, _ = get_bsl_ssl_targets(cached_swings, p, 1)
                tp = bi if bi > sh else sh
                rr = (tp - p) / risk
                if rr < eff_rr:
                    tp = p + risk * (eff_rr + 0.5)

            if is_pyramid:
                # Pyramiding: add sub-entries to existing group
                ote_lvls = calc_ote_levels(sh, sl_, 1)
                for j, lv in enumerate(ote_lvls):
                    sub_tp = tp_levels_buy[j] if tp_levels_buy else tp
                    se = SubEntry(level=lv, sl=sl_p, tp=sub_tp)
                    if p <= lv:
                        se.filled, se.fill_price, se.fill_idx = True, p, i
                    tg.sub_entries.append(se)
                last_pyramid_idx = i
            else:
                tg = TradeGroup(
                    direction=1, open_time=bt, open_idx=i,
                    original_sl=sl_p, original_tp=tp, active=True,
                    swing_high=sh, swing_low=sl_, entry_price=p,
                    h1_bos=cached_bos, m5_ok=m5_ok,
                    conf_score=score, conf_detail=conf_detail, eff_rr=eff_rr,
                    tp_levels=tp_levels_buy, h1_sh=h1_sh, h1_sl=h1_sl,
                )
                ote_lvls = calc_ote_levels(sh, sl_, 1)
                for j, lv in enumerate(ote_lvls):
                    sub_tp = tp_levels_buy[j] if tp_levels_buy else tp
                    se = SubEntry(level=lv, sl=sl_p, tp=sub_tp)
                    if p <= lv:
                        se.filled, se.fill_price, se.fill_idx = True, p, i
                    tg.sub_entries.append(se)
                last_pyramid_idx = i

        elif direction < 0 and p > mid:
            if not check_in_ote_zone(p, sh, sl_, False):
                continue
            er = CANDLE_RATIO * (0.7 if wr else 1) * (0.8 if az else 1)
            if not check_strong_candle(pb, -1, er):
                continue
            sl_p = sh + SL_BUFFER
            risk = sl_p - p
            if risk <= 0 or risk > MAX_SL:
                continue

            tp_levels_sell = []
            if use_crt_tp and cur_d1 is not None and len(cur_d1) >= 2:
                crt = compute_crt_targets(-1, p, cur_d1, cached_swings)
                if crt.valid and crt.tp1 < p:
                    tp = crt.tp1
                    tp_levels_sell = [crt.tp1, crt.tp2, crt.tp3]
                    rr = (p - tp) / risk
                    if rr < eff_rr:
                        continue
                else:
                    continue
            elif use_fib_tp:
                fib_tps = compute_fib_extension_tps(-1, h1_sh, h1_sl)
                if fib_tps is None or fib_tps[0] >= p:
                    continue
                rr = (p - fib_tps[0]) / risk
                if rr < eff_rr:
                    continue
                tp = fib_tps[0]
                tp_levels_sell = fib_tps
            else:
                si, _ = get_bsl_ssl_targets(cached_swings, p, -1)
                tp = si if si > 0 and si < sl_ else sl_
                rr = (p - tp) / risk
                if rr < eff_rr:
                    tp = p - risk * (eff_rr + 0.5)

            if is_pyramid:
                ote_lvls = calc_ote_levels(sh, sl_, -1)
                for j, lv in enumerate(ote_lvls):
                    sub_tp = tp_levels_sell[j] if tp_levels_sell else tp
                    se = SubEntry(level=lv, sl=sl_p, tp=sub_tp)
                    if p >= lv:
                        se.filled, se.fill_price, se.fill_idx = True, p, i
                    tg.sub_entries.append(se)
                last_pyramid_idx = i
            else:
                tg = TradeGroup(
                    direction=-1, open_time=bt, open_idx=i,
                    original_sl=sl_p, original_tp=tp, active=True,
                    swing_high=sh, swing_low=sl_, entry_price=p,
                    h1_bos=cached_bos, m5_ok=m5_ok,
                    conf_score=score, conf_detail=conf_detail, eff_rr=eff_rr,
                    tp_levels=tp_levels_sell, h1_sh=h1_sh, h1_sl=h1_sl,
                )
                ote_lvls = calc_ote_levels(sh, sl_, -1)
                for j, lv in enumerate(ote_lvls):
                    sub_tp = tp_levels_sell[j] if tp_levels_sell else tp
                    se = SubEntry(level=lv, sl=sl_p, tp=sub_tp)
                    if p >= lv:
                        se.filled, se.fill_price, se.fill_idx = True, p, i
                    tg.sub_entries.append(se)
                last_pyramid_idx = i

    if tg.active:
        records.append(finalize_record(tg, trade_id, entry_df))
    print()
    return records


# ── Candle Window Extraction ──
def extract_candle_windows(records, entry_df, upper_df=None, m5_df=None, before=120, after=60):
    """Extract M1, H1, M5 candle windows around each trade for charting"""
    upper_times = upper_df["time"].values if upper_df is not None else None
    m5_times = m5_df["time"].values if m5_df is not None else None

    def _extract(df, start, end):
        w = df.iloc[start:end]
        return {
            "times": w["time"].dt.strftime("%Y-%m-%d %H:%M").tolist(),
            "opens": [round(float(x), 2) for x in w["open"].values],
            "highs": [round(float(x), 2) for x in w["high"].values],
            "lows": [round(float(x), 2) for x in w["low"].values],
            "closes": [round(float(x), 2) for x in w["close"].values],
        }

    for rec in records:
        trade_time = pd.Timestamp(rec["time"])

        # M1 candles
        m1_start = max(0, rec["idx"] - before)
        m1_end = min(len(entry_df), rec["last_idx"] + after)
        rec["candles"] = _extract(entry_df, m1_start, m1_end)
        rec["candles"]["start_idx"] = int(m1_start)

        # H1 candles (~50 bars before, ~20 after trade)
        if upper_df is not None and upper_times is not None:
            h1_idx = int(np.searchsorted(upper_times, trade_time.to_datetime64(), side="right")) - 1
            h1_idx = max(0, min(h1_idx, len(upper_df) - 1))
            h1_start = max(0, h1_idx - 50)
            h1_end = min(len(upper_df), h1_idx + 20)
            rec["h1_candles"] = _extract(upper_df, h1_start, h1_end)
            rec["h1_candles"]["trade_bar"] = h1_idx - h1_start

        # M5 candles (~60 bars before, ~30 after trade)
        if m5_df is not None and m5_times is not None:
            m5_idx = int(np.searchsorted(m5_times, trade_time.to_datetime64(), side="right")) - 1
            m5_idx = max(0, min(m5_idx, len(m5_df) - 1))
            m5_start = max(0, m5_idx - 60)
            m5_end = min(len(m5_df), m5_idx + 30)
            rec["m5_candles"] = _extract(m5_df, m5_start, m5_end)
            rec["m5_candles"]["trade_bar"] = m5_idx - m5_start

    return records


# ── Summary Stats ──
def calc_summary(records):
    if not records:
        return {}
    all_events = []
    for r in records:
        all_events.extend(r["events"])
    if not all_events:
        return {}
    df = pd.DataFrame(all_events)
    w = df[df["pnl"] > 0]["pnl"].sum()
    l = abs(df[df["pnl"] < 0]["pnl"].sum()) if len(df[df["pnl"] < 0]) > 0 else 0
    pf = round(w / l, 2) if l > 0 else 999
    net = round(df["pnl"].sum(), 2)
    cum = INITIAL_BALANCE + df["pnl"].cumsum()
    dd = round(float((cum - cum.expanding().max()).min()), 2)
    sl_n = len(df[df["type"] == "SL"])
    sl2_n = len(df[df["type"] == "SL2"])
    tp1_n = len(df[df["type"] == "TP1"])
    tp2_n = len(df[df["type"] == "TP2"])
    be_rate = round(sl2_n / (sl_n + sl2_n) * 100) if (sl_n + sl2_n) > 0 else 0
    wr = round(len(df[df["pnl"] > 0]) / len(df) * 100, 1)
    # Equity curve
    eq = (INITIAL_BALANCE + df["pnl"].cumsum()).round(2).tolist()
    return {
        "net": net, "pf": pf, "dd": dd, "wr": wr, "be_rate": be_rate,
        "total_events": len(df), "trade_groups": len(records),
        "tp1": tp1_n, "tp2": tp2_n, "sl": sl_n, "sl2": sl2_n,
        "equity": eq,
    }


# ── HTML Report Generator ──
def generate_html(records, summary, version_label, output_path):
    # Filter: only trades with actual events (skip unfilled groups)
    active_records = [r for r in records if r["events"]]

    trades_json = json.dumps(active_records, ensure_ascii=False)
    summary_json = json.dumps(summary, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<title>ICT BOT {version_label} Trade Report</title>
<script src="https://cdn.plot.ly/plotly-2.35.0.min.js"></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#0f0f1a; color:#e0e0e0; font-family:'Segoe UI',system-ui,sans-serif; }}
.header {{ background:#161625; padding:16px 24px; border-bottom:1px solid #2a2a4a; }}
.header h1 {{ font-size:20px; color:#fff; margin-bottom:8px; }}
.stats {{ display:flex; gap:24px; flex-wrap:wrap; }}
.stat {{ text-align:center; }}
.stat .val {{ font-size:22px; font-weight:700; }}
.stat .lbl {{ font-size:11px; color:#888; text-transform:uppercase; }}
.stat .val.pos {{ color:#26a69a; }}
.stat .val.neg {{ color:#ef5350; }}
.main {{ display:flex; height:calc(100vh - 90px); }}
.sidebar {{ width:280px; min-width:280px; background:#12121f; border-right:1px solid #2a2a4a; overflow-y:auto; }}
.filter-bar {{ display:flex; padding:8px; gap:4px; border-bottom:1px solid #2a2a4a; flex-wrap:wrap; }}
.filter-btn {{ background:#1e1e35; border:1px solid #3a3a5a; color:#ccc; padding:4px 10px; border-radius:4px; cursor:pointer; font-size:12px; }}
.filter-btn.active {{ background:#2196F3; color:#fff; border-color:#2196F3; }}
.trade-item {{ padding:10px 12px; border-bottom:1px solid #1e1e35; cursor:pointer; transition:background 0.15s; }}
.trade-item:hover {{ background:#1a1a30; }}
.trade-item.selected {{ background:#1e2d4a; border-left:3px solid #2196F3; }}
.trade-item .top {{ display:flex; justify-content:space-between; align-items:center; }}
.trade-item .dir {{ font-weight:700; font-size:13px; }}
.trade-item .dir.buy {{ color:#26a69a; }}
.trade-item .dir.sell {{ color:#ef5350; }}
.trade-item .pnl {{ font-weight:600; font-size:13px; }}
.trade-item .pnl.pos {{ color:#26a69a; }}
.trade-item .pnl.neg {{ color:#ef5350; }}
.trade-item .meta {{ font-size:11px; color:#888; margin-top:2px; }}
.trade-item .result-badge {{ display:inline-block; padding:1px 6px; border-radius:3px; font-size:10px; font-weight:600; }}
.badge-TP1,.badge-TP2 {{ background:#1b3a30; color:#26a69a; }}
.badge-SL {{ background:#3a1b1b; color:#ef5350; }}
.badge-SL2 {{ background:#2a2a3a; color:#888; }}
.content {{ flex:1; display:flex; flex-direction:column; overflow:hidden; }}
.upper-charts {{ display:flex; height:33%; min-height:170px; border-bottom:1px solid #2a2a4a; }}
.tf-chart {{ flex:1; position:relative; overflow:hidden; }}
.tf-divider {{ width:1px; background:#2a2a4a; }}
.tf-label {{ position:absolute; top:4px; left:8px; font-size:10px; color:#555; z-index:10; font-weight:700; letter-spacing:0.5px; pointer-events:none; }}
.m1-chart {{ flex:1; min-height:0; position:relative; }}
.chart-toolbar {{ position:absolute; top:6px; right:12px; z-index:20; display:flex; gap:4px; }}
.chart-toolbar button {{ background:#1e1e35; border:1px solid #3a3a5a; color:#ccc; padding:3px 10px; border-radius:3px; cursor:pointer; font-size:11px; transition:all 0.15s; }}
.chart-toolbar button:hover {{ background:#2a2a4a; color:#fff; }}
.chart-toolbar button.active {{ background:#2196F3; color:#fff; border-color:#2196F3; }}
.info-panel {{ background:#161625; border-top:1px solid #2a2a4a; padding:16px 20px; max-height:220px; overflow-y:auto; }}
.info-grid {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px; }}
.info-section h3 {{ font-size:13px; color:#2196F3; margin-bottom:6px; }}
.info-section p {{ font-size:12px; line-height:1.6; color:#ccc; }}
.info-section .check {{ color:#26a69a; }}
.info-section .cross {{ color:#ef5350; }}
.flow-box {{ background:#1a1a2e; border:1px solid #2a2a4a; border-radius:6px; padding:12px; margin-top:10px; font-size:12px; line-height:1.8; }}
.flow-box .step {{ padding:2px 0; }}
.flow-box .step.active {{ color:#fff; font-weight:600; }}
.equity-mini {{ height:60px; margin-top:8px; }}
.no-trade {{ display:flex; align-items:center; justify-content:center; height:100%; color:#666; font-size:16px; }}
</style>
</head>
<body>

<div class="header">
  <h1>ICT BOT {version_label} Trade Report</h1>
  <div class="stats" id="stats-bar"></div>
</div>

<div class="main">
  <div class="sidebar">
    <div class="filter-bar" id="filter-bar"></div>
    <div id="trade-list"></div>
  </div>
  <div class="content">
    <div class="upper-charts">
      <div class="tf-chart" id="h1-chart"><div class="tf-label">H1 \u74b0\u5883\u8a8d\u8b58</div></div>
      <div class="tf-divider"></div>
      <div class="tf-chart" id="m5-chart"><div class="tf-label">M5 \u30d7\u30eb\u30d0\u30c3\u30af</div></div>
    </div>
    <div class="m1-chart" id="m1-chart">
      <div class="tf-label">M1 \u30a8\u30f3\u30c8\u30ea\u30fc</div>
      <div class="no-trade" id="placeholder">\u5de6\u306e\u30ea\u30b9\u30c8\u304b\u3089\u30c8\u30ec\u30fc\u30c9\u3092\u9078\u629e\u3057\u3066\u304f\u3060\u3055\u3044</div>
    </div>
    <div class="info-panel" id="info-panel" style="display:none;"></div>
  </div>
</div>

<script>
const TRADES = {trades_json};
const SUMMARY = {summary_json};

// ── Render Stats Bar ──
function renderStats() {{
  const s = SUMMARY;
  const bar = document.getElementById('stats-bar');
  const items = [
    ['Net P/L', '$' + (s.net > 0 ? '+' : '') + s.net.toFixed(2), s.net >= 0 ? 'pos' : 'neg'],
    ['Profit Factor', s.pf.toFixed(2), s.pf >= 2 ? 'pos' : 'neg'],
    ['Max DD', '$' + s.dd.toFixed(2), 'neg'],
    ['Win Rate', s.wr + '%', s.wr >= 5 ? 'pos' : 'neg'],
    ['BE Rate', s.be_rate + '%', 'pos'],
    ['Groups', s.trade_groups, ''],
    ['Events', s.total_events, ''],
    ['TP1', s.tp1, 'pos'],
    ['TP2', s.tp2, 'pos'],
    ['SL', s.sl, 'neg'],
    ['SL2/BE', s.sl2, ''],
  ];
  bar.innerHTML = items.map(([lbl, val, cls]) =>
    `<div class="stat"><div class="val ${{cls}}">${{val}}</div><div class="lbl">${{lbl}}</div></div>`
  ).join('');
}}

// ── Render Filter Buttons ──
function renderFilters() {{
  const bar = document.getElementById('filter-bar');
  const counts = {{}};
  TRADES.forEach(t => {{ counts[t.result] = (counts[t.result] || 0) + 1; }});
  const filters = [
    ['ALL', TRADES.length],
    ['TP1', counts['TP1'] || 0],
    ['TP2', counts['TP2'] || 0],
    ['SL', counts['SL'] || 0],
    ['SL2', counts['SL2'] || 0],
  ];
  bar.innerHTML = filters.map(([f, n], i) =>
    `<button class="filter-btn ${{i === 0 ? 'active' : ''}}" data-filter="${{f}}" onclick="applyFilter('${{f}}', this)">${{f}} (${{n}})</button>`
  ).join('');
}}

let currentFilter = 'ALL';
function applyFilter(filter, btn) {{
  currentFilter = filter;
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderTradeList();
}}

// ── Render Trade List ──
function renderTradeList() {{
  const list = document.getElementById('trade-list');
  const filtered = currentFilter === 'ALL' ? TRADES : TRADES.filter(t => t.result === currentFilter);
  list.innerHTML = filtered.map(t => {{
    const pnlCls = t.pnl >= 0 ? 'pos' : 'neg';
    const dirCls = t.dir > 0 ? 'buy' : 'sell';
    return `<div class="trade-item" data-id="${{t.id}}" onclick="selectTrade(${{t.id}})">
      <div class="top">
        <span class="dir ${{dirCls}}">#${{t.id + 1}} ${{t.dir_str}}</span>
        <span class="pnl ${{pnlCls}}">${{t.pnl >= 0 ? '+' : ''}}$$${{t.pnl.toFixed(2)}}</span>
      </div>
      <div class="meta">
        ${{t.time_jst}} &nbsp;
        <span class="result-badge badge-${{t.result}}">${{t.result}}</span>
        &nbsp; Score:${{t.score}} RR:${{t.eff_rr}}
      </div>
    </div>`;
  }}).join('');
}}

// ── Shared chart helpers ──
const DARK_LAYOUT = {{
  paper_bgcolor: '#0f0f1a', plot_bgcolor: '#0f0f1a',
  font: {{color: '#e0e0e0', size: 10}},
  showlegend: false, dragmode: 'pan',
}};
const PLOTLY_CFG = {{responsive: true, scrollZoom: true, displayModeBar: false}};

// H1 Fib levels: retracement (0, 0.5, 0.618, 0.786, 1.0) + extension (1.618, 2.618)
// BUY: measured from high (swing top = 0, swing bottom = 1), pullback into discount
// SELL: measured from low (swing bottom = 0, swing top = 1), pullback into premium
function calcH1Fibs(t) {{
  if (!t.h1_sh || !t.h1_sl || t.h1_sh <= t.h1_sl) return null;
  const rng = t.h1_sh - t.h1_sl;
  const fibs = [0, 0.5, 0.618, 0.786, 1.0];
  const exts = [1.618, 2.618];
  const levels = [];
  if (t.dir > 0) {{
    // BUY: 0 = swing high (起点), 1 = swing low
    fibs.forEach(f => levels.push({{ fib: f, price: t.h1_sh - rng * f }}));
    exts.forEach(f => levels.push({{ fib: f, price: t.h1_sl + rng * f }}));  // extension beyond high
  }} else {{
    // SELL: 0 = swing low (起点), 1 = swing high
    fibs.forEach(f => levels.push({{ fib: f, price: t.h1_sl + rng * f }}));
    exts.forEach(f => levels.push({{ fib: f, price: t.h1_sh - rng * f }}));  // extension beyond low
  }}
  // OTE zone bounds (0.618 - 0.786 retracement)
  const oteHigh = levels.find(l => l.fib === 0.618).price;
  const oteLow = levels.find(l => l.fib === 0.786).price;
  return {{
    levels: levels,
    oteHigh: Math.max(oteHigh, oteLow),
    oteLow: Math.min(oteHigh, oteLow),
  }};
}}
// Backward compat wrapper
function calcH1OTE(t) {{
  const f = calcH1Fibs(t);
  if (!f) return null;
  return {{ high: f.oteHigh, low: f.oteLow }};
}}

// Draw H1 Fib levels (lines + OTE band) into shapes/annotations arrays
function drawH1Fibs(t, shapes, annotations, x0, x1, labelX, labelAnchor) {{
  const f = calcH1Fibs(t);
  if (!f) return;
  // OTE zone band (cyan)
  shapes.push({{type:'rect', x0:x0, x1:x1, y0:f.oteLow, y1:f.oteHigh,
    fillcolor:'rgba(0,188,212,0.12)', line:{{width:0}}}});
  // Fib level lines + labels
  const fibColors = {{
    0:     'rgba(0,188,212,0.25)',  // swing extreme (起点)
    0.5:   'rgba(0,188,212,0.18)',  // 50%
    0.618: 'rgba(0,188,212,0.35)',  // OTE top
    0.786: 'rgba(0,188,212,0.35)',  // OTE bottom
    1.0:   'rgba(0,188,212,0.25)',  // swing end
    1.618: 'rgba(124,77,255,0.30)', // TP2 extension
    2.618: 'rgba(124,77,255,0.20)', // TP3 extension
  }};
  const fibDash = {{
    0: 'solid', 0.5: 'dot', 0.618: 'dot', 0.786: 'dot', 1.0: 'solid',
    1.618: 'dash', 2.618: 'dash',
  }};
  f.levels.forEach(l => {{
    const color = fibColors[l.fib] || 'rgba(0,188,212,0.2)';
    const dash = fibDash[l.fib] || 'dot';
    const w = (l.fib === 0 || l.fib === 1.0) ? 1.5 : 1;
    shapes.push({{type:'line', x0:x0, x1:x1, y0:l.price, y1:l.price,
      line:{{color:color, width:w, dash:dash}}}});
    // Label
    let label = l.fib.toString();
    if (l.fib === 0) label = 'H1 0 (\u8d77\u70b9)';
    else if (l.fib === 1.0) label = 'H1 1.0';
    else if (l.fib === 1.618) label = 'H1 -0.618';
    else if (l.fib === 2.618) label = 'H1 -1.618';
    else label = 'H1 ' + l.fib;
    const lColor = l.fib >= 1.618 ? 'rgba(124,77,255,0.6)' : 'rgba(0,188,212,0.55)';
    annotations.push({{x:labelX, y:l.price, text:label + ' ' + l.price.toFixed(2),
      showarrow:false, font:{{size:8, color:lColor}}, xanchor:labelAnchor}});
  }});
}}

function makeCandleTrace(c, name) {{
  return {{
    type: 'candlestick', x: c.times,
    open: c.opens, high: c.highs, low: c.lows, close: c.closes,
    increasing: {{line: {{color: '#26a69a'}}, fillcolor: '#26a69a'}},
    decreasing: {{line: {{color: '#ef5350'}}, fillcolor: '#ef5350'}},
    name: name,
  }};
}}

// ── H1 Chart ──
function renderH1Chart(t) {{
  const el = document.getElementById('h1-chart');
  if (!t.h1_candles) {{ el.innerHTML = '<div class="tf-label">H1 \u74b0\u5883\u8a8d\u8b58</div><div class="no-trade">No H1 data</div>'; return; }}
  const c = t.h1_candles;
  const trace = makeCandleTrace(c, 'H1');
  const ft = c.times[0], lt = c.times[c.times.length - 1];
  const tb = Math.max(0, Math.min(c.trade_bar || 0, c.times.length - 1));
  const tradeTime = c.times[tb];
  const shapes = [
    {{type:'line', x0:tradeTime, x1:tradeTime, y0:0, y1:1, yref:'paper', line:{{color:'#2196F3', width:2, dash:'dash'}}}},
    {{type:'line', x0:ft, x1:lt, y0:t.swing_high, y1:t.swing_high, line:{{color:'rgba(255,193,7,0.5)', width:1, dash:'dot'}}}},
    {{type:'line', x0:ft, x1:lt, y0:t.swing_low, y1:t.swing_low, line:{{color:'rgba(255,193,7,0.5)', width:1, dash:'dot'}}}},
    {{type:'line', x0:ft, x1:lt, y0:t.entry, y1:t.entry, line:{{color:'#2196F3', width:1, dash:'dot'}}}},
  ];
  const annotations = [
    {{x:lt, y:t.swing_high, text:'SwH', showarrow:false, font:{{size:9, color:'rgba(255,193,7,0.7)'}}, xanchor:'left'}},
    {{x:lt, y:t.swing_low, text:'SwL', showarrow:false, font:{{size:9, color:'rgba(255,193,7,0.7)'}}, xanchor:'left'}},
  ];
  // H1 Fib levels (0, 0.5, 0.618, 0.786, 1.0, 1.618, 2.618) + OTE band
  drawH1Fibs(t, shapes, annotations, ft, lt, ft, 'right');
  // Auto-fit: Y range from all H1 Fib levels, X centered on trade bar
  const yPrices = [t.swing_high, t.swing_low, t.entry, t.sl];
  if (t.tp_levels && t.tp_levels.length) t.tp_levels.forEach(v => yPrices.push(v));
  else yPrices.push(t.tp);
  if (t.h1_sh) yPrices.push(t.h1_sh, t.h1_sl);
  const h1f = calcH1Fibs(t);
  if (h1f) h1f.levels.forEach(l => yPrices.push(l.price));
  const yMin = Math.min(...yPrices), yMax = Math.max(...yPrices);
  const yPad = (yMax - yMin) * 0.15 || 5;
  const xStart = Math.max(0, tb - 20);
  const xEnd = Math.min(c.times.length - 1, tb + 10);

  const dirIcon = t.dir > 0 ? '\u2191' : '\u2193';
  const layout = {{...DARK_LAYOUT,
    margin: {{l:50, r:50, t:30, b:25}},
    title: {{text: `H1 ${{dirIcon}} BOS \u00d7${{t.h1_bos}}`, font: {{size: 12, color: '#888'}}}},
    xaxis: {{type:'category', showgrid:false, nticks:10, tickangle:-30, color:'#555', rangeslider:{{visible:false}}, tickfont:{{size:9}}, range:[xStart, xEnd]}},
    yaxis: {{showgrid:true, gridcolor:'#1e1e35', color:'#666', side:'right', tickfont:{{size:9}}, range:[yMin - yPad, yMax + yPad]}},
    shapes, annotations,
  }};
  Plotly.newPlot('h1-chart', [trace], layout, PLOTLY_CFG);
}}

// ── M5 Chart ──
function renderM5Chart(t) {{
  const el = document.getElementById('m5-chart');
  if (!t.m5_candles) {{ el.innerHTML = '<div class="tf-label">M5 \u30d7\u30eb\u30d0\u30c3\u30af</div><div class="no-trade">No M5 data</div>'; return; }}
  const c = t.m5_candles;
  const trace = makeCandleTrace(c, 'M5');
  const ft = c.times[0], lt = c.times[c.times.length - 1];
  const tb = Math.max(0, Math.min(c.trade_bar || 0, c.times.length - 1));
  const tradeTime = c.times[tb];
  const shapes = [
    {{type:'line', x0:tradeTime, x1:tradeTime, y0:0, y1:1, yref:'paper', line:{{color:'#2196F3', width:2, dash:'dash'}}}},
    {{type:'line', x0:ft, x1:lt, y0:t.entry, y1:t.entry, line:{{color:'#2196F3', width:1, dash:'dot'}}}},
    {{type:'line', x0:ft, x1:lt, y0:t.sl, y1:t.sl, line:{{color:'rgba(239,83,80,0.4)', width:1, dash:'dash'}}}},
  ];
  // H1 Fib levels + OTE band
  const m5Anno = [];
  drawH1Fibs(t, shapes, m5Anno, ft, lt, ft, 'right');
  // M5 chart: show TP levels
  if (t.tp_levels && t.tp_levels.length === 3) {{
    const tpColors = ['rgba(38,166,154,0.6)', 'rgba(0,188,212,0.4)', 'rgba(124,77,255,0.3)'];
    t.tp_levels.forEach((lv, i) => {{
      shapes.push({{type:'line', x0:ft, x1:lt, y0:lv, y1:lv, line:{{color:tpColors[i], width:1, dash:'dash'}}}});
    }});
  }} else {{
    shapes.push({{type:'line', x0:ft, x1:lt, y0:t.tp, y1:t.tp, line:{{color:'rgba(38,166,154,0.4)', width:1, dash:'dash'}}}});
  }}
  // Auto-fit: Y range from trade levels + H1 Fib levels
  const yPrices = [t.entry, t.sl];
  if (t.tp_levels && t.tp_levels.length) t.tp_levels.forEach(v => yPrices.push(v));
  else yPrices.push(t.tp);
  t.ote_levels.forEach(v => yPrices.push(v));
  const h1f5 = calcH1Fibs(t);
  if (h1f5) h1f5.levels.forEach(l => yPrices.push(l.price));
  const yMin = Math.min(...yPrices), yMax = Math.max(...yPrices);
  const yPad = (yMax - yMin) * 0.15 || 3;
  const xStart = Math.max(0, tb - 25);
  const xEnd = Math.min(c.times.length - 1, tb + 15);

  const mssLabel = t.m5_ok ? '\u2713 MSS\u8EE2\u63DB\u6E08' : '\u2717 \u672A\u8EE2\u63DB';
  const mssColor = t.m5_ok ? '#26a69a' : '#ef5350';
  const layout = {{...DARK_LAYOUT,
    margin: {{l:50, r:50, t:30, b:25}},
    title: {{text: `M5 ${{mssLabel}}`, font: {{size: 12, color: mssColor}}}},
    xaxis: {{type:'category', showgrid:false, nticks:10, tickangle:-30, color:'#555', rangeslider:{{visible:false}}, tickfont:{{size:9}}, range:[xStart, xEnd]}},
    yaxis: {{showgrid:true, gridcolor:'#1e1e35', color:'#666', side:'right', tickfont:{{size:9}}, range:[yMin - yPad, yMax + yPad]}},
    shapes, annotations: m5Anno,
  }};
  Plotly.newPlot('m5-chart', [trace], layout, PLOTLY_CFG);
}}

// ── Select & Render Trade ──
let selectedId = -1;
function selectTrade(id) {{
  selectedId = id;
  _fitMode = 'fit';  // Always start auto-fitted on trade selection
  document.querySelectorAll('.trade-item').forEach(el => {{
    el.classList.toggle('selected', parseInt(el.dataset.id) === id);
  }});
  const t = TRADES.find(x => x.id === id);
  if (!t || !t.candles) return;
  renderH1Chart(t);
  renderM5Chart(t);
  renderM1Chart(t);
  renderInfo(t);
}}

// ── Auto-fit range calculator ──
function calcFitRange(t) {{
  const c = t.candles;
  const hasFibTPs = t.tp_levels && t.tp_levels.length === 3;
  const entryIdx = t.idx - c.start_idx;

  // Y: gather all trade-relevant prices (including H1 OTE zone)
  const yP = [t.entry, t.sl];
  if (hasFibTPs) t.tp_levels.forEach(v => yP.push(v));
  else yP.push(t.tp);
  t.ote_levels.forEach(v => yP.push(v));
  t.events.forEach(e => yP.push(e.price));
  const h1oteFit = calcH1OTE(t);
  if (h1oteFit) {{ yP.push(h1oteFit.high, h1oteFit.low); }}
  const yMin = Math.min(...yP), yMax = Math.max(...yP);
  const yPad = (yMax - yMin) * 0.12 || 3;

  // X: entry to last event, with padding
  const evtIndices = t.events.map(e => e.idx - c.start_idx).filter(i => i >= 0 && i < c.times.length);
  const lastEvtIdx = evtIndices.length ? Math.max(...evtIndices) : entryIdx;
  const tradeBars = lastEvtIdx - entryIdx;
  const padBefore = Math.max(15, Math.round(tradeBars * 0.25));
  const padAfter = Math.max(10, Math.round(tradeBars * 0.2));
  const xStart = Math.max(0, entryIdx - padBefore);
  const xEnd = Math.min(c.times.length - 1, lastEvtIdx + padAfter);

  return {{ yRange: [yMin - yPad, yMax + yPad], xRange: [xStart, xEnd] }};
}}

let _currentTrade = null;
let _fitMode = 'fit';  // 'fit' or 'full'

function setFitMode(mode) {{
  _fitMode = mode;
  document.querySelectorAll('.chart-toolbar button').forEach(b => b.classList.remove('active'));
  const btn = document.querySelector(`.chart-toolbar button[data-mode="${{mode}}"]`);
  if (btn) btn.classList.add('active');
  if (_currentTrade) renderM1Chart(_currentTrade);
}}

function renderM1Chart(t) {{
  _currentTrade = t;
  const c = t.candles;
  const placeholder = document.getElementById('placeholder');
  if (placeholder) placeholder.style.display = 'none';

  // Ensure toolbar exists
  let toolbar = document.querySelector('#m1-chart .chart-toolbar');
  if (!toolbar) {{
    toolbar = document.createElement('div');
    toolbar.className = 'chart-toolbar';
    toolbar.innerHTML = `
      <button data-mode="fit" class="active" onclick="setFitMode('fit')">Fit Trade</button>
      <button data-mode="entry" onclick="setFitMode('entry')">Entry Zone</button>
      <button data-mode="full" onclick="setFitMode('full')">Full</button>
    `;
    document.getElementById('m1-chart').appendChild(toolbar);
  }}
  // Update active state
  toolbar.querySelectorAll('button').forEach(b => b.classList.toggle('active', b.dataset.mode === _fitMode));

  const trace = {{
    type: 'candlestick',
    x: c.times,
    open: c.opens, high: c.highs, low: c.lows, close: c.closes,
    increasing: {{line: {{color: '#26a69a'}}, fillcolor: '#26a69a'}},
    decreasing: {{line: {{color: '#ef5350'}}, fillcolor: '#ef5350'}},
    name: 'M1',
  }};

  // Entry time in candle array
  const entryTimeIdx = t.idx - c.start_idx;
  const entryTime = c.times[Math.max(0, Math.min(entryTimeIdx, c.times.length - 1))];

  // Event markers
  const markerX = [entryTime];
  const markerY = [t.entry];
  const markerText = [t.dir_str + ' Entry\\n' + t.entry.toFixed(2)];
  const markerColor = [t.dir > 0 ? '#2196F3' : '#FF9800'];
  const markerSymbol = [t.dir > 0 ? 'triangle-up' : 'triangle-down'];
  const markerSize = [14];

  t.events.forEach(evt => {{
    const evtIdx = evt.idx - c.start_idx;
    if (evtIdx >= 0 && evtIdx < c.times.length) {{
      markerX.push(c.times[evtIdx]);
      markerY.push(evt.price);
      markerText.push(evt.type + '\\n$' + (evt.pnl >= 0 ? '+' : '') + evt.pnl.toFixed(2));
      if (evt.type === 'TP1' || evt.type === 'TP2') {{
        markerColor.push('#26a69a');
        markerSymbol.push('star');
      }} else if (evt.type === 'SL') {{
        markerColor.push('#ef5350');
        markerSymbol.push('x');
      }} else {{
        markerColor.push('#888');
        markerSymbol.push('circle');
      }}
      markerSize.push(12);
    }}
  }});

  const markers = {{
    type: 'scatter', mode: 'markers+text',
    x: markerX, y: markerY,
    text: markerText, textposition: 'top center',
    textfont: {{size: 10, color: '#fff'}},
    marker: {{color: markerColor, symbol: markerSymbol, size: markerSize, line: {{width: 1, color: '#fff'}}}},
    name: 'Events', hoverinfo: 'text',
  }};

  // OTE zone
  const oteMin = Math.min(...t.ote_levels);
  const oteMax = Math.max(...t.ote_levels);
  const firstTime = c.times[0];
  const lastTime = c.times[c.times.length - 1];

  const hasFibTPs = t.tp_levels && t.tp_levels.length === 3;
  const shapes = [
    // SL line
    {{type:'line', x0:firstTime, x1:lastTime, y0:t.sl, y1:t.sl, line:{{color:'#ef5350', width:1, dash:'dash'}}}},
    // Entry line
    {{type:'line', x0:firstTime, x1:lastTime, y0:t.entry, y1:t.entry, line:{{color:'#2196F3', width:1, dash:'dot'}}}},
    // M1 OTE zone (yellow)
    {{type:'rect', x0:firstTime, x1:lastTime, y0:oteMin, y1:oteMax,
      fillcolor:'rgba(255,193,7,0.08)', line:{{width:0}}}},
  ];

  // TP lines: Fib mode = 3 separate lines, otherwise single TP
  if (hasFibTPs) {{
    const tpColors = ['#26a69a', '#00bcd4', '#7c4dff'];
    const tpLabels = ['TP1 (1.0)', 'TP2 (1.618)', 'TP3 (2.618)'];
    t.tp_levels.forEach((lv, i) => {{
      shapes.push({{type:'line', x0:firstTime, x1:lastTime, y0:lv, y1:lv,
        line:{{color:tpColors[i], width: i === 0 ? 2 : 1, dash: i === 0 ? 'dash' : 'dot'}}}});
    }});
  }} else {{
    shapes.push({{type:'line', x0:firstTime, x1:lastTime, y0:t.tp, y1:t.tp, line:{{color:'#26a69a', width:1, dash:'dash'}}}});
  }}

  // OTE level lines (M1)
  t.ote_levels.forEach((lv, i) => {{
    shapes.push({{type:'line', x0:firstTime, x1:lastTime, y0:lv, y1:lv,
      line:{{color:'rgba(255,193,7,0.3)', width:1, dash:'dot'}}}});
  }});

  // H1 Fib levels + OTE band — use separate annotation array, merge later
  const h1FibAnno = [];
  drawH1Fibs(t, shapes, h1FibAnno, firstTime, lastTime, firstTime, 'right');

  // Annotations — positioned at right edge of VISIBLE range, not full data
  const fit = calcFitRange(t);
  const annoIdx = _fitMode === 'full' ? c.times.length - 1 : fit.xRange[1];
  const annoTime = c.times[Math.min(annoIdx, c.times.length - 1)];

  const annotations = [
    {{x:annoTime, y:t.sl, text:'SL ' + t.sl.toFixed(2), showarrow:false, font:{{size:10, color:'#ef5350'}}, xanchor:'left'}},
    {{x:annoTime, y:t.entry, text:'Entry ' + t.entry.toFixed(2), showarrow:false, font:{{size:10, color:'#2196F3'}}, xanchor:'left'}},
  ];

  // TP annotations: Fib mode = 3 labels, otherwise single
  if (hasFibTPs) {{
    const tpColors = ['#26a69a', '#00bcd4', '#7c4dff'];
    const tpLabels = ['TP1 (1.0)', 'TP2 (1.618)', 'TP3 (2.618)'];
    t.tp_levels.forEach((lv, i) => {{
      annotations.push({{x:annoTime, y:lv, text:tpLabels[i] + ' ' + lv.toFixed(2), showarrow:false, font:{{size:10, color:tpColors[i]}}, xanchor:'left'}});
    }});
  }} else {{
    annotations.push({{x:annoTime, y:t.tp, text:'TP ' + t.tp.toFixed(2), showarrow:false, font:{{size:10, color:'#26a69a'}}, xanchor:'left'}});
  }}

  t.ote_levels.forEach((lv, i) => {{
    const fibs = ['0.618', '0.702', '0.786'];
    annotations.push({{x:firstTime, y:lv, text:fibs[i], showarrow:false, font:{{size:9, color:'rgba(255,193,7,0.6)'}}, xanchor:'right'}});
  }});
  // Merge H1 Fib annotations
  h1FibAnno.forEach(a => annotations.push(a));

  // === Auto-fit range calculation ===
  // 'fit'   = SL ~ all TPs, entry ~ last event (trade full picture)
  // 'entry' = SL ~ TP1 only, tight X around entry zone
  // 'full'  = all data, no range restriction
  const xAxisCfg = {{
    type: 'category', showgrid: false, tickangle: -45, nticks: 20,
    color: '#666', rangeslider: {{visible: false}},
  }};
  const yAxisCfg = {{
    showgrid: true, gridcolor: '#1e1e35', color: '#888', side: 'right',
  }};

  if (_fitMode === 'fit') {{
    xAxisCfg.range = fit.xRange;
    yAxisCfg.range = fit.yRange;
  }} else if (_fitMode === 'entry') {{
    // Entry zone: tight view around entry/SL/TP1/OTE only
    const eP = [t.entry, t.sl];
    t.ote_levels.forEach(v => eP.push(v));
    if (hasFibTPs) eP.push(t.tp_levels[0]);  // Only TP1 (nearest)
    else eP.push(t.tp);
    const eMin = Math.min(...eP), eMax = Math.max(...eP);
    const ePad = (eMax - eMin) * 0.2 || 3;
    yAxisCfg.range = [eMin - ePad, eMax + ePad];
    const xPad = 20;
    xAxisCfg.range = [
      Math.max(0, entryTimeIdx - xPad),
      Math.min(c.times.length - 1, entryTimeIdx + xPad * 2)
    ];
  }}
  // 'full' = no range set, Plotly auto-scales

  const layout = {{
    paper_bgcolor: '#0f0f1a',
    plot_bgcolor: '#0f0f1a',
    font: {{color: '#e0e0e0', size: 11}},
    margin: {{l:60, r:80, t:40, b:40}},
    xaxis: xAxisCfg,
    yaxis: yAxisCfg,
    shapes: shapes,
    annotations: annotations,
    title: {{
      text: `M1 #${{t.id + 1}} ${{t.dir_str}} | ${{t.time_jst}} | ${{t.result}} | $${{t.pnl >= 0 ? '+' : ''}}${{t.pnl.toFixed(2)}} | Score:${{t.score}} RR:${{t.eff_rr}}`,
      font: {{size: 13, color: '#fff'}},
    }},
    showlegend: false,
    dragmode: 'pan',
  }};

  Plotly.newPlot('m1-chart', [trace, markers], layout, {{
    responsive: true,
    scrollZoom: true,
    displayModeBar: true,
    modeBarButtonsToRemove: ['lasso2d', 'select2d'],
  }});
}}

function renderInfo(t) {{
  const panel = document.getElementById('info-panel');
  panel.style.display = 'block';

  const d = t.detail || {{}};
  const check = v => v ? '<span class="check">\\u2713</span>' : '<span class="cross">\\u2717</span>';

  const risk = t.dir > 0 ? (t.entry - t.sl) : (t.sl - t.entry);
  const reward = t.dir > 0 ? (t.tp - t.entry) : (t.entry - t.tp);
  const actualRR = risk > 0 ? (reward / risk).toFixed(1) : '?';
  const hasFib = t.tp_levels && t.tp_levels.length === 3;

  // Trade flow
  const tpDesc = hasFib
    ? `TP1: ${{t.tp_levels[0].toFixed(2)}} (1.0) | TP2: ${{t.tp_levels[1].toFixed(2)}} (1.618) | TP3: ${{t.tp_levels[2].toFixed(2)}} (2.618)`
    : `TP: ${{t.tp.toFixed(2)}}`;
  const flowSteps = [
    `H1 ${{t.dir > 0 ? '\\u2191 Uptrend' : '\\u2193 Downtrend'}} (BOS \\u00d7${{t.h1_bos}})${{t.h1_sh ? ' | H1 SH:' + t.h1_sh.toFixed(2) + ' SL:' + t.h1_sl.toFixed(2) : ''}}`,
    `M5 MSS ${{t.m5_ok ? '\\u2713 \\u8EE2\\u63DB\\u78BA\\u8A8D\\u6E08\\u307F' : '\\u2717 \\u672A\\u8EE2\\u63DB'}}`,
    `M1 OTE\\u30BE\\u30FC\\u30F3 Entry @ ${{t.entry.toFixed(2)}}`,
    `SL: ${{t.sl.toFixed(2)}} | ${{tpDesc}} | RR: ${{actualRR}}`,
  ];
  t.events.forEach(evt => {{
    const prefix = evt.type.startsWith('TP') ? '\\u2713' : '\\u2717';
    flowSteps.push(`${{prefix}} ${{evt.type}} @ ${{evt.price.toFixed(2)}} (${{evt.pnl >= 0 ? '+' : ''}}$${{evt.pnl.toFixed(2)}})`);
  }});

  panel.innerHTML = `
    <div class="info-grid">
      <div class="info-section">
        <h3>\\ud83d\\udcca Trade Setup</h3>
        <p>
          Direction: <strong>${{t.dir_str}}</strong><br>
          Entry: ${{t.entry.toFixed(2)}}<br>
          SL: ${{t.sl.toFixed(2)}} | Risk: ${{risk.toFixed(2)}} | RR: ${{actualRR}}<br>
          ${{hasFib
            ? '<span style="color:#26a69a">TP1(1.0):</span> ' + t.tp_levels[0].toFixed(2) +
              ' | <span style="color:#00bcd4">TP2(1.618):</span> ' + t.tp_levels[1].toFixed(2) +
              ' | <span style="color:#7c4dff">TP3(2.618):</span> ' + t.tp_levels[2].toFixed(2)
            : 'TP: ' + t.tp.toFixed(2)
          }}<br>
          ${{t.h1_sh ? 'H1 Swing: ' + t.h1_sh.toFixed(2) + ' / ' + t.h1_sl.toFixed(2) + '<br>' : ''}}
          OTE: ${{t.ote_levels.map(l => l.toFixed(2)).join(' / ')}}
        </p>
      </div>
      <div class="info-section">
        <h3>\\ud83c\\udfaf Confluence (Score: ${{t.score}}/9)</h3>
        <p>
          ${{check(d.ote)}} OTE (+2)<br>
          ${{check(d.ob)}} OB ${{d.ob ? '(Q:' + (d.ob_quality || 0).toFixed(1) + ')' : ''}} (+${{d.ob && d.ob_quality >= 2.0 ? 2 : d.ob ? 1 : 0}})<br>
          ${{check(d.fvg)}} FVG (+${{d.fvg ? 1 : 0}})<br>
          ${{check(d.wr)}} Wick Rejection (+${{d.wr ? 1 : 0}})<br>
          ${{check(d.lq)}} Liquidity Sweep (+${{d.lq ? 1 : 0}})<br>
          ${{check(d.m5)}} M5 MSS (+${{d.m5 ? 1 : 0}})<br>
          ${{check(d.bos >= 3)}} BOS \\u00d7${{d.bos || 0}} ${{d.bos >= 3 ? '(+1)' : ''}}
        </p>
      </div>
      <div class="info-section">
        <h3>\\ud83d\\udcc8 Dynamic RR</h3>
        <p>
          Score ${{t.score}} \\u2192 MIN_RR: ${{t.eff_rr}}<br>
          ${{t.score >= 7 ? '\\ud83d\\udfe2 \\u9ad8\\u78ba\\u4fe1 (RR\\u7de9\\u548c)' :
            t.score >= 5 ? '\\ud83d\\udfe1 \\u6a19\\u6e96' :
            t.score >= 3 ? '\\ud83d\\udfe0 \\u4f4e\\u78ba\\u4fe1 (RR\\u53b3\\u683c)' :
            '\\ud83d\\udd34 \\u6975\\u4f4e\\u78ba\\u4fe1'}}<br><br>
          Result: <strong>${{t.result}}</strong><br>
          P&L: <strong style="color:${{t.pnl >= 0 ? '#26a69a' : '#ef5350'}}">${{t.pnl >= 0 ? '+' : ''}}$${{t.pnl.toFixed(2)}}</strong>
        </p>
      </div>
    </div>
    <div class="flow-box">
      <strong>\\ud83d\\udd04 Trade Flow:</strong><br>
      ${{flowSteps.map((s, i) => `<div class="step${{i === flowSteps.length - 1 ? ' active' : ''}}">${{i + 1}}. ${{s}}</div>`).join('')}}
    </div>
  `;
}}

// ── Initialize ──
renderStats();
renderFilters();
renderTradeList();

// Auto-select first TP1 trade if available
const firstTP = TRADES.find(t => t.result === 'TP1' || t.result === 'TP2');
if (firstTP) selectTrade(firstTP.id);
else if (TRADES.length > 0) selectTrade(TRADES[0].id);

// Keyboard navigation
document.addEventListener('keydown', e => {{
  if (selectedId < 0) return;
  const visible = (currentFilter === 'ALL' ? TRADES : TRADES.filter(t => t.result === currentFilter));
  const curIdx = visible.findIndex(t => t.id === selectedId);
  if (e.key === 'ArrowDown' || e.key === 'j') {{
    e.preventDefault();
    if (curIdx < visible.length - 1) selectTrade(visible[curIdx + 1].id);
  }} else if (e.key === 'ArrowUp' || e.key === 'k') {{
    e.preventDefault();
    if (curIdx > 0) selectTrade(visible[curIdx - 1].id);
  }}
}});
</script>
</body>
</html>"""

    output_path = Path(output_path)
    output_path.write_text(html, encoding="utf-8")
    print(f"\n  Report saved: {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024:.0f} KB")
    return str(output_path)


# ── Main ──
def main():
    parser = argparse.ArgumentParser(description="ICT BOT Trade Report Generator")
    parser.add_argument("--session", default="tokyo-lnny",
                        choices=list(SESSION_PRESETS.keys()),
                        help="Session preset (default: tokyo-lnny)")
    parser.add_argument("--baseline", action="store_true", help="Run v2.1 baseline")
    parser.add_argument("--fib-tp", action="store_true", dest="fib_tp", help="Use Fib Extension TPs (1.0/1.618/2.618)")
    parser.add_argument("--crt-tp", action="store_true", dest="crt_tp", help="Use Daily CRT TPs (weinkya V4)")
    parser.add_argument("--ema200", action="store_true", help="200EMA confluence filter")
    parser.add_argument("--m15-confirm", action="store_true", dest="m15_confirm", help="M15 body confirmation")
    parser.add_argument("--pyramid", action="store_true", help="Enable pyramiding")
    parser.add_argument("--structure-trail", action="store_true", dest="structure_trail", help="Structure-based SL trailing")
    parser.add_argument("--weinkya", action="store_true", help="Enable ALL weinkya V4 features (CRT+EMA+M15+pyramid+trail)")
    parser.add_argument("--output", default=None, help="Output HTML path")
    args = parser.parse_args()

    use_v3 = not args.baseline
    use_fib_tp = args.fib_tp
    use_crt = args.crt_tp or args.weinkya
    use_ema = args.ema200 or args.weinkya
    use_m15 = args.m15_confirm or args.weinkya
    use_pyramid = args.pyramid or args.weinkya
    use_trail = args.structure_trail or args.weinkya
    if use_crt:
        use_fib_tp = False  # CRT overrides Fib TP
    version = "v4-weinkya" if args.weinkya else (
        "v3-CRT" if use_crt else (
        "v3-FibTP" if use_fib_tp else ("v3" if use_v3 else "v2.1")))

    if not mt5.initialize():
        print("MT5 initialization failed. Make sure MT5 is running.")
        return

    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        print(f"Symbol {SYMBOL} not found")
        mt5.shutdown()
        return

    print(f"ICT BOT {version} Trade Report Generator")
    print(f"Session: {args.session} | Symbol: {SYMBOL}")
    print()

    # Fetch data
    print("  Fetching M1 data...", end=" ", flush=True)
    e = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 72000)
    print(f"{len(e)} bars")
    print("  Fetching H1 data...", end=" ", flush=True)
    u = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, 5000)
    print(f"{len(u)} bars")

    d1_data = None
    if use_crt:
        print("  Fetching D1 data...", end=" ", flush=True)
        d = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_D1, 0, 500)
        print(f"{len(d)} bars")
        d1_data = pd.DataFrame(d)
        d1_data["time"] = pd.to_datetime(d1_data["time"], unit="s")

    mt5.shutdown()

    edf = pd.DataFrame(e)
    edf["time"] = pd.to_datetime(edf["time"], unit="s")
    udf = pd.DataFrame(u)
    udf["time"] = pd.to_datetime(udf["time"], unit="s")
    m5 = edf.set_index("time").resample("5min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"}
    ).dropna().reset_index()

    days = (edf.iloc[-1]["time"] - edf.iloc[0]["time"]).days
    spv = (LOT / NUM_SPLITS) * sym.trade_contract_size

    print(f"  Period: {days} days | M5: {len(m5)} bars")
    features = []
    if use_crt:
        features.append("CRT-TP")
    elif use_fib_tp:
        features.append(f"Fib-TP({FIB_EXT_TP1}/{FIB_EXT_TP2}/{FIB_EXT_TP3})")
    if use_ema:
        features.append("200EMA")
    if use_m15:
        features.append("M15-Confirm")
    if use_pyramid:
        features.append("Pyramiding")
    if use_trail:
        features.append("StructureTrail")
    if features:
        print(f"  Features: {' | '.join(features)}")
    print()
    print(f"  Running {version} backtest...")

    records = run_with_recording(
        edf, udf, m5, spv, args.session, use_v3, use_fib_tp,
        d1_df=d1_data, use_crt_tp=use_crt,
        use_ema200=use_ema, use_m15_confirm=use_m15,
        use_pyramiding=use_pyramid, use_structure_trail=use_trail,
    )
    print(f"  {len(records)} trade groups recorded")
    print()

    # Extract candle windows
    print("  Extracting chart data...", end=" ", flush=True)
    records = extract_candle_windows(records, edf, udf, m5)
    print("done")

    # Calculate summary
    summary = calc_summary(records)
    if summary:
        print(f"  Net: ${summary['net']:+.2f} | PF: {summary['pf']:.2f} | DD: ${summary['dd']:.2f}")
        print(f"  Groups: {summary['trade_groups']} | Events: {summary['total_events']}")
        print(f"  TP1: {summary['tp1']} | TP2: {summary['tp2']} | SL: {summary['sl']} | SL2: {summary['sl2']}")

    # Generate HTML
    output = args.output or f"trade_report_{version}_{args.session}.html"
    print()
    html_path = generate_html(records, summary, f"{version} ({args.session})", output)

    # Open in browser
    print("  Opening in browser...")
    webbrowser.open(html_path)


if __name__ == "__main__":
    main()
