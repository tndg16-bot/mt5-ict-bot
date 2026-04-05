"""
H1 OTE Filter + Fibonacci Extension TP Backtest (v3)

Modes:
  v3_baseline:       Current v3 (no H1 filter, BSL/SSL TP, partial close)
  h1_fib_only:       No H1 filter + Fib Extension TPs (per-entry full close)
  h1_discount_bsl:   H1 discount zone + BSL/SSL TP
  h1_discount_fib:   H1 discount zone + Fib extension TPs
  h1_ote_wide_fib:   H1 wide OTE (0.5-0.886) + Fib extension TPs

Session support (JST hours, matching bot.py):
  all, tokyo-lnny, london-ny, london+ny, london, tokyo, ny

Fib Extension TPs (from H1 swing):
  BUY:  TP1=SwingHigh(1.0), TP2=SH+range*0.618(1.618), TP3=SH+range*1.618(2.618)
  SELL: TP1=SwingLow(1.0),  TP2=SL-range*0.618(1.618), TP3=SL-range*1.618(2.618)
  E1(0.618)→TP1, E2(0.702)→TP2, E3(0.786)→TP3

  Fib mode: each entry closes 100% at its individual TP (server-side, no partial close)
  Legacy mode: each entry does 50% partial close at TP, then extends TP

Usage:
  python backtest_h1ote_fib.py                              # default: tokyo-lnny, all modes
  python backtest_h1ote_fib.py --session london              # single session
  python backtest_h1ote_fib.py --all-sessions                # compare all sessions
  python backtest_h1ote_fib.py --mode h1_fib_only --session all  # specific mode
"""
import argparse
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import MetaTrader5 as mt5
import pandas as pd
from dataclasses import dataclass, field
from datetime import timedelta, timezone
from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
    detect_order_blocks, detect_fvg, check_price_at_ob_or_fvg,
    get_bsl_ssl_targets, check_m5_pullback_complete,
    check_sharp_move_cooldown, check_liquidity_swept,
    calc_confluence_score, score_to_min_rr,
)

SYMBOL = "XAUUSDm"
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
LOOKBACK_UPPER = 100
JST = timezone(timedelta(hours=9))

# Fib Extension levels
FIB_EXT_TP1 = 1.0    # Swing extreme (起点)
FIB_EXT_TP2 = 1.618  # -0.618 extension
FIB_EXT_TP3 = 2.618  # -1.618 extension

# Session presets (JST hours, matching bot.py / trade_report.py)
SESSION_PRESETS = {
    "all": (0, 0),
    "tokyo-lnny": (9, 7),
    "london-ny": (22, 1),
    "london+ny": (16, 7),
    "london": (16, 1),
    "tokyo": (9, 16),
    "ny": (1, 7),
}


def in_session(bar_time, session="tokyo-lnny"):
    """Check if bar_time falls within the session window (JST hours)."""
    preset = SESSION_PRESETS.get(session)
    if preset is None or preset == (0, 0):
        return True
    t = bar_time.tz_localize("UTC").astimezone(JST) if bar_time.tzinfo is None else bar_time.astimezone(JST)
    h = t.hour
    start, end = preset
    if start < end:
        return start <= h < end
    else:
        return h >= start or h < end


@dataclass
class SubEntry:
    level: float
    idx: int = 0        # 0=E1(0.618), 1=E2(0.702), 2=E3(0.786)
    filled: bool = False
    fill_price: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    trail_trigger: float = 0.0  # price that triggers trailing SL move
    trail_sl: float = 0.0       # SL target when trail triggered
    trail_done: bool = False     # trail has been activated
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
    active: bool = False


def calc_ote_levels(sw_high, sw_low, direction):
    rng = sw_high - sw_low
    if direction > 0:
        return [sw_high - rng * f for f in FIB_LEVELS]
    return [sw_low + rng * f for f in FIB_LEVELS]


# ── H1 Zone Checks ──
def check_h1_discount(price, h1_sh, h1_sl, direction):
    """BUY: price below H1 50% (discount). SELL: price above 50% (premium)."""
    if h1_sh <= h1_sl:
        return False
    mid = (h1_sh + h1_sl) / 2
    return price <= mid if direction > 0 else price >= mid


def check_h1_ote_wide(price, h1_sh, h1_sl, direction):
    """Wide OTE: 0.5-0.886 retracement zone."""
    rng = h1_sh - h1_sl
    if rng <= 0:
        return False
    if direction > 0:
        upper = h1_sh - rng * 0.5
        lower = h1_sh - rng * 0.886
        return lower <= price <= upper
    else:
        lower = h1_sl + rng * 0.5
        upper = h1_sl + rng * 0.886
        return lower <= price <= upper


def compute_fib_extension_tps(direction, h1_sh, h1_sl):
    """
    Compute 3 TPs from Fibonacci extensions of H1 swing.

    BUY:  TP1 = SH (1.0), TP2 = SL + range*1.618, TP3 = SL + range*2.618
    SELL: TP1 = SL (1.0), TP2 = SH - range*1.618, TP3 = SH - range*2.618
    """
    rng = h1_sh - h1_sl
    if rng <= 0:
        return None
    if direction > 0:
        tp1 = h1_sh                         # 1.0 (起点)
        tp2 = h1_sl + rng * FIB_EXT_TP2     # 1.618
        tp3 = h1_sl + rng * FIB_EXT_TP3     # 2.618
    else:
        tp1 = h1_sl                          # 1.0 (起点)
        tp2 = h1_sh - rng * FIB_EXT_TP2     # 1.618 below
        tp3 = h1_sh - rng * FIB_EXT_TP3     # 2.618 below
    return [tp1, tp2, tp3]


# ── Trade Management ──
def manage_trade(tg, bar, sub_pv, trades, fib_mode=False):
    """
    Manage active trade group.
    fib_mode=True:  Each entry closes 100% at its individual TP (no partial close).
    fib_mode=False: Legacy partial close (50% at TP1, extend, 50% at TP2).
    """
    for se in tg.sub_entries:
        if se.closed:
            continue
        if not se.filled:
            if tg.direction > 0 and bar["low"] <= se.level:
                se.filled, se.fill_price = True, se.level
            elif tg.direction < 0 and bar["high"] >= se.level:
                se.filled, se.fill_price = True, se.level
            if not se.filled:
                continue

        d = tg.direction

        if d > 0:
            # SL hit
            if bar["low"] <= se.sl:
                m = (1 - PARTIAL_CLOSE_PCT) if (not fib_mode and se.partial_done) else 1
                pnl = (se.sl - se.fill_price) * sub_pv * m
                result = "TSL" if (fib_mode and se.trail_done) else ("SL2" if se.be_moved else "SL")
                trades.append({"pnl": round(pnl, 2), "result": result})
                se.closed = True
            elif fib_mode:
                # Fib mode: full close at individual TP
                if bar["high"] >= se.tp:
                    pnl = (se.tp - se.fill_price) * sub_pv
                    trades.append({"pnl": round(pnl, 2), "result": f"TP{se.idx + 1}"})
                    se.closed = True
                elif se.trail_trigger > 0 and not se.trail_done and bar["high"] >= se.trail_trigger:
                    # Trailing stop: move SL to TP1 level
                    se.sl = se.trail_sl
                    se.trail_done = True
                    se.be_moved = True
                elif not se.be_moved and (bar["high"] - se.fill_price) >= BE_TRIGGER_PTS:
                    se.sl, se.be_moved = se.fill_price, True
            else:
                # Legacy: partial close at TP1, extend, then full close at TP2
                if not se.partial_done and bar["high"] >= se.tp:
                    pnl = (se.tp - se.fill_price) * sub_pv * PARTIAL_CLOSE_PCT
                    trades.append({"pnl": round(pnl, 2), "result": "TP1"})
                    se.partial_done, se.sl, se.be_moved = True, se.fill_price, True
                    se.tp += (se.tp - se.fill_price) * 0.5
                elif se.partial_done and bar["high"] >= se.tp:
                    pnl = (se.tp - se.fill_price) * sub_pv * (1 - PARTIAL_CLOSE_PCT)
                    trades.append({"pnl": round(pnl, 2), "result": "TP2"})
                    se.closed = True
                elif not se.be_moved and (bar["high"] - se.fill_price) >= BE_TRIGGER_PTS:
                    se.sl, se.be_moved = se.fill_price, True
        else:
            # SELL
            if bar["high"] >= se.sl:
                m = (1 - PARTIAL_CLOSE_PCT) if (not fib_mode and se.partial_done) else 1
                pnl = (se.fill_price - se.sl) * sub_pv * m
                result = "TSL" if (fib_mode and se.trail_done) else ("SL2" if se.be_moved else "SL")
                trades.append({"pnl": round(pnl, 2), "result": result})
                se.closed = True
            elif fib_mode:
                if bar["low"] <= se.tp:
                    pnl = (se.fill_price - se.tp) * sub_pv
                    trades.append({"pnl": round(pnl, 2), "result": f"TP{se.idx + 1}"})
                    se.closed = True
                elif se.trail_trigger > 0 and not se.trail_done and bar["low"] <= se.trail_trigger:
                    se.sl = se.trail_sl
                    se.trail_done = True
                    se.be_moved = True
                elif not se.be_moved and (se.fill_price - bar["low"]) >= BE_TRIGGER_PTS:
                    se.sl, se.be_moved = se.fill_price, True
            else:
                if not se.partial_done and bar["low"] <= se.tp:
                    pnl = (se.fill_price - se.tp) * sub_pv * PARTIAL_CLOSE_PCT
                    trades.append({"pnl": round(pnl, 2), "result": "TP1"})
                    se.partial_done, se.sl, se.be_moved = True, se.fill_price, True
                    se.tp -= (se.fill_price - se.tp) * 0.5
                elif se.partial_done and bar["low"] <= se.tp:
                    pnl = (se.fill_price - se.tp) * sub_pv * (1 - PARTIAL_CLOSE_PCT)
                    trades.append({"pnl": round(pnl, 2), "result": "TP2"})
                    se.closed = True
                elif not se.be_moved and (se.fill_price - bar["low"]) >= BE_TRIGGER_PTS:
                    se.sl, se.be_moved = se.fill_price, True


# ── Main Backtest Runner ──
def run(entry_df, upper_df, m5_df, sub_pv, mode="v3_baseline", session="all", trail_pct=0.0):
    """
    Modes:
      v3_baseline       = no H1 filter, BSL/SSL TP (legacy partial close)
      h1_fib_only       = No H1 filter, Fib extension TPs (per-entry full close)
      h1_discount_bsl   = H1 discount zone, BSL/SSL TP
      h1_discount_fib   = H1 discount zone, Fib extension TPs
      h1_ote_wide_fib   = H1 wide OTE (0.5-0.886), Fib extension TPs
    """
    h1_filter = "none"
    if "discount" in mode:
        h1_filter = "discount"
    elif "ote_wide" in mode:
        h1_filter = "ote_wide"

    use_fib_tp = "fib" in mode

    trades = []
    direction = 0
    cached_swings = []
    cached_bos = 0
    tg = TradeGroup()
    n = len(entry_df)
    upper_times = upper_df["time"].values
    m5_times = m5_df["time"].values
    ui = mi = 0
    progress = max(1, n // 5)

    h1_sh = 0.0
    h1_sl = 999999.0
    h1_rejected = 0
    session_skipped = 0

    for i in range(LOOKBACK_UPPER, n):
        bar = entry_df.iloc[i]
        bt = bar["time"]

        if i % progress == 0:
            print(f"    {i * 100 // n}%", end=" ", flush=True)

        # ── Always update: Upper TF tracking + M5 index ──
        # (must run on every bar regardless of session for accurate H1 state)
        while ui < len(upper_times) - 1 and upper_times[ui + 1] <= bt:
            ui += 1
        while mi < len(m5_times) - 1 and m5_times[mi + 1] <= bt:
            mi += 1

        us = max(0, ui - LOOKBACK_UPPER + 1)
        if ui + 1 - us >= 10:
            usl = upper_df.iloc[us:ui + 1].reset_index(drop=True)
            usw = detect_swings(usl, SWING_PERIOD)
            cached_swings = usw
            tr = detect_bos_and_mss(usw)
            cached_bos = tr.bos_count
            if tr.direction != 0 and tr.mss_level > 0:
                direction = 0 if check_mss_broken(usl, tr.mss_level, tr.direction) else tr.direction

            _sh, _sl = get_recent_swing_range(usw)
            if _sh > 0 and _sl < 999999:
                h1_sh, h1_sl = _sh, _sl

        # ── Manage active trades (always, even outside session) ──
        if tg.active:
            manage_trade(tg, bar, sub_pv, trades, fib_mode=use_fib_tp)
            if all(s.closed for s in tg.sub_entries):
                tg.active = False
            continue

        # ── Session filter (new entries only) ──
        if not in_session(bt, session):
            session_skipped += 1
            continue

        if direction == 0:
            continue

        # ── H1 Zone Filter ──
        if h1_filter == "discount":
            if not check_h1_discount(bar["close"], h1_sh, h1_sl, direction):
                h1_rejected += 1
                continue
        elif h1_filter == "ote_wide":
            if not check_h1_ote_wide(bar["close"], h1_sh, h1_sl, direction):
                h1_rejected += 1
                continue

        # M5 pullback check (mi already advanced above)
        ms = max(0, mi - 59)
        m5_ok = True
        if mi + 1 - ms >= 20:
            msl = m5_df.iloc[ms:mi + 1].reset_index(drop=True)
            m5_ok = check_m5_pullback_complete(msl, direction, SWING_PERIOD)
            if not m5_ok:
                continue

        # Sharp cooldown
        wcd = entry_df.iloc[max(0, i - 30):i + 1].reset_index(drop=True)
        if check_sharp_move_cooldown(wcd, direction, 3.0, 10):
            continue

        # M1 entry analysis
        ws = max(0, i - 60)
        w = entry_df.iloc[ws:i + 1].reset_index(drop=True)
        if len(w) < 20:
            continue

        esw = detect_swings(w, SWING_PERIOD)
        if len(esw) < 2:
            continue
        if not detect_entry_mss(esw, w, direction):
            continue

        sh, sl_ = get_recent_swing_range(esw)
        if sh <= sl_:
            continue
        rng = sh - sl_
        mid = sl_ + rng * 0.5
        p = bar["close"]
        pb = entry_df.iloc[i - 1]

        wr = check_wick_rejection(w, esw, direction)
        obs = detect_order_blocks(w)
        fvgs = detect_fvg(w, min_body_atr_ratio=1.0)
        az, zt = check_price_at_ob_or_fvg(p, obs, fvgs, direction, 2.0, 1.5, False)
        lq = check_liquidity_swept(w, esw, direction)

        oq = 0.0
        if az and zt == "OB":
            for ob in reversed(obs):
                if (ob.is_bullish if direction > 0 else not ob.is_bullish) and not ob.broken:
                    oq = ob.quality
                    break

        ote_ok = check_in_ote_zone(p, sh, sl_, direction > 0)
        score = calc_confluence_score(ote_ok, az and zt == "OB", oq, az and zt == "FVG", wr, lq, m5_ok, cached_bos)
        eff_rr = score_to_min_rr(score, MIN_RR)

        # ── BUY ──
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

            if use_fib_tp:
                fib_tps = compute_fib_extension_tps(1, h1_sh, h1_sl)
                if fib_tps is None:
                    continue
                if fib_tps[0] <= p:
                    continue
                tps = fib_tps
                rr1 = (tps[0] - p) / risk
                if rr1 < eff_rr:
                    continue
            else:
                bi, _ = get_bsl_ssl_targets(cached_swings, p, 1)
                orig_tp = bi if bi > sh else sh
                rr = (orig_tp - p) / risk
                if rr < eff_rr:
                    orig_tp = p + risk * (eff_rr + 0.5)
                tps = [orig_tp, orig_tp, orig_tp]

            tg = TradeGroup(direction=1, open_time=bt, original_sl=sl_p, active=True)
            for j, lv in enumerate(calc_ote_levels(sh, sl_, 1)):
                se = SubEntry(level=lv, idx=j, sl=sl_p, tp=tps[j])
                if p <= lv:
                    se.filled, se.fill_price = True, p
                tg.sub_entries.append(se)

            # Trailing stop setup (Fib mode, E2/E3 only)
            if use_fib_tp and trail_pct > 0:
                for se in tg.sub_entries:
                    if se.idx == 0:
                        continue  # E1 closes at TP1, no trail
                    ref = se.fill_price if se.filled else se.level
                    dist = se.tp - ref
                    if dist > 0:
                        se.trail_trigger = ref + dist * trail_pct
                        se.trail_sl = tps[0]  # Move SL to TP1 level

        # ── SELL ──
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

            if use_fib_tp:
                fib_tps = compute_fib_extension_tps(-1, h1_sh, h1_sl)
                if fib_tps is None:
                    continue
                if fib_tps[0] >= p:
                    continue
                tps = fib_tps
                rr1 = (p - tps[0]) / risk
                if rr1 < eff_rr:
                    continue
            else:
                si, _ = get_bsl_ssl_targets(cached_swings, p, -1)
                orig_tp = si if si > 0 and si < sl_ else sl_
                rr = (p - orig_tp) / risk
                if rr < eff_rr:
                    orig_tp = p - risk * (eff_rr + 0.5)
                tps = [orig_tp, orig_tp, orig_tp]

            tg = TradeGroup(direction=-1, open_time=bt, original_sl=sl_p, active=True)
            for j, lv in enumerate(calc_ote_levels(sh, sl_, -1)):
                se = SubEntry(level=lv, idx=j, sl=sl_p, tp=tps[j])
                if p >= lv:
                    se.filled, se.fill_price = True, p
                tg.sub_entries.append(se)

            # Trailing stop setup (Fib mode, E2/E3 only)
            if use_fib_tp and trail_pct > 0:
                for se in tg.sub_entries:
                    if se.idx == 0:
                        continue
                    ref = se.fill_price if se.filled else se.level
                    dist = ref - se.tp
                    if dist > 0:
                        se.trail_trigger = ref - dist * trail_pct
                        se.trail_sl = tps[0]  # Move SL to TP1 level

    print()
    if h1_filter != "none":
        print(f"    [H1 {h1_filter} filter rejected {h1_rejected} bars]")
    if session != "all":
        print(f"    [Session {session} skipped {session_skipped} bars]")
    return trades


# ── Stats ──
def stats(trades, label, fib_mode=False):
    if not trades:
        print(f"  {label}: No trades")
        return None
    df = pd.DataFrame(trades)
    w = df[df["pnl"] > 0]["pnl"].sum()
    l = abs(df[df["pnl"] < 0]["pnl"].sum()) if len(df[df["pnl"] < 0]) > 0 else 0
    pf = w / l if l > 0 else float("inf")
    net = df["pnl"].sum()
    cum = INITIAL_BALANCE + df["pnl"].cumsum()
    dd = (cum - cum.expanding().max()).min()
    sl_n = len(df[df["result"] == "SL"])
    sl2_n = len(df[df["result"] == "SL2"])
    tsl_n = len(df[df["result"] == "TSL"])
    tp1_n = len(df[df["result"] == "TP1"])
    tp2_n = len(df[df["result"] == "TP2"])
    tp3_n = len(df[df["result"] == "TP3"])
    wr = len(df[df["pnl"] > 0]) / len(df) * 100
    stops = sl_n + sl2_n + tsl_n
    be = sl2_n / (sl_n + sl2_n) * 100 if sl_n + sl2_n > 0 else 0

    tp1_avg = df[df["result"] == "TP1"]["pnl"].mean() if tp1_n > 0 else 0
    tp2_avg = df[df["result"] == "TP2"]["pnl"].mean() if tp2_n > 0 else 0
    tp3_avg = df[df["result"] == "TP3"]["pnl"].mean() if tp3_n > 0 else 0
    tsl_avg = df[df["result"] == "TSL"]["pnl"].mean() if tsl_n > 0 else 0
    tsl_sum = df[df["result"] == "TSL"]["pnl"].sum() if tsl_n > 0 else 0

    win_pnl = df[df["pnl"] > 0]["pnl"].mean() if len(df[df["pnl"] > 0]) > 0 else 0
    loss_pnl = abs(df[df["pnl"] < 0]["pnl"].mean()) if len(df[df["pnl"] < 0]) > 0 else 0
    avg_rr = win_pnl / loss_pnl if loss_pnl > 0 else 0

    print(f"  {label}:")
    print(f"    Net: ${net:+.2f} | PF: {pf:.2f} | DD: ${dd:.2f} | WR: {wr:.1f}% | BE: {be:.0f}%")
    if fib_mode:
        tsl_str = f" TSL:{tsl_n}" if tsl_n > 0 else ""
        print(f"    Events: {len(df)} | TP1:{tp1_n} TP2:{tp2_n} TP3:{tp3_n} SL:{sl_n} SL2:{sl2_n}{tsl_str}")
        tsl_line = f" | TSL avg: ${tsl_avg:+.2f} (${tsl_sum:+.2f})" if tsl_n > 0 else ""
        print(f"    Avg TP1: ${tp1_avg:+.2f} | Avg TP2: ${tp2_avg:+.2f} | Avg TP3: ${tp3_avg:+.2f} | Avg RR: {avg_rr:.1f}{tsl_line}")
    else:
        print(f"    Events: {len(df)} | TP1:{tp1_n} TP2:{tp2_n} SL:{sl_n} SL2:{sl2_n}")
        print(f"    Avg TP1: ${tp1_avg:+.2f} | Avg TP2: ${tp2_avg:+.2f} | Avg RR: {avg_rr:.1f}")

    return {"label": label, "net": net, "pf": pf, "dd": dd, "events": len(df), "wr": wr,
            "be": be, "tp1": tp1_n, "tp2": tp2_n, "tp3": tp3_n, "sl": sl_n, "sl2": sl2_n,
            "tsl": tsl_n, "tsl_avg": tsl_avg, "tsl_sum": tsl_sum,
            "tp1_avg": tp1_avg, "tp2_avg": tp2_avg, "tp3_avg": tp3_avg, "avg_rr": avg_rr}


def main():
    parser = argparse.ArgumentParser(description="H1 OTE + Fib Extension TP Backtest v3")
    parser.add_argument("--session", default="tokyo-lnny", choices=list(SESSION_PRESETS.keys()),
                        help="Session filter (default: tokyo-lnny)")
    parser.add_argument("--all-sessions", action="store_true",
                        help="Compare Fib TP + Baseline across all sessions")
    parser.add_argument("--trail", type=float, default=0.0,
                        help="Trailing stop trigger (0-1). E.g., 0.9 = move SL to TP1 when 90%% of TP reached")
    parser.add_argument("--trail-compare", action="store_true",
                        help="Compare trailing stop at 0%%/80%%/85%%/90%%/95%% trigger levels")
    parser.add_argument("--bars", type=int, default=72000, help="M1 bars to load (default: 72000)")
    parser.add_argument("--mode", default=None,
                        choices=["v3_baseline", "h1_fib_only", "h1_discount_bsl",
                                 "h1_discount_fib", "h1_ote_wide_fib", "all"],
                        help="Run specific mode only (default: all modes)")
    args = parser.parse_args()

    if not mt5.initialize():
        print("MT5 failed")
        return
    sym = mt5.symbol_info(SYMBOL)
    e = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, args.bars)
    u = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, 5000)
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

    if args.trail_compare:
        # ═══════════════════════════════════════════════════════════
        #  Trailing Stop Comparison: test different trigger levels
        # ═══════════════════════════════════════════════════════════
        session = args.session
        sess_info = SESSION_PRESETS[session]
        sess_str = f"{session} (JST {sess_info[0]:02d}:00-{sess_info[1]:02d}:00)" if sess_info != (0, 0) else "all (24h)"

        trail_levels = [0.0, 0.80, 0.85, 0.90, 0.95]
        trail_labels = {
            0.0:  "No Trail (current)",
            0.80: "Trail 80% → TP1",
            0.85: "Trail 85% → TP1",
            0.90: "Trail 90% → TP1",
            0.95: "Trail 95% → TP1",
        }

        print(f"{'=' * 115}")
        print(f"  Trailing Stop Comparison — Fib TP ({days} days, {sess_str})")
        print(f"  E2/E3: when price reaches X% of TP distance, move SL to TP1 (swing extreme)")
        print(f"  Fib: TP1={FIB_EXT_TP1} / TP2=-{FIB_EXT_TP2} / TP3=-{FIB_EXT_TP3}")
        print(f"{'=' * 115}")
        print()

        results_trail = {}
        for tl in trail_levels:
            lbl = trail_labels[tl]
            print(f"  Running: {lbl}...")
            t = run(edf, udf, m5, spv, mode="h1_fib_only", session=session, trail_pct=tl)
            r = stats(t, lbl, fib_mode=True)
            results_trail[tl] = r
            print()

        # Comparison table
        base_r = results_trail.get(0.0)
        print(f"{'=' * 115}")
        print(f"  TRAILING STOP COMPARISON — {sess_str}")
        print(f"{'=' * 115}")
        hdr = f"  {'Trail Mode':<28} {'Net':>10} {'PF':>7} {'DD':>10} {'Evts':>6} {'WR%':>6} {'AvgRR':>6} {'TP1':>5} {'TP2':>5} {'TP3':>5} {'TSL':>5} {'SL':>5} {'SL2':>5}"
        print(hdr)
        print(f"  {'-'*26} {'-'*10} {'-'*7} {'-'*10} {'-'*6} {'-'*6} {'-'*6} {'-'*5} {'-'*5} {'-'*5} {'-'*5} {'-'*5} {'-'*5}")
        for tl in trail_levels:
            r = results_trail.get(tl)
            if r:
                lbl = trail_labels[tl]
                tsl = r.get('tsl', 0)
                print(f"  {lbl:<28} ${r['net']:>+8.2f} {r['pf']:>6.2f} ${r['dd']:>8.2f} {r['events']:>6} {r['wr']:>5.1f}% {r['avg_rr']:>5.1f} {r['tp1']:>5} {r['tp2']:>5} {r['tp3']:>5} {tsl:>5} {r['sl']:>5} {r['sl2']:>5}")

        # Delta from no-trail
        if base_r:
            print()
            print(f"  {'DELTA from No Trail':<28} {'dNet':>10} {'dPF':>7} {'dDD':>10} {'dWR':>6} {'TSL':>5} {'TSL$':>10} {'TSLavg':>10}")
            print(f"  {'-'*26} {'-'*10} {'-'*7} {'-'*10} {'-'*6} {'-'*5} {'-'*10} {'-'*10}")
            for tl in trail_levels[1:]:
                r = results_trail.get(tl)
                if r:
                    lbl = trail_labels[tl]
                    tsl = r.get('tsl', 0)
                    tsl_sum = r.get('tsl_sum', 0)
                    tsl_avg = r.get('tsl_avg', 0)
                    print(f"  {lbl:<28} ${r['net']-base_r['net']:>+8.2f} {r['pf']-base_r['pf']:>+6.2f} ${r['dd']-base_r['dd']:>+8.2f} {r['wr']-base_r['wr']:>+5.1f}% {tsl:>5} ${tsl_sum:>+8.2f} ${tsl_avg:>+8.2f}")

    elif args.all_sessions:
        # ═══════════════════════════════════════════════════════════
        #  Cross-session comparison: Fib TP + Baseline for each session
        # ═══════════════════════════════════════════════════════════
        print(f"{'=' * 110}")
        print(f"  Fib Extension TP — Session Comparison ({days} days)")
        print(f"  M1: {len(edf)} | H1: {len(udf)} | M5: {len(m5)}")
        print(f"  Fib: TP1={FIB_EXT_TP1} (起点) / TP2=-{FIB_EXT_TP2} / TP3=-{FIB_EXT_TP3}")
        print(f"{'=' * 110}")
        print()

        sessions = ["all", "tokyo-lnny", "tokyo", "london", "london+ny", "london-ny", "ny"]
        session_labels = {
            "all":        "All (24h)",
            "tokyo-lnny": "Tokyo-LN-NY (09-07)",
            "tokyo":      "Tokyo (09-16)",
            "london":     "London (16-01)",
            "london+ny":  "London+NY (16-07)",
            "london-ny":  "LN-NY Overlap (22-01)",
            "ny":         "NY (01-07)",
        }

        results_fib = {}
        results_base = {}
        for sess in sessions:
            lbl = session_labels[sess]
            print(f"  Running: Fib TPs — {lbl}...")
            t = run(edf, udf, m5, spv, mode="h1_fib_only", session=sess)
            r = stats(t, f"Fib: {lbl}", fib_mode=True)
            results_fib[sess] = r
            print()

            print(f"  Running: Baseline — {lbl}...")
            t2 = run(edf, udf, m5, spv, mode="v3_baseline", session=sess)
            r2 = stats(t2, f"Base: {lbl}", fib_mode=False)
            results_base[sess] = r2
            print()

        # ── Fib TP Table ──
        print(f"{'=' * 110}")
        print(f"  FIB TP (per-entry full close) — SESSION COMPARISON")
        print(f"{'=' * 110}")
        hdr = f"  {'Session':<28} {'Net':>10} {'PF':>7} {'DD':>10} {'Evts':>6} {'WR%':>6} {'AvgRR':>6} {'TP1':>5} {'TP2':>5} {'TP3':>5} {'SL':>5}"
        print(hdr)
        print(f"  {'-'*26} {'-'*10} {'-'*7} {'-'*10} {'-'*6} {'-'*6} {'-'*6} {'-'*5} {'-'*5} {'-'*5} {'-'*5}")
        for sess in sessions:
            r = results_fib.get(sess)
            if r:
                lbl = session_labels[sess]
                print(f"  {lbl:<28} ${r['net']:>+8.2f} {r['pf']:>6.2f} ${r['dd']:>8.2f} {r['events']:>6} {r['wr']:>5.1f}% {r['avg_rr']:>5.1f} {r['tp1']:>5} {r['tp2']:>5} {r['tp3']:>5} {r['sl']:>5}")

        # ── Baseline Table ──
        print()
        print(f"  BASELINE (BSL/SSL TP, partial close)")
        print(f"  {'-'*26} {'-'*10} {'-'*7} {'-'*10} {'-'*6} {'-'*6} {'-'*6} {'-'*5} {'-'*5} {'-'*5} {'-'*5}")
        for sess in sessions:
            r = results_base.get(sess)
            if r:
                lbl = session_labels[sess]
                print(f"  {lbl:<28} ${r['net']:>+8.2f} {r['pf']:>6.2f} ${r['dd']:>8.2f} {r['events']:>6} {r['wr']:>5.1f}% {r['avg_rr']:>5.1f} {r['tp1']:>5} {r['tp2']:>5} {'---':>5} {r['sl']:>5}")

        # ── Delta Table ──
        print()
        print(f"  FIB vs BASELINE DELTA")
        print(f"  {'-'*26} {'-'*10} {'-'*7} {'-'*10} {'-'*6}")
        for sess in sessions:
            rf = results_fib.get(sess)
            rb = results_base.get(sess)
            if rf and rb:
                lbl = session_labels[sess]
                print(f"  {lbl:<28} ${rf['net']-rb['net']:>+8.2f} {rf['pf']-rb['pf']:>+6.2f} ${rf['dd']-rb['dd']:>+8.2f} {rf['events']-rb['events']:>+6}")

        # ── TP Average Table ──
        print()
        print(f"  FIB TP AVERAGE COMPARISON")
        print(f"  {'-'*26} {'-'*10} {'-'*10} {'-'*10}")
        print(f"  {'Session':<28} {'TP1 Avg':>10} {'TP2 Avg':>10} {'TP3 Avg':>10}")
        print(f"  {'-'*26} {'-'*10} {'-'*10} {'-'*10}")
        for sess in sessions:
            r = results_fib.get(sess)
            if r:
                lbl = session_labels[sess]
                print(f"  {lbl:<28} ${r['tp1_avg']:>+8.2f} ${r['tp2_avg']:>+8.2f} ${r['tp3_avg']:>+8.2f}")

    else:
        # ═══════════════════════════════════════════════════════════
        #  Single session, multiple modes
        # ═══════════════════════════════════════════════════════════
        session = args.session
        sess_info = SESSION_PRESETS[session]
        if sess_info == (0, 0):
            sess_str = "all (24h)"
        else:
            sess_str = f"{session} (JST {sess_info[0]:02d}:00-{sess_info[1]:02d}:00)"

        print(f"{'=' * 95}")
        print(f"  H1 OTE + Fib Extension TP Backtest v3 ({days} days, {sess_str})")
        print(f"  M1: {len(edf)} | H1: {len(udf)} | M5: {len(m5)}")
        print(f"  Fib: TP1={FIB_EXT_TP1} (起点) / TP2=-{FIB_EXT_TP2} / TP3=-{FIB_EXT_TP3}")
        print(f"{'=' * 95}")
        print()

        all_modes = [
            ("v3_baseline",      "v3 Baseline (BSL/SSL TP)"),
            ("h1_fib_only",      "Fib TPs Only (no H1 filter)"),
            ("h1_discount_bsl",  "H1 Discount + BSL/SSL TP"),
            ("h1_discount_fib",  "H1 Discount + Fib TPs"),
            ("h1_ote_wide_fib",  "H1 Wide OTE + Fib TPs"),
        ]

        if args.mode and args.mode != "all":
            modes = [(m, l) for m, l in all_modes if m == args.mode]
        else:
            modes = all_modes

        results = {}
        for mode, label in modes:
            fib = "fib" in mode
            print(f"  Running: {label}...")
            t = run(edf, udf, m5, spv, mode=mode, session=session, trail_pct=args.trail)
            r = stats(t, label, fib_mode=fib)
            results[mode] = r
            print()

        # Comparison table
        if len(results) > 1:
            base = results.get("v3_baseline")

            print(f"{'=' * 110}")
            print(f"  COMPARISON TABLE — {sess_str}")
            print(f"{'=' * 110}")
            hdr = f"  {'Mode':<40} {'Net':>10} {'PF':>7} {'DD':>10} {'Evts':>6} {'WR%':>6} {'AvgRR':>6} {'TP1':>5} {'TP2':>5} {'TP3':>5} {'SL':>5}"
            print(hdr)
            sep = f"  {'-'*38} {'-'*10} {'-'*7} {'-'*10} {'-'*6} {'-'*6} {'-'*6} {'-'*5} {'-'*5} {'-'*5} {'-'*5}"
            print(sep)
            for mode, label in modes:
                r = results.get(mode)
                if r:
                    tp3 = r.get('tp3', 0)
                    tp3_str = f"{tp3:>5}" if tp3 > 0 else f"{'---':>5}"
                    print(f"  {label:<40} ${r['net']:>+8.2f} {r['pf']:>6.2f} ${r['dd']:>8.2f} {r['events']:>6} {r['wr']:>5.1f}% {r['avg_rr']:>5.1f} {r['tp1']:>5} {r['tp2']:>5} {tp3_str} {r['sl']:>5}")

            if base:
                print()
                print(f"  {'DELTA from Baseline':<40} {'dNet':>10} {'dPF':>7} {'dDD':>10} {'dEvt':>6}")
                sep2 = f"  {'-'*38} {'-'*10} {'-'*7} {'-'*10} {'-'*6}"
                print(sep2)
                for mode, label in modes[1:]:
                    r = results.get(mode)
                    if r:
                        print(f"  {label:<40} ${r['net']-base['net']:>+8.2f} {r['pf']-base['pf']:>+6.2f} ${r['dd']-base['dd']:>+8.2f} {r['events']-base['events']:>+6}")

            print()
            print(f"  {'TP Average Comparison':<40} {'TP1avg':>10} {'TP2avg':>10} {'TP3avg':>10}")
            print(f"  {'-'*38} {'-'*10} {'-'*10} {'-'*10}")
            for mode, label in modes:
                r = results.get(mode)
                if r:
                    tp3_avg = r.get('tp3_avg', 0)
                    print(f"  {label:<40} ${r['tp1_avg']:>+8.2f} ${r['tp2_avg']:>+8.2f} ${tp3_avg:>+8.2f}")


if __name__ == "__main__":
    main()
