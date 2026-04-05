"""
MTF TP Split Backtest (Fixed Baseline + Dynamic OB/FVG Exit)

Modes:
  original:      v3 exact (all 3 subs share same H1-based TP)
  mtf_a:         0.618→M1, 0.702→M5, 0.786→H1 (quick→runner)
  mtf_b:         0.618→H1, 0.702→M5, 0.786→M1 (runner→quick)
  mtf_a_dynamic: MTF-A + close at upper TF OB/FVG if candle rejects
"""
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
    active: bool = False
    # Dynamic exit zones: [(zone_low, zone_high, label), ...]
    resistance_zones: list = field(default_factory=list)


def calc_ote_levels(sw_high, sw_low, direction):
    rng = sw_high - sw_low
    if direction > 0:
        return [sw_high - rng * f for f in FIB_LEVELS]
    return [sw_low + rng * f for f in FIB_LEVELS]


def in_london(bar_time):
    t = bar_time.tz_localize("UTC").astimezone(JST) if bar_time.tzinfo is None else bar_time.astimezone(JST)
    return t.hour >= 16 or t.hour < 1


# ── MTF TP Computation ──
def compute_mtf_tps(direction, entry_price, risk, m1_target, m5_swings, orig_tp, mode):
    """
    Compute 3 TPs for [0.618, 0.702, 0.786] sub-entries.
    orig_tp = exact TP from original v3 logic (H1-based) — used as H1 target.
    """
    if mode == "original":
        return [orig_tp, orig_tp, orig_tp]

    if direction > 0:  # BUY
        m1_tp = m1_target  # M1 swing high (nearest)
        h1_tp = orig_tp     # H1 target (farthest, exact match to v3)

        # M1 must be above entry
        if m1_tp <= entry_price:
            m1_tp = entry_price + risk * 1.5

        # M5: nearest M5 swing high BETWEEN m1_tp and h1_tp
        m5_candidates = sorted([s.price for s in m5_swings
                                if s.is_high and s.price > m1_tp and s.price < h1_tp])
        m5_tp = m5_candidates[0] if m5_candidates else (m1_tp + h1_tp) / 2

        # Ensure strict ordering: m1 < m5 < h1
        if m5_tp <= m1_tp:
            m5_tp = (m1_tp + h1_tp) / 2
        if m5_tp >= h1_tp:
            m5_tp = (m1_tp + h1_tp) / 2
        if m1_tp >= h1_tp:
            m1_tp = entry_price + risk * 1.5
            m5_tp = (m1_tp + h1_tp) / 2

    else:  # SELL
        m1_tp = m1_target  # M1 swing low
        h1_tp = orig_tp

        if m1_tp >= entry_price:
            m1_tp = entry_price - risk * 1.5

        m5_candidates = sorted([s.price for s in m5_swings
                                if not s.is_high and s.price < m1_tp and s.price > h1_tp],
                               reverse=True)
        m5_tp = m5_candidates[0] if m5_candidates else (m1_tp + h1_tp) / 2

        if m5_tp >= m1_tp:
            m5_tp = (m1_tp + h1_tp) / 2
        if m5_tp <= h1_tp:
            m5_tp = (m1_tp + h1_tp) / 2
        if m1_tp <= h1_tp:
            m1_tp = entry_price - risk * 1.5
            m5_tp = (m1_tp + h1_tp) / 2

    if mode == "mtf_a" or mode == "mtf_a_dynamic":
        return [m1_tp, m5_tp, h1_tp]  # 0.618→quick, 0.786→runner
    elif mode == "mtf_b":
        return [h1_tp, m5_tp, m1_tp]  # 0.618→runner, 0.786→quick
    return [orig_tp, orig_tp, orig_tp]


# ── Dynamic Exit: OB/FVG Resistance Check ──
def find_resistance_zones(direction, entry_price, h1_window, m5_window):
    """Find OB and FVG zones from upper TFs that act as resistance ahead of trade."""
    zones = []

    for df_label, df_window in [("H1", h1_window), ("M5", m5_window)]:
        if df_window is None or len(df_window) < 10:
            continue
        obs = detect_order_blocks(df_window)
        fvgs = detect_fvg(df_window, min_body_atr_ratio=0.8)

        if direction > 0:  # BUY: bearish OBs/FVGs above entry = resistance
            for ob in obs:
                if not ob.is_bullish and not ob.broken and ob.zone_low > entry_price:
                    zones.append((ob.zone_low, ob.zone_high, f"{df_label}_OB"))
            for fvg in fvgs:
                if not fvg.is_bullish and fvg.zone_low > entry_price:
                    zones.append((fvg.zone_low, fvg.zone_high, f"{df_label}_FVG"))
        else:  # SELL: bullish OBs/FVGs below entry = support
            for ob in obs:
                if ob.is_bullish and not ob.broken and ob.zone_high < entry_price:
                    zones.append((ob.zone_low, ob.zone_high, f"{df_label}_OB"))
            for fvg in fvgs:
                if fvg.is_bullish and fvg.zone_high < entry_price:
                    zones.append((fvg.zone_low, fvg.zone_high, f"{df_label}_FVG"))

    # Sort by distance from entry (nearest first)
    if direction > 0:
        zones.sort(key=lambda z: z[0])
    else:
        zones.sort(key=lambda z: -z[1])
    return zones


def candle_rejects_at_zone(bar, direction, zone_low, zone_high):
    """
    Check if candle shows rejection at a resistance/support zone.
    Returns True if rejection detected → should consider closing.
    """
    body = abs(bar["close"] - bar["open"])
    bar_range = bar["high"] - bar["low"]
    if bar_range <= 0:
        return False

    if direction > 0:  # BUY hitting resistance above
        upper_wick = bar["high"] - max(bar["close"], bar["open"])
        # Rejection: big upper wick into zone, close below zone
        if bar["high"] >= zone_low and upper_wick > body * 1.2:
            return True
        # Strong bearish candle at zone level
        if bar["close"] < bar["open"] and bar["high"] >= zone_low:
            if body > bar_range * 0.6:
                return True
    else:  # SELL hitting support below
        lower_wick = min(bar["close"], bar["open"]) - bar["low"]
        if bar["low"] <= zone_high and lower_wick > body * 1.2:
            return True
        if bar["close"] > bar["open"] and bar["low"] <= zone_high:
            if body > bar_range * 0.6:
                return True
    return False


# ── Trade Management ──
def manage_trade(tg, bar, sub_pv, trades, use_dynamic=False):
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

        # ── Dynamic exit: check if candle rejects at OB/FVG zone ──
        if use_dynamic and se.partial_done and not se.closed and tg.resistance_zones:
            for zl, zh, zlabel in tg.resistance_zones:
                if d > 0 and bar["high"] >= zl and candle_rejects_at_zone(bar, d, zl, zh):
                    close_p = min(bar["close"], zh)
                    pnl = (close_p - se.fill_price) * sub_pv * (1 - PARTIAL_CLOSE_PCT)
                    trades.append({"pnl": round(pnl, 2), "result": "DYN"})
                    se.closed = True
                    break
                elif d < 0 and bar["low"] <= zh and candle_rejects_at_zone(bar, d, zl, zh):
                    close_p = max(bar["close"], zl)
                    pnl = (se.fill_price - close_p) * sub_pv * (1 - PARTIAL_CLOSE_PCT)
                    trades.append({"pnl": round(pnl, 2), "result": "DYN"})
                    se.closed = True
                    break
            if se.closed:
                continue

        if d > 0:
            if bar["low"] <= se.sl:
                m = (1 - PARTIAL_CLOSE_PCT) if se.partial_done else 1
                pnl = (se.sl - se.fill_price) * sub_pv * m
                trades.append({"pnl": round(pnl, 2), "result": "SL2" if se.be_moved else "SL"})
                se.closed = True
            elif not se.partial_done and bar["high"] >= se.tp:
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
            if bar["high"] >= se.sl:
                m = (1 - PARTIAL_CLOSE_PCT) if se.partial_done else 1
                pnl = (se.fill_price - se.sl) * sub_pv * m
                trades.append({"pnl": round(pnl, 2), "result": "SL2" if se.be_moved else "SL"})
                se.closed = True
            elif not se.partial_done and bar["low"] <= se.tp:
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
def run(entry_df, upper_df, m5_df, sub_pv, tp_mode="original"):
    trades = []
    direction = 0
    cached_swings = []
    cached_bos = 0
    cached_m5_swings = []
    tg = TradeGroup()
    n = len(entry_df)
    upper_times = upper_df["time"].values
    m5_times = m5_df["time"].values
    ui = mi = 0
    progress = max(1, n // 5)
    use_dynamic = tp_mode == "mtf_a_dynamic"

    # Cache for H1/M5 windows (for dynamic exit zone detection)
    cached_h1_window = None
    cached_m5_window = None

    for i in range(LOOKBACK_UPPER, n):
        bar = entry_df.iloc[i]
        bt = bar["time"]

        if i % progress == 0:
            print(f"    {i * 100 // n}%", end=" ", flush=True)

        if not in_london(bt):
            if tg.active:
                manage_trade(tg, bar, sub_pv, trades, use_dynamic)
                if all(s.closed for s in tg.sub_entries):
                    tg.active = False
            continue

        # Upper TF tracking
        while ui < len(upper_times) - 1 and upper_times[ui + 1] <= bt:
            ui += 1
        us = max(0, ui - LOOKBACK_UPPER + 1)
        if ui + 1 - us >= 10:
            usl = upper_df.iloc[us:ui + 1].reset_index(drop=True)
            cached_h1_window = usl
            usw = detect_swings(usl, SWING_PERIOD)
            cached_swings = usw
            tr = detect_bos_and_mss(usw)
            cached_bos = tr.bos_count
            if tr.direction != 0 and tr.mss_level > 0:
                direction = 0 if check_mss_broken(usl, tr.mss_level, tr.direction) else tr.direction

        if tg.active:
            manage_trade(tg, bar, sub_pv, trades, use_dynamic)
            if all(s.closed for s in tg.sub_entries):
                tg.active = False
            continue

        if direction == 0:
            continue

        # M5: update index + detect swings
        while mi < len(m5_times) - 1 and m5_times[mi + 1] <= bt:
            mi += 1
        ms = max(0, mi - 59)
        m5_ok = True
        if mi + 1 - ms >= 20:
            msl = m5_df.iloc[ms:mi + 1].reset_index(drop=True)
            cached_m5_window = msl
            cached_m5_swings = detect_swings(msl, SWING_PERIOD)
            m5_ok = check_m5_pullback_complete(msl, direction, SWING_PERIOD)
            if not m5_ok:
                continue

        # Sharp cooldown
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

            # Original TP (exact v3 logic)
            bi, _ = get_bsl_ssl_targets(cached_swings, p, 1)
            orig_tp = bi if bi > sh else sh
            rr = (orig_tp - p) / risk
            if rr < eff_rr:
                orig_tp = p + risk * (eff_rr + 0.5)

            # MTF TPs
            tps = compute_mtf_tps(1, p, risk, sh, cached_m5_swings, orig_tp, tp_mode)

            tg = TradeGroup(direction=1, open_time=bt, original_sl=sl_p, active=True)

            # Dynamic exit zones
            if use_dynamic:
                tg.resistance_zones = find_resistance_zones(1, p, cached_h1_window, cached_m5_window)

            for j, lv in enumerate(calc_ote_levels(sh, sl_, 1)):
                se = SubEntry(level=lv, sl=sl_p, tp=tps[j])
                if p <= lv:
                    se.filled, se.fill_price = True, p
                tg.sub_entries.append(se)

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

            # Original TP (exact v3 logic)
            si, _ = get_bsl_ssl_targets(cached_swings, p, -1)
            orig_tp = si if si > 0 and si < sl_ else sl_
            rr = (p - orig_tp) / risk
            if rr < eff_rr:
                orig_tp = p - risk * (eff_rr + 0.5)

            # MTF TPs
            tps = compute_mtf_tps(-1, p, risk, sl_, cached_m5_swings, orig_tp, tp_mode)

            tg = TradeGroup(direction=-1, open_time=bt, original_sl=sl_p, active=True)

            if use_dynamic:
                tg.resistance_zones = find_resistance_zones(-1, p, cached_h1_window, cached_m5_window)

            for j, lv in enumerate(calc_ote_levels(sh, sl_, -1)):
                se = SubEntry(level=lv, sl=sl_p, tp=tps[j])
                if p >= lv:
                    se.filled, se.fill_price = True, p
                tg.sub_entries.append(se)

    print()
    return trades


# ── Stats ──
def stats(trades, label):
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
    tp1_n = len(df[df["result"] == "TP1"])
    tp2_n = len(df[df["result"] == "TP2"])
    dyn_n = len(df[df["result"] == "DYN"])
    be = sl2_n / (sl_n + sl2_n) * 100 if sl_n + sl2_n > 0 else 0
    wr = len(df[df["pnl"] > 0]) / len(df) * 100

    tp1_avg = df[df["result"] == "TP1"]["pnl"].mean() if tp1_n > 0 else 0
    tp2_avg = df[df["result"] == "TP2"]["pnl"].mean() if tp2_n > 0 else 0
    dyn_avg = df[df["result"] == "DYN"]["pnl"].mean() if dyn_n > 0 else 0

    print(f"  {label}:")
    print(f"    Net: ${net:+.2f} | PF: {pf:.2f} | DD: ${dd:.2f} | WR: {wr:.1f}%")
    print(f"    Events: {len(df)} | TP1:{tp1_n} TP2:{tp2_n} SL:{sl_n} SL2:{sl2_n} DYN:{dyn_n}")
    print(f"    Avg: TP1=${tp1_avg:+.2f}  TP2=${tp2_avg:+.2f}  DYN=${dyn_avg:+.2f}")
    return {"label": label, "net": net, "pf": pf, "dd": dd, "events": len(df), "wr": wr,
            "tp1": tp1_n, "tp2": tp2_n, "sl": sl_n, "sl2": sl2_n, "dyn": dyn_n,
            "tp1_avg": tp1_avg, "tp2_avg": tp2_avg}


def main():
    if not mt5.initialize():
        print("MT5 failed")
        return
    sym = mt5.symbol_info(SYMBOL)
    e = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 72000)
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

    print(f"=" * 70)
    print(f"  MTF TP Comparison ({days} days, london)")
    print(f"  M1: {len(edf)} | H1: {len(udf)} | M5: {len(m5)}")
    print(f"=" * 70)
    print()

    modes = [
        ("original", "v3 Original (shared TP)"),
        ("mtf_a", "MTF-A: 0.618->M1, 0.702->M5, 0.786->H1"),
        ("mtf_b", "MTF-B: 0.618->H1, 0.702->M5, 0.786->M1"),
        ("mtf_a_dynamic", "MTF-A + Dynamic OB/FVG Exit"),
    ]

    results = {}
    for mode, label in modes:
        print(f"  Running: {label}...")
        t = run(edf, udf, m5, spv, tp_mode=mode)
        print()
        results[mode] = stats(t, label)
        print()

    # Comparison table
    base = results.get("original")
    if base:
        print("=" * 70)
        print("  COMPARISON TABLE")
        print("=" * 70)
        print(f"  {'Mode':<40} {'Net':>10} {'PF':>7} {'DD':>10} {'TP1':>5} {'TP2':>5} {'DYN':>5} {'SL':>5}")
        print(f"  {'-'*38} {'-'*10} {'-'*7} {'-'*10} {'-'*5} {'-'*5} {'-'*5} {'-'*5}")
        for mode, label in modes:
            r = results.get(mode)
            if r:
                print(f"  {label:<40} ${r['net']:>+8.2f} {r['pf']:>6.2f} ${r['dd']:>8.2f} {r['tp1']:>5} {r['tp2']:>5} {r['dyn']:>5} {r['sl']:>5}")

        print()
        print(f"  {'DELTA from Original':<40} {'dNet':>10} {'dPF':>7} {'dDD':>10} {'dTP1':>5} {'dTP2':>5}")
        print(f"  {'-'*38} {'-'*10} {'-'*7} {'-'*10} {'-'*5} {'-'*5}")
        for mode, label in modes[1:]:
            r = results.get(mode)
            if r:
                dn = r['net'] - base['net']
                dp = r['pf'] - base['pf']
                dd = r['dd'] - base['dd']
                print(f"  {label:<40} ${dn:>+8.2f} {dp:>+6.2f} ${dd:>+8.2f} {r['tp1']-base['tp1']:>+5} {r['tp2']-base['tp2']:>+5}")


if __name__ == "__main__":
    main()
