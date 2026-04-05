"""
v3 Backtest for BTCUSDm
Same v3 logic (P0+P1+P3+P5) as backtest_v3_quick.py, BTC-scaled parameters.

BTC scaling rationale vs XAUUSDm:
  - XAUUSD contract_size=100, LOT=0.01 → point_value=1.0 (1pt=$1)
  - BTCUSDm contract_size=1,   LOT=0.01 → point_value=0.01 (1pt=$0.01)
  - BTC price ~67k, GOLD ~3k: BTC is ~22x by price
  - SL_BUFFER: 2.0 → 100 (50x, covers BTC M1 noise)
  - MAX_SL:    20  → 2000 (100x)
  - BE_TRIGGER: 0.5 → 50
  - min_body_atr_ratio for FVG: 1.0 (same)
"""
import MetaTrader5 as mt5
import pandas as pd
from dataclasses import dataclass, field
from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
    detect_order_blocks, detect_fvg, check_price_at_ob_or_fvg,
    get_bsl_ssl_targets, check_m5_pullback_complete,
    check_sharp_move_cooldown, check_liquidity_swept,
    calc_confluence_score, score_to_min_rr,
)

SYMBOL = "BTCUSDm"
SWING_PERIOD = 3
SL_BUFFER = 100.0       # BTC noise buffer (vs 2.0 for GOLD)
MAX_SL = 2000.0         # Max SL in USD (vs 20.0 for GOLD)
MIN_RR = 3.0
CANDLE_RATIO = 0.50
LOT = 0.01
INITIAL_BALANCE = 100.0
PARTIAL_CLOSE_PCT = 0.50
NUM_SPLITS = 3
FIB_LEVELS = [0.618, 0.702, 0.786]
BE_TRIGGER_PTS = 50.0   # BTC BE trigger (vs 0.5 for GOLD)
LOOKBACK_UPPER = 100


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


def calc_ote_levels(sw_high, sw_low, direction):
    rng = sw_high - sw_low
    if direction > 0:
        return [sw_high - rng * f for f in FIB_LEVELS]
    return [sw_low + rng * f for f in FIB_LEVELS]


def in_london(bar_time):
    from datetime import timedelta, timezone
    JST = timezone(timedelta(hours=9))
    t = bar_time.tz_localize("UTC").astimezone(JST) if bar_time.tzinfo is None else bar_time.astimezone(JST)
    return t.hour >= 16 or t.hour < 1


def manage_trade(tg, bar, sub_pv, trades):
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
            if bar["low"] <= se.sl:
                pnl = (se.sl - se.fill_price) * sub_pv * ((1 - PARTIAL_CLOSE_PCT) if se.partial_done else 1)
                trades.append({"pnl": round(pnl, 4), "result": "SL2" if se.be_moved else "SL"})
                se.closed = True
            elif not se.partial_done and bar["high"] >= se.tp:
                pnl = (se.tp - se.fill_price) * sub_pv * PARTIAL_CLOSE_PCT
                trades.append({"pnl": round(pnl, 4), "result": "TP1"})
                se.partial_done, se.sl, se.be_moved = True, se.fill_price, True
                se.tp += (se.tp - se.fill_price) * 0.5
            elif se.partial_done and bar["high"] >= se.tp:
                pnl = (se.tp - se.fill_price) * sub_pv * (1 - PARTIAL_CLOSE_PCT)
                trades.append({"pnl": round(pnl, 4), "result": "TP2"})
                se.closed = True
            elif not se.be_moved and (bar["high"] - se.fill_price) >= BE_TRIGGER_PTS:
                se.sl, se.be_moved = se.fill_price, True
        else:
            if bar["high"] >= se.sl:
                pnl = (se.fill_price - se.sl) * sub_pv * ((1 - PARTIAL_CLOSE_PCT) if se.partial_done else 1)
                trades.append({"pnl": round(pnl, 4), "result": "SL2" if se.be_moved else "SL"})
                se.closed = True
            elif not se.partial_done and bar["low"] <= se.tp:
                pnl = (se.fill_price - se.tp) * sub_pv * PARTIAL_CLOSE_PCT
                trades.append({"pnl": round(pnl, 4), "result": "TP1"})
                se.partial_done, se.sl, se.be_moved = True, se.fill_price, True
                se.tp -= (se.fill_price - se.tp) * 0.5
            elif se.partial_done and bar["low"] <= se.tp:
                pnl = (se.fill_price - se.tp) * sub_pv * (1 - PARTIAL_CLOSE_PCT)
                trades.append({"pnl": round(pnl, 4), "result": "TP2"})
                se.closed = True
            elif not se.be_moved and (se.fill_price - bar["low"]) >= BE_TRIGGER_PTS:
                se.sl, se.be_moved = se.fill_price, True


def run(entry_df, upper_df, m5_df, sub_pv):
    trades = []
    direction = 0
    cached_swings = []
    cached_bos = 0
    tg = TradeGroup()
    n = len(entry_df)
    upper_times = upper_df["time"].values
    m5_times = m5_df["time"].values
    ui = mi = 0
    progress = max(1, n // 10)

    for i in range(LOOKBACK_UPPER, n):
        bar = entry_df.iloc[i]
        bt = bar["time"]

        if i % progress == 0:
            pct = i * 100 // n
            print(f"    {pct}%", end=" ", flush=True)

        if not in_london(bt):
            if tg.active:
                manage_trade(tg, bar, sub_pv, trades)
                if all(s.closed for s in tg.sub_entries):
                    tg.active = False
            continue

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

        if tg.active:
            manage_trade(tg, bar, sub_pv, trades)
            if all(s.closed for s in tg.sub_entries):
                tg.active = False
            continue

        if direction == 0:
            continue

        # M5 pullback filter (P0)
        while mi < len(m5_times) - 1 and m5_times[mi + 1] <= bt:
            mi += 1
        ms = max(0, mi - 59)
        m5_ok = True
        if mi + 1 - ms >= 20:
            msl = m5_df.iloc[ms:mi + 1].reset_index(drop=True)
            m5_ok = check_m5_pullback_complete(msl, direction, SWING_PERIOD)
            if not m5_ok:
                continue

        # Sharp move cooldown (P5)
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
        az, zt = check_price_at_ob_or_fvg(p, obs, fvgs, direction, SL_BUFFER, SL_BUFFER * 0.75, False)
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
            bi, _ = get_bsl_ssl_targets(cached_swings, p, 1)
            tp = bi if bi > sh else sh
            rr = (tp - p) / risk
            if rr < eff_rr:
                tp = p + risk * (eff_rr + 0.5)
            tg = TradeGroup(direction=1, open_time=bt, original_sl=sl_p, original_tp=tp, active=True)
            for lv in calc_ote_levels(sh, sl_, 1):
                se = SubEntry(level=lv, sl=sl_p, tp=tp)
                if p <= lv:
                    se.filled, se.fill_price = True, p
                tg.sub_entries.append(se)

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
            si, _ = get_bsl_ssl_targets(cached_swings, p, -1)
            tp = si if si > 0 and si < sl_ else sl_
            rr = (p - tp) / risk
            if rr < eff_rr:
                tp = p - risk * (eff_rr + 0.5)
            tg = TradeGroup(direction=-1, open_time=bt, original_sl=sl_p, original_tp=tp, active=True)
            for lv in calc_ote_levels(sh, sl_, -1):
                se = SubEntry(level=lv, sl=sl_p, tp=tp)
                if p >= lv:
                    se.filled, se.fill_price = True, p
                tg.sub_entries.append(se)

    print()
    return trades


def stats(trades, label, days):
    if not trades:
        print(f"  {label}: No trades")
        return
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
    be = sl2_n / (sl_n + sl2_n) * 100 if sl_n + sl2_n > 0 else 0
    wr_pct = len(df[df["pnl"] > 0]) / len(df) * 100

    wins = df[df["pnl"] > 0]
    losses = df[df["pnl"] < 0]
    avg_win = wins["pnl"].mean() if len(wins) > 0 else 0
    avg_loss = losses["pnl"].mean() if len(losses) > 0 else 0
    payoff = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")
    expectancy = (wr_pct / 100 * avg_win) + ((1 - wr_pct / 100) * avg_loss)

    # L/S breakdown
    buy_df = df[df["result"].isin(["SL", "TP1"])]  # proxy for entry events
    cycles = sl_n + tp1_n  # unique trade cycles (first event)

    print()
    print("=" * 60)
    print(f"  {label}")
    print("=" * 60)
    print(f"  Period:       {days} days | London session only")
    print(f"  Symbol:       {SYMBOL}")
    print(f"  Initial:      ${INITIAL_BALANCE:.2f}  Final: ${INITIAL_BALANCE + net:.2f}")
    print(f"  Net P/L:      ${net:+.4f}  ({net / INITIAL_BALANCE * 100:+.1f}%)")
    print(f"  Profit Factor:{pf:.2f}")
    print(f"  Max Drawdown: ${dd:.4f}")
    print(f"  Events:       {len(df)} | Cycles: {cycles}")
    print(f"  Win Rate:     {wr_pct:.1f}%  BE Rate: {be:.0f}%")
    print(f"  TP1:{tp1_n}  TP2:{tp2_n}  SL:{sl_n}  SL2:{sl2_n}")
    print(f"  Avg Win:      ${avg_win:+.4f}")
    print(f"  Avg Loss:     ${avg_loss:+.4f}")
    print(f"  Payoff Ratio: {payoff:.3f}")
    print(f"  Expectancy:   ${expectancy:+.4f}/event")

    # Monthly breakdown
    print()
    print("  --- Monthly ---")
    df["month"] = pd.to_datetime(df["close_time"] if "close_time" in df.columns else df.index).dt.to_period("M") if "close_time" in df.columns else "N/A"

    return {"net": net, "pf": pf, "dd": dd, "events": len(df), "cycles": cycles,
            "wr": wr_pct, "be": be, "tp1": tp1_n, "tp2": tp2_n, "sl": sl_n, "sl2": sl2_n,
            "payoff": payoff, "expectancy": expectancy}


def main():
    if not mt5.initialize():
        print(f"MT5 failed: {mt5.last_error()}")
        return
    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        print(f"Symbol {SYMBOL} not found")
        mt5.shutdown()
        return

    print(f"Symbol: {SYMBOL} | contract_size={sym.trade_contract_size} | point={sym.point}")
    print(f"LOT={LOT} | SL_BUFFER={SL_BUFFER} | MAX_SL={MAX_SL} | MIN_RR={MIN_RR}")

    # 72000 M1 bars ≈ 50 days (BTC trades 24/7 so more bars per day)
    e = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 72000)
    u = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, 5000)
    mt5.shutdown()

    if e is None or len(e) == 0:
        print("No M1 data for BTC")
        return

    edf = pd.DataFrame(e)
    edf["time"] = pd.to_datetime(edf["time"], unit="s")
    udf = pd.DataFrame(u)
    udf["time"] = pd.to_datetime(udf["time"], unit="s")
    m5 = edf.set_index("time").resample("5min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"}
    ).dropna().reset_index()

    days = (edf.iloc[-1]["time"] - edf.iloc[0]["time"]).days
    spv = (LOT / NUM_SPLITS) * sym.trade_contract_size

    print(f"M1: {len(edf)} bars ({edf.iloc[0]['time']} to {edf.iloc[-1]['time']}) = {days} days")
    print(f"H1: {len(udf)} bars | M5: {len(m5)} bars")
    print(f"sub_point_value: {spv:.4f}")
    print()

    print("  Running v3 (P0+P1+P3+P5) for BTC...")
    t = run(edf, udf, m5, spv)
    stats(t, "BTCUSDm v3 (P0+P1+P3+P5)", days)


if __name__ == "__main__":
    main()
