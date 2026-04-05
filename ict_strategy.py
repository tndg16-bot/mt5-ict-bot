"""
ICT Strategy Detection Module (weinkya-based)
正式なBOS/MSSロジック:
  - BOS = 高値が高値を更新(上昇) / 安値が安値を更新(下降) → トレンド継続
  - MSS = BOS同士を結んだ安値(上昇)or高値(下降)を実体で抜ける → トレンド転換
  - 実体確定必須（ヒゲNG）
  - 転換後すぐエントリーNG → 押し目/戻りをOTEゾーンまで待つ
L.01: Wick Rejection / Liquidity Sweep
L.02: Order Block (OB), Fair Value Gap (FVG), Breaker OB
"""

import pandas as pd
from dataclasses import dataclass
from typing import Optional


@dataclass
class SwingPoint:
    bar: int
    price: float
    time: pd.Timestamp
    is_high: bool


@dataclass
class BOSPoint:
    """Break of Structure point."""
    bar: int
    price: float
    time: pd.Timestamp
    is_bullish: bool  # True = HH (bullish BOS), False = LL (bearish BOS)


@dataclass
class TrendState:
    """Current market structure state."""
    direction: int          # +1 bullish, -1 bearish, 0 flat
    mss_level: float        # MSS line: break this = trend reversal
    last_bos_price: float   # Most recent BOS price
    bos_count: int          # Number of consecutive BOS in same direction


@dataclass
class M5PullbackResult:
    """M5 pullback analysis result with impulse swing for OTE calculation.

    weinkya手法: OTEはM5のMSSインパルス波にフィボを引いて算出する。
    "安値から高値に対してフィボ引いたら見てOTもバチバチ" (V5 08:24)
    """
    confirmed: bool             # M5プルバック完了 or M5同方向
    impulse_high: float = 0.0   # M5インパルス波の高値 (OTE Fib用)
    impulse_low: float = 0.0    # M5インパルス波の安値 (OTE Fib用)


@dataclass
class OrderBlock:
    """L.02: Order Block zone."""
    bar: int
    zone_high: float    # Top of OB zone
    zone_low: float     # Bottom of OB zone
    is_bullish: bool    # True = bullish OB (last bearish candle before impulse up)
    broken: bool = False  # True = becomes Breaker OB
    quality: float = 0.0  # impulse body / OB body (higher = stronger OB)


@dataclass
class FairValueGap:
    """L.02: Fair Value Gap (FVG) zone."""
    bar: int            # Middle candle index
    zone_high: float    # Top of gap
    zone_low: float     # Bottom of gap
    is_bullish: bool    # True = bullish FVG (gap below impulse)


@dataclass
class CRTTargets:
    """Daily CRT (Candle Range Theory) TP targets — weinkya V4 primary TP method.

    "日足のCRT取りに来る" — 前日の日足レンジの逆端をターゲットにする。
    """
    tp1: float = 0.0       # SSL/BSL直近 (weinkya: "直近1番こいつで5054")
    tp2: float = 0.0       # 日足CRT (前日レンジの逆端)
    tp3: float = 0.0       # 延長TP (CRT beyond or next liquidity)
    prev_high: float = 0.0
    prev_low: float = 0.0
    valid: bool = False


@dataclass
class TradeSignal:
    direction: int  # +1 buy, -1 sell
    entry: float
    sl: float
    tp: float       # TP1: internal liquidity target (nearest BSL/SSL)
    rr: float
    reason: str
    time: pd.Timestamp
    sw_high: float = 0.0  # Entry TF swing high (for OTE 3-split)
    sw_low: float = 0.0   # Entry TF swing low (for OTE 3-split)
    tp2: float = 0.0      # TP2: external liquidity target (major BSL/SSL)
    tp3: float = 0.0      # TP3: Fib 2.618 extension (runner)
    fib_tps: list = None   # [TP1, TP2, TP3] when using Fib Extension TPs
    crt: CRTTargets = None # CRT targets if available


# ============================================================
# Core Detection Functions
# ============================================================

def detect_swings(df: pd.DataFrame, period: int = 3) -> list[SwingPoint]:
    """Detect swing highs and lows using fractal method."""
    swings = []
    highs = df["high"].values
    lows = df["low"].values
    times = df["time"].values
    n = len(df)

    for i in range(period, n - period):
        # Swing High
        is_sh = True
        for j in range(1, period + 1):
            if highs[i - j] >= highs[i] or highs[i + j] >= highs[i]:
                is_sh = False
                break
        if is_sh:
            swings.append(SwingPoint(i, highs[i], pd.Timestamp(times[i]), True))

        # Swing Low
        is_sl = True
        for j in range(1, period + 1):
            if lows[i - j] <= lows[i] or lows[i + j] <= lows[i]:
                is_sl = False
                break
        if is_sl:
            swings.append(SwingPoint(i, lows[i], pd.Timestamp(times[i]), False))

    return swings


def detect_bos_and_mss(swings: list[SwingPoint]) -> TrendState:
    """
    Detect BOS (Break of Structure) and compute MSS level.

    BOS定義:
      上昇BOS = Swing HighがPrev Swing Highを上回る (HH)
      下降BOS = Swing LowがPrev Swing Lowを下回る (LL)

    MSS定義:
      上昇トレンド中: 連続するBOS(HH)間の最安値 = MSSライン
        → この安値を実体で割ったらトレンド転換(bearish)
      下降トレンド中: 連続するBOS(LL)間の最高値 = MSSライン
        → この高値を実体で超えたらトレンド転換(bullish)
    """
    if len(swings) < 4:
        return TrendState(0, 0.0, 0.0, 0)

    # Separate swing highs and lows
    sh_list = [s for s in swings if s.is_high]
    sl_list = [s for s in swings if not s.is_high]

    if len(sh_list) < 2 or len(sl_list) < 2:
        return TrendState(0, 0.0, 0.0, 0)

    # Detect BOS sequences
    bullish_bos = []  # Pairs of (prev_SH, curr_SH) where HH
    bearish_bos = []  # Pairs of (prev_SL, curr_SL) where LL

    for i in range(1, len(sh_list)):
        if sh_list[i].price > sh_list[i - 1].price:
            bullish_bos.append((sh_list[i - 1], sh_list[i]))

    for i in range(1, len(sl_list)):
        if sl_list[i].price < sl_list[i - 1].price:
            bearish_bos.append((sl_list[i - 1], sl_list[i]))

    # Determine which BOS is more recent
    last_bull_time = bullish_bos[-1][1].time if bullish_bos else pd.Timestamp.min
    last_bear_time = bearish_bos[-1][1].time if bearish_bos else pd.Timestamp.min

    if not bullish_bos and not bearish_bos:
        return TrendState(0, 0.0, 0.0, 0)

    if last_bull_time > last_bear_time and bullish_bos:
        # Bullish trend: most recent BOS is HH
        # MSS level = lowest low BETWEEN the two most recent BOS highs
        prev_sh, curr_sh = bullish_bos[-1]
        mss_level = _find_lowest_between(swings, prev_sh, curr_sh)

        # Count consecutive bullish BOS
        bos_count = 0
        for i in range(len(bullish_bos) - 1, -1, -1):
            # Check this BOS is not superseded by a bearish BOS
            if bearish_bos and bullish_bos[i][1].time < last_bear_time:
                break
            bos_count += 1

        return TrendState(
            direction=1,
            mss_level=mss_level,
            last_bos_price=curr_sh.price,
            bos_count=bos_count,
        )

    elif bearish_bos:
        # Bearish trend: most recent BOS is LL
        # MSS level = highest high BETWEEN the two most recent BOS lows
        prev_sl, curr_sl = bearish_bos[-1]
        mss_level = _find_highest_between(swings, prev_sl, curr_sl)

        bos_count = 0
        for i in range(len(bearish_bos) - 1, -1, -1):
            if bullish_bos and bearish_bos[i][1].time < last_bull_time:
                break
            bos_count += 1

        return TrendState(
            direction=-1,
            mss_level=mss_level,
            last_bos_price=curr_sl.price,
            bos_count=bos_count,
        )

    return TrendState(0, 0.0, 0.0, 0)


def _find_lowest_between(
    swings: list[SwingPoint], sw_a: SwingPoint, sw_b: SwingPoint
) -> float:
    """Find the lowest swing low between two swing highs (for bullish MSS)."""
    t_start = min(sw_a.time, sw_b.time)
    t_end = max(sw_a.time, sw_b.time)
    lowest = 999999.0
    for s in swings:
        if not s.is_high and t_start <= s.time <= t_end:
            lowest = min(lowest, s.price)
    # If no swing low found between, use the nearest swing low before
    if lowest == 999999.0:
        for s in reversed(swings):
            if not s.is_high and s.time <= t_end:
                lowest = s.price
                break
    return lowest


def _find_highest_between(
    swings: list[SwingPoint], sw_a: SwingPoint, sw_b: SwingPoint
) -> float:
    """Find the highest swing high between two swing lows (for bearish MSS)."""
    t_start = min(sw_a.time, sw_b.time)
    t_end = max(sw_a.time, sw_b.time)
    highest = 0.0
    for s in swings:
        if s.is_high and t_start <= s.time <= t_end:
            highest = max(highest, s.price)
    if highest == 0.0:
        for s in reversed(swings):
            if s.is_high and s.time <= t_end:
                highest = s.price
                break
    return highest


def check_mss_broken(df: pd.DataFrame, mss_level: float, direction: int) -> bool:
    """
    Check if MSS level has been broken by candle BODY close.
    実体で確定して抜けること（ヒゲだけではNG）

    direction = current trend direction (+1 bullish, -1 bearish)
    For bullish trend: MSS broken = close BELOW mss_level → trend reversing to bearish
    For bearish trend: MSS broken = close ABOVE mss_level → trend reversing to bullish
    """
    if mss_level <= 0:
        return False

    last_close = df.iloc[-1]["close"]

    if direction > 0:
        # Bullish trend → MSS broken when price closes below
        return last_close < mss_level
    else:
        # Bearish trend → MSS broken when price closes above
        return last_close > mss_level


# ============================================================
# Entry TF Analysis
# ============================================================

def detect_entry_mss(
    swings: list[SwingPoint], entry_df: pd.DataFrame, entry_direction: int
) -> bool:
    """
    Lower TF MSS: confirm the pullback structure exists for entry.
    L.05: "安値と安値を結んだMSSを上に実体で抜ける → 転換確認"

    Relaxed version:
      BUY: LL sequence existed (pullback), then price recovered above
           the high between those LLs OR made HL (reversal sign)
      SELL: HH sequence existed (pullback), then price dropped below
            the low between those HHs OR made LH (reversal sign)
    """
    if len(swings) < 4:
        return False

    sh_list = [s for s in swings if s.is_high]
    sl_list = [s for s in swings if not s.is_high]
    current_close = entry_df.iloc[-1]["close"]

    if entry_direction > 0:  # BUY
        if len(sl_list) < 2 or len(sh_list) < 1:
            return False

        recent_lows = sl_list[-4:] if len(sl_list) >= 4 else sl_list

        # Check 1: LL existed (pullback happened)
        has_ll = any(
            recent_lows[i].price < recent_lows[i - 1].price
            for i in range(1, len(recent_lows))
        )
        if not has_ll:
            return False

        # Check 2: After the LL, price is now showing reversal
        last_ll = recent_lows[-1]

        # Option A: HL formed after LL (structure shift)
        later_lows = [s for s in sl_list if s.time > last_ll.time]
        if later_lows and later_lows[-1].price > last_ll.price:
            return True  # HL formed → reversal confirmed

        # Option B: Price closed above the high between the LLs
        # Find the MSS high (highest high near the LL area)
        mss_high = 0.0
        for s in sh_list:
            if s.time >= recent_lows[-2].time:
                mss_high = max(mss_high, s.price)
        if mss_high > 0 and current_close > mss_high:
            return True  # Price broke above structure

        # Option C: Current price is above the last LL + recovering
        if len(sh_list) >= 2:
            last_sh = sh_list[-1]
            if last_sh.time > last_ll.time and current_close > last_ll.price:
                return True  # Made a high after LL, price above LL

        return False

    else:  # SELL
        if len(sh_list) < 2 or len(sl_list) < 1:
            return False

        recent_highs = sh_list[-4:] if len(sh_list) >= 4 else sh_list

        has_hh = any(
            recent_highs[i].price > recent_highs[i - 1].price
            for i in range(1, len(recent_highs))
        )
        if not has_hh:
            return False

        last_hh = recent_highs[-1]

        # Option A: LH formed after HH
        later_highs = [s for s in sh_list if s.time > last_hh.time]
        if later_highs and later_highs[-1].price < last_hh.price:
            return True

        # Option B: Price closed below the low between the HHs
        mss_low = 999999.0
        for s in sl_list:
            if s.time >= recent_highs[-2].time:
                mss_low = min(mss_low, s.price)
        if mss_low < 999999.0 and current_close < mss_low:
            return True

        # Option C: Made a low after HH, price below HH
        if len(sl_list) >= 2:
            last_sl = sl_list[-1]
            if last_sl.time > last_hh.time and current_close < last_hh.price:
                return True

        return False


def check_in_ote_zone(price: float, swing_high: float, swing_low: float, is_buy: bool) -> bool:
    """Check if price is in OTE zone (0.618-0.786 Fibonacci retracement)."""
    rng = swing_high - swing_low
    if rng <= 0:
        return False

    if is_buy:
        # BUY: OTE = 61.8%-78.6% retracement from high (discount zone)
        ote_upper = swing_high - rng * 0.618
        ote_lower = swing_high - rng * 0.786
        return ote_lower <= price <= ote_upper
    else:
        # SELL: OTE = 61.8%-78.6% retracement from low (premium zone)
        ote_lower = swing_low + rng * 0.618
        ote_upper = swing_low + rng * 0.786
        return ote_lower <= price <= ote_upper


def check_strong_candle(row: pd.Series, direction: int, candle_ratio: float = 0.50) -> bool:
    """Check if a candle is a strong directional candle."""
    body = abs(row["close"] - row["open"])
    wick = row["high"] - row["low"]
    if wick <= 0:
        return False
    ratio = body / wick

    if direction > 0:
        return row["close"] > row["open"] and ratio > candle_ratio
    else:
        return row["close"] < row["open"] and ratio > candle_ratio


def check_wick_rejection(
    entry_df: pd.DataFrame,
    swings: list[SwingPoint],
    direction: int,
    lookback: int = 10,
) -> bool:
    """
    L.01: 髭リジェクション / 流動性スイープ検出

    安値をヒゲで抜けたが実体で戻した → BUYシグナル強化
    高値をヒゲで抜けたが実体で戻した → SELLシグナル強化

    "前回安値をちょんてヒゲで全て返した場合" → 反転確率高い
    ICTではこれを "Liquidity Sweep" と呼ぶ

    Args:
        entry_df: Entry TF OHLC data
        swings: Detected swing points
        direction: Trade direction (+1 BUY, -1 SELL)
        lookback: How many recent bars to check for wick rejection

    Returns:
        True if wick rejection pattern detected (strengthens entry)
    """
    if len(entry_df) < 3:
        return False

    # Get relevant swing levels to check against
    if direction > 0:  # BUY: look for sweep of swing lows
        swing_levels = [s.price for s in swings if not s.is_high]
    else:  # SELL: look for sweep of swing highs
        swing_levels = [s.price for s in swings if s.is_high]

    if not swing_levels:
        return False

    # Check recent bars for wick rejection
    check_start = max(0, len(entry_df) - lookback)
    for i in range(check_start, len(entry_df)):
        bar = entry_df.iloc[i]
        body_low = min(bar["open"], bar["close"])
        body_high = max(bar["open"], bar["close"])

        for level in swing_levels:
            if direction > 0:  # BUY: wick went below swing low but body stayed above
                # Wick swept the level (low < level) but body closed above (body_low > level)
                if bar["low"] < level and body_low >= level:
                    return True
                # Also: wick went below, body closed slightly below but with strong rejection
                if bar["low"] < level and bar["close"] > level and bar["close"] > bar["open"]:
                    return True
            else:  # SELL: wick went above swing high but body stayed below
                if bar["high"] > level and body_high <= level:
                    return True
                if bar["high"] > level and bar["close"] < level and bar["close"] < bar["open"]:
                    return True

    return False


# ============================================================
# L.02: Order Block / FVG / Breaker OB Detection
# ============================================================

def detect_order_blocks(
    df: pd.DataFrame,
    min_impulse_ratio: float = 1.5,
    lookback: int = 30,
) -> list[OrderBlock]:
    """
    L.02: Detect Order Blocks.

    Bullish OB: Last bearish candle before a strong bullish impulse
      → 急騰前の最後の陰線
    Bearish OB: Last bullish candle before a strong bearish impulse
      → 急落前の最後の陽線

    Args:
        df: OHLC DataFrame
        min_impulse_ratio: Minimum ratio of impulse candle body to avg body
        lookback: How many bars to look back
    """
    obs: list[OrderBlock] = []
    n = len(df)
    if n < 5:
        return obs

    start = max(0, n - lookback)

    # Calculate average candle body size for reference
    bodies = abs(df["close"] - df["open"])
    avg_body = bodies.iloc[start:].mean()
    if avg_body <= 0:
        return obs

    for i in range(start + 1, n):
        bar = df.iloc[i]
        prev = df.iloc[i - 1]

        bar_body = abs(bar["close"] - bar["open"])
        prev_body = abs(prev["close"] - prev["open"])

        # Bullish impulse: strong bullish candle
        if bar["close"] > bar["open"] and bar_body > avg_body * min_impulse_ratio:
            # Previous candle was bearish → Bullish Order Block
            if prev["close"] < prev["open"]:
                quality = bar_body / prev_body if prev_body > 0 else 0.0
                obs.append(OrderBlock(
                    bar=i - 1,
                    zone_high=max(prev["open"], prev["close"]),
                    zone_low=min(prev["open"], prev["close"]),
                    is_bullish=True,
                    quality=quality,
                ))

        # Bearish impulse: strong bearish candle
        if bar["close"] < bar["open"] and bar_body > avg_body * min_impulse_ratio:
            # Previous candle was bullish → Bearish Order Block
            if prev["close"] > prev["open"]:
                quality = bar_body / prev_body if prev_body > 0 else 0.0
                obs.append(OrderBlock(
                    bar=i - 1,
                    zone_high=max(prev["open"], prev["close"]),
                    zone_low=min(prev["open"], prev["close"]),
                    is_bullish=False,
                    quality=quality,
                ))

    # Mark broken OBs (Breaker OBs)
    for ob in obs:
        for i in range(ob.bar + 2, n):
            bar = df.iloc[i]
            if ob.is_bullish and bar["close"] < ob.zone_low:
                ob.broken = True
                break
            elif not ob.is_bullish and bar["close"] > ob.zone_high:
                ob.broken = True
                break

    return obs


def detect_fvg(
    df: pd.DataFrame,
    min_gap_pct: float = 0.001,
    lookback: int = 30,
    min_body_atr_ratio: float = 0.0,
) -> list[FairValueGap]:
    """
    L.02: Detect Fair Value Gaps (FVG).

    Bullish FVG: Candle 1 high < Candle 3 low (gap below impulse up)
    Bearish FVG: Candle 1 low > Candle 3 high (gap above impulse down)

    Phase 3: min_body_atr_ratio > 0 の場合、中央足のbody sizeがATR×比率以上
    のみ有効とする。弱いFVGを除外。

    Middle candle must be a strong move (急騰/急落).
    Small FVGs are filtered out (weinkya: "小さいFVGはNG").
    """
    fvgs: list[FairValueGap] = []
    n = len(df)
    if n < 5:
        return fvgs

    start = max(2, n - lookback)

    # Phase 3: Calculate ATR for body size filter (vectorized for performance)
    atr = 0.0
    if min_body_atr_ratio > 0 and n > 14:
        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        tr_arr = []
        for j in range(max(1, n - 15), n):
            tr_arr.append(max(highs[j] - lows[j],
                              abs(highs[j] - closes[j - 1]),
                              abs(lows[j] - closes[j - 1])))
        atr = sum(tr_arr) / len(tr_arr) if tr_arr else 0.0

    for i in range(start, n):
        c1 = df.iloc[i - 2]
        c2 = df.iloc[i - 1]  # Middle candle (impulse)
        c3 = df.iloc[i]

        c2_body = abs(c2["close"] - c2["open"])

        # Phase 3: FVG ATR filter — 弱いインパルスのFVGを除外
        if min_body_atr_ratio > 0 and atr > 0:
            if c2_body < atr * min_body_atr_ratio:
                continue

        # Bullish FVG: gap between c1 high and c3 low
        if c2["close"] > c2["open"]:  # Bullish middle candle
            gap_low = c1["high"]
            gap_high = c3["low"]
            if gap_high > gap_low:  # Valid gap exists
                gap_size = gap_high - gap_low
                mid_price = (gap_high + gap_low) / 2
                if mid_price > 0 and gap_size / mid_price >= min_gap_pct:
                    fvgs.append(FairValueGap(
                        bar=i - 1,
                        zone_high=gap_high,
                        zone_low=gap_low,
                        is_bullish=True,
                    ))

        # Bearish FVG: gap between c3 high and c1 low
        if c2["close"] < c2["open"]:  # Bearish middle candle
            gap_high = c1["low"]
            gap_low = c3["high"]
            if gap_high > gap_low:  # Valid gap exists
                gap_size = gap_high - gap_low
                mid_price = (gap_high + gap_low) / 2
                if mid_price > 0 and gap_size / mid_price >= min_gap_pct:
                    fvgs.append(FairValueGap(
                        bar=i - 1,
                        zone_high=gap_high,
                        zone_low=gap_low,
                        is_bullish=False,
                    ))

    return fvgs


def check_price_at_ob_or_fvg(
    price: float,
    obs: list[OrderBlock],
    fvgs: list[FairValueGap],
    direction: int,
    tolerance: float = 1.0,
    min_ob_quality: float = 1.5,
    use_breaker_obs: bool = False,
) -> tuple[bool, str]:
    """
    L.02: Check if price is near a valid OB or FVG zone.

    For BUY: check bullish OBs and bullish FVGs (unfilled)
    For SELL: check bearish OBs and bearish FVGs (unfilled)

    Args:
        min_ob_quality: Minimum OB quality (impulse body / OB body).
            Higher = only strong OBs where significant liquidation occurred.
        use_breaker_obs: If False (default), penetrated OBs are fully skipped.
            weinkya: "OBを抜かれたら完全スキップ。Breakerとしても使わない。"

    Returns: (is_at_zone, zone_type_string)
    """
    if direction > 0:
        # Check bullish OBs (not broken)
        for ob in reversed(obs):
            if ob.is_bullish and not ob.broken and ob.quality >= min_ob_quality:
                if ob.zone_low - tolerance <= price <= ob.zone_high + tolerance:
                    return True, "OB"

        # Check bullish FVGs
        for fvg in reversed(fvgs):
            if fvg.is_bullish:
                if fvg.zone_low - tolerance <= price <= fvg.zone_high + tolerance:
                    return True, "FVG"

        # Check Breaker OBs (bearish OB that broke up → now support)
        if use_breaker_obs:
            for ob in reversed(obs):
                if not ob.is_bullish and ob.broken and ob.quality >= min_ob_quality:
                    if ob.zone_low - tolerance <= price <= ob.zone_high + tolerance:
                        return True, "BRK"

    else:
        # Check bearish OBs (not broken)
        for ob in reversed(obs):
            if not ob.is_bullish and not ob.broken and ob.quality >= min_ob_quality:
                if ob.zone_low - tolerance <= price <= ob.zone_high + tolerance:
                    return True, "OB"

        # Check bearish FVGs
        for fvg in reversed(fvgs):
            if not fvg.is_bullish:
                if fvg.zone_low - tolerance <= price <= fvg.zone_high + tolerance:
                    return True, "FVG"

        # Check Breaker OBs (bullish OB that broke down → now resistance)
        if use_breaker_obs:
            for ob in reversed(obs):
                if ob.is_bullish and ob.broken and ob.quality >= min_ob_quality:
                    if ob.zone_low - tolerance <= price <= ob.zone_high + tolerance:
                        return True, "BRK"

    return False, ""


def get_recent_swing_range(swings: list[SwingPoint]) -> tuple[float, float]:
    """Get most recent swing high and swing low prices."""
    sh, sl = 0.0, 999999.0
    for sw in reversed(swings):
        if sw.is_high and sh == 0.0:
            sh = sw.price
        if not sw.is_high and sl == 999999.0:
            sl = sw.price
        if sh > 0 and sl < 999999:
            break
    return sh, sl


# ============================================================
# L.03: BSL/SSL (Buy/Sell Side Liquidity) Targets
# ============================================================

def get_bsl_ssl_targets(
    upper_swings: list[SwingPoint],
    current_price: float,
    direction: int,
) -> tuple[float, float]:
    """
    L.03 + BSL/SSL 2026: Get internal and external liquidity targets.

    Internal liquidity (IRL) = nearest BSL/SSL → TP1 (short-term target)
    External liquidity (ERL) = furthest/major BSL/SSL → TP2 (day trade target)

    weinkya 2026:
      "内部の流動性を取りに行くのであればここで利確しなきゃいけないし、
       外部を取りに行くのであればここまでは握らなきゃいけない"
      "短期は内部、デイトレは外部"

    BUY: BSL targets = swing HIGHs above price
    SELL: SSL targets = swing LOWs below price

    Returns: (internal_target, external_target)
        internal = nearest liquidity level (TP1)
        external = furthest liquidity level (TP2)
        Either may be 0.0 if not found.
    """
    if direction > 0:  # BUY → target BSL (highs above)
        targets = sorted(
            [s.price for s in upper_swings if s.is_high and s.price > current_price]
        )
        if not targets:
            return 0.0, 0.0
        internal = targets[0]                    # Nearest BSL
        external = targets[-1] if len(targets) > 1 else internal  # Furthest BSL
        return internal, external
    else:  # SELL → target SSL (lows below)
        targets = sorted(
            [s.price for s in upper_swings if not s.is_high and s.price < current_price],
            reverse=True,
        )
        if not targets:
            return 0.0, 0.0
        internal = targets[0]                    # Nearest SSL
        external = targets[-1] if len(targets) > 1 else internal  # Furthest SSL
        return internal, external


def check_liquidity_swept(
    entry_df: pd.DataFrame,
    swings: list[SwingPoint],
    direction: int,
    lookback: int = 20,
) -> bool:
    """
    L.03: Check if opposite-side liquidity was recently swept.

    BUY: Check if SSL (sell side = previous lows) was recently swept
         → price went below previous lows then came back up
    SELL: Check if BSL (buy side = previous highs) was recently swept
         → price went above previous highs then came back down

    "セルサイドリクイティを取った後にロングを狙う"
    """
    if len(entry_df) < 5:
        return False

    check_start = max(0, len(entry_df) - lookback)

    if direction > 0:  # BUY: check if SSL was swept
        # Get swing lows to check
        swing_lows = [s.price for s in swings if not s.is_high]
        if not swing_lows:
            return False

        for i in range(check_start, len(entry_df)):
            bar = entry_df.iloc[i]
            for level in swing_lows:
                # Wick went below but closed above → liquidity swept
                if bar["low"] < level and bar["close"] > level:
                    return True
        return False

    else:  # SELL: check if BSL was swept
        swing_highs = [s.price for s in swings if s.is_high]
        if not swing_highs:
            return False

        for i in range(check_start, len(entry_df)):
            bar = entry_df.iloc[i]
            for level in swing_highs:
                if bar["high"] > level and bar["close"] < level:
                    return True
        return False


# ============================================================
# L.05/L.06: Mid TF (M5) Pullback Completion Check
# ============================================================

def get_m5_pullback_result(
    mid_df: pd.DataFrame,
    direction: int,
    swing_period: int = 3,
    mss_lookback: int = 50,
) -> M5PullbackResult:
    """
    weinkya手法 OTE改修: M5プルバック完了 + インパルス波H/L取得

    ★OTEの基準はM5のインパルス波★
    weinkya V5 [08:24]: "安値から高値に対してフィボ引いたら見てOTもバチバチ"
    weinkya V3 [17:02]: "ここにフィボ引いてあげてここに対してのOTから戻り売り"

    フロー (BUY):
    1. H1上昇トレンド確認
    2. M5 MSS転換検出 → インパルス波 (プルバック底→MSS break高値) を特定
    3. そのインパルス波にフィボ → OTE (0.618-0.786) を算出
    4. M1でOTEゾーン到達時のPA確認 → エントリー

    Returns M5PullbackResult:
    - confirmed: M5プルバック完了
    - impulse_high/low: M5インパルス波のH/L (OTE計算用)
    """
    if mid_df is None or len(mid_df) < 20:
        return M5PullbackResult(confirmed=True)

    mid_swings = detect_swings(mid_df, swing_period)
    if len(mid_swings) < 4:
        return M5PullbackResult(confirmed=True)

    mid_trend = detect_bos_and_mss(mid_swings)

    # M5 impulse swing = most recent swing H/L on M5
    m5_sh, m5_sl = get_recent_swing_range(mid_swings)
    has_valid = m5_sh > 0 and m5_sl < 999999 and m5_sh > m5_sl

    def _result(confirmed: bool) -> M5PullbackResult:
        if has_valid:
            return M5PullbackResult(confirmed=confirmed, impulse_high=m5_sh, impulse_low=m5_sl)
        return M5PullbackResult(confirmed=confirmed)

    if mid_trend.direction == 0:
        return _result(True)

    # Case 1: M5が既にH1と同方向 → インパルス波 = 直近M5スイング
    if mid_trend.direction == direction:
        return _result(True)

    # Case 2: M5が逆方向 → MSS転換チェック
    transition = _detect_mss_transition(mid_df, mid_swings, mid_trend, direction, mss_lookback)
    if transition:
        return _result(True)

    return M5PullbackResult(confirmed=False)


def check_m5_pullback_complete(
    mid_df: pd.DataFrame,
    direction: int,
    swing_period: int = 3,
    mss_lookback: int = 50,
) -> bool:
    """Legacy wrapper → get_m5_pullback_result().confirmed"""
    return get_m5_pullback_result(mid_df, direction, swing_period, mss_lookback).confirmed


def _detect_mss_transition(
    mid_df: pd.DataFrame,
    mid_swings: list[SwingPoint],
    mid_trend: TrendState,
    target_direction: int,
    lookback: int,
) -> bool:
    """
    M5のMSS転換を検出する。

    BUY (target_direction=+1) の場合:
    - M5は下降トレンド（LL→LL）
    - 直近でLLを結んだ高値（MSSライン）を実体で上抜け → 転換

    SELL (target_direction=-1) の場合:
    - M5は上昇トレンド（HH→HH）
    - 直近でHHを結んだ安値（MSSライン）を実体で下抜け → 転換
    """
    mss_level = mid_trend.mss_level
    if mss_level <= 0:
        return False

    # 直近lookback本のM5足でMSS breakが発生しているかチェック
    check_start = max(0, len(mid_df) - lookback)

    if target_direction > 0:
        # BUY: M5は現在bearish → MSSラインを上に実体で抜けた瞬間を探す
        for i in range(check_start, len(mid_df)):
            if mid_df.iloc[i]["close"] > mss_level:
                return True
    else:
        # SELL: M5は現在bullish → MSSラインを下に実体で抜けた瞬間を探す
        for i in range(check_start, len(mid_df)):
            if mid_df.iloc[i]["close"] < mss_level:
                return True

    return False


# Legacy alias for backward compatibility
def check_mid_tf_alignment(
    mid_df: pd.DataFrame,
    direction: int,
    swing_period: int = 3,
) -> bool:
    """Legacy wrapper → check_m5_pullback_complete"""
    return check_m5_pullback_complete(mid_df, direction, swing_period)


# ============================================================
# Phase 2: LL-LL-LH Break Pattern (Explicit MSS Detection)
# ============================================================

def detect_ll_ll_lh_break(
    swings: list[SwingPoint],
    entry_df: pd.DataFrame,
    direction: int,
) -> bool:
    """
    Phase 2: LL→LL→LH break パターン明示検出

    weinkya BSL/SSL 2026 + L.05/L.06:
    BUYの場合:
      1. Swing Lowが2回連続で切り下げ（LL→LL）= 下降構造
      2. 2つのLLの間の最高Swing High = MSSライン
      3. 直近の実体がMSSラインを上抜け = 構造転換
      4. これが「押し目完了」の明確なシグナル

    SELLの場合:
      1. HH→HH = 上昇構造
      2. 2つのHHの間の最低Swing Low = MSSライン
      3. 実体で下抜け = 構造転換

    detect_entry_mss()より厳密: 2回以上の連続パターンを要求
    """
    if len(swings) < 4:
        return False

    sh_list = [s for s in swings if s.is_high]
    sl_list = [s for s in swings if not s.is_high]
    current_close = entry_df.iloc[-1]["close"]

    if direction > 0:  # BUY: LL→LL→LH break
        if len(sl_list) < 3 or len(sh_list) < 1:
            return False

        # Find consecutive LLs (at least 2)
        recent_lows = sl_list[-6:] if len(sl_list) >= 6 else sl_list
        ll_pairs = []
        for i in range(1, len(recent_lows)):
            if recent_lows[i].price < recent_lows[i - 1].price:
                ll_pairs.append((recent_lows[i - 1], recent_lows[i]))

        if len(ll_pairs) < 1:
            return False  # No LL sequence found

        # Use the most recent LL pair
        ll_prev, ll_curr = ll_pairs[-1]

        # Find the highest Swing High between the two LLs (= MSS line)
        mss_high = 0.0
        for s in sh_list:
            if ll_prev.time <= s.time <= ll_curr.time:
                mss_high = max(mss_high, s.price)

        # If no SH between LLs, use the nearest SH after ll_prev
        if mss_high == 0.0:
            for s in sh_list:
                if s.time >= ll_prev.time:
                    mss_high = s.price
                    break

        if mss_high == 0.0:
            return False

        # Check if current price broke above MSS line (body close)
        return current_close > mss_high

    else:  # SELL: HH→HH→HL break
        if len(sh_list) < 3 or len(sl_list) < 1:
            return False

        recent_highs = sh_list[-6:] if len(sh_list) >= 6 else sh_list
        hh_pairs = []
        for i in range(1, len(recent_highs)):
            if recent_highs[i].price > recent_highs[i - 1].price:
                hh_pairs.append((recent_highs[i - 1], recent_highs[i]))

        if len(hh_pairs) < 1:
            return False

        hh_prev, hh_curr = hh_pairs[-1]

        # Find lowest SL between the two HHs
        mss_low = 999999.0
        for s in sl_list:
            if hh_prev.time <= s.time <= hh_curr.time:
                mss_low = min(mss_low, s.price)

        if mss_low == 999999.0:
            for s in sl_list:
                if s.time >= hh_prev.time:
                    mss_low = s.price
                    break

        if mss_low == 999999.0:
            return False

        return current_close < mss_low


# ============================================================
# Phase 5: Sharp Move Cooldown
# ============================================================

def check_sharp_move_cooldown(
    entry_df: pd.DataFrame,
    direction: int,
    atr_multiple: float = 3.0,
    lookback: int = 10,
) -> bool:
    """
    Phase 5: 急変動後のクールダウン

    Live 4/2: "急落後はすぐ反発を狙うな"

    直近lookback本で、direction方向への急変動（ATR×倍率超）があった場合、
    反転方向のエントリーをブロック。

    例: 急落後のBUYをブロック（デッドキャットバウンス防止）

    Returns True if cooldown is active (should NOT trade).
    """
    n = len(entry_df)
    if n < lookback + 15:
        return False

    # Calculate ATR (14-period) using numpy-style access for speed
    highs = entry_df["high"].values
    lows = entry_df["low"].values
    closes = entry_df["close"].values
    opens = entry_df["open"].values

    tr_arr = []
    for j in range(max(1, n - 15), n):
        tr_arr.append(max(highs[j] - lows[j],
                          abs(highs[j] - closes[j - 1]),
                          abs(lows[j] - closes[j - 1])))
    atr = sum(tr_arr) / len(tr_arr) if tr_arr else 0.0

    if atr <= 0:
        return False

    threshold = atr * atr_multiple

    # Check recent bars for sharp move against our direction
    check_start = max(0, n - lookback)
    for i in range(check_start, n):
        move = closes[i] - opens[i]

        if direction > 0:
            if move < -threshold:
                return True
        else:
            if move > threshold:
                return True

    return False


# ============================================================
# Phase 1: Confluence Score System
# ============================================================

def calc_confluence_score(
    in_ote: bool,
    at_ob: bool,
    ob_quality: float,
    at_fvg: bool,
    has_wick_rejection: bool,
    liq_swept: bool,
    m5_confirmed: bool,
    bos_count: int,
) -> int:
    """
    Phase 1 + Phase 4: コンフルエンススコア計算

    各要素にポイントを割り当て、合計スコアに応じてRR要件を動的に変える。

    スコア構成:
    - OTEゾーン内: +2（必須条件なので常に2）
    - OB重なり: +1（品質2.0以上で+2）
    - FVG重なり: +1
    - Wick Rejection: +1
    - Liquidity Sweep: +1
    - M5 MSS転換確認: +1
    - BOS Count >= 3 (Phase 4): +1

    スコア → MIN_RR:
    - 7-9点（高確信）: MIN_RR = 2.0
    - 5-6点（標準）: MIN_RR = 3.0
    - 3-4点（低確信）: MIN_RR = 4.0
    - 0-2点: MIN_RR = 5.0（ほぼエントリー不可）
    """
    score = 0

    if in_ote:
        score += 2
    if at_ob:
        score += 2 if ob_quality >= 2.0 else 1
    if at_fvg:
        score += 1
    if has_wick_rejection:
        score += 1
    if liq_swept:
        score += 1
    if m5_confirmed:
        score += 1
    # Phase 4: BOS count
    if bos_count >= 3:
        score += 1

    return score


def score_to_min_rr(score: int, base_rr: float = 3.0) -> float:
    """Phase 1: スコアに基づく動的RR要件"""
    if score >= 7:
        return max(2.0, base_rr - 1.0)   # 高確信 → RR緩和
    elif score >= 5:
        return base_rr                     # 標準
    elif score >= 3:
        return base_rr + 1.0              # 低確信 → RR厳格化
    else:
        return base_rr + 2.0              # 極低確信 → ほぼ不可


# ============================================================
# weinkya V4 Features: CRT / 200EMA / M15 Body Confirm
# ============================================================

def compute_crt_targets(
    direction: int,
    entry_price: float,
    d1_df: pd.DataFrame,
    upper_swings: list,
) -> CRTTargets:
    """Compute TP targets using Daily CRT (Candle Range Theory).

    weinkya V4: "日足のCRT取りに来る" + "直近1番こいつで5054" (SSL)
    TP1 = SSL/BSL直近 (部分利確用, 近い), TP2 = 日足CRT, TP3 = 延長

    重要: TP1は近い目標にしないとpartial closeが遅すぎて損失が膨らむ。
    weinkya実践: TP1=SSL直近(5054), TP2=CRT(5015), TP3=延長(4785)
    """
    if d1_df is None or len(d1_df) < 2:
        return CRTTargets()

    prev = d1_df.iloc[-2]  # 前日
    prev_h, prev_l = float(prev["high"]), float(prev["low"])
    prev_rng = prev_h - prev_l
    if prev_rng <= 0:
        return CRTTargets()

    # TP1: nearest SSL/BSL (CLOSE target for partial close)
    tp1_int = 0.0
    tp1_ext = 0.0
    if upper_swings:
        tp1_int, tp1_ext = get_bsl_ssl_targets(upper_swings, entry_price, direction)

    if direction > 0:  # BUY → targets above
        # TP1: nearest BSL (internal liquidity)
        tp1 = tp1_int if tp1_int > entry_price else prev_h
        # TP2: daily CRT (previous day high)
        tp2 = prev_h
        # TP3: extension beyond CRT
        tp3 = prev_h + prev_rng * 0.618
        # Ensure TP ordering: TP1 < TP2 < TP3
        if tp1 >= tp2:
            tp1 = entry_price + (tp2 - entry_price) * 0.5
        if tp3 <= tp2:
            tp3 = tp2 + prev_rng * 0.5
    else:  # SELL → targets below
        # TP1: nearest SSL (internal liquidity)
        tp1 = tp1_int if 0 < tp1_int < entry_price else prev_l
        # TP2: daily CRT (previous day low)
        tp2 = prev_l
        # TP3: extension beyond CRT
        tp3 = prev_l - prev_rng * 0.618
        # Ensure TP ordering: TP1 > TP2 > TP3
        if tp1 <= tp2:
            tp1 = entry_price - (entry_price - tp2) * 0.5
        if tp3 >= tp2:
            tp3 = tp2 - prev_rng * 0.5

    return CRTTargets(
        tp1=tp1, tp2=tp2, tp3=tp3,
        prev_high=prev_h, prev_low=prev_l, valid=True,
    )


def calc_ema(series, period: int = 200):
    """Calculate EMA (Exponential Moving Average)."""
    return series.ewm(span=period, adjust=False).mean()


def check_ema200_confluence(entry_df: pd.DataFrame, direction: int, tolerance: float = 5.0) -> bool:
    """Check if price is near 200EMA acting as S/R.

    weinkya: "200EMA + 斜め (trendline) as key resistance confluence"
    For SELL: price near/above 200EMA (it acts as resistance)
    For BUY: price near/below 200EMA (it acts as support)
    """
    if len(entry_df) < 200:
        return False

    ema200 = calc_ema(entry_df["close"], 200).iloc[-1]
    price = entry_df.iloc[-1]["close"]
    dist = abs(price - ema200)

    if direction > 0:
        # BUY: price near or just above EMA (support)
        return dist <= tolerance or (price > ema200 and dist <= tolerance * 2)
    else:
        # SELL: price near or just below EMA (resistance)
        return dist <= tolerance or (price < ema200 and dist <= tolerance * 2)


def check_m15_body_confirm(m1_df: pd.DataFrame, direction: int) -> bool:
    """Check M15 candle body confirmation.

    weinkya V4: 15分足の実体で方向確認してからエントリー。
    "60点くらいの確定" — 15m実体確認で精度UP。

    Check the PREVIOUS completed M15 candle (not the forming one).
    The forming candle is in pullback direction, so it conflicts with entry direction.
    We look at the M15 candle that completed 15-30 bars ago (the impulse candle).
    Also check wick rejection: the current M15 should show rejection from entry zone.
    """
    if len(m1_df) < 30:
        return False

    # Previous completed M15 candle (15-30 bars ago = the impulse)
    prev_15 = m1_df.iloc[-30:-15]
    if len(prev_15) < 15:
        return False

    m15_open = float(prev_15.iloc[0]["open"])
    m15_close = float(prev_15.iloc[-1]["close"])
    m15_high = float(prev_15["high"].max())
    m15_low = float(prev_15["low"].min())
    m15_range = m15_high - m15_low

    if m15_range <= 0:
        return False

    body = abs(m15_close - m15_open)
    body_ratio = body / m15_range

    # Previous M15 should have had momentum in trade direction (impulse)
    if body_ratio < 0.25:
        return False

    if direction > 0:
        return m15_close > m15_open  # Previous M15 was bullish impulse
    else:
        return m15_close < m15_open  # Previous M15 was bearish impulse


# ============================================================
# Main Signal Generator (weinkya ICT)
# ============================================================

def generate_signal(
    upper_df: pd.DataFrame,
    entry_df: pd.DataFrame,
    swing_period: int = 3,
    sl_buffer: float = 2.0,
    max_sl: float = 20.0,
    min_rr: float = 3.0,
    candle_ratio: float = 0.50,
    require_ote: bool = True,
    require_mss: bool = True,
    mid_df: pd.DataFrame = None,
    require_mid_tf: bool = True,
    # Phase flags (all default True for v3)
    use_confluence_score: bool = False,
    use_ll_pattern: bool = False,
    use_fvg_atr_filter: bool = False,
    fvg_min_body_atr: float = 1.0,
    use_sharp_cooldown: bool = False,
    sharp_cd_atr_mult: float = 3.0,
    sharp_cd_lookback: int = 10,
    use_fib_tp: bool = False,
    # weinkya V4 features
    d1_df: pd.DataFrame = None,        # Daily data for CRT TP
    use_crt_tp: bool = False,           # Use CRT instead of Fib Extension
    use_ema200: bool = False,           # 200EMA confluence
    use_m15_confirm: bool = False,      # M15 body confirmation
) -> Optional[TradeSignal]:
    """
    weinkya ICT Strategy v3 (全Phase統合版):

    1. Upper TF (H1): BOS追跡 → トレンド方向 + MSSライン算出
    2. MSSが破られていないか確認（実体判定）
    2.5 Phase 0: Mid TF (M5) プルバック完了チェック (L.05/L.06)
    3. Phase 5: 急変動クールダウン
    4. Entry TF (M1): Phase 2 LL-LL-LH break or 従来MSS確認
    5. OTEゾーン + OB/FVG + WR + LQ 検出
    6. Phase 1: コンフルエンススコア → 動的RR要件
    7. エントリー判定 + TP/SL設定
    """
    # --- Step 1: Upper TF BOS/MSS Analysis ---
    upper_swings = detect_swings(upper_df, swing_period)
    trend = detect_bos_and_mss(upper_swings)

    if trend.direction == 0 or trend.mss_level <= 0:
        return None

    # --- Step 2: Check if MSS is broken (trend would be reversing) ---
    if check_mss_broken(upper_df, trend.mss_level, trend.direction):
        return None

    direction = trend.direction

    # --- Step 2.5 (Phase 0): Mid TF (M5) Pullback + Impulse Swing ---
    # weinkya手法: OTEはM5インパルス波にフィボを引いて算出
    m5_result = M5PullbackResult(confirmed=True)
    m5_confirmed = True
    if require_mid_tf and mid_df is not None:
        m5_result = get_m5_pullback_result(mid_df, direction, swing_period)
        m5_confirmed = m5_result.confirmed
        if not m5_confirmed:
            return None  # M5 プルバック未完了 → MSS転換を待つ

    # --- Step 3 (Phase 5): Sharp Move Cooldown ---
    if use_sharp_cooldown:
        if check_sharp_move_cooldown(entry_df, direction, sharp_cd_atr_mult, sharp_cd_lookback):
            return None  # 急変動後のクールダウン中

    # --- Step 4: Entry TF Analysis ---
    entry_swings = detect_swings(entry_df, swing_period)
    if len(entry_swings) < 4:
        return None

    # Phase 2: LL-LL-LH break (stricter) or legacy MSS
    if use_ll_pattern:
        if not detect_ll_ll_lh_break(entry_swings, entry_df, direction):
            return None
    elif require_mss:
        if not detect_entry_mss(entry_swings, entry_df, direction):
            return None

    # M1 swings (for MSS detection, OB/FVG, WR — NOT for OTE)
    m1_sw_high, m1_sw_low = get_recent_swing_range(entry_swings)
    if m1_sw_high <= m1_sw_low:
        return None

    # ★ OTE swing: M5インパルス波を優先、なければM1にフォールバック ★
    # weinkya: "安値から高値に対してフィボ引いたら見てOTもバチバチ" (V5 08:24)
    if (m5_result.impulse_high > 0 and m5_result.impulse_low > 0
            and m5_result.impulse_high > m5_result.impulse_low):
        sw_high = m5_result.impulse_high
        sw_low = m5_result.impulse_low
    else:
        sw_high, sw_low = m1_sw_high, m1_sw_low

    rng = sw_high - sw_low
    mid50 = sw_low + rng * 0.5

    last_bar = entry_df.iloc[-2]
    current_price = entry_df.iloc[-1]["close"]

    # --- Step 5: Confluence Detection ---
    has_wick_rejection = check_wick_rejection(entry_df, entry_swings, direction)

    entry_obs = detect_order_blocks(entry_df)
    # Phase 3: FVG ATR filter
    if use_fvg_atr_filter:
        entry_fvgs = detect_fvg(entry_df, min_body_atr_ratio=fvg_min_body_atr)
    else:
        entry_fvgs = detect_fvg(entry_df)

    at_zone, zone_type = check_price_at_ob_or_fvg(
        current_price, entry_obs, entry_fvgs, direction, tolerance=2.0,
        min_ob_quality=1.5, use_breaker_obs=True,
    )

    # Get OB quality for scoring
    ob_quality = 0.0
    if at_zone and zone_type == "OB":
        for ob in reversed(entry_obs):
            matched = (ob.is_bullish if direction > 0 else not ob.is_bullish)
            if matched and not ob.broken:
                ob_quality = ob.quality
                break

    liq_swept = check_liquidity_swept(entry_df, entry_swings, direction)

    # --- Step 6 (Phase 1+4): Confluence Score → Dynamic RR ---
    if use_confluence_score:
        in_ote = check_in_ote_zone(
            current_price, sw_high, sw_low, direction > 0
        ) if require_ote else True

        score = calc_confluence_score(
            in_ote=in_ote,
            at_ob=(at_zone and zone_type == "OB"),
            ob_quality=ob_quality,
            at_fvg=(at_zone and zone_type == "FVG"),
            has_wick_rejection=has_wick_rejection,
            liq_swept=liq_swept,
            m5_confirmed=m5_confirmed,
            bos_count=trend.bos_count,
        )
        effective_min_rr = score_to_min_rr(score, min_rr)
    else:
        score = 0
        effective_min_rr = min_rr

    # --- Step 6.5: 200EMA confluence (weinkya: dynamic S/R) ---
    ema200_ok = False
    if use_ema200:
        ema200_ok = check_ema200_confluence(entry_df, direction)
        if use_confluence_score and ema200_ok:
            score += 1  # Boost score when at 200EMA

    # --- Step 6.6: M15 body confirmation → score boost (not hard filter) ---
    # weinkya: "60点くらいの確定" = quality boost, not gate
    if use_m15_confirm and len(entry_df) >= 30:
        if check_m15_body_confirm(entry_df, direction):
            if use_confluence_score:
                score += 1

    # --- Step 6.7: Minimum structural confluence (weinkya V4 lesson) ---
    # OTE alone → stopped out (Entry 12). Need Breaker OB/OB/FVG/WR/LQ (Entry 13).
    has_confluence = at_zone or has_wick_rejection or liq_swept
    if not has_confluence:
        return None

    # --- Step 7: Direction-specific entry logic ---
    if direction > 0:  # BUY
        if current_price >= mid50:
            return None
        if require_ote and not check_in_ote_zone(current_price, sw_high, sw_low, True):
            return None

        effective_ratio = candle_ratio
        if has_wick_rejection:
            effective_ratio *= 0.7
        if at_zone:
            effective_ratio *= 0.8
        if not check_strong_candle(last_bar, 1, effective_ratio):
            return None

        entry = current_price
        sl = sw_low - sl_buffer
        risk = entry - sl
        if risk <= 0 or risk > max_sl:
            return None

        # TP computation: CRT > Fib Extension > BSL/SSL
        fib_tps_list = None
        crt_targets = None
        if use_crt_tp and d1_df is not None:
            crt_targets = compute_crt_targets(1, entry, d1_df, upper_swings)
            if crt_targets.valid and crt_targets.tp1 > entry:
                tp = crt_targets.tp1
                tp2 = crt_targets.tp2
                tp3 = crt_targets.tp3
                fib_tps_list = [tp, tp2, tp3]
                rr = (tp - entry) / risk
                if rr < effective_min_rr:
                    return None
            else:
                return None
        elif use_fib_tp:
            # H1 swing range for Fib Extension
            h1_sh, h1_sl = get_recent_swing_range(upper_swings)
            h1_rng = h1_sh - h1_sl
            if h1_rng > 0 and h1_sh > entry:
                tp = h1_sh                          # 1.0 (起点)
                tp2 = h1_sl + h1_rng * 1.618        # -0.618 ext
                tp3 = h1_sl + h1_rng * 2.618        # -1.618 ext
                fib_tps_list = [tp, tp2, tp3]
                rr = (tp - entry) / risk
                if rr < effective_min_rr:
                    return None  # Fib TP too close, skip
            else:
                return None  # H1 swing invalid for Fib TP
        else:
            bsl_internal, bsl_external = get_bsl_ssl_targets(upper_swings, current_price, 1)
            tp = bsl_internal if bsl_internal > sw_high else sw_high
            tp2 = bsl_external if bsl_external > tp else tp
            tp3 = 0.0
            reward = tp - entry
            rr = reward / risk
            if rr < effective_min_rr:
                tp = entry + risk * (effective_min_rr + 0.5)
                rr = (tp - entry) / risk
            if tp2 <= tp:
                tp2 = tp + (tp - entry) * 0.5

        tags = ""
        if has_wick_rejection:
            tags += "+WR"
        if at_zone:
            tags += f"+{zone_type}"
        if liq_swept:
            tags += "+LQ"
        if ema200_ok:
            tags += "+EMA"
        if use_confluence_score:
            tags += f" S{score}"
        if use_crt_tp:
            tags += " CRT"
        elif use_fib_tp:
            tags += " FibTP"
        return TradeSignal(
            direction=1,
            entry=entry, sl=sl, tp=tp,
            rr=round(rr, 2),
            reason=f"BUY: BOS+OTE{tags} MSS@{trend.mss_level:.2f} ({current_price:.2f}) RR={rr:.1f}",
            time=pd.Timestamp(entry_df.iloc[-1]["time"]),
            sw_high=sw_high, sw_low=sw_low,
            tp2=tp2, tp3=tp3,
            fib_tps=fib_tps_list,
            crt=crt_targets,
        )

    else:  # SELL
        if current_price <= mid50:
            return None
        if require_ote and not check_in_ote_zone(current_price, sw_high, sw_low, False):
            return None

        effective_ratio = candle_ratio
        if has_wick_rejection:
            effective_ratio *= 0.7
        if at_zone:
            effective_ratio *= 0.8
        if not check_strong_candle(last_bar, -1, effective_ratio):
            return None

        entry = current_price
        sl = sw_high + sl_buffer
        risk = sl - entry
        if risk <= 0 or risk > max_sl:
            return None

        # TP computation: CRT > Fib Extension > BSL/SSL
        fib_tps_list = None
        crt_targets = None
        if use_crt_tp and d1_df is not None:
            crt_targets = compute_crt_targets(-1, entry, d1_df, upper_swings)
            if crt_targets.valid and crt_targets.tp1 < entry:
                tp = crt_targets.tp1
                tp2 = crt_targets.tp2
                tp3 = crt_targets.tp3
                fib_tps_list = [tp, tp2, tp3]
                rr = (entry - tp) / risk
                if rr < effective_min_rr:
                    return None
            else:
                return None
        elif use_fib_tp:
            h1_sh, h1_sl = get_recent_swing_range(upper_swings)
            h1_rng = h1_sh - h1_sl
            if h1_rng > 0 and h1_sl < entry:
                tp = h1_sl                          # 1.0 (起点)
                tp2 = h1_sh - h1_rng * 1.618        # -0.618 ext
                tp3 = h1_sh - h1_rng * 2.618        # -1.618 ext
                fib_tps_list = [tp, tp2, tp3]
                rr = (entry - tp) / risk
                if rr < effective_min_rr:
                    return None
            else:
                return None
        else:
            ssl_internal, ssl_external = get_bsl_ssl_targets(upper_swings, current_price, -1)
            tp = ssl_internal if ssl_internal > 0 and ssl_internal < sw_low else sw_low
            tp2 = ssl_external if ssl_external > 0 and ssl_external < tp else tp
            tp3 = 0.0
            reward = entry - tp
            rr = reward / risk
            if rr < effective_min_rr:
                tp = entry - risk * (effective_min_rr + 0.5)
                rr = (entry - tp) / risk
            if tp2 >= tp:
                tp2 = tp - (entry - tp) * 0.5

        tags = ""
        if has_wick_rejection:
            tags += "+WR"
        if at_zone:
            tags += f"+{zone_type}"
        if liq_swept:
            tags += "+LQ"
        if ema200_ok:
            tags += "+EMA"
        if use_confluence_score:
            tags += f" S{score}"
        if use_crt_tp:
            tags += " CRT"
        elif use_fib_tp:
            tags += " FibTP"
        return TradeSignal(
            direction=-1,
            entry=entry, sl=sl, tp=tp,
            rr=round(rr, 2),
            reason=f"SELL: BOS+OTE{tags} MSS@{trend.mss_level:.2f} ({current_price:.2f}) RR={rr:.1f}",
            time=pd.Timestamp(entry_df.iloc[-1]["time"]),
            sw_high=sw_high, sw_low=sw_low,
            tp2=tp2, tp3=tp3,
            fib_tps=fib_tps_list,
            crt=crt_targets,
        )


# ============================================================
# Legacy compatibility (used by backtest)
# ============================================================

def get_trend(swings: list[SwingPoint]) -> int:
    """Legacy wrapper: use detect_bos_and_mss instead."""
    return detect_bos_and_mss(swings).direction


def get_trend_with_mss(swings: list[SwingPoint]) -> TrendState:
    """Get full trend state including MSS level."""
    return detect_bos_and_mss(swings)
