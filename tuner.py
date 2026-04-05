"""
ICT Bot Daily Performance Analyzer & Parameter Tuner

Analyzes recent trading performance from MT5 deal history and generates
parameter recommendations to optimize BE trigger, trailing stop, TP targets,
and re-entry RR filter.

Usage:
  python tuner.py                  # Analyze last 24 hours
  python tuner.py --days 7         # Analyze last 7 days
  python tuner.py --days 3 --apply # Analyze 3 days + write to params.json

Problem context (v2.1 defaults):
  - BE_TRIGGER_PTS = 0.5 is too tight for M1 ATR of 5-10pt
  - Trailing stop never activates (positions close at BE before +1.5pt)
  - Re-entry RR filter too strict during trending conditions
  - Missed +28pt H1 move with no positions open
"""

import sys
import io
import os
import json
import logging
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dataclasses import dataclass, asdict

# --- UTF-8 stdout for Japanese Windows ---
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace"
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding="utf-8", errors="replace"
    )

import MetaTrader5 as mt5
import pandas as pd

# ============================================================
# Constants
# ============================================================

SYMBOL = "XAUUSDm"
MAGIC_ICT = 20260401
MAGIC_SCALP = 99
JST = timezone(timedelta(hours=9))

# Current defaults (v2.1) — these are what we're evaluating
CURRENT_DEFAULTS = {
    "BE_TRIGGER_PTS": 0.5,
    "TRAIL_START_PTS": 1.5,
    "TRAIL_MIN_STEP": 0.3,
    "SCALP_TP_PTS": 3.0,
    "SWING_TP_PTS": 8.0,
    "MIN_REENTRY_RR": 1.0,
    "MIN_RR": 3.0,
    "COOLDOWN_MINUTES": 30,
}

# Output paths
PARAMS_FILE = Path(__file__).parent / "params.json"
OBSIDIAN_REPORT_DIR = Path(
    r"C:\Users\chatg\Obsidian Vault\Projects\mt5-ict-bot\tuner_reports"
)
LOG_FILE = Path(__file__).parent / "tuner.log"

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ],
)
log = logging.getLogger("Tuner")


# ============================================================
# Data Classes
# ============================================================

@dataclass
class DealRecord:
    """Parsed deal from MT5 history."""
    ticket: int
    order: int
    position_id: int
    time: datetime
    time_jst: datetime
    deal_type: int       # 0=BUY, 1=SELL
    entry_type: int      # 0=IN, 1=OUT, 2=INOUT, 3=OUT_BY
    volume: float
    price: float
    profit: float
    commission: float
    swap: float
    magic: int
    comment: str
    symbol: str


@dataclass
class TradeRoundTrip:
    """A matched open-close pair for analysis."""
    position_id: int
    direction: int           # +1 BUY, -1 SELL
    open_time: datetime
    close_time: datetime
    open_price: float
    close_price: float
    volume: float
    profit_pts: float
    profit_usd: float
    holding_secs: float
    magic: int
    comment_open: str
    comment_close: str
    outcome: str             # "win", "be", "loss"


@dataclass
class AnalysisResult:
    """Full analysis output."""
    period_start: datetime
    period_end: datetime
    days_analyzed: int

    # Trade counts
    total_trades: int
    wins: int
    breakevens: int
    losses: int
    win_rate: float
    be_rate: float
    loss_rate: float

    # Profit/Loss
    total_profit_usd: float
    avg_win_pts: float
    avg_loss_pts: float
    avg_be_pts: float
    max_win_pts: float
    max_loss_pts: float
    profit_factor: float

    # Timing
    avg_holding_secs: float
    avg_win_holding_secs: float
    avg_loss_holding_secs: float

    # Volatility
    m1_atr_10: float
    m1_atr_20: float
    h1_atr_14: float
    current_m1_atr_10: float

    # Missed moves
    missed_moves: list           # List of dicts with gap analysis
    max_missed_pts: float

    # By magic
    ict_trades: int
    scalp_trades: int

    # Raw data for recommendations
    win_distances: list          # pts for each win
    be_distances: list           # max favorable excursion before BE close


# ============================================================
# MT5 Data Fetch
# ============================================================

def init_mt5() -> bool:
    """Initialize MT5 connection."""
    if not mt5.initialize():
        log.error(f"MT5 init failed: {mt5.last_error()}")
        return False
    info = mt5.terminal_info()
    if info:
        log.info(f"MT5 connected: {info.name} Build {info.build}")
    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        log.error(f"Symbol {SYMBOL} not found")
        return False
    if not sym.visible:
        mt5.symbol_select(SYMBOL, True)
    return True


def fetch_deals(days: int) -> list[DealRecord]:
    """Fetch deal history from MT5 for the given number of days."""
    utc_now = datetime.now(timezone.utc)
    date_from = utc_now - timedelta(days=days)
    date_to = utc_now + timedelta(hours=1)  # Small buffer

    deals = mt5.history_deals_get(date_from, date_to, group=f"*{SYMBOL}*")
    if deals is None or len(deals) == 0:
        log.warning(f"No deals found for {SYMBOL} in last {days} days")
        # Try without group filter
        deals = mt5.history_deals_get(date_from, date_to)
        if deals is None:
            return []
        deals = [d for d in deals if d.symbol == SYMBOL]
        if not deals:
            log.warning("Still no deals found after fallback query")
            return []

    records = []
    for d in deals:
        dt_utc = datetime.fromtimestamp(d.time, tz=timezone.utc)
        dt_jst = dt_utc.astimezone(JST)
        records.append(DealRecord(
            ticket=d.ticket,
            order=d.order,
            position_id=d.position_id,
            time=dt_utc,
            time_jst=dt_jst,
            deal_type=d.type,
            entry_type=d.entry,
            volume=d.volume,
            price=d.price,
            profit=d.profit,
            commission=d.commission,
            swap=d.swap,
            magic=d.magic,
            comment=d.comment,
            symbol=d.symbol,
        ))

    # Filter to bot trades (MAGIC_ICT or MAGIC_SCALP) + manual (magic=0 with ICT comment)
    bot_records = [
        r for r in records
        if r.magic in (MAGIC_ICT, MAGIC_SCALP, 0)
        and r.symbol == SYMBOL
    ]

    log.info(f"Fetched {len(records)} total deals, {len(bot_records)} bot-related")
    return bot_records


def match_round_trips(deals: list[DealRecord]) -> list[TradeRoundTrip]:
    """Match IN and OUT deals into round-trip trades."""
    # Group by position_id
    by_pos = {}
    for d in deals:
        if d.position_id == 0:
            continue  # balance operations, etc.
        by_pos.setdefault(d.position_id, []).append(d)

    trips = []
    for pos_id, pos_deals in by_pos.items():
        ins = [d for d in pos_deals if d.entry_type == 0]   # DEAL_ENTRY_IN
        outs = [d for d in pos_deals if d.entry_type == 1]  # DEAL_ENTRY_OUT

        if not ins or not outs:
            continue

        open_deal = ins[0]
        close_deal = outs[-1]  # Last out deal

        # Direction
        direction = 1 if open_deal.deal_type == 0 else -1  # 0=BUY, 1=SELL

        # Profit in points
        if direction > 0:
            profit_pts = close_deal.price - open_deal.price
        else:
            profit_pts = open_deal.price - close_deal.price

        # Total profit from all OUT deals
        total_profit = sum(d.profit + d.commission + d.swap for d in outs)

        holding = (close_deal.time - open_deal.time).total_seconds()

        # Classify outcome
        # BE threshold: within 0.3pt of zero (spread/slippage tolerance)
        if profit_pts > 0.3:
            outcome = "win"
        elif profit_pts < -0.3:
            outcome = "loss"
        else:
            outcome = "be"

        trips.append(TradeRoundTrip(
            position_id=pos_id,
            direction=direction,
            open_time=open_deal.time,
            close_time=close_deal.time,
            open_price=open_deal.price,
            close_price=close_deal.price,
            volume=open_deal.volume,
            profit_pts=round(profit_pts, 2),
            profit_usd=round(total_profit, 2),
            holding_secs=holding,
            magic=open_deal.magic,
            comment_open=open_deal.comment,
            comment_close=close_deal.comment,
            outcome=outcome,
        ))

    trips.sort(key=lambda t: t.open_time)
    return trips


# ============================================================
# Volatility Analysis
# ============================================================

def calc_atr(timeframe: int, period: int, bar_count: int = 200) -> float:
    """Calculate ATR for the given timeframe and period."""
    rates = mt5.copy_rates_from_pos(SYMBOL, timeframe, 0, bar_count)
    if rates is None or len(rates) < period + 1:
        return 0.0

    df = pd.DataFrame(rates)
    df["tr"] = df.apply(
        lambda r: max(
            r["high"] - r["low"],
            abs(r["high"] - r["close"]),  # Simplified; prev close approximated
            abs(r["low"] - r["close"]),
        ),
        axis=1,
    )

    # Proper TR needs previous close
    for i in range(1, len(df)):
        prev_close = df.iloc[i - 1]["close"]
        high = df.iloc[i]["high"]
        low = df.iloc[i]["low"]
        df.loc[df.index[i], "tr"] = max(
            high - low,
            abs(high - prev_close),
            abs(low - prev_close),
        )

    atr_series = df["tr"].rolling(window=period).mean()
    return round(atr_series.iloc[-1], 3) if not atr_series.empty else 0.0


def get_volatility_metrics() -> dict:
    """Get current volatility metrics across timeframes."""
    return {
        "m1_atr_10": calc_atr(mt5.TIMEFRAME_M1, 10),
        "m1_atr_20": calc_atr(mt5.TIMEFRAME_M1, 20),
        "h1_atr_14": calc_atr(mt5.TIMEFRAME_H1, 14),
        "current_m1_atr_10": calc_atr(mt5.TIMEFRAME_M1, 10, bar_count=50),
    }


# ============================================================
# Missed Move Analysis
# ============================================================

def analyze_missed_moves(
    trips: list[TradeRoundTrip], days: int
) -> list[dict]:
    """
    Identify periods with no open positions and calculate how much
    price moved during those gaps. Highlights missed opportunities.
    """
    if not trips:
        return []

    missed = []
    for i in range(len(trips) - 1):
        gap_start = trips[i].close_time
        gap_end = trips[i + 1].open_time
        gap_secs = (gap_end - gap_start).total_seconds()

        # Only analyze gaps longer than 5 minutes
        if gap_secs < 300:
            continue

        # Fetch M1 bars during the gap
        gap_minutes = int(gap_secs / 60) + 1
        if gap_minutes > 1440:  # Cap at 1 day
            gap_minutes = 1440

        rates = mt5.copy_rates_range(
            SYMBOL, mt5.TIMEFRAME_M1,
            gap_start.replace(tzinfo=None),
            gap_end.replace(tzinfo=None),
        )
        if rates is None or len(rates) < 2:
            continue

        df = pd.DataFrame(rates)
        high = df["high"].max()
        low = df["low"].min()
        move_pts = round(high - low, 2)

        # Only report significant moves (> 5pt on M1 = meaningful for XAU)
        if move_pts > 5.0:
            gap_start_jst = gap_start.astimezone(JST)
            gap_end_jst = gap_end.astimezone(JST)
            missed.append({
                "start_jst": gap_start_jst.strftime("%Y-%m-%d %H:%M"),
                "end_jst": gap_end_jst.strftime("%Y-%m-%d %H:%M"),
                "gap_minutes": round(gap_secs / 60, 1),
                "high": round(high, 2),
                "low": round(low, 2),
                "move_pts": move_pts,
                "direction": "UP" if df.iloc[-1]["close"] > df.iloc[0]["open"] else "DOWN",
            })

    # Also check gap after last trade to now
    if trips:
        last_close = trips[-1].close_time
        now = datetime.now(timezone.utc)
        gap_secs = (now - last_close).total_seconds()
        if gap_secs > 300:
            gap_minutes = min(int(gap_secs / 60) + 1, 1440)
            rates = mt5.copy_rates_range(
                SYMBOL, mt5.TIMEFRAME_M1,
                last_close.replace(tzinfo=None),
                now.replace(tzinfo=None),
            )
            if rates is not None and len(rates) >= 2:
                df = pd.DataFrame(rates)
                high = df["high"].max()
                low = df["low"].min()
                move_pts = round(high - low, 2)
                if move_pts > 5.0:
                    start_jst = last_close.astimezone(JST)
                    end_jst = now.astimezone(JST)
                    missed.append({
                        "start_jst": start_jst.strftime("%Y-%m-%d %H:%M"),
                        "end_jst": end_jst.strftime("%Y-%m-%d %H:%M"),
                        "gap_minutes": round(gap_secs / 60, 1),
                        "high": round(high, 2),
                        "low": round(low, 2),
                        "move_pts": move_pts,
                        "direction": "UP" if df.iloc[-1]["close"] > df.iloc[0]["open"] else "DOWN",
                        "note": "CURRENT (no positions since last close)",
                    })

    missed.sort(key=lambda m: m["move_pts"], reverse=True)
    return missed


# ============================================================
# Full Analysis
# ============================================================

def run_analysis(days: int) -> AnalysisResult | None:
    """Run complete analysis on recent trade data."""
    deals = fetch_deals(days)
    if not deals:
        log.warning("No deals to analyze")
        return None

    trips = match_round_trips(deals)
    if not trips:
        log.warning("No round-trip trades found")
        return None

    log.info(f"Matched {len(trips)} round-trip trades")

    # --- Classify outcomes ---
    wins = [t for t in trips if t.outcome == "win"]
    losses = [t for t in trips if t.outcome == "loss"]
    bes = [t for t in trips if t.outcome == "be"]

    total = len(trips)
    win_rate = len(wins) / total * 100 if total else 0
    be_rate = len(bes) / total * 100 if total else 0
    loss_rate = len(losses) / total * 100 if total else 0

    # --- P&L ---
    total_profit = sum(t.profit_usd for t in trips)
    gross_win = sum(t.profit_usd for t in wins) if wins else 0
    gross_loss = abs(sum(t.profit_usd for t in losses)) if losses else 0
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")

    win_pts = [t.profit_pts for t in wins]
    loss_pts = [t.profit_pts for t in losses]
    be_pts = [t.profit_pts for t in bes]

    avg_win = sum(win_pts) / len(win_pts) if win_pts else 0
    avg_loss = sum(loss_pts) / len(loss_pts) if loss_pts else 0
    avg_be = sum(be_pts) / len(be_pts) if be_pts else 0
    max_win = max(win_pts) if win_pts else 0
    max_loss = min(loss_pts) if loss_pts else 0

    # --- Holding times ---
    avg_hold = sum(t.holding_secs for t in trips) / total if total else 0
    avg_win_hold = (
        sum(t.holding_secs for t in wins) / len(wins) if wins else 0
    )
    avg_loss_hold = (
        sum(t.holding_secs for t in losses) / len(losses) if losses else 0
    )

    # --- Volatility ---
    vol = get_volatility_metrics()

    # --- Missed moves ---
    missed = analyze_missed_moves(trips, days)
    max_missed = max((m["move_pts"] for m in missed), default=0)

    # --- By magic ---
    ict_count = len([t for t in trips if t.magic == MAGIC_ICT])
    scalp_count = len([t for t in trips if t.magic == MAGIC_SCALP])

    # --- BE excursion analysis (approximate) ---
    # For BE trades, estimate max favorable excursion (MFE) from M1 data
    be_distances = []
    for t in bes:
        rates = mt5.copy_rates_range(
            SYMBOL, mt5.TIMEFRAME_M1,
            t.open_time.replace(tzinfo=None),
            t.close_time.replace(tzinfo=None),
        )
        if rates is not None and len(rates) > 0:
            df = pd.DataFrame(rates)
            if t.direction > 0:  # BUY
                mfe = df["high"].max() - t.open_price
            else:  # SELL
                mfe = t.open_price - df["low"].min()
            be_distances.append(round(mfe, 2))

    now_utc = datetime.now(timezone.utc)
    period_start = now_utc - timedelta(days=days)

    return AnalysisResult(
        period_start=period_start,
        period_end=now_utc,
        days_analyzed=days,
        total_trades=total,
        wins=len(wins),
        breakevens=len(bes),
        losses=len(losses),
        win_rate=round(win_rate, 1),
        be_rate=round(be_rate, 1),
        loss_rate=round(loss_rate, 1),
        total_profit_usd=round(total_profit, 2),
        avg_win_pts=round(avg_win, 2),
        avg_loss_pts=round(avg_loss, 2),
        avg_be_pts=round(avg_be, 2),
        max_win_pts=round(max_win, 2),
        max_loss_pts=round(max_loss, 2),
        profit_factor=round(pf, 2),
        avg_holding_secs=round(avg_hold, 0),
        avg_win_holding_secs=round(avg_win_hold, 0),
        avg_loss_holding_secs=round(avg_loss_hold, 0),
        m1_atr_10=vol["m1_atr_10"],
        m1_atr_20=vol["m1_atr_20"],
        h1_atr_14=vol["h1_atr_14"],
        current_m1_atr_10=vol["current_m1_atr_10"],
        missed_moves=missed,
        max_missed_pts=round(max_missed, 2),
        ict_trades=ict_count,
        scalp_trades=scalp_count,
        win_distances=win_pts,
        be_distances=be_distances,
    )


# ============================================================
# Parameter Recommendations
# ============================================================

def generate_recommendations(result: AnalysisResult) -> dict:
    """
    Generate parameter recommendations based on analysis.

    Philosophy: conservative incremental adjustments.
    Each parameter change is bounded to avoid overshooting.
    """
    current = CURRENT_DEFAULTS.copy()
    recommended = {}
    reasons = {}

    m1_atr = result.m1_atr_10
    h1_atr = result.h1_atr_14

    # ----------------------------------------------------------
    # 1. BE_TRIGGER_PTS
    #    Target: 30-50% of M1 ATR so trades can breathe
    #    Problem: 0.5pt is ~5-10% of M1 ATR → instant BE → instant stop
    # ----------------------------------------------------------
    if m1_atr > 0:
        ideal_be = round(m1_atr * 0.4, 1)  # 40% of M1 ATR
        # Clamp: minimum 1.0, maximum 5.0
        ideal_be = max(1.0, min(5.0, ideal_be))
        # Conservative: move at most 1.0pt per tuning cycle
        delta = ideal_be - current["BE_TRIGGER_PTS"]
        capped_delta = max(-1.0, min(1.0, delta))
        new_be = round(current["BE_TRIGGER_PTS"] + capped_delta, 1)
        new_be = max(1.0, min(5.0, new_be))
        recommended["BE_TRIGGER_PTS"] = new_be
        reasons["BE_TRIGGER_PTS"] = (
            f"M1 ATR(10)={m1_atr:.1f}pt -> 40% = {ideal_be:.1f}pt. "
            f"Current {current['BE_TRIGGER_PTS']}pt is "
            f"{current['BE_TRIGGER_PTS']/m1_atr*100:.0f}% of ATR "
            f"(target: 30-50%). "
            f"BE rate: {result.be_rate:.0f}% "
            f"({'too high' if result.be_rate > 50 else 'acceptable'})"
        )
    else:
        recommended["BE_TRIGGER_PTS"] = current["BE_TRIGGER_PTS"]
        reasons["BE_TRIGGER_PTS"] = "No ATR data available; keeping default"

    # ----------------------------------------------------------
    # 2. TRAIL_START_PTS
    #    Target: ~1x M1 ATR so trailing starts after a meaningful move
    #    Must be > BE_TRIGGER_PTS (trail starts after BE is set)
    # ----------------------------------------------------------
    if m1_atr > 0:
        ideal_trail = round(m1_atr * 1.0, 1)
        ideal_trail = max(2.0, min(10.0, ideal_trail))
        # Must be above the new BE trigger
        ideal_trail = max(recommended["BE_TRIGGER_PTS"] + 0.5, ideal_trail)
        delta = ideal_trail - current["TRAIL_START_PTS"]
        capped_delta = max(-2.0, min(2.0, delta))
        new_trail = round(current["TRAIL_START_PTS"] + capped_delta, 1)
        new_trail = max(recommended["BE_TRIGGER_PTS"] + 0.5, min(10.0, new_trail))
        recommended["TRAIL_START_PTS"] = new_trail
        reasons["TRAIL_START_PTS"] = (
            f"M1 ATR(10)={m1_atr:.1f}pt -> 1.0x = {ideal_trail:.1f}pt. "
            f"Must be > BE_TRIGGER ({recommended['BE_TRIGGER_PTS']}pt). "
            f"Avg win holding: {result.avg_win_holding_secs:.0f}s"
        )
    else:
        recommended["TRAIL_START_PTS"] = current["TRAIL_START_PTS"]
        reasons["TRAIL_START_PTS"] = "No ATR data; keeping default"

    # ----------------------------------------------------------
    # 3. TRAIL_MIN_STEP
    #    Target: ~5% of M1 ATR (avoid excessive SL modifications)
    # ----------------------------------------------------------
    if m1_atr > 0:
        ideal_step = round(m1_atr * 0.05, 2)
        ideal_step = max(0.1, min(1.0, ideal_step))
        recommended["TRAIL_MIN_STEP"] = ideal_step
        reasons["TRAIL_MIN_STEP"] = (
            f"5% of M1 ATR = {ideal_step:.2f}pt"
        )
    else:
        recommended["TRAIL_MIN_STEP"] = current["TRAIL_MIN_STEP"]
        reasons["TRAIL_MIN_STEP"] = "No ATR data; keeping default"

    # ----------------------------------------------------------
    # 4. SCALP_TP_PTS
    #    Target: based on actual win distances or ~0.5-0.7x M1 ATR
    # ----------------------------------------------------------
    if result.win_distances:
        # Use median win distance as a guide (conservative)
        sorted_wins = sorted(result.win_distances)
        median_win = sorted_wins[len(sorted_wins) // 2]
        # Scalp TP = 50-70% of median win
        ideal_scalp_tp = round(median_win * 0.6, 1)
        ideal_scalp_tp = max(1.5, min(10.0, ideal_scalp_tp))
        delta = ideal_scalp_tp - current["SCALP_TP_PTS"]
        capped_delta = max(-1.5, min(1.5, delta))
        new_scalp_tp = round(current["SCALP_TP_PTS"] + capped_delta, 1)
        new_scalp_tp = max(1.5, min(10.0, new_scalp_tp))
        recommended["SCALP_TP_PTS"] = new_scalp_tp
        reasons["SCALP_TP_PTS"] = (
            f"Median win = {median_win:.1f}pt -> 60% = {ideal_scalp_tp:.1f}pt. "
            f"Win range: {min(sorted_wins):.1f} to {max(sorted_wins):.1f}pt"
        )
    elif m1_atr > 0:
        ideal_scalp_tp = round(m1_atr * 0.6, 1)
        ideal_scalp_tp = max(1.5, min(10.0, ideal_scalp_tp))
        recommended["SCALP_TP_PTS"] = ideal_scalp_tp
        reasons["SCALP_TP_PTS"] = f"No wins data; using 0.6x M1 ATR = {ideal_scalp_tp:.1f}pt"
    else:
        recommended["SCALP_TP_PTS"] = current["SCALP_TP_PTS"]
        reasons["SCALP_TP_PTS"] = "No data; keeping default"

    # ----------------------------------------------------------
    # 5. SWING_TP_PTS
    #    Target: ~1.5-2.0x M1 ATR or based on best wins
    # ----------------------------------------------------------
    if result.win_distances and len(result.win_distances) >= 3:
        # Use 75th percentile of wins
        sorted_wins = sorted(result.win_distances)
        p75_idx = int(len(sorted_wins) * 0.75)
        p75_win = sorted_wins[p75_idx]
        ideal_swing_tp = round(p75_win * 0.85, 1)  # Slightly below p75
        ideal_swing_tp = max(4.0, min(25.0, ideal_swing_tp))
        delta = ideal_swing_tp - current["SWING_TP_PTS"]
        capped_delta = max(-3.0, min(3.0, delta))
        new_swing_tp = round(current["SWING_TP_PTS"] + capped_delta, 1)
        new_swing_tp = max(4.0, min(25.0, new_swing_tp))
        recommended["SWING_TP_PTS"] = new_swing_tp
        reasons["SWING_TP_PTS"] = (
            f"P75 win = {p75_win:.1f}pt -> 85% = {ideal_swing_tp:.1f}pt. "
            f"Max win: {result.max_win_pts:.1f}pt"
        )
    elif h1_atr > 0:
        ideal_swing_tp = round(h1_atr * 0.5, 1)
        ideal_swing_tp = max(4.0, min(25.0, ideal_swing_tp))
        recommended["SWING_TP_PTS"] = ideal_swing_tp
        reasons["SWING_TP_PTS"] = f"No enough wins; using 0.5x H1 ATR = {ideal_swing_tp:.1f}pt"
    else:
        recommended["SWING_TP_PTS"] = current["SWING_TP_PTS"]
        reasons["SWING_TP_PTS"] = "No data; keeping default"

    # ----------------------------------------------------------
    # 6. MIN_REENTRY_RR
    #    Trending market -> lower RR acceptable (0.8)
    #    Ranging market -> higher RR required (1.2-1.5)
    #    Detect from: consecutive wins = trending, mixed = ranging
    # ----------------------------------------------------------
    if result.total_trades >= 3:
        # Simple trend detection: ratio of wins to total
        # High win rate + large avg win = trending
        win_ratio = result.wins / result.total_trades
        if win_ratio >= 0.4 and result.avg_win_pts > 3.0:
            market_type = "trending"
            ideal_rr = 0.8
        elif win_ratio <= 0.15 or result.be_rate > 70:
            market_type = "choppy"
            ideal_rr = 1.5
        else:
            market_type = "mixed"
            ideal_rr = 1.0

        # Conservative change: max 0.3 per cycle
        delta = ideal_rr - current["MIN_REENTRY_RR"]
        capped_delta = max(-0.3, min(0.3, delta))
        new_rr = round(current["MIN_REENTRY_RR"] + capped_delta, 1)
        new_rr = max(0.5, min(2.0, new_rr))
        recommended["MIN_REENTRY_RR"] = new_rr
        reasons["MIN_REENTRY_RR"] = (
            f"Market type: {market_type} "
            f"(win rate {result.win_rate:.0f}%, avg win {result.avg_win_pts:.1f}pt). "
            f"Ideal RR: {ideal_rr}"
        )
    else:
        recommended["MIN_REENTRY_RR"] = current["MIN_REENTRY_RR"]
        reasons["MIN_REENTRY_RR"] = "Too few trades for market classification"

    # ----------------------------------------------------------
    # 7. COOLDOWN_MINUTES
    #    If high BE rate, reduce cooldown so re-entry fires faster
    #    If high loss rate, increase cooldown
    # ----------------------------------------------------------
    if result.be_rate > 60:
        # Many BEs = possibly too tight parameters, but also want faster re-entry
        ideal_cd = 15
    elif result.loss_rate > 30:
        ideal_cd = 45
    else:
        ideal_cd = 30

    delta = ideal_cd - current["COOLDOWN_MINUTES"]
    capped_delta = max(-15, min(15, delta))
    new_cd = current["COOLDOWN_MINUTES"] + capped_delta
    new_cd = max(10, min(60, new_cd))
    recommended["COOLDOWN_MINUTES"] = new_cd
    reasons["COOLDOWN_MINUTES"] = (
        f"BE rate {result.be_rate:.0f}%, loss rate {result.loss_rate:.0f}% "
        f"-> cooldown {new_cd} min"
    )

    return {"recommended": recommended, "reasons": reasons}


# ============================================================
# Report Generation
# ============================================================

def format_secs(secs: float) -> str:
    """Format seconds to human-readable duration."""
    if secs < 60:
        return f"{secs:.0f}s"
    elif secs < 3600:
        return f"{secs/60:.1f}m"
    else:
        return f"{secs/3600:.1f}h"


def generate_report(result: AnalysisResult, recs: dict) -> str:
    """Generate a formatted text report."""
    recommended = recs["recommended"]
    reasons = recs["reasons"]
    current = CURRENT_DEFAULTS

    now_jst = datetime.now(JST)
    start_jst = result.period_start.astimezone(JST)
    end_jst = result.period_end.astimezone(JST)

    lines = []
    lines.append("=" * 70)
    lines.append("  ICT Bot Tuner Report")
    lines.append(f"  Generated: {now_jst.strftime('%Y-%m-%d %H:%M JST')}")
    lines.append(f"  Period: {start_jst.strftime('%Y-%m-%d %H:%M')} - "
                 f"{end_jst.strftime('%Y-%m-%d %H:%M')} JST "
                 f"({result.days_analyzed} days)")
    lines.append("=" * 70)

    # --- Performance Summary ---
    lines.append("")
    lines.append("--- Performance Summary ---")
    lines.append(f"  Total trades:    {result.total_trades}")
    lines.append(f"  Wins:            {result.wins} ({result.win_rate:.1f}%)")
    lines.append(f"  Breakevens:      {result.breakevens} ({result.be_rate:.1f}%)")
    lines.append(f"  Losses:          {result.losses} ({result.loss_rate:.1f}%)")
    lines.append(f"  Net P&L:         ${result.total_profit_usd:+.2f}")
    lines.append(f"  Profit Factor:   {result.profit_factor:.2f}")
    lines.append("")
    lines.append(f"  Avg win:         {result.avg_win_pts:+.2f} pt")
    lines.append(f"  Avg loss:        {result.avg_loss_pts:+.2f} pt")
    lines.append(f"  Avg BE drift:    {result.avg_be_pts:+.2f} pt")
    lines.append(f"  Max win:         {result.max_win_pts:+.2f} pt")
    lines.append(f"  Max loss:        {result.max_loss_pts:+.2f} pt")
    lines.append("")
    lines.append(f"  Avg holding:     {format_secs(result.avg_holding_secs)}")
    lines.append(f"  Avg win hold:    {format_secs(result.avg_win_holding_secs)}")
    lines.append(f"  Avg loss hold:   {format_secs(result.avg_loss_holding_secs)}")
    lines.append("")
    lines.append(f"  ICT trades:      {result.ict_trades}")
    lines.append(f"  Scalp trades:    {result.scalp_trades}")

    # --- BE Excursion Analysis ---
    if result.be_distances:
        avg_mfe = sum(result.be_distances) / len(result.be_distances)
        max_mfe = max(result.be_distances)
        lines.append("")
        lines.append("--- BE Trades: Max Favorable Excursion (MFE) ---")
        lines.append(f"  Avg MFE before BE close: {avg_mfe:.2f} pt")
        lines.append(f"  Max MFE before BE close: {max_mfe:.2f} pt")
        lines.append(f"  -> Trades reached ~{avg_mfe:.1f}pt profit then retraced to BE")
        if avg_mfe > 2.0:
            lines.append(f"  -> Consider wider trailing or partial TP at ~{avg_mfe*0.6:.1f}pt")

    # --- Volatility ---
    lines.append("")
    lines.append("--- Current Volatility ---")
    lines.append(f"  M1 ATR(10):      {result.m1_atr_10:.2f} pt")
    lines.append(f"  M1 ATR(20):      {result.m1_atr_20:.2f} pt")
    lines.append(f"  H1 ATR(14):      {result.h1_atr_14:.2f} pt")
    lines.append(f"  Live M1 ATR(10): {result.current_m1_atr_10:.2f} pt")

    # --- Missed Moves ---
    if result.missed_moves:
        lines.append("")
        lines.append("--- Missed Moves (no positions during these moves) ---")
        for i, m in enumerate(result.missed_moves[:5]):  # Top 5
            note = f" ** {m.get('note', '')}" if m.get("note") else ""
            lines.append(
                f"  [{i+1}] {m['start_jst']} - {m['end_jst']} "
                f"({m['gap_minutes']:.0f}min) "
                f"| {m['direction']} {m['move_pts']:.1f}pt "
                f"(H={m['high']:.2f} L={m['low']:.2f}){note}"
            )
        lines.append(f"  Max missed move: {result.max_missed_pts:.1f} pt")

    # --- Parameter Recommendations ---
    lines.append("")
    lines.append("=" * 70)
    lines.append("  PARAMETER RECOMMENDATIONS")
    lines.append("=" * 70)
    lines.append("")
    lines.append(
        f"  {'Parameter':<22} {'Current':>10} {'Recommended':>12} {'Change':>10}"
    )
    lines.append("  " + "-" * 56)

    for param in [
        "BE_TRIGGER_PTS", "TRAIL_START_PTS", "TRAIL_MIN_STEP",
        "SCALP_TP_PTS", "SWING_TP_PTS", "MIN_REENTRY_RR", "COOLDOWN_MINUTES"
    ]:
        cur = current[param]
        rec = recommended[param]
        delta = rec - cur
        delta_str = f"{delta:+.1f}" if isinstance(rec, float) else f"{delta:+d}"
        marker = " <--" if abs(delta) > 0.01 else ""
        lines.append(
            f"  {param:<22} {cur:>10} {rec:>12} {delta_str:>10}{marker}"
        )

    lines.append("")
    lines.append("  Reasoning:")
    for param, reason in reasons.items():
        lines.append(f"    {param}:")
        lines.append(f"      {reason}")

    # --- Actionable Summary ---
    lines.append("")
    lines.append("=" * 70)
    lines.append("  ACTION ITEMS")
    lines.append("=" * 70)

    changes = {
        k: v for k, v in recommended.items()
        if abs(v - current[k]) > 0.01
    }
    if changes:
        lines.append("")
        for param, new_val in changes.items():
            old_val = current[param]
            lines.append(f"  [CHANGE] {param}: {old_val} -> {new_val}")
        lines.append("")
        lines.append(f"  Run with --apply to write these to {PARAMS_FILE.name}")
    else:
        lines.append("")
        lines.append("  No parameter changes recommended at this time.")

    # --- Diagnostic Notes ---
    lines.append("")
    lines.append("--- Diagnostic Notes ---")

    if result.be_rate > 50:
        lines.append(
            f"  [WARNING] BE rate is {result.be_rate:.0f}% (>50%). "
            f"BE trigger may be too tight relative to volatility."
        )
    if result.max_missed_pts > 15:
        lines.append(
            f"  [WARNING] Missed a {result.max_missed_pts:.0f}pt move. "
            f"Consider lowering re-entry RR filter or cooldown."
        )
    if result.avg_holding_secs < 60:
        lines.append(
            f"  [WARNING] Avg holding time is {format_secs(result.avg_holding_secs)}. "
            f"Trades are closing too quickly — likely immediate BE + stop."
        )
    if result.total_trades == 0:
        lines.append("  [INFO] No trades in this period.")

    lines.append("")
    lines.append("=" * 70)

    return "\n".join(lines)


# ============================================================
# Output: params.json and Obsidian report
# ============================================================

def load_existing_params() -> dict:
    """Load existing params.json if it exists."""
    if PARAMS_FILE.exists():
        try:
            with open(PARAMS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            log.warning(f"Failed to read existing params.json: {e}")
    return {}


def save_params(recommended: dict):
    """Save recommended parameters to params.json."""
    existing = load_existing_params()

    # Merge: update with new recommendations, keep other keys
    existing.update(recommended)

    # Add metadata
    existing["_tuner_updated"] = datetime.now(JST).isoformat()
    existing["_tuner_version"] = "1.0"

    with open(PARAMS_FILE, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)

    log.info(f"Parameters saved to {PARAMS_FILE}")


def save_obsidian_report(report_text: str, result: AnalysisResult):
    """Save report to Obsidian vault as a markdown file."""
    OBSIDIAN_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    now_jst = datetime.now(JST)
    filename = f"tuner_{now_jst.strftime('%Y%m%d_%H%M')}.md"
    filepath = OBSIDIAN_REPORT_DIR / filename

    # Wrap in code block for Obsidian readability
    md_content = f"""---
date: {now_jst.strftime('%Y-%m-%d')}
type: tuner-report
days: {result.days_analyzed}
trades: {result.total_trades}
win_rate: {result.win_rate}
be_rate: {result.be_rate}
profit: {result.total_profit_usd}
---

# ICT Bot Tuner Report - {now_jst.strftime('%Y-%m-%d %H:%M')}

```
{report_text}
```

## Quick Reference

| Metric | Value |
|--------|-------|
| Total Trades | {result.total_trades} |
| Win / BE / Loss | {result.wins} / {result.breakevens} / {result.losses} |
| Win Rate | {result.win_rate}% |
| BE Rate | {result.be_rate}% |
| Net P&L | ${result.total_profit_usd:+.2f} |
| Profit Factor | {result.profit_factor} |
| M1 ATR(10) | {result.m1_atr_10} pt |
| H1 ATR(14) | {result.h1_atr_14} pt |
| Max Missed Move | {result.max_missed_pts} pt |
"""

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(md_content)

    log.info(f"Report saved to {filepath}")
    return filepath


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="ICT Bot Daily Performance Analyzer & Parameter Tuner"
    )
    parser.add_argument(
        "--days", type=int, default=1,
        help="Number of days to analyze (default: 1)"
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Auto-apply recommended parameters to params.json"
    )
    parser.add_argument(
        "--no-report", action="store_true",
        help="Skip saving Obsidian report"
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output results as JSON instead of text report"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    log.info(f"ICT Bot Tuner starting (analyzing last {args.days} day(s))")

    if not init_mt5():
        log.error("Cannot connect to MT5. Is the terminal running?")
        sys.exit(1)

    try:
        result = run_analysis(args.days)
        if result is None:
            print("\nNo trade data found for the specified period.")
            print("Check that MT5 is connected and has deal history.")
            mt5.shutdown()
            sys.exit(0)

        recs = generate_recommendations(result)

        if args.json:
            # JSON output mode
            output = {
                "analysis": {
                    k: v for k, v in asdict(result).items()
                    if k not in ("missed_moves", "win_distances", "be_distances",
                                 "period_start", "period_end")
                },
                "volatility": {
                    "m1_atr_10": result.m1_atr_10,
                    "m1_atr_20": result.m1_atr_20,
                    "h1_atr_14": result.h1_atr_14,
                },
                "current_params": CURRENT_DEFAULTS,
                "recommended_params": recs["recommended"],
                "reasons": recs["reasons"],
                "missed_moves_count": len(result.missed_moves),
                "max_missed_pts": result.max_missed_pts,
            }
            print(json.dumps(output, indent=2, ensure_ascii=False, default=str))
        else:
            # Text report mode
            report = generate_report(result, recs)
            print(report)

            # Save to Obsidian
            if not args.no_report:
                save_obsidian_report(report, result)

        # Apply parameters
        if args.apply:
            save_params(recs["recommended"])
            print(f"\nParameters written to {PARAMS_FILE}")
            print("Restart bot.py to use new parameters.")
        elif not args.json:
            # Show params.json hint
            changes = {
                k: v for k, v in recs["recommended"].items()
                if abs(v - CURRENT_DEFAULTS[k]) > 0.01
            }
            if changes:
                print(f"\nTo apply changes: python tuner.py --days {args.days} --apply")

    except Exception as e:
        log.exception(f"Tuner failed: {e}")
        raise
    finally:
        mt5.shutdown()
        log.info("MT5 connection closed")


if __name__ == "__main__":
    main()
