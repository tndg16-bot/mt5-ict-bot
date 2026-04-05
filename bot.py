"""
ICT Weinkya Trading Bot v4 - OTE 3-Split + CRT TP + Full weinkya Features

Strategy:
  - H1 BOS trend → M5 MSS pullback → M1 OTE zone detection
  - Breaker OB + OTE confluence required (weinkya V4 lesson)
  - 3 entries across OTE zone (0.618, 0.702, 0.786 fib levels)
  - v4: CRT TP (TP1=SSL/BSL, TP2=Daily CRT, TP3=Extension) + 200EMA + M15 score boost
  - Aggressive BE: SL → entry price after +0.5pt profit
  - Session filter: configurable trading hours

Usage:
  python bot.py --weinkya --session tokyo-lnny  # Recommended: v4 weinkya full (PF 4.47)
  python bot.py --fib-tp --session tokyo-lnny   # Legacy: Fib TP (PF 3.93)
  python bot.py --lot 0.01 --session london     # London session, BSL/SSL TP
  python bot.py --session all                   # 24h (no filter)
  python bot.py --start 9 --end 7               # Custom JST hours
"""

import MetaTrader5 as mt5
import pandas as pd
import time
import logging
import os
import argparse
import threading
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field
from ict_strategy import generate_signal, TradeSignal, check_m5_pullback_complete, calc_ema

# JST timezone
JST = timezone(timedelta(hours=9))

# --- Session Presets (JST hours) ---
SESSION_PRESETS = {
    "all":        (0, 0),      # No filter (24h)
    "tokyo-lnny": (9, 7),      # Tokyo→London+NY: JST 09:00-07:00 (22h, Fib TP recommended)
    "london-ny":  (22, 1),     # London-NY overlap only: JST 22:00-01:00 (PF 6.14)
    "london+ny":  (16, 7),     # London + London-NY + NY: JST 16:00-07:00 (PF 2.62)
    "london":     (16, 1),     # London + London-NY: JST 16:00-01:00 (PF 2.88)
    "tokyo":      (9, 16),     # Tokyo: JST 09:00-16:00
    "ny":         (1, 7),      # NY: JST 01:00-07:00
}

# --- Parse CLI args ---
def parse_args():
    parser = argparse.ArgumentParser(description="ICT Weinkya Bot v3")
    parser.add_argument("--lot", type=float, default=0.01,
                        help="Lot size per split entry (default: 0.01)")
    parser.add_argument("--symbol", type=str, default="XAUUSDm",
                        help="Trading symbol (default: XAUUSDm)")
    parser.add_argument("--session", type=str, default="tokyo-lnny",
                        choices=list(SESSION_PRESETS.keys()),
                        help="Session preset (default: tokyo-lnny)")
    parser.add_argument("--start", type=int, default=None,
                        help="Custom session start hour (JST, 0-23)")
    parser.add_argument("--end", type=int, default=None,
                        help="Custom session end hour (JST, 0-23)")
    parser.add_argument("--fib-tp", action="store_true", dest="fib_tp", default=True,
                        help="Use Fib Extension TPs 1.0/1.618/2.618 (default: on)")
    parser.add_argument("--no-fib-tp", action="store_false", dest="fib_tp",
                        help="Use BSL/SSL TPs (legacy v2.1 mode)")
    parser.add_argument("--weinkya", action="store_true",
                        help="v4 weinkya mode: CRT TP + 200EMA + M15 boost (PF 4.47)")
    return parser.parse_args()

# --- Symbol-specific parameter profiles ---
SYMBOL_PROFILES = {
    "XAUUSDm": {
        "sl_buffer": 2.0, "max_sl": 20.0, "min_rr": 3.0, "candle_ratio": 0.50,
        "be_trigger": 2.0, "be_atr_ratio": 0.4, "be_min": 1.5, "be_max": 5.0,
        "trail_start": 3.0, "trail_min_step": 0.5, "min_atr_filter": 2.5,
        "scalp_tp_atr": 1.2, "swing_tp_atr": 2.5,
    },
    "USDJPYm": {
        "sl_buffer": 0.050, "max_sl": 0.500, "min_rr": 2.5, "candle_ratio": 0.50,
        "be_trigger": 0.020, "be_atr_ratio": 0.4, "be_min": 0.010, "be_max": 0.080,
        "trail_start": 0.030, "trail_min_step": 0.005, "min_atr_filter": 0.003,
        "scalp_tp_atr": 1.2, "swing_tp_atr": 2.5,
    },
    "EURUSDm": {
        "sl_buffer": 0.00050, "max_sl": 0.00500, "min_rr": 2.5, "candle_ratio": 0.50,
        "be_trigger": 0.00020, "be_atr_ratio": 0.4, "be_min": 0.00010, "be_max": 0.00080,
        "trail_start": 0.00030, "trail_min_step": 0.00005, "min_atr_filter": 0.00004,
        "scalp_tp_atr": 1.2, "swing_tp_atr": 2.5,
    },
    "BTCUSDm": {
        # contract_size=1, point=0.01 → point_value = LOT * 1 per point
        # BTC M1 ATR ~100-300 USD, daily range ~2-5% (~1500-3500 USD at 67k)
        # SL_BUFFER=100: covers ~1-2x M1 ATR noise
        # MAX_SL=2000: ~3% of 67k, equivalent to GOLD's 20pt / 3300 = 0.6%... wider for BTC
        "sl_buffer": 100.0, "max_sl": 2000.0, "min_rr": 3.0, "candle_ratio": 0.50,
        "be_trigger": 50.0, "be_atr_ratio": 0.4, "be_min": 50.0, "be_max": 500.0,
        "trail_start": 100.0, "trail_min_step": 20.0, "min_atr_filter": 50.0,
        "scalp_tp_atr": 1.2, "swing_tp_atr": 2.5,
    },
}

args = parse_args()

# --- v4 weinkya Mode ---
USE_WEINKYA = args.weinkya             # v4: CRT TP + 200EMA + M15 boost
USE_FIB_TP = args.fib_tp if not USE_WEINKYA else False  # CRT overrides Fib
USE_CRT_TP = USE_WEINKYA              # Daily CRT TP targets
USE_EMA200 = USE_WEINKYA              # 200EMA confluence boost
USE_M15_CONFIRM = USE_WEINKYA         # M15 body score boost
D1_TF = mt5.TIMEFRAME_D1              # Daily timeframe for CRT

# --- Config (symbol-adaptive) ---
SYMBOL = args.symbol
_prof = SYMBOL_PROFILES.get(SYMBOL, SYMBOL_PROFILES["XAUUSDm"])

LOT_PER_SPLIT = args.lot               # Each sub-entry lot (total = lot × 3)
NUM_SPLITS = 3
FIB_LEVELS = [0.618, 0.702, 0.786]
MAGIC = 20260401                       # ICT main entries
SCALP_MAGIC = 99                       # Scalp re-entry system
UPPER_TF = mt5.TIMEFRAME_H1
MID_TF = mt5.TIMEFRAME_M5       # L.05/L.06: intermediate TF for trend alignment
ENTRY_TF = mt5.TIMEFRAME_M1
LOOKBACK = 100
SWING_PERIOD = 3
SL_BUFFER = _prof["sl_buffer"]
MAX_SL = _prof["max_sl"]
MIN_RR = _prof["min_rr"]
CANDLE_RATIO = _prof["candle_ratio"]
REQUIRE_OTE = True
REQUIRE_MSS = True
CHECK_INTERVAL = 5             # Seconds between checks

# Risk Management (weinkya: "連敗は必ず来る。ダメージを最小限にする")
COOLDOWN_MINUTES = 30
MAX_CONSEC_LOSS = 3
LOT_REDUCE_AFTER = 2             # Reduce lot after N consecutive losses
LOT_REDUCE_FACTOR = 0.5          # Reduce to 50% of normal lot

# Adaptive BE — based on M1 ATR (dynamic, recalculated each cycle)
BE_TRIGGER_PTS = _prof["be_trigger"]   # Default fallback (static)
BE_ATR_RATIO = _prof["be_atr_ratio"]   # BE trigger = M1 ATR(10) × this ratio
BE_MIN_PTS = _prof["be_min"]           # Floor: never trigger below this
BE_MAX_PTS = _prof["be_max"]           # Ceiling: never wait longer than this

# TP Management (2/3 close at TP1, 1/3 rides to TP2)
TP1_CLOSE_COUNT = 2           # Close 2 of 3 sub-entries at TP1

# Pending entry timeout
PENDING_TIMEOUT_SECS = 7200   # Cancel unfilled entries after 2 hours

# Session Filter (JST)
if args.start is not None and args.end is not None:
    SESSION_START_JST = args.start   # Custom
    SESSION_END_JST = args.end
else:
    SESSION_START_JST, SESSION_END_JST = SESSION_PRESETS[args.session]

# Break time filter (JST)
BREAK_START_H = 5
BREAK_START_M = 55
BREAK_END_H = 7
BREAK_END_M = 10

# --- Logging (per-symbol log file) ---
_log_file = f"ict_bot_{SYMBOL}.log" if SYMBOL != "XAUUSDm" else "ict_bot.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(_log_file, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(f"ICT_{SYMBOL}")


# ============================================================
# State Tracking
# ============================================================

@dataclass
class SubEntry:
    """One of the 3 OTE split entries."""
    index: int             # 0, 1, 2
    ote_level: float       # Target entry price
    filled: bool = False
    ticket: int = 0        # MT5 position ticket
    fill_price: float = 0.0
    be_moved: bool = False
    closed: bool = False
    tp: float = 0.0        # Per-entry TP (Fib mode: each sub has own TP)


@dataclass
class TradeGroup:
    """Tracks a group of 3 split entries as one logical trade."""
    active: bool = False
    direction: int = 0     # +1 BUY, -1 SELL
    entries: list = field(default_factory=list)
    tp1: float = 0.0
    tp2: float = 0.0
    tp3: float = 0.0       # Fib TP mode: TP3 (2.618 extension runner)
    sl: float = 0.0
    open_time: object = None
    tp1_done: bool = False  # TP1 profit-taking executed (legacy mode only)
    lot_size: float = 0.0   # Actual lot per split (may be reduced after losses)
    use_fib_tp: bool = False  # Fib Extension TP mode (per-entry TPs)

    def reset(self):
        self.active = False
        self.direction = 0
        self.entries = []
        self.tp1 = 0.0
        self.tp2 = 0.0
        self.tp3 = 0.0
        self.sl = 0.0
        self.open_time = None
        self.tp1_done = False
        self.lot_size = 0.0
        self.use_fib_tp = False

    def filled_open(self) -> list:
        """Filled entries that are still open."""
        return [e for e in self.entries if e.filled and not e.closed]

    def pending(self) -> list:
        """Unfilled entries that are still active."""
        return [e for e in self.entries if not e.filled and not e.closed]

    def all_done(self) -> bool:
        """All filled entries closed and no pending."""
        filled = [e for e in self.entries if e.filled]
        if not filled:
            return False
        pending = self.pending()
        return all(e.closed for e in filled) and len(pending) == 0


# ============================================================
# Utility Functions
# ============================================================

def is_break_time() -> bool:
    """Check if current time is in daily break window (JST 5:55-7:10)."""
    now = datetime.now(JST)
    t = now.hour * 60 + now.minute
    start = BREAK_START_H * 60 + BREAK_START_M
    end = BREAK_END_H * 60 + BREAK_END_M
    return start <= t <= end


def is_session_active() -> bool:
    """Check if current time is within the configured trading session (JST).
    Returns True if no filter (all sessions) or time is within range.
    """
    if SESSION_START_JST == 0 and SESSION_END_JST == 0:
        return True  # No filter

    now = datetime.now(JST)
    h = now.hour

    if SESSION_START_JST < SESSION_END_JST:
        # Same-day range: e.g. 9-16
        return SESSION_START_JST <= h < SESSION_END_JST
    else:
        # Overnight range: e.g. 16-7 (16,17,...23,0,1,...6)
        return h >= SESSION_START_JST or h < SESSION_END_JST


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
        log.error(f"Symbol {SYMBOL} not found!")
        symbols = mt5.symbols_get()
        if symbols:
            for s in symbols:
                if "XAU" in s.name or "GOLD" in s.name:
                    log.info(f"  -> {s.name}")
        return False

    if not sym.visible:
        mt5.symbol_select(SYMBOL, True)

    log.info(f"Symbol: {SYMBOL} | Digits: {sym.digits} | Spread: {sym.spread}")
    return True


def get_ohlc(timeframe: int, count: int = LOOKBACK):
    """Get OHLC data as DataFrame."""
    rates = mt5.copy_rates_from_pos(SYMBOL, timeframe, 0, count)
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df


def get_positions() -> list:
    """Get open positions by this bot."""
    positions = mt5.positions_get(symbol=SYMBOL)
    if positions is None:
        return []
    return [p for p in positions if p.magic == MAGIC]


def count_positions() -> int:
    """Count open positions by this bot."""
    return len(get_positions())


# ============================================================
# MT5 Order Operations
# ============================================================

def send_market_order(direction: int, sl: float, comment: str = "",
                      lot: float = 0, tp: float = 0.0) -> int:
    """
    Send a market order. Returns position ticket or 0 on failure.
    Args:
        lot: Override lot size. If 0, uses LOT_PER_SPLIT.
    """
    sym_info = mt5.symbol_info(SYMBOL)
    if sym_info is None:
        return 0

    digits = sym_info.digits
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        return 0

    actual_lot = lot if lot > 0 else LOT_PER_SPLIT

    if direction > 0:
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
    else:
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": actual_lot,
        "type": order_type,
        "price": price,
        "sl": round(sl, digits),
        "tp": round(tp, digits) if tp > 0 else 0.0,  # Server-side TP (Fib mode) or managed in code
        "deviation": 30,
        "magic": MAGIC,
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    # Get tickets before sending
    before_tickets = set(p.ticket for p in get_positions())

    result = mt5.order_send(request)
    if result is None:
        log.error(f"order_send None: {mt5.last_error()}")
        return 0

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        # Try FOK filling
        if result.retcode == mt5.TRADE_RETCODE_INVALID_FILL:
            request["type_filling"] = mt5.ORDER_FILLING_FOK
            result = mt5.order_send(request)
            if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
                log.error(f"Order failed (FOK): {result.retcode if result else 'None'}")
                return 0
        else:
            log.error(f"Order failed: retcode={result.retcode} {result.comment}")
            return 0

    # Find new position ticket
    time.sleep(0.3)
    after_tickets = set(p.ticket for p in get_positions())
    new_tickets = after_tickets - before_tickets
    if new_tickets:
        ticket = new_tickets.pop()
        log.info(f"  Opened #{ticket} {'BUY' if direction > 0 else 'SELL'} "
                 f"@ {price:.2f} SL={sl:.2f} [{comment}]")
        return ticket

    # Fallback: use result.order or result.deal
    log.warning(f"Could not find new ticket, using result.order={result.order}")
    return result.order


def close_position(ticket: int) -> bool:
    """Close a position completely at market."""
    positions = mt5.positions_get(ticket=ticket)
    if positions is None or len(positions) == 0:
        log.warning(f"Position #{ticket} not found for close")
        return False

    pos = positions[0]
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        return False

    if pos.type == mt5.ORDER_TYPE_BUY:
        price = tick.bid
        order_type = mt5.ORDER_TYPE_SELL
    else:
        price = tick.ask
        order_type = mt5.ORDER_TYPE_BUY

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": pos.volume,
        "type": order_type,
        "position": ticket,
        "price": price,
        "deviation": 30,
        "magic": MAGIC,
        "comment": "ICT close",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        log.info(f"  Closed #{ticket} @ {price:.2f}")
        return True

    # Try FOK
    if result and result.retcode == mt5.TRADE_RETCODE_INVALID_FILL:
        request["type_filling"] = mt5.ORDER_FILLING_FOK
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            log.info(f"  Closed #{ticket} @ {price:.2f} (FOK)")
            return True

    log.error(f"Close failed #{ticket}: {result.retcode if result else 'None'}")
    return False


def modify_position_sl(ticket: int, new_sl: float) -> bool:
    """Modify SL of a position (keep existing TP)."""
    positions = mt5.positions_get(ticket=ticket)
    if positions is None or len(positions) == 0:
        return False

    pos = positions[0]
    digits = mt5.symbol_info(SYMBOL).digits

    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol": SYMBOL,
        "sl": round(new_sl, digits),
        "tp": pos.tp,
    }

    result = mt5.order_send(request)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        return True

    log.error(f"Modify SL failed #{ticket}: {result.retcode if result else 'None'}")
    return False


def modify_position_sl_tp(ticket: int, new_sl: float, new_tp: float) -> bool:
    """Modify both SL and TP of a position."""
    digits = mt5.symbol_info(SYMBOL).digits
    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol": SYMBOL,
        "sl": round(new_sl, digits),
        "tp": round(new_tp, digits),
    }
    result = mt5.order_send(request)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        return True
    log.error(f"Modify SL/TP failed #{ticket}: {result.retcode if result else 'None'}")
    return False


# ============================================================
# Real-time Position Manager (0.3s) — BE + Trail + Re-entry
# ============================================================
_be_tracked = set()        # Tickets already moved to BE
_trail_state = {}          # ticket -> last trail SL
_known_tickets = {}        # ticket -> position snapshot (scalp only)
_mgr_thread = None
_mgr_stop = threading.Event()

MGR_POLL_SEC = 0.3         # Near real-time polling interval
SCALP_TP_PTS = 5.0         # Scalp target (fallback)
SWING_TP_PTS = 12.0        # Swing target (fallback)
SCALP_TP_ATR_MULT = _prof["scalp_tp_atr"]   # Scalp TP = M1 ATR × this
SWING_TP_ATR_MULT = _prof["swing_tp_atr"]   # Swing TP = M1 ATR × this
SCALP_RATIO = 2            # out of every 4 entries, 2 are scalps
REENTRY_LOT = 0.01         # Re-entry lot size
REENTRY_ENABLED = True     # Toggle auto re-entry
MIN_REENTRY_RR = 1.5       # Minimum RR (raised: spread-adjusted, was 0.8)
TRAIL_START_PTS = _prof["trail_start"]     # Start trailing after profit
TRAIL_MIN_STEP = _prof["trail_min_step"]   # Minimum SL move to avoid spam

# --- Scalp Re-entry Filters ---
MIN_ATR_FILTER = _prof["min_atr_filter"]   # Skip re-entry when M1 ATR < this
MAX_SCALP_POSITIONS = 2       # Maximum concurrent scalp positions
REENTRY_COOLDOWN_SEC = 30     # Minimum seconds between re-entries
LOSS_COOLDOWN_SEC = 120       # Cooldown after a scalp loss
MAX_SCALP_LOSSES_HOUR = 4     # Stop scalping after N losses within 1 hour
DIRECTION_CONFIRM_POLLS = 2   # Direction must be stable for N polls before entry

# --- Scalp state ---
_last_reentry_time = 0
_scalp_loss_times = []
_last_direction = 0
_direction_streak = 0

# ATR cache (refreshed every 60s to avoid excessive API calls)
_atr_cache = {"m1": 0, "h1": 0, "ts": 0}

def _get_spread_pts():
    """Get current spread in points (e.g. 2.5 for XAUUSDm)."""
    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        return 3.0  # Fallback: Exness Standard typical
    return sym.spread * sym.point  # spread(int) × point(0.001) → pts

def _get_m1_atr():
    """Get M1 ATR(10), cached for 60 seconds."""
    now = time.time()
    if now - _atr_cache["ts"] < 60 and _atr_cache["m1"] > 0:
        return _atr_cache["m1"]
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 10)
    if rates is None or len(rates) < 5:
        return BE_TRIGGER_PTS
    atr = sum(r[2] - r[3] for r in rates) / len(rates)
    _atr_cache["m1"] = atr
    # Also cache H1
    h1 = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, 10)
    if h1 is not None and len(h1) > 0:
        _atr_cache["h1"] = sum(r[2] - r[3] for r in h1) / len(h1)
    _atr_cache["ts"] = now
    return atr

def _adaptive_be_trigger():
    """Calculate BE trigger based on current M1 ATR."""
    atr = _get_m1_atr()
    trigger = atr * BE_ATR_RATIO
    return max(BE_MIN_PTS, min(BE_MAX_PTS, trigger))

def _calc_m1_sl():
    """Calculate SL from M1 swing low (last 3 bars) - 0.5pt buffer. Tight SL."""
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 3)
    if rates is None or len(rates) == 0:
        return None
    m1_low = min(r[3] for r in rates)
    return round(m1_low - 0.5, mt5.symbol_info(SYMBOL).digits)


def _assess_momentum():
    """
    Assess M1 momentum via price action.
    Returns: 'strong', 'normal', 'weak', or 'reversing'

    Criteria:
    - Consecutive bullish candles, body size, higher lows
    - ATR comparison for volatility context
    """
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 10)
    if rates is None or len(rates) < 5:
        return "normal"

    # Last 5 candles analysis
    last5 = rates[-5:]
    bodies = [abs(r[4] - r[1]) for r in last5]   # |close - open|
    avg_body = sum(bodies) / len(bodies) if bodies else 0

    # Count consecutive bullish from most recent
    consec_bull = 0
    for r in reversed(last5):
        if r[4] >= r[1]:  # close >= open
            consec_bull += 1
        else:
            break

    # Higher lows check (last 3)
    last3 = rates[-3:]
    higher_lows = all(last3[i][3] > last3[i - 1][3] for i in range(1, len(last3)))

    # Lower highs check (reversal sign)
    lower_highs = all(last3[i][2] < last3[i - 1][2] for i in range(1, len(last3)))
    consec_bear = 0
    for r in reversed(last5):
        if r[4] < r[1]:
            consec_bear += 1
        else:
            break

    # ATR (10 bar range for context)
    all10 = rates[-10:]
    atr = sum(r[2] - r[3] for r in all10) / len(all10)

    # Current candle body relative to ATR
    cur_body = bodies[-1] if bodies else 0
    body_ratio = cur_body / atr if atr > 0 else 0

    # Decision
    if consec_bear >= 3 or lower_highs:
        return "reversing"
    elif consec_bull >= 3 and higher_lows and body_ratio > 0.5:
        return "strong"
    elif consec_bull >= 2 or higher_lows:
        return "normal"
    else:
        return "weak"


def _calc_trail_sl(p, tick, momentum):
    """
    Calculate trailing SL based on momentum.
    Only moves SL UP (for BUY) — never down.

    BUY:
      Strong:   M1 5-bar swing low - 0.5  (give room to breathe)
      Normal:   M1 3-bar swing low - 0.3  (standard trail)
      Weak:     M1 1-bar low - 0.2        (tight, protect profit)
      Reversing: bid - 1.0                 (very tight, almost market exit)
    SELL: mirror (swing highs + buffer)
    """
    digits = mt5.symbol_info(SYMBOL).digits
    is_buy = (p.type == 0)

    if momentum == "strong":
        rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 5)
        if rates is None or len(rates) == 0:
            return None
        if is_buy:
            return round(min(r[3] for r in rates) - 0.5, digits)
        else:
            return round(max(r[2] for r in rates) + 0.5, digits)

    elif momentum == "normal":
        rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 3)
        if rates is None or len(rates) == 0:
            return None
        if is_buy:
            return round(min(r[3] for r in rates) - 0.3, digits)
        else:
            return round(max(r[2] for r in rates) + 0.3, digits)

    elif momentum == "weak":
        rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 1)
        if rates is None or len(rates) == 0:
            return None
        if is_buy:
            return round(rates[-1][3] - 0.2, digits)
        else:
            return round(rates[-1][2] + 0.2, digits)

    else:  # reversing
        if is_buy:
            return round(tick.bid - 1.0, digits)
        else:
            return round(tick.ask + 1.0, digits)

def _detect_direction():
    """
    Determine trade direction from H1 trend + M1 momentum.
    Returns: 1 (BUY), -1 (SELL), or 0 (no trade / choppy)

    Logic:
    - H1: last 3 candles → count bull vs bear, check higher-lows / lower-highs
    - M1: momentum confirmation (strong/normal → agree, reversing → flip)
    """
    h1 = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, 3)
    if h1 is None or len(h1) < 3:
        return 0

    h1_bulls = sum(1 for r in h1 if r[4] >= r[1])
    h1_bears = 3 - h1_bulls
    h1_higher_lows = h1[1][3] > h1[0][3] and h1[2][3] > h1[1][3]
    h1_lower_highs = h1[1][2] < h1[0][2] and h1[2][2] < h1[1][2]

    # H1 bias
    if h1_bulls >= 2 or h1_higher_lows:
        h1_bias = 1   # bullish
    elif h1_bears >= 2 or h1_lower_highs:
        h1_bias = -1  # bearish
    else:
        h1_bias = 0   # mixed

    # M1 momentum confirmation
    momentum = _assess_momentum()
    if momentum == "reversing":
        return -h1_bias if h1_bias != 0 else 0  # Counter-trend reversal
    elif momentum in ("strong", "normal"):
        return h1_bias  # Confirm trend
    else:  # weak
        return 0  # Skip, no clear direction


def _confirm_m1_structure(direction):
    """
    Check M1 price action structure before entry.
    BUY:  price near/bouncing off swing low + bullish candle
    SELL: price near/rejecting swing high + bearish candle
    Returns True if structure confirms.
    """
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 10)
    if rates is None or len(rates) < 5:
        return False

    cur = rates[-1]       # current bar
    cur_open, cur_high, cur_low, cur_close = cur[1], cur[2], cur[3], cur[4]
    cur_body = abs(cur_close - cur_open)
    cur_range = cur_high - cur_low
    if cur_range == 0:
        return False

    if direction == 1:  # BUY
        # Find recent swing low (fractal: bar lower than both neighbors)
        swing_low = None
        for i in range(len(rates) - 2, 0, -1):
            if rates[i][3] < rates[i - 1][3] and rates[i][3] < rates[i + 1][3]:
                swing_low = rates[i][3]
                break
        if swing_low is None:
            swing_low = min(r[3] for r in rates[-5:])

        # Price should be near swing low (within 3pt) and candle bullish
        near_support = (cur_low - swing_low) < 3.0
        bullish_candle = cur_close > cur_open
        # Reject: long upper wick = bearish rejection
        upper_wick = cur_high - max(cur_open, cur_close)
        no_bearish_wick = upper_wick < cur_body * 2

        return near_support and bullish_candle and no_bearish_wick

    else:  # SELL
        # Find recent swing high
        swing_high = None
        for i in range(len(rates) - 2, 0, -1):
            if rates[i][2] > rates[i - 1][2] and rates[i][2] > rates[i + 1][2]:
                swing_high = rates[i][2]
                break
        if swing_high is None:
            swing_high = max(r[2] for r in rates[-5:])

        near_resistance = (swing_high - cur_high) < 3.0
        bearish_candle = cur_close < cur_open
        lower_wick = min(cur_open, cur_close) - cur_low
        no_bullish_wick = lower_wick < cur_body * 2

        return near_resistance and bearish_candle and no_bullish_wick


def _calc_m1_sl_sell():
    """Calculate SL for SELL: M1 swing high (last 3 bars) + 0.5pt buffer."""
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 3)
    if rates is None or len(rates) == 0:
        return None
    m1_high = max(r[2] for r in rates)
    return round(m1_high + 0.5, mt5.symbol_info(SYMBOL).digits)


def _do_reentry(tick, close_type="scalp"):
    """Place a re-entry with structure confirmation + multiple filters."""
    global _last_reentry_time, _scalp_loss_times
    global _last_direction, _direction_streak

    if not REENTRY_ENABLED:
        return False

    # --- Session filter ---
    if is_break_time() or not is_session_active():
        return False

    # --- Margin check ---
    info = mt5.account_info()
    if info is None or info.margin_free < 5:
        return False

    # --- ATR minimum filter (skip low volatility) ---
    atr = _get_m1_atr()
    if atr < MIN_ATR_FILTER:
        log.debug(f"  Skip: ATR={atr:.1f} < {MIN_ATR_FILTER} (low vol)")
        return False

    # --- Position cap ---
    positions = mt5.positions_get(symbol=SYMBOL)
    scalp_count = sum(1 for p in (positions or []) if p.magic in (0, SCALP_MAGIC))
    if scalp_count >= MAX_SCALP_POSITIONS:
        return False

    # --- Cooldown timer ---
    now = time.time()
    if now - _last_reentry_time < REENTRY_COOLDOWN_SEC:
        return False

    # --- Loss cooldown (longer pause after a loss) ---
    _scalp_loss_times = [t for t in _scalp_loss_times if now - t < 3600]
    if _scalp_loss_times and (now - _scalp_loss_times[-1]) < LOSS_COOLDOWN_SEC:
        log.debug(f"  Skip: loss cooldown ({LOSS_COOLDOWN_SEC}s)")
        return False

    # --- Hourly loss cap ---
    if len(_scalp_loss_times) >= MAX_SCALP_LOSSES_HOUR:
        log.debug(f"  Skip: {len(_scalp_loss_times)} losses in last hour (max {MAX_SCALP_LOSSES_HOUR})")
        return False

    # --- Direction detection + stability ---
    direction = _detect_direction()
    if direction == 0:
        _direction_streak = 0
        return False

    if direction == _last_direction:
        _direction_streak += 1
    else:
        _direction_streak = 1
        _last_direction = direction

    if _direction_streak < DIRECTION_CONFIRM_POLLS:
        log.debug(f"  Skip: direction {'BUY' if direction==1 else 'SELL'} not confirmed "
                  f"({_direction_streak}/{DIRECTION_CONFIRM_POLLS})")
        return False

    # --- M1 structure confirmation ---
    if not _confirm_m1_structure(direction):
        log.debug(f"  Skip: no M1 structure for {'BUY' if direction==1 else 'SELL'}")
        return False

    digits = mt5.symbol_info(SYMBOL).digits

    # TP scaled to current ATR
    n = len(positions) if positions else 0
    is_scalp = (n % 4) < SCALP_RATIO
    spread = _get_spread_pts()
    if is_scalp:
        tp_pts = max(spread + 1.5, atr * SCALP_TP_ATR_MULT)  # TP > spread + margin
    else:
        tp_pts = max(spread + 3.0, atr * SWING_TP_ATR_MULT)

    if direction == 1:  # BUY
        sl = _calc_m1_sl()
        if sl is None or sl >= tick.ask:
            return False
        price = tick.ask
        tp = round(price + tp_pts, digits)
        risk = price - sl
        order_type = mt5.ORDER_TYPE_BUY
        dir_label = "BUY"
    else:  # SELL
        sl = _calc_m1_sl_sell()
        if sl is None or sl <= tick.bid:
            return False
        price = tick.bid
        tp = round(price - tp_pts, digits)
        risk = sl - price
        order_type = mt5.ORDER_TYPE_SELL
        dir_label = "SELL"

    # RR filter (spread-adjusted: net reward after spread cost)
    if risk <= 0:
        return False
    net_reward = tp_pts - spread
    rr = net_reward / risk
    if rr < MIN_REENTRY_RR:
        log.debug(f"  ⏭ Skip re-entry: RR={rr:.1f} < {MIN_REENTRY_RR} (spread={spread:.1f})")
        return False

    label = f"re-scalp" if is_scalp else f"re-swing"

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": REENTRY_LOT,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 50,
        "magic": SCALP_MAGIC,
        "comment": label,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }
    result = mt5.order_send(request)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        _last_reentry_time = time.time()
        log.info(f"  ↩ Re-entry: {dir_label} 0.01 @ {result.price:.2f} "
                 f"SL={sl} TP={tp} RR={rr:.1f} [{label}] #{result.order}")
        return True
    return False


def _mgr_loop():
    """Background thread: real-time BE + position monitoring + re-entry."""
    global _be_tracked, _known_tickets, _scalp_loss_times
    while not _mgr_stop.is_set():
        try:
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                _mgr_stop.wait(1)
                continue

            positions = mt5.positions_get(symbol=SYMBOL)

            # Separate: scalp-managed (magic=0 or SCALP_MAGIC) vs ICT (magic=MAGIC)
            all_tickets = {}
            scalp_tickets = {}
            if positions and len(positions) > 0:
                all_tickets = {p.ticket: p for p in positions}
                scalp_tickets = {p.ticket: p for p in positions
                                 if p.magic in (0, SCALP_MAGIC)}

            cur_scalp = set(scalp_tickets.keys())
            prev_scalp = set(_known_tickets.keys())

            # --- Detect closed SCALP positions → classify + re-entry ---
            closed = prev_scalp - cur_scalp
            for ticket in closed:
                old = _known_tickets[ticket]
                magic_label = "scalp" if old.magic == SCALP_MAGIC else "manual"

                # Classify outcome: compare close price vs entry
                if old.type == 0:  # BUY
                    est_pnl = tick.bid - old.price_open
                else:  # SELL
                    est_pnl = old.price_open - tick.ask
                if est_pnl > 0.5:
                    outcome = "WIN"
                elif est_pnl > -0.5:
                    outcome = "BE"
                else:
                    outcome = "LOSS"
                    _scalp_loss_times.append(time.time())

                log.info(f"  ✕ {magic_label} closed #{ticket} "
                         f"entry={old.price_open:.2f} [{old.comment}] → {outcome} "
                         f"(est {est_pnl:+.1f}pt)")
                # Re-entry only for scalp system positions
                if old.magic in (0, SCALP_MAGIC):
                    _do_reentry(tick, close_type=old.comment)

            # --- BE Management (ALL positions, including ICT) ---
            cur_all = set(all_tickets.keys())
            _be_tracked &= cur_all
            be_trigger = _adaptive_be_trigger()  # ATR-based dynamic trigger
            for ticket, p in all_tickets.items():
                if ticket in _be_tracked:
                    continue

                if p.type == 0:  # BUY
                    profit_pts = tick.bid - p.price_open
                else:  # SELL
                    profit_pts = p.price_open - tick.ask

                if profit_pts >= be_trigger:
                    # Spread-adjusted BE: offset SL to cover spread cost
                    spread = _get_spread_pts()
                    digits = mt5.symbol_info(SYMBOL).digits
                    if p.type == 0:  # BUY: SL at entry + spread (close at bid)
                        be_price = round(p.price_open + spread, digits)
                        if p.sl >= be_price:
                            _be_tracked.add(ticket)
                            continue
                    else:  # SELL: SL at entry - spread (close at ask)
                        be_price = round(p.price_open - spread, digits)
                        if p.sl > 0 and p.sl <= be_price:
                            _be_tracked.add(ticket)
                            continue

                    new_sl = be_price
                    if modify_position_sl(ticket, new_sl):
                        _be_tracked.add(ticket)
                        magic_label = "manual" if p.magic == 0 else f"m{p.magic}"
                        log.info(f"  ★ Auto-BE #{ticket} ({magic_label}) SL→{new_sl:.2f} "
                                 f"(spread={spread:.1f}, trigger={be_trigger:.1f}pt)")

            # --- Trailing Stop (all BE'd positions) ---
            # Only assess momentum once per cycle
            momentum = None
            for ticket, p in all_tickets.items():
                if ticket not in _be_tracked:
                    continue  # Not yet at BE, skip trailing

                # Check profit beyond BE
                if p.type == 0:
                    profit_pts = tick.bid - p.price_open
                else:
                    profit_pts = p.price_open - tick.ask

                trail_start = max(TRAIL_START_PTS, be_trigger * 1.5)
                if profit_pts < trail_start:
                    continue  # Not enough profit to start trailing

                # Lazy momentum calc (once per cycle)
                if momentum is None:
                    momentum = _assess_momentum()

                new_trail = _calc_trail_sl(p, tick, momentum)
                if new_trail is None:
                    continue

                # For BUY: new_trail must be above current SL
                # For SELL: new_trail must be below current SL
                if p.type == 0 and new_trail <= p.sl:
                    continue
                if p.type == 1 and (p.sl == 0 or new_trail >= p.sl):
                    continue

                # Minimum step to avoid spam
                step = abs(new_trail - p.sl)
                if step < TRAIL_MIN_STEP:
                    continue

                # Never trail below BE level (protect spread-adjusted BE)
                trail_spread = _get_spread_pts()
                if p.type == 0 and new_trail < p.price_open + trail_spread:
                    continue
                if p.type == 1 and new_trail > p.price_open - trail_spread:
                    continue

                prev_sl = p.sl
                if modify_position_sl(ticket, new_trail):
                    locked = new_trail - p.price_open if p.type == 0 \
                             else p.price_open - new_trail
                    magic_label = "scalp" if p.magic == SCALP_MAGIC \
                                  else ("ICT" if p.magic == MAGIC else "manual")
                    log.info(f"  ⤴ Trail #{ticket} ({magic_label}) "
                             f"SL {prev_sl:.2f}→{new_trail:.2f} "
                             f"[{momentum}] locked={locked:+.1f}pt")

            # Update snapshot (scalp system only — ICT positions not tracked here)
            _known_tickets = scalp_tickets

        except Exception as e:
            log.debug(f"Mgr thread error: {e}")

        _mgr_stop.wait(MGR_POLL_SEC)


def start_be_thread():
    """Start the real-time position manager thread."""
    global _mgr_thread
    _mgr_stop.clear()
    _mgr_thread = threading.Thread(target=_mgr_loop, daemon=True, name="PosManager")
    _mgr_thread.start()
    log.info(f"Position manager started (interval={MGR_POLL_SEC}s, "
             f"re-entry={'ON' if REENTRY_ENABLED else 'OFF'})")


def stop_be_thread():
    """Stop the position manager thread."""
    _mgr_stop.set()
    if _mgr_thread and _mgr_thread.is_alive():
        _mgr_thread.join(timeout=3)
    log.info("Position manager stopped")


# ============================================================
# Level File Output (for MQL5 Indicator)
# ============================================================

def _get_levels_file_path() -> str:
    """Get path to MQL5/Files/ict_levels_<symbol>.txt."""
    fname = f"ict_levels_{SYMBOL}.txt" if SYMBOL != "XAUUSDm" else "ict_levels.txt"
    info = mt5.terminal_info()
    if info and info.data_path:
        return os.path.join(info.data_path, "MQL5", "Files", fname)
    # Fallback
    return rf"C:\Users\chatg\AppData\Roaming\MetaQuotes\Terminal\53785E099C927DB68A545C249CDBCE06\MQL5\Files\{fname}"


def write_levels_file(tg: TradeGroup, direction: int = 0,
                      sw_high: float = 0, sw_low: float = 0):
    """
    Write current levels to file for MQL5 indicator to read.
    Called every loop iteration.
    """
    try:
        path = _get_levels_file_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)

        lines = []
        if tg.active:
            lines.append(f"STATUS=ACTIVE")
            lines.append(f"DIRECTION={tg.direction}")
            lines.append(f"FIB_TP={'1' if tg.use_fib_tp else '0'}")
            for se in tg.entries:
                lines.append(f"E{se.index+1}={se.ote_level:.3f}")
                if tg.use_fib_tp:
                    lines.append(f"E{se.index+1}_TP={se.tp:.3f}")
            lines.append(f"SL={tg.sl:.3f}")
            lines.append(f"TP1={tg.tp1:.3f}")
            lines.append(f"TP2={tg.tp2:.3f}")
            if tg.use_fib_tp and tg.tp3 > 0:
                lines.append(f"TP3={tg.tp3:.3f}")
            lines.append(f"TP1_DONE={'1' if tg.tp1_done else '0'}")
            # Include swing range for OTE zone drawing
            if tg.entries:
                e_levels = [se.ote_level for se in tg.entries]
                lines.append(f"SW_HIGH={max(e_levels) + 5:.3f}")
                lines.append(f"SW_LOW={min(e_levels) - 5:.3f}")
        else:
            lines.append(f"STATUS=NONE")
            lines.append(f"DIRECTION={direction}")
            if sw_high > 0 and sw_low > 0:
                lines.append(f"SW_HIGH={sw_high:.3f}")
                lines.append(f"SW_LOW={sw_low:.3f}")

        with open(path, "w", encoding="ascii") as f:
            f.write("\n".join(lines) + "\n")

    except Exception as e:
        log.debug(f"write_levels_file error: {e}")


# ============================================================
# Trade Group Operations
# ============================================================

def calc_ote_levels(sw_high: float, sw_low: float, direction: int) -> list:
    """Calculate 3 entry levels across OTE zone."""
    rng = sw_high - sw_low
    levels = []
    if direction > 0:  # BUY: discount zone
        for fib in FIB_LEVELS:
            levels.append(round(sw_high - rng * fib, 2))
    else:  # SELL: premium zone
        for fib in FIB_LEVELS:
            levels.append(round(sw_low + rng * fib, 2))
    return levels


def open_trade_group(signal: TradeSignal, tg: TradeGroup, lot_override: float = 0):
    """
    Create 3 split entries across OTE zone.
    Entries at or past current price → immediate market order.
    Others → stored as pending levels (monitored in manage loop).

    Fib TP mode: each sub-entry gets its own TP from signal.fib_tps:
      E1 (0.618) → TP = fib_tps[0] (1.0 = H1 swing extreme)
      E2 (0.702) → TP = fib_tps[1] (1.618 extension)
      E3 (0.786) → TP = fib_tps[2] (2.618 extension = runner)

    Legacy mode: all sub-entries share TP1 (BSL/SSL), TP2 (1.5x ext).

    Args:
        lot_override: If >0, use this lot instead of LOT_PER_SPLIT (for loss reduction).
    """
    ote_levels = calc_ote_levels(signal.sw_high, signal.sw_low, signal.direction)

    # Determine TP mode (CRT or Fib Extension use fib_tps list)
    fib_mode = bool((USE_FIB_TP or USE_CRT_TP) and signal.fib_tps and len(signal.fib_tps) == 3)

    if fib_mode:
        # Per-entry TPs: CRT (SSL→CRT→Ext) or Fib Extension (1.0→1.618→2.618)
        tp1 = signal.fib_tps[0]   # CRT: SSL/BSL nearest | Fib: 1.0 swing extreme
        tp2 = signal.fib_tps[1]   # CRT: Daily CRT       | Fib: 1.618 extension
        tp3 = signal.fib_tps[2]   # CRT: Extension       | Fib: 2.618 runner
    else:
        # Legacy: BSL/SSL TP1, TP2 as 1.5× extension
        tp1 = signal.tp
        if signal.tp2 and signal.tp2 != 0.0:
            tp2 = signal.tp2
        elif signal.direction > 0:
            orig_dist = signal.tp - signal.entry
            tp2 = signal.tp + orig_dist * 0.5
        else:
            orig_dist = signal.entry - signal.tp
            tp2 = signal.tp - orig_dist * 0.5
        tp3 = 0.0

    tg.active = True
    tg.direction = signal.direction
    tg.tp1 = tp1
    tg.tp2 = tp2
    tg.tp3 = tp3
    tg.sl = signal.sl
    tg.open_time = datetime.now()
    tg.tp1_done = False
    tg.entries = []
    tg.lot_size = lot_override if lot_override > 0 else LOT_PER_SPLIT
    tg.use_fib_tp = fib_mode

    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        log.error("Cannot get tick for trade group")
        tg.reset()
        return

    current_price = tick.ask if signal.direction > 0 else tick.bid

    log.info(f"{'='*60}")
    tp_label = "CRT" if USE_CRT_TP else ("Fib TP" if USE_FIB_TP else "BSL/SSL")
    if fib_mode:
        log.info(f"TRADE GROUP [{tp_label}]: {'BUY' if signal.direction > 0 else 'SELL'} "
                 f"SL={signal.sl:.2f}")
        log.info(f"  Fib TPs: TP1={tp1:.2f} (1.0) | TP2={tp2:.2f} (1.618) | TP3={tp3:.2f} (2.618)")
    else:
        log.info(f"TRADE GROUP: {'BUY' if signal.direction > 0 else 'SELL'} "
                 f"TP1={tp1:.2f} TP2={tp2:.2f} SL={signal.sl:.2f}")
    effective_lot = lot_override if lot_override > 0 else LOT_PER_SPLIT
    log.info(f"  OTE levels: {[f'{l:.2f}' for l in ote_levels]}")
    if lot_override > 0:
        log.info(f"  ⚠ Reduced lot: {effective_lot:.3f} (normal: {LOT_PER_SPLIT:.3f})")
    log.info(f"  Reason: {signal.reason}")

    # Per-entry TP assignment
    per_entry_tps = [tp1, tp2, tp3] if fib_mode else [tp1, tp1, tp1]

    for idx, level in enumerate(ote_levels):
        entry_tp = per_entry_tps[idx] if idx < len(per_entry_tps) else tp1
        se = SubEntry(index=idx, ote_level=level, tp=entry_tp)

        # Check if level is already at/past current price → fill immediately
        should_fill = False
        if signal.direction > 0:  # BUY: fill if price <= level
            should_fill = current_price <= level + 0.5  # Small tolerance
        else:  # SELL: fill if price >= level - tolerance
            should_fill = current_price >= level - 0.5

        if should_fill:
            comment = f"ICT_E{idx+1}"
            # In Fib mode: set server-side TP per entry
            server_tp = entry_tp if fib_mode else 0.0
            ticket = send_market_order(signal.direction, signal.sl, comment,
                                       lot=effective_lot, tp=server_tp)
            if ticket > 0:
                se.filled = True
                se.ticket = ticket
                se.fill_price = current_price
                if fib_mode:
                    log.info(f"  E{idx+1} FILLED → TP={entry_tp:.2f}")
            else:
                log.warning(f"  E{idx+1} market order failed, keeping as pending")
        else:
            log.info(f"  E{idx+1} pending @ {level:.2f} → TP={entry_tp:.2f}")

        tg.entries.append(se)


def check_pending_fills(tg: TradeGroup):
    """Check if price has reached any pending entry levels → send market order."""
    if not tg.active:
        return

    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        return

    for se in tg.pending():
        should_fill = False

        if tg.direction > 0:  # BUY: fills when price drops to level
            current = tick.ask
            should_fill = current <= se.ote_level + 0.3
        else:  # SELL: fills when price rises to level
            current = tick.bid
            should_fill = current >= se.ote_level - 0.3

        if should_fill:
            comment = f"ICT_E{se.index+1}"
            # Fib mode: set server-side TP per entry
            server_tp = se.tp if tg.use_fib_tp else 0.0
            ticket = send_market_order(tg.direction, tg.sl, comment,
                                       lot=tg.lot_size, tp=server_tp)
            if ticket > 0:
                se.filled = True
                se.ticket = ticket
                se.fill_price = current
                tp_info = f" → TP={se.tp:.2f}" if tg.use_fib_tp else ""
                log.info(f"  E{se.index+1} FILLED @ {current:.2f} "
                         f"(target was {se.ote_level:.2f}){tp_info}")

    # Timeout: cancel pending entries after 2 hours
    if tg.open_time:
        elapsed = (datetime.now() - tg.open_time).total_seconds()
        if elapsed > PENDING_TIMEOUT_SECS:
            for se in tg.pending():
                se.closed = True
                log.info(f"  E{se.index+1} pending CANCELLED (timeout)")


def manage_trade_group(tg: TradeGroup):
    """
    Manage open positions within the trade group.

    Fib TP mode:
      - Each sub-entry has server-side TP (set at open) → closes automatically
      - BE management still applies (SL → entry after profit trigger)
      - Detect closures (server TP hit or SL hit) and log them

    Legacy mode:
      1. Aggressive BE: +0.5pt → SL to entry
      2. TP1: close 2 of 3 filled positions
      3. TP2: close remaining with server-side TP
    """
    if not tg.active:
        return

    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        return

    filled_open = tg.filled_open()
    if not filled_open:
        return

    # --- Step 1: Aggressive BE (both modes) ---
    for se in filled_open:
        if se.be_moved:
            continue

        if tg.direction > 0:  # BUY
            profit_pts = tick.bid - se.fill_price
        else:  # SELL
            profit_pts = se.fill_price - tick.ask

        if profit_pts >= _adaptive_be_trigger():
            # Spread-adjusted BE: cover spread cost on close
            spread = _get_spread_pts()
            digits = mt5.symbol_info(SYMBOL).digits
            if tg.direction > 0:  # BUY
                new_sl = round(se.fill_price + spread, digits)
            else:  # SELL
                new_sl = round(se.fill_price - spread, digits)
            if modify_position_sl(se.ticket, new_sl):
                se.be_moved = True
                log.info(f"  ★ E{se.index+1} #{se.ticket} SL→BE ({new_sl:.2f} spread={spread:.1f})")

    # --- Step 2: Check for position closures (SL or server-side TP hit) ---
    current_tickets = set(p.ticket for p in get_positions())
    for se in filled_open:
        if se.ticket not in current_tickets:
            se.closed = True
            if tg.use_fib_tp:
                # Fib mode: determine if closed by TP or SL
                if se.be_moved:
                    # Could be TP hit or BE hit — check price vs TP
                    if tg.direction > 0:
                        likely_tp = tick.bid >= se.tp * 0.999  # Near or past TP
                    else:
                        likely_tp = tick.ask <= se.tp * 1.001
                    if likely_tp:
                        log.info(f"  ★★ E{se.index+1} #{se.ticket} TP HIT @ ~{se.tp:.2f}")
                    else:
                        log.info(f"  E{se.index+1} #{se.ticket} closed (BE)")
                else:
                    log.info(f"  E{se.index+1} #{se.ticket} closed (SL)")
            else:
                # Legacy mode
                if se.be_moved:
                    log.info(f"  E{se.index+1} #{se.ticket} closed (SL2=BE)")
                else:
                    log.info(f"  E{se.index+1} #{se.ticket} closed (SL)")

    # Refresh open list after closure check
    filled_open = tg.filled_open()
    if not filled_open:
        return

    # --- Step 3: TP management ---
    if tg.use_fib_tp:
        # Fib TP mode: server-side TPs handle closures automatically.
        # After any TP hit, cancel remaining pending entries.
        filled_closed = [e for e in tg.entries if e.filled and e.closed]
        if filled_closed:
            for se in tg.pending():
                se.closed = True
    else:
        # Legacy mode: TP1 close 2/3, TP2 on remaining
        if not tg.tp1_done:
            tp1_reached = False
            if tg.direction > 0:
                tp1_reached = tick.bid >= tg.tp1
            else:
                tp1_reached = tick.ask <= tg.tp1

            if tp1_reached and len(filled_open) > 0:
                log.info(f"  ★★ TP1 HIT @ {tick.bid if tg.direction > 0 else tick.ask:.2f} "
                         f"(target {tg.tp1:.2f})")

                # Sort: close worst entries first, keep best for TP2
                if tg.direction > 0:
                    # BUY: worst = highest fill price → close those
                    sorted_entries = sorted(filled_open, key=lambda e: -e.fill_price)
                else:
                    # SELL: worst = lowest fill price → close those
                    sorted_entries = sorted(filled_open, key=lambda e: e.fill_price)

                # Close up to TP1_CLOSE_COUNT entries
                close_count = min(TP1_CLOSE_COUNT, len(sorted_entries))

                for se in sorted_entries[:close_count]:
                    if close_position(se.ticket):
                        se.closed = True
                        log.info(f"    TP1 closed E{se.index+1} #{se.ticket}")

                # Set TP2 on remaining positions (server-side for safety)
                remaining = [se for se in sorted_entries[close_count:] if not se.closed]
                for se in remaining:
                    new_sl = se.fill_price  # Exact entry = ±0
                    if modify_position_sl_tp(se.ticket, new_sl, tg.tp2):
                        log.info(f"    E{se.index+1} → TP2={tg.tp2:.2f} SL=BE({new_sl:.2f})")

                tg.tp1_done = True

                # Also cancel any remaining pending entries
                for se in tg.pending():
                    se.closed = True


def cancel_all_pending(tg: TradeGroup):
    """Cancel all unfilled pending entries."""
    for se in tg.pending():
        se.closed = True


# ============================================================
# Main Bot Loop
# ============================================================

def run_bot():
    """Main bot loop."""
    if not init_mt5():
        return

    # Session label
    if SESSION_START_JST == 0 and SESSION_END_JST == 0:
        session_label = "ALL (24h)"
    else:
        session_label = f"JST {SESSION_START_JST:02d}:00-{SESSION_END_JST:02d}:00"
        # Find matching preset name
        for name, (s, e) in SESSION_PRESETS.items():
            if s == SESSION_START_JST and e == SESSION_END_JST:
                session_label += f" ({name})"
                break

    log.info("=" * 60)
    if USE_WEINKYA:
        tp_mode = "CRT (SSL/BSL → Daily CRT → Extension)"
        ver = "v4-weinkya"
        features = "CRT-TP | 200EMA | M15-Boost | Breaker OB | Confluence Required"
    elif USE_FIB_TP:
        tp_mode = "Fib Extension (1.0/1.618/2.618)"
        ver = "v3-FibTP"
        features = "Fib Extension TPs"
    else:
        tp_mode = "BSL/SSL (legacy)"
        ver = "v2.1"
        features = "Legacy mode"
    log.info(f"ICT Weinkya Bot {ver} — OTE 3-Split + {tp_mode}")
    log.info(f"Symbol: {SYMBOL} | Lot/split: {LOT_PER_SPLIT} x {NUM_SPLITS}")
    log.info(f"Features: {features}")
    log.info(f"OTE Fibs: {FIB_LEVELS} | BE trigger: {BE_TRIGGER_PTS}pt")
    if USE_WEINKYA:
        log.info(f"TP: CRT per-entry (E1→SSL/BSL, E2→DailyCRT, E3→Extension)")
    elif USE_FIB_TP:
        log.info(f"TP: Fib Extension per-entry (E1→1.0, E2→1.618, E3→2.618 from H1 swing)")
    else:
        log.info(f"TP1: close {TP1_CLOSE_COUNT}/{NUM_SPLITS}, TP2: 1.5x extension")
    log.info(f"Session: {session_label}")
    log.info(f"Upper: H1 | Mid: M5 | Entry: M1 | RR>={MIN_RR}")
    log.info("=" * 60)

    last_upper_bar = None
    last_entry_bar = None
    trade_count = 0
    last_loss_time = None
    consec_losses = 0

    tg = TradeGroup()

    # Recovery: check for existing positions
    existing = get_positions()
    if existing:
        log.info(f"Found {len(existing)} existing position(s) — manual management needed")

    # Start real-time BE monitoring thread (0.3s interval, all positions)
    start_be_thread()

    try:
        while True:
            upper_df = get_ohlc(UPPER_TF)
            mid_df = get_ohlc(MID_TF, count=200)  # M5: ~16 hours of data
            entry_df = get_ohlc(ENTRY_TF)
            d1_df = get_ohlc(D1_TF, count=10) if USE_CRT_TP else None

            if upper_df is None or entry_df is None:
                log.warning("Failed to get OHLC data, retrying...")
                time.sleep(CHECK_INTERVAL)
                continue

            # Write levels file for MQL5 indicator (always, even during break)
            write_levels_file(tg)

            # Skip during daily break
            if is_break_time():
                log.debug("Break time (5:55-7:10 JST) — skipping")
                time.sleep(30)
                continue

            upper_bar = upper_df.iloc[-1]["time"]
            entry_bar = entry_df.iloc[-1]["time"]

            # --- Manage active trade group ---
            if tg.active:
                check_pending_fills(tg)
                manage_trade_group(tg)

                # Check if trade group is complete
                if tg.all_done():
                    # Determine outcome
                    any_sl_full = any(not e.be_moved for e in tg.entries
                                     if e.filled and e.closed)

                    if tg.use_fib_tp:
                        # Fib TP mode: any entry that reached TP = win
                        # (server-side TP hit → position closed with profit)
                        any_tp_hit = any(
                            e.be_moved and e.closed
                            for e in tg.entries if e.filled
                        )
                        if any_tp_hit and not any_sl_full:
                            log.info("Trade group COMPLETE (Fib TP hit)")
                            if consec_losses > 0:
                                log.info(f"  ✓ Win resets consec_losses ({consec_losses} → 0)")
                            consec_losses = 0
                            last_loss_time = None
                        elif any_sl_full:
                            consec_losses += 1
                            last_loss_time = datetime.now()
                            log.info(f"Trade group COMPLETE (SL hit) — consec_losses={consec_losses}")
                            if consec_losses >= LOT_REDUCE_AFTER:
                                log.warning(f"  ⚠ Lot reduced to {LOT_PER_SPLIT * LOT_REDUCE_FACTOR:.3f} "
                                            f"after {consec_losses} consecutive losses")
                        else:
                            log.info("Trade group COMPLETE (all BE)")
                    else:
                        # Legacy mode
                        if tg.tp1_done:
                            log.info("Trade group COMPLETE (TP1+ hit)")
                            if consec_losses > 0:
                                log.info(f"  ✓ Win resets consec_losses ({consec_losses} → 0)")
                            consec_losses = 0
                            last_loss_time = None
                        elif any_sl_full:
                            consec_losses += 1
                            last_loss_time = datetime.now()
                            log.info(f"Trade group COMPLETE (SL hit) — consec_losses={consec_losses}")
                            if consec_losses >= LOT_REDUCE_AFTER:
                                log.warning(f"  ⚠ Lot reduced to {LOT_PER_SPLIT * LOT_REDUCE_FACTOR:.3f} "
                                            f"after {consec_losses} consecutive losses")
                        else:
                            log.info("Trade group COMPLETE (all BE)")
                            # BE doesn't count as win or loss — don't reset

                    tg.reset()

                # If all filled entries got SL'd but there are still pending,
                # cancel the pending ones
                filled_open = tg.filled_open()
                filled_closed = [e for e in tg.entries if e.filled and e.closed]
                if tg.active and len(filled_open) == 0 and len(filled_closed) > 0:
                    cancel_all_pending(tg)
                    tg.reset()
                    log.info("Trade group RESET (all fills closed)")

            # --- Signal generation (only on new M1 bar, no active group) ---
            if entry_bar != last_entry_bar:
                last_entry_bar = entry_bar

                if upper_bar != last_upper_bar:
                    last_upper_bar = upper_bar
                    # Do NOT reset consec_losses on H1 bar change.
                    # weinkya: losing streaks persist across bars during trend reversals.
                    # Reset only happens on a winning trade (TP1+ hit).
                    log.debug(f"New H1 bar: {upper_bar}")

                # Cooldown
                if last_loss_time:
                    elapsed = (datetime.now() - last_loss_time).total_seconds()
                    if elapsed < COOLDOWN_MINUTES * 60:
                        time.sleep(CHECK_INTERVAL)
                        continue

                # Max consecutive loss limit
                if consec_losses >= MAX_CONSEC_LOSS:
                    time.sleep(CHECK_INTERVAL)
                    continue

                # Session filter: only generate new signals during active session
                if not is_session_active():
                    time.sleep(CHECK_INTERVAL)
                    continue

                # Only open new trade group if none active
                if not tg.active and count_positions() == 0:
                    signal = generate_signal(
                        upper_df=upper_df,
                        entry_df=entry_df,
                        swing_period=SWING_PERIOD,
                        sl_buffer=SL_BUFFER,
                        max_sl=MAX_SL,
                        min_rr=MIN_RR,
                        candle_ratio=CANDLE_RATIO,
                        require_ote=REQUIRE_OTE,
                        require_mss=REQUIRE_MSS,
                        mid_df=mid_df,
                        require_mid_tf=True,
                        # v3 Phase flags
                        use_confluence_score=True,   # Phase 1+4
                        use_fvg_atr_filter=True,     # Phase 3
                        fvg_min_body_atr=1.0,
                        use_sharp_cooldown=True,      # Phase 5
                        sharp_cd_atr_mult=3.0,
                        sharp_cd_lookback=10,
                        # TP mode
                        use_fib_tp=USE_FIB_TP,
                        # v4 weinkya features
                        d1_df=d1_df,
                        use_crt_tp=USE_CRT_TP,
                        use_ema200=USE_EMA200,
                        use_m15_confirm=USE_M15_CONFIRM,
                    )

                    if signal and signal.sw_high > 0 and signal.sw_low > 0:
                        log.info(f"SIGNAL: {signal.reason}")
                        # Lot reduction after consecutive losses
                        reduced_lot = 0  # 0 = use default LOT_PER_SPLIT
                        if consec_losses >= LOT_REDUCE_AFTER:
                            reduced_lot = round(LOT_PER_SPLIT * LOT_REDUCE_FACTOR, 2)
                            # Ensure minimum lot (0.01)
                            reduced_lot = max(0.01, reduced_lot)
                            log.info(f"  ⚠ Consecutive losses={consec_losses}: "
                                     f"lot reduced {LOT_PER_SPLIT} → {reduced_lot}")
                        open_trade_group(signal, tg, lot_override=reduced_lot)
                        if tg.active:
                            trade_count += 1

            # Status logging
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick:
                pos_count = count_positions()
                filled_count = len(tg.filled_open()) if tg.active else 0
                pending_count = len(tg.pending()) if tg.active else 0
                state = ""
                if tg.active:
                    state = f"F:{filled_count} P:{pending_count}"
                    if tg.tp1_done:
                        state += " TP1✓"

                if datetime.now().second % 30 == 0:
                    log.debug(
                        f"Price:{tick.bid:.2f} | "
                        f"Pos:{pos_count} | "
                        f"Groups:{trade_count} CL:{consec_losses} "
                        f"{state}"
                    )

            time.sleep(CHECK_INTERVAL)

    except KeyboardInterrupt:
        log.info("Bot stopped by user (Ctrl+C)")
    finally:
        stop_be_thread()
        log.info(f"Final stats: Trade groups={trade_count}")
        mt5.shutdown()
        log.info("MT5 disconnected")


if __name__ == "__main__":
    run_bot()
