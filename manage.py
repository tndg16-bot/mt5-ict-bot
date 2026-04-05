"""
ICT Bot Position Manager
  [1] SL → 建値 (利益ポジション)
  [2] ±0 決済 (スプレッド加味)
  [S] ポジション再表示
  [Q] 終了
"""

import MetaTrader5 as mt5
import sys

SYMBOL = "XAUUSDm"
MAGIC = 20260401


def init():
    if not mt5.initialize():
        print(f"MT5 init failed: {mt5.last_error()}")
        sys.exit(1)
    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        print(f"Symbol {SYMBOL} not found")
        sys.exit(1)
    print(f"MT5 connected | {SYMBOL} | Spread: {sym.spread}")


def get_positions():
    positions = mt5.positions_get(symbol=SYMBOL)
    if positions is None:
        return []
    return [p for p in positions if p.magic == MAGIC]


def get_spread():
    tick = mt5.symbol_info_tick(SYMBOL)
    return tick.ask - tick.bid if tick else 0


def show_positions():
    positions = get_positions()
    tick = mt5.symbol_info_tick(SYMBOL)
    if not tick:
        print("Tick data unavailable")
        return positions

    spread = tick.ask - tick.bid
    digits = mt5.symbol_info(SYMBOL).digits

    print(f"\n{'='*72}")
    print(f"  Bid: {tick.bid:.{digits}f}  Ask: {tick.ask:.{digits}f}  Spread: {spread:.{digits}f}")
    print(f"{'='*72}")

    if not positions:
        print("  No open positions.")
        return positions

    print(f"  {'Ticket':>10} {'Type':>5} {'Lot':>5} {'Entry':>10} {'SL':>10} {'TP':>10} {'PnL':>8}")
    print(f"  {'-'*66}")

    total_pnl = 0
    for p in positions:
        typ = "BUY" if p.type == 0 else "SELL"
        print(
            f"  {p.ticket:>10} {typ:>5} {p.volume:>5.2f} "
            f"{p.price_open:>10.{digits}f} {p.sl:>10.{digits}f} {p.tp:>10.{digits}f} "
            f"{'+'if p.profit>=0 else ''}{p.profit:>7.2f}"
        )
        total_pnl += p.profit

    print(f"  {'-'*66}")
    print(f"  Total PnL: {'+'if total_pnl>=0 else ''}{total_pnl:.2f}")
    return positions


def move_sl_to_breakeven():
    """[1] 利益ポジションのSLを建値に移動"""
    positions = get_positions()
    if not positions:
        print("  No positions to update.")
        return

    digits = mt5.symbol_info(SYMBOL).digits
    spread = get_spread()
    count = 0

    for p in positions:
        if p.profit <= 0:
            print(f"  -- #{p.ticket} skip (PnL: {p.profit:.2f} <= 0)")
            continue

        # SL = entry price (breakeven)
        new_sl = p.price_open

        # Don't move SL in wrong direction
        if p.type == 0:  # BUY
            if p.sl != 0 and p.sl >= new_sl:
                print(f"  -- #{p.ticket} skip (SL already at/above entry)")
                continue
        else:  # SELL
            if p.sl != 0 and p.sl <= new_sl:
                print(f"  -- #{p.ticket} skip (SL already at/below entry)")
                continue

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": p.ticket,
            "symbol": SYMBOL,
            "sl": round(new_sl, digits),
            "tp": p.tp,
        }

        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            typ = "BUY" if p.type == 0 else "SELL"
            print(f"  OK #{p.ticket} {typ} SL -> {new_sl:.{digits}f} (entry)")
            count += 1
        else:
            comment = result.comment if result else "None"
            print(f"  NG #{p.ticket} failed: {comment}")

    print(f"\n  {count}/{len(positions)} updated.")


def close_at_breakeven():
    """[2] ±0 付近のポジションを決済 (スプレッド加味)"""
    positions = get_positions()
    if not positions:
        print("  No positions to close.")
        return

    tick = mt5.symbol_info_tick(SYMBOL)
    digits = mt5.symbol_info(SYMBOL).digits
    spread = tick.ask - tick.bid

    # "±0" = within 2x spread of entry
    threshold = spread * 2.0

    candidates = []
    for p in positions:
        current = tick.bid if p.type == 0 else tick.ask
        diff = (current - p.price_open) if p.type == 0 else (p.price_open - current)

        if abs(diff) <= threshold:
            candidates.append((p, diff))

    if not candidates:
        print(f"  No positions near breakeven (threshold: {threshold:.{digits}f})")
        print(f"  Current positions:")
        for p in positions:
            current = tick.bid if p.type == 0 else tick.ask
            diff = (current - p.price_open) if p.type == 0 else (p.price_open - current)
            print(f"    #{p.ticket} diff: {diff:+.{digits}f} (threshold: {threshold:.{digits}f})")
        return

    print(f"\n  Closing {len(candidates)} position(s) near ±0:")
    count = 0

    for p, diff in candidates:
        close_type = mt5.ORDER_TYPE_SELL if p.type == 0 else mt5.ORDER_TYPE_BUY
        close_price = tick.bid if p.type == 0 else tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": p.ticket,
            "symbol": SYMBOL,
            "volume": p.volume,
            "type": close_type,
            "price": close_price,
            "deviation": 30,
            "magic": MAGIC,
            "comment": "BE close",
        }

        # Filling mode
        filling = mt5.symbol_info(SYMBOL).filling_mode
        if filling & 2:
            request["type_filling"] = mt5.ORDER_FILLING_IOC
        elif filling & 1:
            request["type_filling"] = mt5.ORDER_FILLING_FOK

        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            typ = "BUY" if p.type == 0 else "SELL"
            print(f"  OK #{p.ticket} {typ} closed @ {close_price:.{digits}f} (diff: {diff:+.{digits}f})")
            count += 1
        else:
            comment = result.comment if result else "None"
            print(f"  NG #{p.ticket} failed: {comment}")

    print(f"\n  {count}/{len(candidates)} closed.")


def main():
    init()

    while True:
        show_positions()
        print(f"\n  [1] SL -> 建値 (利益ポジ)  [2] ±0 決済  [S] 再表示  [Q] 終了")
        try:
            choice = input("  > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "1":
            move_sl_to_breakeven()
        elif choice == "2":
            close_at_breakeven()
        elif choice == "s":
            continue
        elif choice in ("q", "quit"):
            break
        else:
            print("  1/2/S/Q を入力してください")

    mt5.shutdown()
    print("Disconnected.")


if __name__ == "__main__":
    main()
