"""
ICT Bot Daily Report Generator v1.0
MT5口座の実績データから日次レポートを生成し、Obsidian日報に追記する。

Usage:
  python report_bot.py                    # 今日のレポート生成
  python report_bot.py --date 2026-04-01  # 指定日のレポート
  python report_bot.py --days 7           # 直近7日分を一括生成

Schedule (Windows Task Scheduler):
  schtasks /create /tn "MT5 Daily Report" /tr "python C:\\Users\\chatg\\workspace\\mt5-ict-bot\\report_bot.py" /sc daily /st 07:30 /f
"""

import MetaTrader5 as mt5
import pandas as pd
import os
import sys
import argparse
import logging
from datetime import datetime, timedelta, timezone
from collections import defaultdict

# --- Config ---
SYMBOL = "XAUUSDm"
MAGIC = 20260401
JST = timezone(timedelta(hours=9))

OBSIDIAN_VAULT = r"C:\Users\chatg\Obsidian Vault"
DAILY_NOTES_DIR = os.path.join(OBSIDIAN_VAULT, "Daily Notes")

# Session definitions (UTC hours -> JST session name)
SESSIONS = {
    "Tokyo":     (0, 7),     # UTC 00-07 = JST 09:00-16:00
    "London":    (7, 13),    # UTC 07-13 = JST 16:00-22:00
    "London-NY": (13, 16),   # UTC 13-16 = JST 22:00-01:00
    "NY":        (16, 22),   # UTC 16-22 = JST 01:00-07:00
    "Off-hours": (22, 24),   # UTC 22-24 = JST 07:00-09:00
}

# Backtest baselines (from 50-day backtest, london session filter)
BACKTEST = {
    "all":    {"pf": 2.21, "be_rate": 89, "groups_per_day": 7.7, "dd_pct": -19.5},
    "london": {"pf": 2.88, "be_rate": 89, "groups_per_day": 3.0, "dd_pct": -9.4},
}

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("Report")


# ============================================================
# MT5 Data Fetching
# ============================================================

def init_mt5() -> bool:
    if not mt5.initialize():
        log.error(f"MT5 init failed: {mt5.last_error()}")
        return False
    return True


def fetch_deals(date_from: datetime, date_to: datetime) -> pd.DataFrame:
    """Fetch closed deals (DEAL_ENTRY_OUT) for our bot from MT5."""
    deals = mt5.history_deals_get(date_from, date_to)
    if deals is None or len(deals) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(list(deals), columns=deals[0]._asdict().keys())

    # Filter: our bot's trades only
    df = df[df["magic"] == MAGIC].copy()

    # Filter: closing deals only (entry==1 = DEAL_ENTRY_OUT)
    # These have the actual P&L
    df = df[df["entry"] == 1].copy()

    if df.empty:
        return df

    # Convert time
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df["time_jst"] = df["time"].dt.tz_convert(JST)

    # Net P&L including commission and swap
    df["net_pnl"] = df["profit"] + df["commission"] + df["swap"]

    # Classify result from comment
    df["result"] = df["comment"].apply(classify_result)

    return df


def classify_result(comment: str) -> str:
    """Classify deal result from MT5 comment field."""
    c = str(comment).lower()
    if "tp" in c or "take profit" in c:
        return "TP"
    if "sl" in c or "stop loss" in c:
        return "SL"
    if "ict close" in c:
        return "TP"  # Manual close at TP by bot
    return "OTHER"


def fetch_account_info() -> dict:
    """Get current account state."""
    info = mt5.account_info()
    if info is None:
        return {}
    d = {}
    for attr in ["balance", "equity", "margin", "profit"]:
        d[attr] = getattr(info, attr, 0)
    return d


def fetch_open_positions() -> list:
    """Get currently open positions by our bot."""
    positions = mt5.positions_get(symbol=SYMBOL)
    if positions is None:
        return []
    return [p for p in positions if p.magic == MAGIC]


def get_session(utc_hour: int) -> str:
    """Map UTC hour to session name."""
    for name, (start, end) in SESSIONS.items():
        if start < end:
            if start <= utc_hour < end:
                return name
        else:  # overnight
            if utc_hour >= start or utc_hour < end:
                return name
    return "Off-hours"


# ============================================================
# Metric Calculations
# ============================================================

def calc_metrics(df: pd.DataFrame) -> dict:
    """Calculate performance metrics from deals DataFrame."""
    if df.empty:
        return {
            "total_pnl": 0, "gross_profit": 0, "gross_loss": 0,
            "pf": 0, "trades": 0, "wins": 0, "losses": 0, "be": 0,
            "win_rate": 0, "be_rate": 0, "avg_win": 0, "avg_loss": 0,
            "max_dd": 0, "best_trade": 0, "worst_trade": 0,
        }

    total_pnl = df["net_pnl"].sum()
    wins = df[df["net_pnl"] > 0.01]
    losses = df[df["net_pnl"] < -0.01]
    be = df[df["net_pnl"].abs() <= 0.01]

    gross_profit = wins["net_pnl"].sum() if len(wins) > 0 else 0
    gross_loss = abs(losses["net_pnl"].sum()) if len(losses) > 0 else 0
    pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    # Drawdown
    cum_pnl = df["net_pnl"].cumsum()
    peak = cum_pnl.expanding().max()
    dd = cum_pnl - peak
    max_dd = dd.min() if len(dd) > 0 else 0

    # BE rate (among SL events)
    sl_events = len(losses) + len(be)
    be_rate = len(be) / sl_events * 100 if sl_events > 0 else 0

    return {
        "total_pnl": round(total_pnl, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "pf": round(pf, 2) if pf != float("inf") else "inf",
        "trades": len(df),
        "wins": len(wins),
        "losses": len(losses),
        "be": len(be),
        "win_rate": round(len(wins) / len(df) * 100, 1) if len(df) > 0 else 0,
        "be_rate": round(be_rate, 1),
        "avg_win": round(wins["net_pnl"].mean(), 2) if len(wins) > 0 else 0,
        "avg_loss": round(losses["net_pnl"].mean(), 2) if len(losses) > 0 else 0,
        "max_dd": round(max_dd, 2),
        "best_trade": round(df["net_pnl"].max(), 2) if len(df) > 0 else 0,
        "worst_trade": round(df["net_pnl"].min(), 2) if len(df) > 0 else 0,
    }


def calc_session_metrics(df: pd.DataFrame) -> dict:
    """Calculate per-session metrics."""
    results = {}
    if df.empty:
        return results

    df = df.copy()
    df["session"] = df["time"].dt.hour.apply(get_session)

    for session_name in ["Tokyo", "London", "London-NY", "NY"]:
        sdf = df[df["session"] == session_name]
        m = calc_metrics(sdf)
        m["session"] = session_name
        results[session_name] = m

    return results


def calc_trade_groups(df: pd.DataFrame) -> int:
    """Estimate number of trade groups from deals.
    A trade group is ~3 deals within a short time window."""
    if df.empty:
        return 0

    # Group by 5-minute windows to estimate trade groups
    df = df.copy()
    df["group_key"] = df["time"].dt.floor("5min")
    return df["group_key"].nunique()


# ============================================================
# Report Generation
# ============================================================

def generate_report(
    date: datetime,
    today_df: pd.DataFrame,
    week_df: pd.DataFrame,
    month_df: pd.DataFrame,
    all_df: pd.DataFrame,
    account: dict,
    open_positions: list,
) -> str:
    """Generate markdown trading report section."""

    today_m = calc_metrics(today_df)
    week_m = calc_metrics(week_df)
    month_m = calc_metrics(month_df)
    all_m = calc_metrics(all_df)

    today_sessions = calc_session_metrics(today_df)
    all_sessions = calc_session_metrics(all_df)

    today_groups = calc_trade_groups(today_df)
    all_groups = calc_trade_groups(all_df)

    # Operating days
    if not all_df.empty:
        first_day = all_df["time_jst"].min().date()
        last_day = all_df["time_jst"].max().date()
        op_days = max((last_day - first_day).days, 1)
    else:
        op_days = 1

    lines = []
    lines.append("")
    lines.append(f"## Trading Report")
    lines.append("")
    lines.append(f"> Auto-generated by `report_bot.py` at {datetime.now(JST).strftime('%H:%M JST')}")
    lines.append("")

    # --- Account Summary ---
    balance = account.get("balance", 0)
    equity = account.get("equity", 0)
    open_count = len(open_positions)
    open_pnl = account.get("profit", 0)

    lines.append("### Account")
    lines.append("")
    lines.append(f"| Balance | Equity | Open Pos | Unrealized P&L |")
    lines.append(f"|---------|--------|----------|----------------|")
    lines.append(f"| ${balance:,.2f} | ${equity:,.2f} | {open_count} | ${open_pnl:+,.2f} |")
    lines.append("")

    # --- Performance Table ---
    lines.append("### Performance")
    lines.append("")
    lines.append(f"| Metric | Today | This Week | This Month | All-Time |")
    lines.append(f"|--------|------:|----------:|-----------:|---------:|")
    lines.append(f"| P&L | ${today_m['total_pnl']:+.2f} | ${week_m['total_pnl']:+.2f} | ${month_m['total_pnl']:+.2f} | ${all_m['total_pnl']:+.2f} |")
    lines.append(f"| PF | {today_m['pf']} | {week_m['pf']} | {month_m['pf']} | {all_m['pf']} |")
    lines.append(f"| Trades | {today_m['trades']} | {week_m['trades']} | {month_m['trades']} | {all_m['trades']} |")
    lines.append(f"| Win/Loss/BE | {today_m['wins']}/{today_m['losses']}/{today_m['be']} | {week_m['wins']}/{week_m['losses']}/{week_m['be']} | {month_m['wins']}/{month_m['losses']}/{month_m['be']} | {all_m['wins']}/{all_m['losses']}/{all_m['be']} |")
    lines.append(f"| BE Rate | {today_m['be_rate']}% | {week_m['be_rate']}% | {month_m['be_rate']}% | {all_m['be_rate']}% |")
    lines.append(f"| Max DD | ${today_m['max_dd']:.2f} | ${week_m['max_dd']:.2f} | ${month_m['max_dd']:.2f} | ${all_m['max_dd']:.2f} |")
    lines.append("")

    # --- Session Performance ---
    lines.append("### Session Performance (All-Time)")
    lines.append("")
    lines.append(f"| Session | JST | Trades | P&L | PF | Win% |")
    lines.append(f"|---------|-----|-------:|----:|---:|-----:|")
    for sname in ["Tokyo", "London", "London-NY", "NY"]:
        jst_times = {"Tokyo": "09-16", "London": "16-22", "London-NY": "22-01", "NY": "01-07"}
        sm = all_sessions.get(sname, calc_metrics(pd.DataFrame()))
        lines.append(f"| {sname} | {jst_times[sname]} | {sm['trades']} | ${sm['total_pnl']:+.2f} | {sm['pf']} | {sm['win_rate']}% |")
    lines.append("")

    # --- Backtest Comparison ---
    baseline = BACKTEST.get("london", BACKTEST["all"])
    actual_pf = all_m["pf"] if all_m["pf"] != "inf" else 99
    actual_be = all_m["be_rate"]
    actual_gpd = round(all_groups / max(op_days, 1), 1)

    def status(actual, expected, higher_is_better=True):
        if higher_is_better:
            return "OK" if actual >= expected * 0.85 else "LOW"
        else:
            return "OK" if actual <= expected * 1.15 else "HIGH"

    lines.append("### vs Backtest (london filter)")
    lines.append("")
    lines.append(f"| Metric | Actual | Backtest | Status |")
    lines.append(f"|--------|-------:|---------:|--------|")
    pf_status = status(actual_pf, baseline["pf"])
    be_status = status(actual_be, baseline["be_rate"])
    gpd_status = status(actual_gpd, baseline["groups_per_day"])
    lines.append(f"| PF | {all_m['pf']} | {baseline['pf']} | {pf_status} |")
    lines.append(f"| BE Rate | {actual_be}% | {baseline['be_rate']}% | {be_status} |")
    lines.append(f"| Groups/Day | {actual_gpd} | {baseline['groups_per_day']} | {gpd_status} |")
    lines.append("")

    # --- Today's Trade Log ---
    if not today_df.empty:
        lines.append("### Today's Trades")
        lines.append("")
        lines.append(f"| Time (JST) | Type | Price | P&L | Comment |")
        lines.append(f"|------------|------|------:|----:|---------|")
        for _, deal in today_df.iterrows():
            t = deal["time_jst"].strftime("%H:%M")
            d_type = "BUY" if deal["type"] == 0 else "SELL"
            lines.append(f"| {t} | {d_type} | {deal['price']:.2f} | ${deal['net_pnl']:+.2f} | {deal['comment']} |")
        lines.append("")
    else:
        lines.append("### Today's Trades")
        lines.append("")
        lines.append("No trades today.")
        lines.append("")

    # --- Balance Curve (simple sparkline) ---
    if not all_df.empty and len(all_df) >= 2:
        lines.append("### Balance Trend (Daily)")
        lines.append("")
        daily_pnl = all_df.copy()
        daily_pnl["date"] = daily_pnl["time_jst"].dt.date
        daily_sum = daily_pnl.groupby("date")["net_pnl"].sum()

        # Show last 14 days
        recent = daily_sum.tail(14)
        lines.append("```")
        for d, pnl in recent.items():
            bar_len = max(0, int(abs(pnl) / 2))  # Scale: $2 per char
            if pnl >= 0:
                bar = "+" * min(bar_len, 30)
                lines.append(f"  {d} |{bar} ${pnl:+.2f}")
            else:
                bar = "-" * min(bar_len, 30)
                lines.append(f"  {d} |{bar} ${pnl:+.2f}")
        lines.append("```")
        lines.append("")

    lines.append("---")
    lines.append("")

    return "\n".join(lines)


# ============================================================
# Obsidian Integration
# ============================================================

def save_to_daily_note(date: datetime, report_md: str) -> str:
    """Append trading report to Obsidian daily note."""
    date_str = date.strftime("%Y-%m-%d")
    filepath = os.path.join(DAILY_NOTES_DIR, f"{date_str}.md")

    os.makedirs(DAILY_NOTES_DIR, exist_ok=True)

    if os.path.exists(filepath):
        # Read existing content
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        # Check if trading report already exists
        if "## Trading Report" in content:
            # Replace existing report
            before = content.split("## Trading Report")[0].rstrip()
            # Find the next ## section after Trading Report, or end of file
            after_report = content.split("## Trading Report", 1)[1]
            # Find next h2 that isn't part of trading report subsections (### is ok)
            next_h2_pos = -1
            for i, line in enumerate(after_report.split("\n")):
                if i > 0 and line.startswith("## ") and not line.startswith("### "):
                    next_h2_pos = sum(len(l) + 1 for l in after_report.split("\n")[:i])
                    break

            if next_h2_pos > 0:
                after = after_report[next_h2_pos:]
                content = before + "\n\n" + report_md + "\n" + after
            else:
                content = before + "\n\n" + report_md
        else:
            # Append before the last --- or at the end
            content = content.rstrip() + "\n\n" + report_md
    else:
        # Create new daily note with minimal frontmatter
        content = f"""---
date: {date_str}
kind: daily-note
---

# {date_str} - Daily Note

{report_md}"""

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    return filepath


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="ICT Bot Daily Report")
    parser.add_argument("--date", type=str, default=None,
                        help="Report date (YYYY-MM-DD, default: today)")
    parser.add_argument("--days", type=int, default=None,
                        help="Generate reports for last N days")
    args = parser.parse_args()

    if not init_mt5():
        sys.exit(1)

    try:
        if args.days:
            # Batch mode: generate for last N days
            for i in range(args.days):
                d = datetime.now(JST).date() - timedelta(days=i)
                generate_for_date(d)
        else:
            # Single date
            if args.date:
                d = datetime.strptime(args.date, "%Y-%m-%d").date()
            else:
                d = datetime.now(JST).date()
            generate_for_date(d)
    finally:
        mt5.shutdown()


def generate_for_date(report_date):
    """Generate and save report for a specific date."""
    log.info(f"Generating report for {report_date}...")

    # Time ranges (UTC) — trading day = JST 07:00 to JST 07:00 next day
    # JST 07:00 = UTC 22:00 previous day
    day_start_utc = datetime(
        report_date.year, report_date.month, report_date.day,
        22, 0, tzinfo=timezone.utc
    ) - timedelta(days=1)  # Previous day 22:00 UTC = today 07:00 JST
    day_end_utc = day_start_utc + timedelta(days=1)

    # Wider ranges for context
    week_start = day_end_utc - timedelta(days=7)
    month_start = day_end_utc - timedelta(days=30)
    all_start = day_end_utc - timedelta(days=90)

    # Fetch deals
    today_df = fetch_deals(day_start_utc, day_end_utc)
    week_df = fetch_deals(week_start, day_end_utc)
    month_df = fetch_deals(month_start, day_end_utc)
    all_df = fetch_deals(all_start, day_end_utc)

    # Account info (only meaningful for today)
    account = fetch_account_info()
    open_positions = fetch_open_positions()

    # Generate report
    report_md = generate_report(
        report_date, today_df, week_df, month_df, all_df,
        account, open_positions
    )

    # Save to Obsidian daily note
    filepath = save_to_daily_note(
        datetime(report_date.year, report_date.month, report_date.day),
        report_md
    )

    # Summary
    today_m = calc_metrics(today_df)
    log.info(f"Report saved: {filepath}")
    log.info(f"Today: {today_m['trades']} trades | ${today_m['total_pnl']:+.2f} | "
             f"Balance: ${account.get('balance', 0):,.2f}")


if __name__ == "__main__":
    main()
