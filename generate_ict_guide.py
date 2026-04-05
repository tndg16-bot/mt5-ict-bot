"""
ICT Education Guide Generator
Generates an interactive HTML guide with annotated XAUUSD charts
showing all ICT concepts from @weinkya lectures.

Usage: python generate_ict_guide.py
Output: ~/Obsidian Vault/Projects/mt5-ict-bot/ict_guide.html
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import MetaTrader5 as mt5
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import timedelta, timezone
from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, detect_order_blocks, detect_fvg,
    get_bsl_ssl_targets, check_liquidity_swept, check_wick_rejection,
    check_in_ote_zone,
)

SYMBOL = "XAUUSDm"
JST = timezone(timedelta(hours=9))
OUTPUT = os.path.expanduser(r"~\Obsidian Vault\Projects\mt5-ict-bot\ict_guide.html")

# ── Color Palette ──
C_BG = "#1a1a2e"
C_UP = "#26a69a"
C_DN = "#ef5350"
C_OB_BULL = "rgba(38,166,154,0.25)"
C_OB_BEAR = "rgba(239,83,80,0.25)"
C_FVG_BULL = "rgba(33,150,243,0.2)"
C_FVG_BEAR = "rgba(255,152,0,0.2)"
C_OTE = "rgba(156,39,176,0.2)"
C_BSL = "#ff5252"
C_SSL = "#69f0ae"
C_MSS = "#ffd740"
C_BOS = "#42a5f5"
C_SWEEP = "#e040fb"
C_CYAN = "rgba(0,188,212,0.15)"

DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor=C_BG,
    plot_bgcolor="#16213e",
    font=dict(family="Noto Sans JP, sans-serif", size=12),
    xaxis_rangeslider_visible=False,
    margin=dict(l=60, r=30, t=50, b=40),
    height=520,
)


def get_data():
    if not mt5.initialize():
        print("MT5 init failed"); return None, None, None
    h1 = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, 600)
    m5 = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 0, 3000)
    m1 = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 15000)
    mt5.shutdown()
    dfs = []
    for r in [h1, m5, m1]:
        df = pd.DataFrame(r)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        dfs.append(df)
    return dfs[0], dfs[1], dfs[2]


def add_candles(fig, df, name="XAUUSD", row=None, col=None):
    trace = go.Candlestick(
        x=df["time"], open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        increasing_line_color=C_UP, decreasing_line_color=C_DN,
        increasing_fillcolor=C_UP, decreasing_fillcolor=C_DN,
        name=name, showlegend=False,
    )
    if row is not None and col is not None:
        fig.add_trace(trace, row=row, col=col)
    else:
        fig.add_trace(trace)


# ═══════════════════════════════════════════════════════
#  Chart 1: BOS & MSS
# ═══════════════════════════════════════════════════════
def chart_bos_mss(h1):
    df = h1.iloc[-150:].reset_index(drop=True)
    swings = detect_swings(df, 3)
    tr = detect_bos_and_mss(swings)

    fig = go.Figure()
    add_candles(fig, df)

    # Mark swing points
    for sw in swings:
        if sw.is_high:
            fig.add_trace(go.Scatter(
                x=[df.iloc[sw.bar]["time"]], y=[sw.price + 1.5],
                mode="markers+text", marker=dict(symbol="triangle-down", size=10, color=C_DN),
                text=["SH"], textposition="top center", textfont=dict(size=9, color="#ef9a9a"),
                showlegend=False
            ))
        else:
            fig.add_trace(go.Scatter(
                x=[df.iloc[sw.bar]["time"]], y=[sw.price - 1.5],
                mode="markers+text", marker=dict(symbol="triangle-up", size=10, color=C_UP),
                text=["SL"], textposition="bottom center", textfont=dict(size=9, color="#a5d6a7"),
                showlegend=False
            ))

    # Find BOS sequences and draw arrows
    highs = [s for s in swings if s.is_high]
    lows = [s for s in swings if not s.is_high]

    for i in range(1, len(highs)):
        if highs[i].price > highs[i-1].price:
            t0 = df.iloc[highs[i-1].bar]["time"]
            t1 = df.iloc[highs[i].bar]["time"]
            fig.add_annotation(
                x=t1, y=highs[i].price + 3, text="BOS ↑",
                showarrow=True, arrowhead=2, arrowcolor=C_BOS,
                font=dict(size=10, color=C_BOS), ax=0, ay=-25
            )
            fig.add_shape(type="line",
                x0=t0, y0=highs[i-1].price, x1=t1, y1=highs[i-1].price,
                line=dict(color=C_BOS, width=1, dash="dot"))

    for i in range(1, len(lows)):
        if lows[i].price < lows[i-1].price:
            t0 = df.iloc[lows[i-1].bar]["time"]
            t1 = df.iloc[lows[i].bar]["time"]
            fig.add_annotation(
                x=t1, y=lows[i].price - 3, text="BOS ↓",
                showarrow=True, arrowhead=2, arrowcolor=C_DN,
                font=dict(size=10, color=C_DN), ax=0, ay=25
            )
            fig.add_shape(type="line",
                x0=t0, y0=lows[i-1].price, x1=t1, y1=lows[i-1].price,
                line=dict(color=C_DN, width=1, dash="dot"))

    # MSS level
    if tr.mss_level > 0:
        fig.add_shape(type="line",
            x0=df.iloc[0]["time"], y0=tr.mss_level,
            x1=df.iloc[-1]["time"], y1=tr.mss_level,
            line=dict(color=C_MSS, width=2, dash="dash"))
        fig.add_annotation(
            x=df.iloc[-1]["time"], y=tr.mss_level,
            text=f"MSS {tr.mss_level:.2f}", font=dict(color=C_MSS, size=11),
            showarrow=False, xanchor="right")

    fig.update_layout(**DARK_LAYOUT, title="BOS（ブレイク・オブ・ストラクチャー）& MSS（マーケット・ストラクチャー・シフト）")
    return fig


# ═══════════════════════════════════════════════════════
#  Chart 2: Order Block & FVG
# ═══════════════════════════════════════════════════════
def chart_ob_fvg(h1):
    df = h1.iloc[-80:].reset_index(drop=True)
    obs = detect_order_blocks(df, lookback=60)
    fvgs = detect_fvg(df, lookback=60)

    fig = go.Figure()
    add_candles(fig, df)

    # Draw OBs
    for ob in obs[-15:]:
        if ob.bar >= len(df):
            continue
        t = df.iloc[ob.bar]["time"]
        td = timedelta(hours=3)
        c = C_OB_BULL if ob.is_bullish else C_OB_BEAR
        lc = C_UP if ob.is_bullish else C_DN
        label = "Bullish OB" if ob.is_bullish else "Bearish OB"
        if ob.broken:
            label = "Breaker " + label
            c = c.replace("0.25", "0.1")
            lc = "#78909c"

        fig.add_shape(type="rect", x0=t - td, x1=t + td * 3,
            y0=ob.zone_low, y1=ob.zone_high,
            fillcolor=c, line=dict(color=lc, width=1))
        fig.add_annotation(x=t + td * 3, y=(ob.zone_high + ob.zone_low) / 2,
            text=label, font=dict(size=9, color=lc),
            showarrow=False, xanchor="left")

    # Draw FVGs
    for fvg in fvgs[-10:]:
        if fvg.bar >= len(df):
            continue
        t = df.iloc[fvg.bar]["time"]
        td = timedelta(hours=2)
        bull = fvg.is_bullish
        c = C_FVG_BULL if bull else C_FVG_BEAR
        lc = "#42a5f5" if bull else "#ff9800"
        label = "Bullish FVG" if bull else "Bearish FVG"

        fig.add_shape(type="rect", x0=t - td, x1=t + td * 4,
            y0=fvg.zone_low, y1=fvg.zone_high,
            fillcolor=c, line=dict(color=lc, width=1, dash="dot"))
        fig.add_annotation(x=t + td * 4, y=(fvg.zone_high + fvg.zone_low) / 2,
            text=label, font=dict(size=9, color=lc),
            showarrow=False, xanchor="left")

    fig.update_layout(**DARK_LAYOUT, title="Order Block（オーダーブロック）& FVG（フェアバリューギャップ）")
    return fig


# ═══════════════════════════════════════════════════════
#  Chart 3: BSL / SSL Liquidity
# ═══════════════════════════════════════════════════════
def chart_bsl_ssl(h1):
    df = h1.iloc[-120:].reset_index(drop=True)
    swings = detect_swings(df, 3)
    mid_price = (df["high"].max() + df["low"].min()) / 2

    fig = go.Figure()
    add_candles(fig, df)

    # BSL: swing highs above mid
    bsl_levels = []
    ssl_levels = []
    for sw in swings:
        if sw.is_high and sw.price > mid_price * 0.9999:
            bsl_levels.append(sw)
        elif not sw.is_high and sw.price < mid_price * 1.0001:
            ssl_levels.append(sw)

    t_start = df.iloc[0]["time"]
    t_end = df.iloc[-1]["time"]

    for sw in bsl_levels[-8:]:
        t = df.iloc[sw.bar]["time"]
        fig.add_shape(type="line", x0=t, y0=sw.price, x1=t_end, y1=sw.price,
            line=dict(color=C_BSL, width=1, dash="dash"))
        fig.add_annotation(x=t_end, y=sw.price,
            text=f"BSL {sw.price:.1f}", font=dict(size=9, color=C_BSL),
            showarrow=False, xanchor="right", yanchor="bottom")

    for sw in ssl_levels[-8:]:
        t = df.iloc[sw.bar]["time"]
        fig.add_shape(type="line", x0=t, y0=sw.price, x1=t_end, y1=sw.price,
            line=dict(color=C_SSL, width=1, dash="dash"))
        fig.add_annotation(x=t_end, y=sw.price,
            text=f"SSL {sw.price:.1f}", font=dict(size=9, color=C_SSL),
            showarrow=False, xanchor="right", yanchor="top")

    # Annotate explanation
    fig.add_annotation(x=0.02, y=0.98, xref="paper", yref="paper",
        text="BSL = Buy Side Liquidity（ロングのSLが集まる高値）<br>SSL = Sell Side Liquidity（ショートのSLが集まる安値）",
        font=dict(size=11, color="#b0bec5"), showarrow=False,
        xanchor="left", yanchor="top",
        bgcolor="rgba(0,0,0,0.5)", borderpad=6)

    fig.update_layout(**DARK_LAYOUT, title="BSL / SSL（バイサイド・セルサイド・リクイディティ）")
    return fig


# ═══════════════════════════════════════════════════════
#  Chart 4: Liquidity Sweep & Wick Rejection
# ═══════════════════════════════════════════════════════
def chart_sweep(h1):
    df = h1.iloc[-100:].reset_index(drop=True)
    swings = detect_swings(df, 3)

    fig = go.Figure()
    add_candles(fig, df)

    # Find sweep candidates: wick beyond previous swing, body inside
    sweep_bars = []
    for i in range(10, len(df)):
        bar = df.iloc[i]
        for sw in swings:
            if sw.bar >= i or sw.bar < i - 30:
                continue
            # BUY sweep: wick below swing low, close above
            if not sw.is_high and bar["low"] < sw.price and bar["close"] > sw.price:
                sweep_bars.append((i, sw, "bull"))
            # SELL sweep: wick above swing high, close below
            elif sw.is_high and bar["high"] > sw.price and bar["close"] < sw.price:
                sweep_bars.append((i, sw, "bear"))

    # Mark up to 6 sweeps
    seen = set()
    for idx, sw, stype in sweep_bars[-10:]:
        key = (sw.bar, stype)
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > 6:
            break

        bar = df.iloc[idx]
        t = bar["time"]
        sw_t = df.iloc[sw.bar]["time"]

        # Draw the swept level
        fig.add_shape(type="line", x0=sw_t, y0=sw.price, x1=t + timedelta(hours=5), y1=sw.price,
            line=dict(color=C_SWEEP, width=1.5, dash="dot"))

        if stype == "bull":
            fig.add_annotation(x=t, y=bar["low"] - 2,
                text="Sweep ↓<br>Wick否定", font=dict(size=9, color=C_SWEEP),
                showarrow=True, arrowhead=2, arrowcolor=C_SWEEP, ay=30)
        else:
            fig.add_annotation(x=t, y=bar["high"] + 2,
                text="Sweep ↑<br>Wick否定", font=dict(size=9, color=C_SWEEP),
                showarrow=True, arrowhead=2, arrowcolor=C_SWEEP, ay=-30)

    fig.update_layout(**DARK_LAYOUT, title="Liquidity Sweep（流動性スイープ）& Wick Rejection（ヒゲ否定）")
    return fig


# ═══════════════════════════════════════════════════════
#  Chart 5: OTE Zone + 3-Split Entry
# ═══════════════════════════════════════════════════════
def chart_ote(h1):
    df = h1.iloc[-60:].reset_index(drop=True)
    swings = detect_swings(df, 3)
    sh, sl = get_recent_swing_range(swings)

    if sh <= sl:
        df = h1.iloc[-100:-40].reset_index(drop=True)
        swings = detect_swings(df, 3)
        sh, sl = get_recent_swing_range(swings)

    fig = go.Figure()
    add_candles(fig, df)

    rng = sh - sl
    if rng > 0:
        # Fib levels
        fibs = {
            "0 (Swing Low)": sl,
            "0.382": sh - rng * 0.382,
            "0.5": sh - rng * 0.5,
            "0.618 (E1)": sh - rng * 0.618,
            "0.702 (E2)": sh - rng * 0.702,
            "0.786 (E3)": sh - rng * 0.786,
            "1.0 (Swing High)": sh,
        }

        t0 = df.iloc[max(0, len(df) - 40)]["time"]
        t1 = df.iloc[-1]["time"]
        td = timedelta(hours=8)

        # OTE zone (0.618-0.786)
        ote_hi = fibs["0.618 (E1)"]
        ote_lo = fibs["0.786 (E3)"]
        fig.add_shape(type="rect", x0=t0, x1=t1 + td, y0=ote_lo, y1=ote_hi,
            fillcolor=C_OTE, line=dict(width=0))
        fig.add_annotation(x=t1 + td, y=(ote_hi + ote_lo) / 2,
            text="OTE Zone", font=dict(size=12, color="#ce93d8"),
            showarrow=False, xanchor="right")

        # Fib lines
        fib_colors = {
            "0 (Swing Low)": "#78909c",
            "0.382": "#90a4ae",
            "0.5": "#b0bec5",
            "0.618 (E1)": "#ab47bc",
            "0.702 (E2)": "#9c27b0",
            "0.786 (E3)": "#7b1fa2",
            "1.0 (Swing High)": "#78909c",
        }

        for label, price in fibs.items():
            c = fib_colors.get(label, "#78909c")
            w = 2 if "E" in label else 1
            fig.add_shape(type="line", x0=t0, y0=price, x1=t1 + td, y1=price,
                line=dict(color=c, width=w, dash="dot" if "E" not in label else "solid"))
            fig.add_annotation(x=t0, y=price,
                text=f"  {label} = {price:.2f}", font=dict(size=9, color=c),
                showarrow=False, xanchor="left", yanchor="bottom")

        # SL & TP annotations
        sl_price = sl - 2.0
        fig.add_shape(type="line", x0=t0, y0=sl_price, x1=t1 + td, y1=sl_price,
            line=dict(color=C_DN, width=2))
        fig.add_annotation(x=t1 + td, y=sl_price,
            text=f"SL = {sl_price:.2f}", font=dict(size=10, color=C_DN),
            showarrow=False, xanchor="right", yanchor="top")

    fig.update_layout(**DARK_LAYOUT, title="OTE（Optimal Trade Entry）+ 3-Split エントリー")
    return fig


# ═══════════════════════════════════════════════════════
#  Chart 6: Multi-Timeframe (H1 → M5 → M1)
# ═══════════════════════════════════════════════════════
def chart_mtf(h1, m5, m1):
    # Find a recent window where H1 has clear direction
    h1_slice = h1.iloc[-50:].reset_index(drop=True)
    swings_h1 = detect_swings(h1_slice, 3)
    tr = detect_bos_and_mss(swings_h1)

    # Time range: last 2 days of H1
    t_end = h1.iloc[-1]["time"]
    t_start = t_end - timedelta(days=3)

    h1_w = h1[(h1["time"] >= t_start) & (h1["time"] <= t_end)].reset_index(drop=True)
    m5_w = m5[(m5["time"] >= t_start) & (m5["time"] <= t_end)].reset_index(drop=True)
    m1_w = m1[(m1["time"] >= t_start) & (m1["time"] <= t_end)].reset_index(drop=True)

    fig = make_subplots(rows=3, cols=1,
        subplot_titles=["H1 — 環境認識（BOS/MSS でトレンド判定）",
                        "M5 — プルバック確認（M5のMSS転換を待つ）",
                        "M1 — エントリー執行（OTEゾーンで3分割）"],
        vertical_spacing=0.08, row_heights=[0.33, 0.33, 0.34])

    add_candles(fig, h1_w, "H1", 1, 1)
    add_candles(fig, m5_w, "M5", 2, 1)
    add_candles(fig, m1_w, "M1", 3, 1)

    # H1: Mark MSS
    if tr.mss_level > 0 and tr.direction != 0:
        dir_text = "上昇トレンド ↑" if tr.direction > 0 else "下降トレンド ↓"
        dir_color = C_UP if tr.direction > 0 else C_DN
        fig.add_shape(type="line", x0=t_start, y0=tr.mss_level, x1=t_end, y1=tr.mss_level,
            line=dict(color=C_MSS, width=2, dash="dash"), row=1, col=1)
        fig.add_annotation(x=t_end, y=tr.mss_level,
            text=f"MSS {tr.mss_level:.1f}", font=dict(color=C_MSS, size=10),
            showarrow=False, xanchor="right", row=1, col=1)
        fig.add_annotation(x=0.5, y=1.02, xref="paper", yref="paper",
            text=f"H1 方向: {dir_text}", font=dict(color=dir_color, size=13),
            showarrow=False)

    # Layout
    layout = {**DARK_LAYOUT}
    layout["height"] = 900
    layout["title"] = "マルチタイムフレーム分析 — H1 → M5 → M1"
    fig.update_layout(**layout)
    for i in range(1, 4):
        fig.update_xaxes(rangeslider_visible=False, row=i, col=1)

    return fig


# ═══════════════════════════════════════════════════════
#  Chart 7: Fib Extension TP (v3)
# ═══════════════════════════════════════════════════════
def chart_fib_tp(h1):
    df = h1.iloc[-80:].reset_index(drop=True)
    swings = detect_swings(df, 3)
    sh, sl = get_recent_swing_range(swings)
    rng = sh - sl

    fig = go.Figure()
    add_candles(fig, df)

    if rng > 0:
        t0 = df.iloc[max(0, len(df) - 50)]["time"]
        t1 = df.iloc[-1]["time"]
        td = timedelta(hours=10)

        # Retracement levels (entry side)
        ret_levels = {
            "H1 0 (起点/SH)": sh,
            "H1 0.5": sh - rng * 0.5,
            "H1 0.618": sh - rng * 0.618,
            "H1 0.786": sh - rng * 0.786,
            "H1 1.0 (SL)": sl,
        }

        # Extension levels (TP side) — BUY scenario
        ext_levels = {
            "TP1 = 1.0 (SH)": sh,
            "TP2 = -0.618 (1.618)": sl + rng * 1.618,
            "TP3 = -1.618 (2.618)": sl + rng * 2.618,
        }

        # OTE band
        ote_hi = sh - rng * 0.618
        ote_lo = sh - rng * 0.786
        fig.add_shape(type="rect", x0=t0, x1=t1, y0=ote_lo, y1=ote_hi,
            fillcolor=C_CYAN, line=dict(width=0))

        # Retracement lines
        for label, price in ret_levels.items():
            fig.add_shape(type="line", x0=t0, y0=price, x1=t1, y1=price,
                line=dict(color="#00bcd4", width=1, dash="dot"))
            fig.add_annotation(x=t0, y=price,
                text=f"  {label} = {price:.1f}", font=dict(size=9, color="#00bcd4"),
                showarrow=False, xanchor="left", yanchor="bottom")

        # Extension lines
        tp_colors = {"TP1": "#4caf50", "TP2": "#ff9800", "TP3": "#f44336"}
        for label, price in ext_levels.items():
            key = label[:3]
            c = tp_colors.get(key, "#fff")
            fig.add_shape(type="line", x0=t0, y0=price, x1=t1 + td, y1=price,
                line=dict(color=c, width=2))
            fig.add_annotation(x=t1 + td, y=price,
                text=f"{label} = {price:.1f}", font=dict(size=10, color=c),
                showarrow=False, xanchor="right")

    fig.update_layout(**DARK_LAYOUT, title="Fib Extension TP — H1スイングからのTP設定（v3）")
    return fig


# ═══════════════════════════════════════════════════════
#  Chart 8: Confluence Score Visualization
# ═══════════════════════════════════════════════════════
def chart_confluence():
    factors = [
        ("OTE ゾーン内", 2, "必須", "#ab47bc"),
        ("Order Block 接触", 1, "OB quality ≥ 2.0 → +2", "#26a69a"),
        ("Fair Value Gap 接触", 1, "FVGゾーン内", "#42a5f5"),
        ("Wick Rejection", 1, "ヒゲ否定確認", "#e040fb"),
        ("Liquidity Swept", 1, "流動性スイープ済", "#69f0ae"),
        ("M5 プルバック完了", 1, "M5 MSS転換済", "#ffab40"),
        ("BOS Count ≥ 3", 1, "H1 BOS 3回以上", "#42a5f5"),
    ]

    fig = go.Figure()

    y_pos = list(range(len(factors)))
    fig.add_trace(go.Bar(
        y=[f[0] for f in factors],
        x=[f[1] for f in factors],
        orientation="h",
        marker_color=[f[3] for f in factors],
        text=[f"+{f[1]}pt — {f[2]}" for f in factors],
        textposition="inside",
        textfont=dict(size=12, color="white"),
    ))

    # Score → RR mapping
    fig.add_annotation(x=0.98, y=0.02, xref="paper", yref="paper",
        text="<b>Score → 最低RR</b><br>"
             "7-9pt → RR 2.0（緩和）<br>"
             "5-6pt → RR 3.0（標準）<br>"
             "3-4pt → RR 4.0（厳格）<br>"
             "0-2pt → RR 5.0（実質ブロック）",
        font=dict(size=12, color="#e0e0e0"),
        showarrow=False, xanchor="right", yanchor="bottom",
        bgcolor="rgba(0,0,0,0.6)", borderpad=10,
        align="left")

    fig.update_layout(
        **{k: v for k, v in DARK_LAYOUT.items() if k not in ("xaxis_rangeslider_visible", "height")},
        title="Confluence Score（コンフルエンススコア）— 根拠の合算",
        xaxis_title="ポイント",
        height=400,
    )
    return fig


# ═══════════════════════════════════════════════════════
#  HTML Generation
# ═══════════════════════════════════════════════════════
SECTIONS = [
    {
        "id": "bos-mss",
        "lecture": "L.03",
        "title": "1. BOS & MSS — マーケット構造の読み方",
        "desc": """
        <p><b>BOS（Break of Structure）= トレンド継続のサイン</b></p>
        <ul>
            <li>上昇トレンド: 高値が前の高値を更新（HH = Higher High）</li>
            <li>下降トレンド: 安値が前の安値を更新（LL = Lower Low）</li>
            <li>BOSが続く限り、トレンドは継続</li>
        </ul>
        <p><b>MSS（Market Structure Shift）= トレンド転換の早期サイン</b></p>
        <ul>
            <li>BOS同士を結んだ安値（上昇時）or 高値（下降時）= MSS レベル</li>
            <li>実体（close）がMSSを割ったら転換 → 方向転換</li>
            <li>⚠️ ヒゲではなく実体で判定するのが鉄則</li>
        </ul>
        <div class="bot-impl">
            <b>🤖 BOTの実装:</b>
            <code>detect_bos_and_mss()</code> → H1でBOS/MSS検出<br>
            <code>check_mss_broken()</code> → 実体(close)でMSS突破を判定<br>
            <code>detect_entry_mss()</code> → M1でもMSS確認してからエントリー
        </div>
        """,
    },
    {
        "id": "ob-fvg",
        "lecture": "L.02",
        "title": "2. OB & FVG — 大口トレーダーの足跡",
        "desc": """
        <p><b>OB（Order Block）= 大口が入った最後のローソク</b></p>
        <ul>
            <li>Bullish OB: 急騰前の最後の陰線 → 押し目買いの起点</li>
            <li>Bearish OB: 急落前の最後の陽線 → 戻り売りの起点</li>
            <li>Quality = インパルス本体 / OB本体（大きいほど信頼度高）</li>
            <li>OBを<b>抜かれたら完全スキップ</b>（weinkya: 死んだゾーン）</li>
        </ul>
        <p><b>FVG（Fair Value Gap）= 価格の空白地帯</b></p>
        <ul>
            <li>3本ローソクの構造: 1本目の高値 < 3本目の安値（上昇FVG）</li>
            <li>急騰/急落で残った隙間 → 埋め戻す傾向がある</li>
            <li>真ん中のローソクは強い方向性（急騰/急落）が必要</li>
        </ul>
        <p><b>Breaker OB = 抜かれたOBが反転ゾーンになる</b></p>
        <div class="bot-impl">
            <b>🤖 BOTの実装:</b>
            <code>detect_order_blocks()</code> → <code>min_impulse_ratio=1.5</code><br>
            <code>detect_fvg()</code> → 3本ローソクの空白検出<br>
            <code>check_price_at_ob_or_fvg()</code> → OB/FVG接触でスコア+1
        </div>
        """,
    },
    {
        "id": "bsl-ssl",
        "lecture": "L.01 / L.03",
        "title": "3. BSL / SSL — 流動性ターゲット",
        "desc": """
        <p><b>BSL（Buy Side Liquidity）= ロングのSLが集まる高値</b></p>
        <ul>
            <li>前回高値の上にロングのストップロス注文が溜まっている</li>
            <li>上昇時のTP先候補（internal = 直近高値、external = 最遠高値）</li>
        </ul>
        <p><b>SSL（Sell Side Liquidity）= ショートのSLが集まる安値</b></p>
        <ul>
            <li>前回安値の下にショートのストップロス注文が溜まっている</li>
            <li>下降時のTP先候補</li>
        </ul>
        <p><b>weinkya 2026ルール:</b> 短期は内部流動性(IRL)、デイトレは外部流動性(ERL)を狙う</p>
        <div class="bot-impl">
            <b>🤖 BOTの実装:</b>
            <code>get_bsl_ssl_targets()</code> → <code>(internal, external)</code>を返す<br>
            v3ではFib Extension TPに移行（BSL/SSLはLegacyモード）
        </div>
        """,
    },
    {
        "id": "sweep",
        "lecture": "L.01 / L.03",
        "title": "4. Liquidity Sweep & Wick Rejection — スイープとヒゲ否定",
        "desc": """
        <p><b>Liquidity Sweep = 大口がストップを狩る動き</b></p>
        <ul>
            <li>ヒゲが前回高値/安値を超えるが、実体は戻す</li>
            <li>大口トレーダーが個人のSLを狩って注文を集めた証拠</li>
            <li>スイープ後の反転は高確率 → エントリーの好機</li>
        </ul>
        <p><b>Wick Rejection = ヒゲで返す高確率反発</b></p>
        <ul>
            <li>スイングレベルに対してヒゲが伸びるが実体は戻す</li>
            <li>「否定」= そのレベルは守られた → 反転シグナル</li>
        </ul>
        <div class="bot-impl">
            <b>🤖 BOTの実装:</b>
            <code>check_liquidity_swept()</code> → wick超え + close戻り検出<br>
            <code>check_wick_rejection()</code> → スイング付近のヒゲ否定<br>
            どちらもコンフルエンススコア+1
        </div>
        """,
    },
    {
        "id": "ote",
        "lecture": "L.04",
        "title": "5. OTE + 3-Split Entry — 最適エントリーゾーン",
        "desc": """
        <p><b>OTE（Optimal Trade Entry）= フィボナッチの押し目ゾーン</b></p>
        <ul>
            <li>スイング高値→安値の0.618〜0.786リトレースメント</li>
            <li>プルバック（押し目/戻り）が止まりやすい黄金ゾーン</li>
            <li>OTE下にSLを置くことでRR 6〜8倍が可能</li>
        </ul>
        <p><b>3-Split Entry = OTEを3分割</b></p>
        <ul>
            <li>E1: 0.618（最も浅い → TP1 = swing extreme）</li>
            <li>E2: 0.702（中間 → TP2 = 1.618 extension）</li>
            <li>E3: 0.786（最も深い → TP3 = 2.618 extension）</li>
            <li>全部刺さらなくても1〜2個で利益が出る設計</li>
        </ul>
        <div class="bot-impl">
            <b>🤖 BOTの実装:</b>
            <code>check_in_ote_zone()</code> → 0.618-0.786確認<br>
            <code>calc_ote_levels()</code> → 3つのFibレベル算出<br>
            <code>open_trade_group()</code> → 3分割エントリー実行
        </div>
        """,
    },
    {
        "id": "fib-tp",
        "lecture": "L.01(BSL) / v3設計",
        "title": "6. Fib Extension TP — H1スイングからのTP設計（v3）",
        "desc": """
        <p><b>v3のTP戦略: H1スイングからFibonacci Extensionを算出</b></p>
        <ul>
            <li><b>TP1 (E1用)</b> = 1.0 = H1 Swing High（起点到達）</li>
            <li><b>TP2 (E2用)</b> = 1.618 extension（-0.618）</li>
            <li><b>TP3 (E3用)</b> = 2.618 extension（-1.618 = ランナー）</li>
        </ul>
        <p><b>各エントリーが個別のTPを持つ（サーバーサイドTP）</b></p>
        <ul>
            <li>E1は控えめなTPで確実に利確</li>
            <li>E3は遠いTPで大きなRRを狙う（ランナー）</li>
            <li>バックテスト: PF 4.88, Avg RR 28.9, WR 1.6%</li>
        </ul>
        <div class="bot-impl">
            <b>🤖 BOTの実装:</b>
            <code>compute_fib_extension_tps()</code> → [TP1, TP2, TP3]算出<br>
            <code>send_market_order(tp=server_tp)</code> → MT5にTP設定<br>
            サーバー側自動決済（コード管理不要）
        </div>
        """,
    },
    {
        "id": "mtf",
        "lecture": "L.05 / L.06",
        "title": "7. マルチタイムフレーム — H1 → M5 → M1",
        "desc": """
        <p><b>3段階の確認プロセス</b></p>
        <ol>
            <li><b>H1（環境認識）</b>: BOS/MSSでトレンド方向を判定</li>
            <li><b>M5（プルバック確認）</b>: H1方向へのM5 MSS転換を待つ</li>
            <li><b>M1（エントリー執行）</b>: OTEゾーンで3分割エントリー</li>
        </ol>
        <p><b>weinkya L.06の鉄則:</b></p>
        <ul>
            <li>「H1が上昇でもM5が下降トレンド中なら<b>絶対に買うな</b>」</li>
            <li>「M5のMSSを待ってからM1でエントリー」</li>
            <li>これがポジポジ病の最大の薬</li>
        </ul>
        <div class="bot-impl">
            <b>🤖 BOTの実装:</b>
            <code>check_m5_pullback_complete()</code> → M5 MSS転換確認<br>
            <code>_detect_mss_transition()</code> → M5の構造転換検出<br>
            False → エントリーブロック（待機）
        </div>
        """,
    },
    {
        "id": "confluence",
        "lecture": "全講座統合",
        "title": "8. Confluence Score — 根拠を合算して判断",
        "desc": """
        <p><b>全ての根拠をスコア化（最大9pt）</b></p>
        <ul>
            <li>各講座の教えを1つの数値に統合</li>
            <li>スコアが高い → RR要件を緩和（チャンスを逃さない）</li>
            <li>スコアが低い → RR要件を厳格化（根拠不足を弾く）</li>
            <li>「エントリーの根拠なし＝ポジション取るな」を機械的に実現</li>
        </ul>
        <div class="bot-impl">
            <b>🤖 BOTの実装:</b>
            <code>calc_confluence_score()</code> → 合算スコア<br>
            <code>score_to_min_rr()</code> → スコア→最低RR変換<br>
            <code>check_sharp_move_cooldown()</code> → 急落後ブロック（L.06「急落後すぐ反発を狙うな」）
        </div>
        """,
    },
]


def generate_html(charts):
    """Generate the complete HTML guide."""

    nav_items = "\n".join([
        f'<a href="#{s["id"]}">{s["title"].split("—")[0].strip()}</a>'
        for s in SECTIONS
    ])

    sections_html = ""
    for i, sec in enumerate(SECTIONS):
        chart_html = charts[i].to_html(
            full_html=False, include_plotlyjs=(i == 0),
            config={"displayModeBar": True, "scrollZoom": True}
        )
        if i == 0:
            chart_html = chart_html.replace(
                '<script type="text/javascript">',
                '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>\n<script type="text/javascript">',
                1
            )

        sections_html += f"""
        <section id="{sec['id']}">
            <div class="section-header">
                <span class="lecture-badge">{sec['lecture']}</span>
                <h2>{sec['title']}</h2>
            </div>
            <div class="explanation">{sec['desc']}</div>
            <div class="chart-container">{chart_html}</div>
        </section>
        """

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ICT手法 完全ガイド — @weinkya講座ベース</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@300;400;700&display=swap');

* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{
    background: {C_BG};
    color: #e0e0e0;
    font-family: 'Noto Sans JP', sans-serif;
    font-size: 15px;
    line-height: 1.7;
}}
.header {{
    background: linear-gradient(135deg, #0a0a1a 0%, #1a1a3e 50%, #0d0d2b 100%);
    padding: 50px 40px 40px;
    text-align: center;
    border-bottom: 2px solid #ffd740;
}}
.header h1 {{
    font-size: 2.2em;
    color: #ffd740;
    font-weight: 700;
    margin-bottom: 10px;
}}
.header .subtitle {{
    color: #90a4ae;
    font-size: 1.1em;
}}
nav {{
    background: #0d1117;
    padding: 15px 40px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    border-bottom: 1px solid #333;
    position: sticky;
    top: 0;
    z-index: 100;
}}
nav a {{
    color: #90caf9;
    text-decoration: none;
    padding: 5px 14px;
    border-radius: 20px;
    font-size: 0.85em;
    background: rgba(66,165,245,0.1);
    border: 1px solid rgba(66,165,245,0.3);
    transition: all 0.2s;
}}
nav a:hover {{
    background: rgba(66,165,245,0.3);
    color: #fff;
}}
.container {{ max-width: 1200px; margin: 0 auto; padding: 0 20px; }}
section {{
    margin: 40px 0;
    background: #16213e;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #2a2a4a;
}}
.section-header {{
    padding: 20px 30px 10px;
}}
.section-header h2 {{
    color: #e0e0e0;
    font-size: 1.4em;
    font-weight: 700;
}}
.lecture-badge {{
    display: inline-block;
    background: #ffd740;
    color: #1a1a2e;
    padding: 2px 12px;
    border-radius: 12px;
    font-size: 0.75em;
    font-weight: 700;
    margin-bottom: 8px;
}}
.explanation {{
    padding: 10px 30px 20px;
    color: #b0bec5;
}}
.explanation p {{ margin: 10px 0 5px; }}
.explanation b {{ color: #e0e0e0; }}
.explanation ul, .explanation ol {{
    margin-left: 20px;
    margin-bottom: 8px;
}}
.explanation li {{ margin: 3px 0; }}
.bot-impl {{
    background: rgba(0,188,212,0.08);
    border-left: 3px solid #00bcd4;
    padding: 12px 16px;
    margin-top: 15px;
    border-radius: 0 8px 8px 0;
    font-size: 0.9em;
}}
.bot-impl code {{
    background: rgba(0,0,0,0.3);
    padding: 2px 6px;
    border-radius: 3px;
    font-family: 'Consolas', monospace;
    color: #80cbc4;
}}
.chart-container {{
    padding: 0 10px 10px;
}}
.footer {{
    text-align: center;
    padding: 30px;
    color: #546e7a;
    font-size: 0.85em;
    border-top: 1px solid #333;
    margin-top: 40px;
}}
</style>
</head>
<body>
<div class="header">
    <h1>ICT手法 完全ガイド</h1>
    <div class="subtitle">@weinkya YouTube講座ベース — XAUUSD実データで全概念を可視化</div>
</div>
<nav class="container">
    {nav_items}
</nav>
<div class="container">
    {sections_html}
</div>
<div class="footer">
    Generated from live XAUUSD data via MT5 | ICT Trading Bot v3 | @weinkya methodology
</div>
</body>
</html>"""

    return html


def main():
    print("Fetching XAUUSD data from MT5...")
    h1, m5, m1 = get_data()
    if h1 is None:
        return

    print(f"  H1: {len(h1)} bars | M5: {len(m5)} bars | M1: {len(m1)} bars")

    print("Generating charts...")
    charts = [
        chart_bos_mss(h1),
        chart_ob_fvg(h1),
        chart_bsl_ssl(h1),
        chart_sweep(h1),
        chart_ote(h1),
        chart_fib_tp(h1),
        chart_mtf(h1, m5, m1),
        chart_confluence(),
    ]

    print("Generating HTML...")
    html = generate_html(charts)

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\nDone! Output: {OUTPUT}")
    print(f"File size: {os.path.getsize(OUTPUT) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
