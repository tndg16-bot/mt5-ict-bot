"""
M5 Impulse OTE — Entry Examples with Full Explanation
修正後OTEロジック（M5インパルス波ベース）のエントリー5例をチャート化する。

Usage:
    python show_m5_ote_examples.py
    python show_m5_ote_examples.py --session london --count 5
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import json
import webbrowser
import argparse
from datetime import timedelta, timezone
from pathlib import Path

from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
    detect_order_blocks, detect_fvg, check_price_at_ob_or_fvg,
    get_bsl_ssl_targets, get_m5_pullback_result,
    check_sharp_move_cooldown, check_liquidity_swept,
    calc_confluence_score, score_to_min_rr,
)

# ── Constants ──
SYMBOL = "XAUUSDm"
SWING_PERIOD = 3
SL_BUFFER = 2.0
MAX_SL = 20.0
MIN_RR = 3.0
CANDLE_RATIO = 0.50
JST = timezone(timedelta(hours=9))

SESSION_PRESETS = {
    "all":        (0, 0),
    "tokyo-lnny": (9, 7),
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
    return h >= start or h < end


def to_jst_str(ts):
    if hasattr(ts, 'tz_localize'):
        t = ts.tz_localize("UTC").astimezone(JST)
    elif hasattr(ts, 'astimezone'):
        t = ts.astimezone(JST)
    else:
        t = pd.Timestamp(ts, tz="UTC").astimezone(JST)
    return t.strftime("%m/%d %H:%M")


# ── Find Entry Examples ──
def find_entries(entry_df, upper_df, m5_df, session="tokyo-lnny", max_entries=10, min_gap_min=60):
    """Find entries using M5 impulse OTE and collect chart data."""
    results = []
    last_entry_time = None
    n = len(entry_df)
    upper_times = upper_df["time"].values
    m5_times = m5_df["time"].values
    ui = mi = 0
    direction = 0
    cached_swings = []
    cached_bos = 0
    h1_sh = 0.0
    h1_sl = 999999.0
    LOOKBACK = 100
    progress_step = max(1, n // 10)

    for i in range(LOOKBACK, n):
        if i % progress_step == 0:
            print(f"  {i * 100 // n}%", end=" ", flush=True)

        bar = entry_df.iloc[i]
        bt = bar["time"]

        if not in_session(bt, session):
            continue

        # Upper TF
        while ui < len(upper_times) - 1 and upper_times[ui + 1] <= bt:
            ui += 1
        us = max(0, ui - LOOKBACK + 1)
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

        if direction == 0:
            continue

        # M5 check + impulse swing
        m5_ok = True
        m5_impulse_high = 0.0
        m5_impulse_low = 0.0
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
        else:
            continue  # Need M5 data for this demo

        # No valid M5 impulse swing → skip
        if m5_impulse_high <= 0 or m5_impulse_low <= 0 or m5_impulse_high <= m5_impulse_low:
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

        m1_sh, m1_sl = get_recent_swing_range(esw)
        if m1_sh <= m1_sl:
            continue

        # ★ M5 impulse swing for OTE ★
        sh, sl_ = m5_impulse_high, m5_impulse_low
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

        # BUY logic
        if direction > 0 and p < mid and ote_ok:
            er = CANDLE_RATIO * (0.7 if wr else 1) * (0.8 if az else 1)
            if not check_strong_candle(pb, 1, er):
                continue
            sl_p = sl_ - SL_BUFFER
            risk = p - sl_p
            if risk <= 0 or risk > MAX_SL:
                continue
            tp = h1_sh  # Fib TP1 = H1 swing high
            rr_val = (tp - p) / risk
            if rr_val < eff_rr:
                continue

            # Min gap between entries
            if last_entry_time is not None:
                gap = (bt - last_entry_time).total_seconds() / 60
                if gap < min_gap_min:
                    continue

            # OTE levels
            ote_618 = sh - rng * 0.618
            ote_702 = sh - rng * 0.702
            ote_786 = sh - rng * 0.786

            last_entry_time = bt
            results.append({
                "idx": i, "time": str(bt), "time_jst": to_jst_str(bt),
                "dir": 1, "dir_str": "BUY",
                "entry": round(float(p), 2),
                "sl": round(float(sl_p), 2),
                "tp": round(float(tp), 2),
                "rr": round(float(rr_val), 1),
                "m5_impulse_high": round(float(sh), 2),
                "m5_impulse_low": round(float(sl_), 2),
                "m1_sw_high": round(float(m1_sh), 2),
                "m1_sw_low": round(float(m1_sl), 2),
                "ote_618": round(float(ote_618), 2),
                "ote_702": round(float(ote_702), 2),
                "ote_786": round(float(ote_786), 2),
                "mid50": round(float(mid), 2),
                "h1_sh": round(float(h1_sh), 2),
                "h1_sl": round(float(h1_sl), 2),
                "h1_dir": direction,
                "score": score,
                "wr": bool(wr), "ob": bool(az and zt == "OB"),
                "fvg": bool(az and zt == "FVG"), "lq": bool(lq),
            })

        # SELL logic
        elif direction < 0 and p > mid and ote_ok:
            er = CANDLE_RATIO * (0.7 if wr else 1) * (0.8 if az else 1)
            if not check_strong_candle(pb, -1, er):
                continue
            sl_p = sh + SL_BUFFER
            risk = sl_p - p
            if risk <= 0 or risk > MAX_SL:
                continue
            tp = h1_sl
            rr_val = (p - tp) / risk
            if rr_val < eff_rr:
                continue

            # Min gap between entries
            if last_entry_time is not None:
                gap = (bt - last_entry_time).total_seconds() / 60
                if gap < min_gap_min:
                    continue

            ote_618 = sl_ + rng * 0.618
            ote_702 = sl_ + rng * 0.702
            ote_786 = sl_ + rng * 0.786

            last_entry_time = bt
            results.append({
                "idx": i, "time": str(bt), "time_jst": to_jst_str(bt),
                "dir": -1, "dir_str": "SELL",
                "entry": round(float(p), 2),
                "sl": round(float(sl_p), 2),
                "tp": round(float(tp), 2),
                "rr": round(float(rr_val), 1),
                "m5_impulse_high": round(float(sh), 2),
                "m5_impulse_low": round(float(sl_), 2),
                "m1_sw_high": round(float(m1_sh), 2),
                "m1_sw_low": round(float(m1_sl), 2),
                "ote_618": round(float(ote_618), 2),
                "ote_702": round(float(ote_702), 2),
                "ote_786": round(float(ote_786), 2),
                "mid50": round(float(mid), 2),
                "h1_sh": round(float(h1_sh), 2),
                "h1_sl": round(float(h1_sl), 2),
                "h1_dir": direction,
                "score": score,
                "wr": bool(wr), "ob": bool(az and zt == "OB"),
                "fvg": bool(az and zt == "FVG"), "lq": bool(lq),
            })

        if len(results) >= max_entries:
            break

    print()
    return results


def extract_windows(results, entry_df, upper_df, m5_df, m1_before=120, m1_after=60):
    """Extract candle windows around each entry for charting."""
    upper_times = upper_df["time"].values
    m5_times = m5_df["time"].values

    def _ohlc(df, start, end):
        w = df.iloc[start:end]
        return {
            "times": w["time"].dt.strftime("%Y-%m-%d %H:%M").tolist(),
            "opens": [round(float(x), 2) for x in w["open"].values],
            "highs": [round(float(x), 2) for x in w["high"].values],
            "lows": [round(float(x), 2) for x in w["low"].values],
            "closes": [round(float(x), 2) for x in w["close"].values],
        }

    for rec in results:
        idx = rec["idx"]
        tt = pd.Timestamp(rec["time"])

        # M1
        s = max(0, idx - m1_before)
        e = min(len(entry_df), idx + m1_after)
        rec["m1"] = _ohlc(entry_df, s, e)
        rec["m1"]["entry_bar"] = idx - s

        # H1
        h1i = int(np.searchsorted(upper_times, tt.to_datetime64(), side="right")) - 1
        h1i = max(0, min(h1i, len(upper_df) - 1))
        h1s = max(0, h1i - 50)
        h1e = min(len(upper_df), h1i + 20)
        rec["h1"] = _ohlc(upper_df, h1s, h1e)
        rec["h1"]["trade_bar"] = h1i - h1s

        # M5
        m5i = int(np.searchsorted(m5_times, tt.to_datetime64(), side="right")) - 1
        m5i = max(0, min(m5i, len(m5_df) - 1))
        m5s = max(0, m5i - 60)
        m5e = min(len(m5_df), m5i + 30)
        rec["m5"] = _ohlc(m5_df, m5s, m5e)
        rec["m5"]["trade_bar"] = m5i - m5s

    return results


def generate_html(results, output_path):
    """Generate interactive HTML with 5 trade examples."""
    data_json = json.dumps(results, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<title>M5 Impulse OTE — Entry Examples</title>
<script src="https://cdn.plot.ly/plotly-2.35.0.min.js"></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#0f0f1a; color:#e0e0e0; font-family:'Segoe UI',system-ui,sans-serif; padding:16px; }}
h1 {{ color:#fff; font-size:22px; margin-bottom:4px; }}
.subtitle {{ color:#888; font-size:13px; margin-bottom:16px; }}
.trade-card {{ background:#161625; border:1px solid #2a2a4a; border-radius:8px; margin-bottom:24px; overflow:hidden; }}
.trade-header {{ padding:12px 16px; border-bottom:1px solid #2a2a4a; display:flex; align-items:center; gap:16px; }}
.trade-header .num {{ font-size:24px; font-weight:700; color:#2196F3; }}
.trade-header .dir {{ font-size:18px; font-weight:700; }}
.trade-header .dir.buy {{ color:#26a69a; }}
.trade-header .dir.sell {{ color:#ef5350; }}
.trade-header .meta {{ font-size:13px; color:#aaa; }}
.trade-header .rr {{ font-size:16px; font-weight:600; color:#ffd740; }}
.charts-row {{ display:flex; height:320px; }}
.chart-cell {{ flex:1; position:relative; }}
.chart-divider {{ width:1px; background:#2a2a4a; }}
.tf-label {{ position:absolute; top:4px; left:8px; font-size:10px; color:#666; z-index:10; font-weight:700; letter-spacing:0.5px; pointer-events:none; }}
.explain {{ padding:16px; background:#12121f; border-top:1px solid #2a2a4a; font-size:13px; line-height:1.8; }}
.explain h3 {{ color:#2196F3; font-size:14px; margin-bottom:8px; }}
.explain .step {{ margin-bottom:6px; }}
.explain .step-num {{ display:inline-block; width:22px; height:22px; background:#2196F3; color:#fff; text-align:center; line-height:22px; border-radius:50%; font-size:11px; font-weight:700; margin-right:6px; }}
.explain .tag {{ display:inline-block; padding:1px 8px; border-radius:3px; font-size:11px; font-weight:600; margin-left:4px; }}
.tag-ote {{ background:#1a3a5a; color:#64b5f6; }}
.tag-ob {{ background:#1a3a2a; color:#81c784; }}
.tag-fvg {{ background:#3a2a1a; color:#ffb74d; }}
.tag-wr {{ background:#3a1a3a; color:#ce93d8; }}
.tag-lq {{ background:#1a3a3a; color:#4dd0e1; }}
.levels-table {{ margin-top:8px; }}
.levels-table td {{ padding:2px 12px 2px 0; font-size:12px; }}
.levels-table .label {{ color:#888; }}
.levels-table .val {{ font-weight:600; }}
.levels-table .val.m5 {{ color:#ffd740; }}
.levels-table .val.m1 {{ color:#999; }}
.diff-note {{ margin-top:8px; padding:8px 12px; background:#1a2a1a; border-left:3px solid #4caf50; border-radius:0 4px 4px 0; font-size:12px; color:#a5d6a7; }}
</style>
</head>
<body>
<h1>M5 Impulse OTE — Entry Examples</h1>
<p class="subtitle">weinkya手法修正: OTEをM5インパルス波から算出（旧: M1直近スイング）</p>

<div id="cards"></div>

<script>
const DATA = {data_json};

const DARK = {{
    paper_bgcolor: '#161625',
    plot_bgcolor: '#161625',
    font: {{ color: '#ccc', size: 10 }},
    xaxis: {{ gridcolor: '#1e1e35', showgrid: true, zeroline: false }},
    yaxis: {{ gridcolor: '#1e1e35', showgrid: true, zeroline: false, side: 'right' }},
    margin: {{ l: 8, r: 50, t: 8, b: 28 }},
}};

function makeCandle(ohlc, name) {{
    return {{
        type: 'candlestick',
        x: ohlc.times,
        open: ohlc.opens, high: ohlc.highs, low: ohlc.lows, close: ohlc.closes,
        increasing: {{ line: {{ color: '#26a69a' }}, fillcolor: '#26a69a' }},
        decreasing: {{ line: {{ color: '#ef5350' }}, fillcolor: '#ef5350' }},
        name: name,
        showlegend: false,
    }};
}}

function renderTrade(rec, idx) {{
    const card = document.createElement('div');
    card.className = 'trade-card';

    const dirClass = rec.dir > 0 ? 'buy' : 'sell';
    const dirStr = rec.dir_str;
    const tags = [];
    if (rec.ob) tags.push('<span class="tag tag-ob">OB</span>');
    if (rec.fvg) tags.push('<span class="tag tag-fvg">FVG</span>');
    if (rec.wr) tags.push('<span class="tag tag-wr">WR</span>');
    if (rec.lq) tags.push('<span class="tag tag-lq">LQ</span>');

    card.innerHTML = `
        <div class="trade-header">
            <span class="num">#${{idx + 1}}</span>
            <span class="dir ${{dirClass}}">${{dirStr}}</span>
            <span class="meta">${{rec.time_jst}} JST</span>
            <span class="rr">RR ${{rec.rr}}</span>
            <span class="meta">Score: ${{rec.score}}</span>
            <span>${{tags.join(' ')}}</span>
        </div>
        <div class="charts-row">
            <div class="chart-cell" id="h1_${{idx}}"><span class="tf-label">H1</span></div>
            <div class="chart-divider"></div>
            <div class="chart-cell" id="m5_${{idx}}"><span class="tf-label">M5 (OTE Source)</span></div>
            <div class="chart-divider"></div>
            <div class="chart-cell" id="m1_${{idx}}"><span class="tf-label">M1 (Entry)</span></div>
        </div>
        <div class="explain" id="exp_${{idx}}"></div>
    `;
    document.getElementById('cards').appendChild(card);

    // --- H1 Chart ---
    const h1Traces = [makeCandle(rec.h1, 'H1')];
    const h1Layout = {{ ...DARK, xaxis: {{ ...DARK.xaxis, rangeslider: {{ visible: false }} }} }};
    // H1 BOS direction arrow
    const h1shapes = [];
    if (rec.h1_sh > 0) {{
        h1shapes.push({{ type: 'line', y0: rec.h1_sh, y1: rec.h1_sh, x0: 0, x1: 1, xref: 'paper', line: {{ color: '#26a69a', width: 1, dash: 'dot' }} }});
        h1shapes.push({{ type: 'line', y0: rec.h1_sl, y1: rec.h1_sl, x0: 0, x1: 1, xref: 'paper', line: {{ color: '#ef5350', width: 1, dash: 'dot' }} }});
    }}
    h1Layout.shapes = h1shapes;
    const h1Ann = [];
    h1Ann.push({{ x: rec.h1.times[rec.h1.trade_bar], y: rec.dir > 0 ? rec.h1_sl : rec.h1_sh,
        text: rec.h1_dir > 0 ? '▲ BOS Bullish' : '▼ BOS Bearish',
        showarrow: false, font: {{ color: rec.h1_dir > 0 ? '#26a69a' : '#ef5350', size: 11 }} }});
    h1Layout.annotations = h1Ann;
    Plotly.newPlot(`h1_${{idx}}`, h1Traces, h1Layout, {{ responsive: true, displayModeBar: false }});

    // --- M5 Chart (OTE Source) ---
    const m5Traces = [makeCandle(rec.m5, 'M5')];
    const m5Layout = {{ ...DARK, xaxis: {{ ...DARK.xaxis, rangeslider: {{ visible: false }} }} }};
    const m5shapes = [];
    // M5 impulse swing lines
    m5shapes.push({{ type: 'line', y0: rec.m5_impulse_high, y1: rec.m5_impulse_high, x0: 0, x1: 1, xref: 'paper',
        line: {{ color: '#ffd740', width: 2 }} }});
    m5shapes.push({{ type: 'line', y0: rec.m5_impulse_low, y1: rec.m5_impulse_low, x0: 0, x1: 1, xref: 'paper',
        line: {{ color: '#ffd740', width: 2 }} }});
    // OTE zone shading
    m5shapes.push({{ type: 'rect', y0: rec.ote_786, y1: rec.ote_618, x0: 0, x1: 1, xref: 'paper',
        fillcolor: 'rgba(33,150,243,0.15)', line: {{ width: 0 }} }});
    // Fib lines
    m5shapes.push({{ type: 'line', y0: rec.ote_618, y1: rec.ote_618, x0: 0, x1: 1, xref: 'paper',
        line: {{ color: '#64b5f6', width: 1, dash: 'dash' }} }});
    m5shapes.push({{ type: 'line', y0: rec.ote_786, y1: rec.ote_786, x0: 0, x1: 1, xref: 'paper',
        line: {{ color: '#64b5f6', width: 1, dash: 'dash' }} }});
    m5shapes.push({{ type: 'line', y0: rec.mid50, y1: rec.mid50, x0: 0, x1: 1, xref: 'paper',
        line: {{ color: '#666', width: 1, dash: 'dot' }} }});
    m5Layout.shapes = m5shapes;
    const m5Ann = [
        {{ x: 1, xref: 'paper', y: rec.m5_impulse_high, text: `M5 High ${{rec.m5_impulse_high}}`, showarrow: false,
            xanchor: 'right', font: {{ color: '#ffd740', size: 10 }} }},
        {{ x: 1, xref: 'paper', y: rec.m5_impulse_low, text: `M5 Low ${{rec.m5_impulse_low}}`, showarrow: false,
            xanchor: 'right', font: {{ color: '#ffd740', size: 10 }} }},
        {{ x: 1, xref: 'paper', y: rec.ote_618, text: '0.618', showarrow: false,
            xanchor: 'right', font: {{ color: '#64b5f6', size: 9 }} }},
        {{ x: 1, xref: 'paper', y: rec.ote_786, text: '0.786', showarrow: false,
            xanchor: 'right', font: {{ color: '#64b5f6', size: 9 }} }},
        {{ x: 1, xref: 'paper', y: rec.mid50, text: '50%', showarrow: false,
            xanchor: 'right', font: {{ color: '#888', size: 9 }} }},
    ];
    m5Layout.annotations = m5Ann;
    Plotly.newPlot(`m5_${{idx}}`, m5Traces, m5Layout, {{ responsive: true, displayModeBar: false }});

    // --- M1 Chart (Entry) ---
    const m1Traces = [makeCandle(rec.m1, 'M1')];
    const m1Layout = {{ ...DARK, xaxis: {{ ...DARK.xaxis, rangeslider: {{ visible: false }} }} }};
    const m1shapes = [];
    // OTE zone
    m1shapes.push({{ type: 'rect', y0: rec.ote_786, y1: rec.ote_618, x0: 0, x1: 1, xref: 'paper',
        fillcolor: 'rgba(33,150,243,0.12)', line: {{ width: 0 }} }});
    // Entry line
    m1shapes.push({{ type: 'line', y0: rec.entry, y1: rec.entry, x0: 0, x1: 1, xref: 'paper',
        line: {{ color: '#2196F3', width: 2 }} }});
    // SL line
    m1shapes.push({{ type: 'line', y0: rec.sl, y1: rec.sl, x0: 0, x1: 1, xref: 'paper',
        line: {{ color: '#ef5350', width: 1.5, dash: 'dash' }} }});
    // TP line
    m1shapes.push({{ type: 'line', y0: rec.tp, y1: rec.tp, x0: 0, x1: 1, xref: 'paper',
        line: {{ color: '#26a69a', width: 1.5, dash: 'dash' }} }});
    // Old M1 swing range for comparison
    m1shapes.push({{ type: 'line', y0: rec.m1_sw_high, y1: rec.m1_sw_high, x0: 0, x1: 0.3, xref: 'paper',
        line: {{ color: '#666', width: 1, dash: 'dot' }} }});
    m1shapes.push({{ type: 'line', y0: rec.m1_sw_low, y1: rec.m1_sw_low, x0: 0, x1: 0.3, xref: 'paper',
        line: {{ color: '#666', width: 1, dash: 'dot' }} }});
    m1Layout.shapes = m1shapes;
    const entryBar = rec.m1.entry_bar;
    const m1Ann = [
        {{ x: rec.m1.times[entryBar], y: rec.entry, text: `Entry ${{rec.entry}}`,
            showarrow: true, arrowhead: 2, arrowcolor: '#2196F3', font: {{ color: '#2196F3', size: 10 }} }},
        {{ x: 0, xref: 'paper', y: rec.sl, text: `SL ${{rec.sl}}`, showarrow: false,
            font: {{ color: '#ef5350', size: 9 }} }},
        {{ x: 0, xref: 'paper', y: rec.tp, text: `TP ${{rec.tp}}`, showarrow: false,
            font: {{ color: '#26a69a', size: 9 }} }},
    ];
    m1Layout.annotations = m1Ann;
    Plotly.newPlot(`m1_${{idx}}`, m1Traces, m1Layout, {{ responsive: true, displayModeBar: false }});

    // --- Explanation ---
    const oteRange = Math.abs(rec.m5_impulse_high - rec.m5_impulse_low).toFixed(1);
    const m1Range = Math.abs(rec.m1_sw_high - rec.m1_sw_low).toFixed(1);
    const risk = Math.abs(rec.entry - rec.sl).toFixed(1);
    const confluences = [];
    if (rec.ob) confluences.push('Order Block');
    if (rec.fvg) confluences.push('FVG');
    if (rec.wr) confluences.push('Wick Rejection');
    if (rec.lq) confluences.push('Liquidity Swept');
    const confStr = confluences.length ? confluences.join(' + ') : 'なし';

    document.getElementById(`exp_${{idx}}`).innerHTML = `
        <h3>エントリー解説 #${{idx + 1}}</h3>
        <div class="step"><span class="step-num">1</span>
            <b>H1環境認識:</b> ${{rec.h1_dir > 0 ? 'BOS上昇トレンド ▲' : 'BOS下降トレンド ▼'}}
            — H1 Swing: ${{rec.h1_sl}} → ${{rec.h1_sh}}</div>
        <div class="step"><span class="step-num">2</span>
            <b>M5インパルス波:</b> <span style="color:#ffd740">${{rec.m5_impulse_low}} → ${{rec.m5_impulse_high}}</span>
            (レンジ: ${{oteRange}}pt)
            — ここにフィボを引いてOTEゾーンを算出</div>
        <div class="step"><span class="step-num">3</span>
            <b>OTEゾーン (M5 Fib 0.618-0.786):</b> <span style="color:#64b5f6">${{rec.ote_618}} ~ ${{rec.ote_786}}</span>
            — 50%ライン: ${{rec.mid50}}</div>
        <div class="step"><span class="step-num">4</span>
            <b>M1 PA確認:</b> 価格 ${{rec.entry}} がOTEゾーン内 → ${{dirStr}}エントリー
            — コンフルエンス: ${{confStr}}</div>
        <div class="step"><span class="step-num">5</span>
            <b>SL/TP:</b> SL=${{rec.sl}} (M5インパルス波${{rec.dir > 0 ? '安値' : '高値'}}-${{SL_BUFFER}}pt)
            TP=${{rec.tp}} (H1 Swing ${{rec.dir > 0 ? 'High' : 'Low'}})
            Risk=${{risk}}pt RR=${{rec.rr}}</div>
        <div class="diff-note">
            <b>旧ロジックとの差分:</b> 旧M1スイング: ${{rec.m1_sw_low}} → ${{rec.m1_sw_high}} (レンジ${{m1Range}}pt)
            → <b>新M5インパルス: ${{rec.m5_impulse_low}} → ${{rec.m5_impulse_high}} (レンジ${{oteRange}}pt)</b>
            — M5の構造的スイングでOTEを引くことで、ノイズではなく意味のあるリトレースメントを捉えている
        </div>
    `;
}}

DATA.forEach((rec, i) => renderTrade(rec, i));
</script>
</body>
</html>"""

    Path(output_path).write_text(html, encoding="utf-8")
    print(f"\nSaved: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="M5 Impulse OTE Examples")
    parser.add_argument("--session", default="tokyo-lnny",
                        choices=list(SESSION_PRESETS.keys()))
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--days", type=int, default=49)
    args = parser.parse_args()

    print("Initializing MT5...")
    if not mt5.initialize():
        print("MT5 init failed")
        return
    if not mt5.symbol_info(SYMBOL):
        print(f"Symbol {SYMBOL} not found")
        mt5.shutdown()
        return

    m1_bars = args.days * 24 * 60
    h1_bars = args.days * 24

    print(f"Loading data ({args.days} days)...")
    print("  M1...", end=" ", flush=True)
    m1_raw = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, m1_bars)
    print(f"{len(m1_raw)} bars")
    print("  H1...", end=" ", flush=True)
    h1_raw = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, h1_bars)
    print(f"{len(h1_raw)} bars")
    mt5.shutdown()

    m1 = pd.DataFrame(m1_raw)
    m1["time"] = pd.to_datetime(m1["time"], unit="s")
    h1 = pd.DataFrame(h1_raw)
    h1["time"] = pd.to_datetime(h1["time"], unit="s")
    # M5 from M1 resample (same as trade_report.py)
    m5 = m1.set_index("time").resample("5min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"}
    ).dropna().reset_index()

    print(f"  M1: {len(m1)} | H1: {len(h1)} | M5: {len(m5)}")
    print(f"Scanning for entries ({args.session})...")

    entries = find_entries(m1, h1, m5, session=args.session, max_entries=args.count)
    print(f"Found {len(entries)} entries")

    if not entries:
        print("No entries found. Try a different session or more days.")
        return

    print("Extracting chart windows...")
    entries = extract_windows(entries, m1, h1, m5)

    out = str(Path(__file__).parent / "m5_ote_examples.html")
    generate_html(entries, out)
    webbrowser.open(out)


if __name__ == "__main__":
    main()
