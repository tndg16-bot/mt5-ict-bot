"""
weinkya配信 vs BOTエントリー比較チャート
配信の同じ時間帯のMT5データでBOTロジックを走らせ、実際のエントリーと比較する。

Video 4: 2026-03-13 UTC NY session (JST 3/14) — SELL entries
Video 5: 2026-03-10 UTC London session — SELL entries (based on price range ~5,200)
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import json
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ict_strategy import (
    detect_swings, detect_bos_and_mss, check_mss_broken,
    get_recent_swing_range, check_strong_candle,
    detect_entry_mss, check_in_ote_zone, check_wick_rejection,
    detect_order_blocks, detect_fvg, check_price_at_ob_or_fvg,
    get_m5_pullback_result, check_sharp_move_cooldown,
    check_liquidity_swept, calc_confluence_score, score_to_min_rr,
)

SYMBOL = "XAUUSDm"
SWING_PERIOD = 3
SL_BUFFER = 2.0
MAX_SL = 20.0
MIN_RR = 3.0
CANDLE_RATIO = 0.50
JST = timezone(timedelta(hours=9))

# ─── weinkya's actual entries (from screenshots + transcripts) ───
WEINKYA_ENTRIES = [
    {
        "label": "V4 #1: Breaker OB + OTE SELL",
        "video": "Video 4 (3/14 NY session shorts)",
        "date_utc": "2026-03-13",
        "approx_utc_hour": 13.5,  # ~13:30 UTC
        "direction": -1,
        "entry_price_approx": 5112,  # From screenshot: OTE zone 5,107-5,122
        "ote_zone": [5107, 5122],    # Purple box / breaker area from M5
        "sl_approx": 5145,           # Above BSL 5,145.95
        "tp_approx": 5015,           # Target: low ~5,015
        "notes": "M5で5,145→5,085の下落後、5,107-5,122のBreaker OB+OTEゾーンへの戻りでSELL。15分足実体確認後エントリー。",
        "m5_impulse": [5085, 5145],  # M5 impulse swing (down from BSL to near BSL)
    },
    {
        "label": "V4 #2: 1min CISD SELL (deeper entry)",
        "video": "Video 4 (3/14 NY session shorts)",
        "date_utc": "2026-03-13",
        "approx_utc_hour": 14.0,
        "direction": -1,
        "entry_price_approx": 5105,
        "ote_zone": [5100, 5115],
        "sl_approx": 5125,
        "tp_approx": 5035,
        "notes": "M1でCISD確認後の追加SELL。1分足の構造転換でエントリータイミングを取る。",
        "m5_impulse": [5085, 5125],
    },
    {
        "label": "V4 #3: Pyramid SELL @5114",
        "video": "Video 4 (3/14 NY session shorts)",
        "date_utc": "2026-03-13",
        "approx_utc_hour": 14.5,
        "direction": -1,
        "entry_price_approx": 5114,
        "ote_zone": [5107, 5122],
        "sl_approx": 5117.5,
        "tp_approx": 5014,
        "notes": "ピラミッディング追加SELL。SL 5117.5。+300pips到達。CRT日足TP 5014。",
        "m5_impulse": [5085, 5128],
    },
    # --- Video 1 (v21GPbfl7-o): ~March 6 UTC, London session ---
    {
        "label": "V1 #1: Breaker OB LONG @5087",
        "video": "Video 1 (3/6 London session — 逆張りLONG)",
        "date_utc": "2026-03-06",
        "approx_utc_hour": 11.0,
        "direction": 1,
        "entry_price_approx": 5087,
        "ote_zone": [5070, 5095],
        "sl_approx": 5062,
        "tp_approx": 5125,
        "notes": "前日NY急落後のLondon session。Breaker OBゾーンでロング。SL 5087(OBレベル)、TP 5125(当日高値)。逆張り注意。",
        "m5_impulse": [5051, 5100],
    },
    # --- Video 5 (x9CmdvRQkcE): April 1 UTC, NY session ---
    {
        "label": "V5 #1: Counter-trend SHORT @~4750",
        "video": "Video 5 (4/1 NY session — 逆張りSHORT)",
        "date_utc": "2026-04-01",
        "approx_utc_hour": 14.0,
        "direction": -1,
        "entry_price_approx": 4750,
        "ote_zone": [4740, 4770],
        "sl_approx": 4755,
        "tp_approx": 4700,
        "notes": "金爆上げ後の逆張りSHORT。$500×2口座。SL 4747-4755。逆張り明言。前日RR17のロング利確後。",
        "m5_impulse": [4700, 4800],
    },
    # --- Video 2 (fzd1i4w_Psw): ~March 27 UTC, LONG ---
    {
        "label": "V2 #1: Pullback LONG (SL 4395)",
        "video": "Video 2 (3/27頃 — ロング、Trump相場回復)",
        "date_utc": "2026-03-27",
        "approx_utc_hour": 12.0,
        "direction": 1,
        "entry_price_approx": 4420,
        "ote_zone": [4390, 4430],
        "sl_approx": 4395,
        "tp_approx": 4550,
        "notes": "March大暴落(4098)からの回復相場。SL 4395→4399→4430とトレイリング。BOSラインで部分利確。",
        "m5_impulse": [4375, 4500],
    },
]


def load_data(date_str, hours_before=24, hours_after=12):
    """Load M1, M5, H1 data around a specific date."""
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    start = dt - timedelta(hours=hours_before)
    end = dt + timedelta(hours=hours_after)

    m1 = mt5.copy_rates_range(SYMBOL, mt5.TIMEFRAME_M1, start, end)
    h1 = mt5.copy_rates_range(SYMBOL, mt5.TIMEFRAME_H1,
                               start - timedelta(days=5), end)

    m1_df = pd.DataFrame(m1)
    m1_df["time"] = pd.to_datetime(m1_df["time"], unit="s")
    h1_df = pd.DataFrame(h1)
    h1_df["time"] = pd.to_datetime(h1_df["time"], unit="s")

    # M5 from M1 resample
    m5_df = m1_df.set_index("time").resample("5min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"}
    ).dropna().reset_index()

    return m1_df, m5_df, h1_df


def find_bot_signals(m1_df, m5_df, h1_df, start_hour_utc, end_hour_utc, target_date):
    """Run bot logic and find signals in the time window."""
    signals = []
    h1_times = h1_df["time"].values
    m5_times = m5_df["time"].values
    ui = mi = 0
    direction = 0
    cached_bos = 0
    h1_sh = 0.0
    h1_sl = 999999.0

    for i in range(100, len(m1_df)):
        bar = m1_df.iloc[i]
        bt = bar["time"]

        # Filter to target time window
        if bt.date() != pd.Timestamp(target_date).date():
            # Still update upper TF
            while ui < len(h1_times) - 1 and h1_times[ui + 1] <= bt:
                ui += 1
            us = max(0, ui - 99)
            if ui + 1 - us >= 10:
                usl = h1_df.iloc[us:ui + 1].reset_index(drop=True)
                usw = detect_swings(usl, SWING_PERIOD)
                tr = detect_bos_and_mss(usw)
                cached_bos = tr.bos_count
                if tr.direction != 0 and tr.mss_level > 0:
                    direction = 0 if check_mss_broken(usl, tr.mss_level, tr.direction) else tr.direction
                _sh, _sl = get_recent_swing_range(usw)
                if _sh > 0 and _sl < 999999:
                    h1_sh, h1_sl = _sh, _sl
            continue

        hour_utc = bt.hour + bt.minute / 60
        if hour_utc < start_hour_utc or hour_utc > end_hour_utc:
            # Update TF indices
            while ui < len(h1_times) - 1 and h1_times[ui + 1] <= bt:
                ui += 1
            us = max(0, ui - 99)
            if ui + 1 - us >= 10:
                usl = h1_df.iloc[us:ui + 1].reset_index(drop=True)
                usw = detect_swings(usl, SWING_PERIOD)
                tr = detect_bos_and_mss(usw)
                cached_bos = tr.bos_count
                if tr.direction != 0 and tr.mss_level > 0:
                    direction = 0 if check_mss_broken(usl, tr.mss_level, tr.direction) else tr.direction
                _sh, _sl = get_recent_swing_range(usw)
                if _sh > 0 and _sl < 999999:
                    h1_sh, h1_sl = _sh, _sl
            continue

        # Upper TF update
        while ui < len(h1_times) - 1 and h1_times[ui + 1] <= bt:
            ui += 1
        us = max(0, ui - 99)
        if ui + 1 - us >= 10:
            usl = h1_df.iloc[us:ui + 1].reset_index(drop=True)
            usw = detect_swings(usl, SWING_PERIOD)
            tr = detect_bos_and_mss(usw)
            cached_bos = tr.bos_count
            if tr.direction != 0 and tr.mss_level > 0:
                direction = 0 if check_mss_broken(usl, tr.mss_level, tr.direction) else tr.direction
            _sh, _sl = get_recent_swing_range(usw)
            if _sh > 0 and _sl < 999999:
                h1_sh, h1_sl = _sh, _sl

        if direction == 0:
            continue

        # M5 impulse
        while mi < len(m5_times) - 1 and m5_times[mi + 1] <= bt:
            mi += 1
        ms = max(0, mi - 59)
        if mi + 1 - ms < 20:
            continue
        msl = m5_df.iloc[ms:mi + 1].reset_index(drop=True)
        m5r = get_m5_pullback_result(msl, direction, SWING_PERIOD)
        if not m5r.confirmed:
            continue

        # Sharp cooldown
        wcd = m1_df.iloc[max(0, i - 30):i + 1].reset_index(drop=True)
        if check_sharp_move_cooldown(wcd, direction, 3.0, 10):
            continue

        ws = max(0, i - 60)
        w = m1_df.iloc[ws:i + 1].reset_index(drop=True)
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

        # OTE swing: M5 impulse or M1 fallback
        if m5r.impulse_high > 0 and m5r.impulse_low > 0 and m5r.impulse_high > m5r.impulse_low:
            sh, sl_ = m5r.impulse_high, m5r.impulse_low
        else:
            sh, sl_ = m1_sh, m1_sl

        rng = sh - sl_
        mid = sl_ + rng * 0.5
        p = bar["close"]
        pb = m1_df.iloc[i - 1]

        wr = check_wick_rejection(w, esw, direction)
        obs = detect_order_blocks(w)
        fvgs = detect_fvg(w, min_body_atr_ratio=1.0)
        az, zt = check_price_at_ob_or_fvg(p, obs, fvgs, direction, 2.0, 1.5, True)
        lq = check_liquidity_swept(w, esw, direction)
        oq = 0.0
        if az and zt == "OB":
            for ob in reversed(obs):
                if (ob.is_bullish if direction > 0 else not ob.is_bullish) and not ob.broken:
                    oq = ob.quality
                    break

        ote_ok = check_in_ote_zone(p, sh, sl_, direction > 0)
        score = calc_confluence_score(ote_ok, az and zt == "OB", oq, az and zt == "FVG", wr, lq, True, cached_bos)

        def _check_entry(d):
            if not ote_ok:
                return None
            er = CANDLE_RATIO * (0.7 if wr else 1) * (0.8 if az else 1)
            if not check_strong_candle(pb, d, er):
                return None
            if d > 0:
                sl_p = sl_ - SL_BUFFER
                risk = p - sl_p
            else:
                sl_p = sh + SL_BUFFER
                risk = sl_p - p
            if risk <= 0 or risk > MAX_SL:
                return None
            return {"sl": sl_p, "risk": risk}

        # Minimum structural confluence (weinkya V4 lesson)
        has_confluence = az or wr or lq
        if not has_confluence:
            continue

        if direction > 0 and p < mid:
            r = _check_entry(1)
            if r:
                signals.append({
                    "time": str(bt), "time_utc": bt.strftime("%H:%M"),
                    "dir": 1, "dir_str": "BUY", "price": round(float(p), 2),
                    "sl": round(float(r["sl"]), 2),
                    "m5_high": round(float(sh), 2), "m5_low": round(float(sl_), 2),
                    "m1_high": round(float(m1_sh), 2), "m1_low": round(float(m1_sl), 2),
                    "ote_ok": ote_ok, "score": score,
                    "h1_dir": direction, "h1_sh": round(float(h1_sh), 2), "h1_sl": round(float(h1_sl), 2),
                    "wr": bool(wr), "ob": bool(az and zt == "OB"), "lq": bool(lq),
                })

        elif direction < 0 and p > mid:
            r = _check_entry(-1)
            if r:
                signals.append({
                    "time": str(bt), "time_utc": bt.strftime("%H:%M"),
                    "dir": -1, "dir_str": "SELL", "price": round(float(p), 2),
                    "sl": round(float(r["sl"]), 2),
                    "m5_high": round(float(sh), 2), "m5_low": round(float(sl_), 2),
                    "m1_high": round(float(m1_sh), 2), "m1_low": round(float(m1_sl), 2),
                    "ote_ok": ote_ok, "score": score,
                    "h1_dir": direction, "h1_sh": round(float(h1_sh), 2), "h1_sl": round(float(h1_sl), 2),
                    "wr": bool(wr), "ob": bool(az and zt == "OB"), "lq": bool(lq),
                })

    return signals


def extract_chart_data(m1_df, m5_df, h1_df, target_date, start_h, end_h):
    """Extract OHLC for charts."""
    def _ohlc(df, mask=None):
        w = df[mask] if mask is not None else df
        return {
            "times": w["time"].dt.strftime("%Y-%m-%d %H:%M").tolist(),
            "opens": [round(float(x), 2) for x in w["open"].values],
            "highs": [round(float(x), 2) for x in w["high"].values],
            "lows": [round(float(x), 2) for x in w["low"].values],
            "closes": [round(float(x), 2) for x in w["close"].values],
        }

    td = pd.Timestamp(target_date)

    # M1: wider window for context
    m1_start = td - timedelta(hours=2)
    m1_end = td + timedelta(hours=end_h - start_h + 4)
    m1_mask = (m1_df["time"] >= m1_start) & (m1_df["time"] <= m1_end)

    # M5: same window
    m5_start = td - timedelta(hours=6)
    m5_end = td + timedelta(hours=end_h - start_h + 6)
    m5_mask = (m5_df["time"] >= m5_start) & (m5_df["time"] <= m5_end)

    # H1: wider
    h1_start = td - timedelta(days=3)
    h1_end = td + timedelta(days=1)
    h1_mask = (h1_df["time"] >= h1_start) & (h1_df["time"] <= h1_end)

    return {
        "m1": _ohlc(m1_df, m1_mask),
        "m5": _ohlc(m5_df, m5_mask),
        "h1": _ohlc(h1_df, h1_mask),
    }


def generate_comparison_html(scenarios, output_path):
    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.bool_, np.integer)):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            return super().default(obj)

    data_json = json.dumps(scenarios, ensure_ascii=False, cls=NpEncoder)

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<title>weinkya配信 vs BOT — エントリー比較</title>
<script src="https://cdn.plot.ly/plotly-2.35.0.min.js"></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#0a0a14; color:#e0e0e0; font-family:'Segoe UI',system-ui,sans-serif; padding:16px; }}
h1 {{ color:#fff; font-size:22px; margin-bottom:4px; }}
.subtitle {{ color:#888; font-size:13px; margin-bottom:20px; }}

.scenario {{ background:#12121f; border:1px solid #2a2a4a; border-radius:8px; margin-bottom:32px; overflow:hidden; }}
.scenario-header {{ padding:14px 20px; background:#161630; border-bottom:1px solid #2a2a4a; }}
.scenario-header h2 {{ color:#fff; font-size:17px; margin-bottom:4px; }}
.scenario-header .video {{ color:#2196F3; font-size:12px; }}

.charts-grid {{ display:grid; grid-template-columns:1fr 1fr 1fr; height:360px; }}
.chart-cell {{ position:relative; border-right:1px solid #2a2a4a; }}
.chart-cell:last-child {{ border-right:none; }}
.tf-badge {{ position:absolute; top:8px; left:10px; z-index:20; padding:3px 10px; border-radius:4px; font-size:13px; font-weight:800; letter-spacing:1px; pointer-events:none; }}
.tf-badge.h1 {{ background:rgba(255,183,77,0.2); color:#ffb74d; border:1px solid rgba(255,183,77,0.4); }}
.tf-badge.m5 {{ background:rgba(255,215,64,0.2); color:#ffd740; border:1px solid rgba(255,215,64,0.4); }}
.tf-badge.m1 {{ background:rgba(33,150,243,0.2); color:#64b5f6; border:1px solid rgba(33,150,243,0.4); }}

.compare-section {{ display:grid; grid-template-columns:1fr 1fr; border-top:1px solid #2a2a4a; }}
.compare-box {{ padding:16px 20px; }}
.compare-box.weinkya {{ border-right:1px solid #2a2a4a; background:#0f1a0f; }}
.compare-box.bot {{ background:#0f0f1a; }}
.compare-box h3 {{ font-size:14px; margin-bottom:10px; }}
.compare-box h3.weinkya-title {{ color:#4caf50; }}
.compare-box h3.bot-title {{ color:#2196F3; }}
.compare-box .detail {{ font-size:12px; line-height:1.9; }}
.compare-box .detail .label {{ color:#888; display:inline-block; width:120px; }}
.compare-box .detail .val {{ font-weight:600; }}

.diff-banner {{ padding:12px 20px; background:#1a1a2a; border-top:1px solid #2a2a4a; font-size:13px; }}
.diff-banner .match {{ color:#4caf50; }}
.diff-banner .mismatch {{ color:#ef5350; }}
.diff-banner .partial {{ color:#ffd740; }}
</style>
</head>
<body>
<h1>weinkya配信 vs BOTエントリー比較</h1>
<p class="subtitle">配信で実際に行われたエントリー判断と、修正後BOTロジックのシグナルを同一チャートで比較</p>

<div id="app"></div>

<script>
const SCENARIOS = {data_json};

const DARK = {{
    paper_bgcolor: '#12121f',
    plot_bgcolor: '#12121f',
    font: {{ color: '#ccc', size: 10 }},
    xaxis: {{ gridcolor: '#1a1a30', showgrid: true, zeroline: false, rangeslider: {{ visible: false }} }},
    yaxis: {{ gridcolor: '#1a1a30', showgrid: true, zeroline: false, side: 'right' }},
    margin: {{ l: 8, r: 55, t: 8, b: 28 }},
}};

function candle(ohlc) {{
    return {{
        type: 'candlestick', x: ohlc.times,
        open: ohlc.opens, high: ohlc.highs, low: ohlc.lows, close: ohlc.closes,
        increasing: {{ line: {{ color: '#26a69a' }}, fillcolor: '#26a69a' }},
        decreasing: {{ line: {{ color: '#ef5350' }}, fillcolor: '#ef5350' }},
        showlegend: false,
    }};
}}

function hline(y, color, w, dash) {{
    return {{ type:'line', y0:y, y1:y, x0:0, x1:1, xref:'paper', line:{{ color, width:w||1, dash:dash||'solid' }} }};
}}

function rect(y0, y1, color) {{
    return {{ type:'rect', y0, y1, x0:0, x1:1, xref:'paper', fillcolor:color, line:{{width:0}} }};
}}

function ann(x, y, text, color, size) {{
    return {{ x, xref:'paper', y, text, showarrow:false, font:{{ color, size:size||10 }} }};
}}

SCENARIOS.forEach((sc, si) => {{
    const div = document.createElement('div');
    div.className = 'scenario';

    const wk = sc.weinkya;
    const botSigs = sc.bot_signals;
    const charts = sc.charts;

    // Header
    div.innerHTML = `
        <div class="scenario-header">
            <h2>${{wk.label}}</h2>
            <span class="video">${{wk.video}} | ${{wk.notes}}</span>
        </div>
        <div class="charts-grid">
            <div class="chart-cell"><span class="tf-badge h1">H1 環境認識</span><div id="h1_${{si}}" style="width:100%;height:100%"></div></div>
            <div class="chart-cell"><span class="tf-badge m5">M5 OTEソース</span><div id="m5_${{si}}" style="width:100%;height:100%"></div></div>
            <div class="chart-cell"><span class="tf-badge m1">M1 エントリー</span><div id="m1_${{si}}" style="width:100%;height:100%"></div></div>
        </div>
    `;

    // Compare section
    const botFirst = botSigs.length > 0 ? botSigs[0] : null;
    const botList = botSigs.map(s => `${{s.time_utc}} ${{s.dir_str}} @${{s.price}} (M5: ${{s.m5_low}}-${{s.m5_high}})`).join('<br>');

    const matchStatus = botSigs.length > 0
        ? (botSigs.some(s => s.dir === wk.direction) ? 'match' : 'mismatch')
        : 'mismatch';
    const matchLabel = matchStatus === 'match' ? '✅ 方向一致' : '❌ BOTシグナルなし';

    div.innerHTML += `
        <div class="compare-section">
            <div class="compare-box weinkya">
                <h3 class="weinkya-title">🎥 weinkya実際のエントリー</h3>
                <div class="detail">
                    <div><span class="label">方向:</span><span class="val" style="color:${{wk.direction<0?'#ef5350':'#26a69a'}}">${{wk.direction>0?'BUY':'SELL'}}</span></div>
                    <div><span class="label">エントリー:</span><span class="val">~${{wk.entry_price_approx}}</span></div>
                    <div><span class="label">OTEゾーン:</span><span class="val" style="color:#ffd740">${{wk.ote_zone[0]}} ~ ${{wk.ote_zone[1]}}</span></div>
                    <div><span class="label">M5インパルス:</span><span class="val">${{wk.m5_impulse[0]}} → ${{wk.m5_impulse[1]}}</span></div>
                    <div><span class="label">SL:</span><span class="val">~${{wk.sl_approx}}</span></div>
                    <div><span class="label">TP:</span><span class="val">~${{wk.tp_approx}}</span></div>
                </div>
            </div>
            <div class="compare-box bot">
                <h3 class="bot-title">🤖 BOTシグナル (M5 OTE修正後)</h3>
                <div class="detail">
                    ${{botSigs.length > 0 ? botList : '<span style="color:#ef5350">該当時間帯でシグナルなし</span>'}}
                    ${{botFirst ? `
                    <div style="margin-top:8px"><span class="label">H1方向:</span><span class="val">${{botFirst.h1_dir>0?'▲ Bullish':'▼ Bearish'}}</span></div>
                    <div><span class="label">M5 OTEスイング:</span><span class="val" style="color:#ffd740">${{botFirst.m5_low}} ~ ${{botFirst.m5_high}}</span></div>
                    <div><span class="label">(旧)M1スイング:</span><span class="val" style="color:#666">${{botFirst.m1_low}} ~ ${{botFirst.m1_high}}</span></div>
                    <div><span class="label">Score:</span><span class="val">${{botFirst.score}}</span> OB:${{botFirst.ob}} WR:${{botFirst.wr}} LQ:${{botFirst.lq}}</div>
                    ` : ''}}
                </div>
            </div>
        </div>
        <div class="diff-banner">
            <span class="${{matchStatus}}">${{matchLabel}}</span>
            ${{botFirst && matchStatus==='match' ? `
                — BOTエントリー @${{botFirst.price}} vs weinkya @${{wk.entry_price_approx}}
                (差: ${{Math.abs(botFirst.price - wk.entry_price_approx).toFixed(1)}}pt)
            ` : matchStatus==='mismatch' && botSigs.length===0 ? `
                — BOTはこの時間帯でエントリー条件を満たさなかった。原因を分析する必要あり。
            ` : ''}}
        </div>
    `;

    document.getElementById('app').appendChild(div);

    // ─── Render Charts ───

    // H1
    const h1L = JSON.parse(JSON.stringify(DARK));
    h1L.shapes = [
        hline(wk.sl_approx, '#ef5350', 1, 'dot'),
        hline(wk.tp_approx, '#26a69a', 1, 'dot'),
    ];
    h1L.annotations = [
        ann(1, wk.sl_approx, 'SL '+wk.sl_approx, '#ef5350'),
        ann(1, wk.tp_approx, 'TP '+wk.tp_approx, '#26a69a'),
    ];
    Plotly.newPlot(`h1_${{si}}`, [candle(charts.h1)], h1L, {{responsive:true, displayModeBar:false}});

    // M5 with Fibonacci
    const m5L = JSON.parse(JSON.stringify(DARK));
    const imp = wk.m5_impulse;
    const impRng = Math.abs(imp[1] - imp[0]);
    const isBuy = wk.direction > 0;
    // Fib levels from impulse
    const fib618 = isBuy ? imp[1] - impRng * 0.618 : imp[0] + impRng * 0.618;
    const fib786 = isBuy ? imp[1] - impRng * 0.786 : imp[0] + impRng * 0.786;
    const fib50 = (imp[0] + imp[1]) / 2;

    m5L.shapes = [
        hline(imp[0], '#ffd740', 2), hline(imp[1], '#ffd740', 2),
        rect(Math.min(fib618,fib786), Math.max(fib618,fib786), 'rgba(33,150,243,0.15)'),
        hline(fib618, '#64b5f6', 1, 'dash'), hline(fib786, '#64b5f6', 1, 'dash'),
        hline(fib50, '#666', 1, 'dot'),
        hline(wk.entry_price_approx, '#e040fb', 1.5, 'dash'),
    ];
    m5L.annotations = [
        ann(0.02, imp[1], 'Impulse H: '+imp[1], '#ffd740'),
        ann(0.02, imp[0], 'Impulse L: '+imp[0], '#ffd740'),
        ann(1, fib618, '0.618', '#64b5f6', 9),
        ann(1, fib786, '0.786', '#64b5f6', 9),
        ann(1, fib50, '50%', '#888', 9),
        ann(0.5, wk.entry_price_approx, 'weinkya entry ~'+wk.entry_price_approx, '#e040fb', 11),
    ];
    // Bot signals on M5
    botSigs.forEach(s => {{
        m5L.shapes.push(hline(s.price, '#2196F3', 1.5, 'dash'));
        m5L.annotations.push(ann(0.5, s.price+1, 'BOT '+s.time_utc+' @'+s.price, '#2196F3', 10));
    }});
    Plotly.newPlot(`m5_${{si}}`, [candle(charts.m5)], m5L, {{responsive:true, displayModeBar:false}});

    // M1 with entries
    const m1L = JSON.parse(JSON.stringify(DARK));
    m1L.shapes = [
        rect(Math.min(fib618,fib786), Math.max(fib618,fib786), 'rgba(33,150,243,0.1)'),
        hline(wk.entry_price_approx, '#e040fb', 1.5),
    ];
    m1L.annotations = [
        ann(0.02, wk.entry_price_approx, 'weinkya', '#e040fb', 10),
    ];
    botSigs.forEach(s => {{
        m1L.shapes.push(hline(s.price, '#2196F3', 1.5));
        m1L.annotations.push(ann(0.98, s.price, 'BOT @'+s.price, '#2196F3', 10));
    }});
    Plotly.newPlot(`m1_${{si}}`, [candle(charts.m1)], m1L, {{responsive:true, displayModeBar:false}});
}});
</script>
</body>
</html>"""

    Path(output_path).write_text(html, encoding="utf-8")
    print(f"Saved: {output_path}")


def main():
    print("Initializing MT5...")
    if not mt5.initialize():
        print("MT5 init failed")
        return
    if not mt5.symbol_info(SYMBOL):
        print(f"Symbol {SYMBOL} not found")
        mt5.shutdown()
        return

    scenarios = []

    for we in WEINKYA_ENTRIES:
        print(f"\n=== {we['label']} ===")
        date_str = we["date_utc"]

        print(f"  Loading data around {date_str}...")
        m1_df, m5_df, h1_df = load_data(date_str, hours_before=48, hours_after=24)
        print(f"  M1: {len(m1_df)} | M5: {len(m5_df)} | H1: {len(h1_df)}")

        # Find bot signals in the time window
        start_h = we["approx_utc_hour"] - 1
        end_h = we["approx_utc_hour"] + 2
        print(f"  Scanning UTC {start_h:.0f}:00 - {end_h:.0f}:00...")
        bot_signals = find_bot_signals(m1_df, m5_df, h1_df, start_h, end_h, date_str)
        print(f"  Found {len(bot_signals)} BOT signals")
        for s in bot_signals[:5]:
            print(f"    {s['time_utc']} {s['dir_str']} @{s['price']} M5({s['m5_low']}-{s['m5_high']}) Score={s['score']}")

        # Extract chart data
        charts = extract_chart_data(m1_df, m5_df, h1_df, date_str, int(start_h), int(end_h))

        scenarios.append({
            "weinkya": we,
            "bot_signals": bot_signals[:10],
            "charts": charts,
        })

    mt5.shutdown()

    out = str(Path(__file__).parent / "compare_live_entries.html")
    generate_comparison_html(scenarios, out)
    webbrowser.open(out)


if __name__ == "__main__":
    main()
