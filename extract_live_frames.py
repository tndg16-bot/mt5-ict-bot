"""Extract key frames from weinkya's 5 live trading streams.
Focus: entry decisions, OTE drawing, OB/FVG judgment, market recognition."""
import subprocess, os

OUT_DIR = os.path.join(os.path.dirname(__file__), "screenshots", "live")
os.makedirs(OUT_DIR, exist_ok=True)

VIDEOS = {
    # Video 1: x9CmdvRQkcE — 4/1 XAUUSD & BTC Live
    "x9CmdvRQkcE": {
        1932: "v1_32m12_breaker_OB_entry_zone",
        2677: "v1_44m37_conversion_point_edge",
        4058: "v1_67m38_SSL_levels_identification",
        1620: "v1_27m00_pyramiding_pullback",
        612:  "v1_10m12_daily_candle_bias",
    },
    # Video 2: fzd1i4w_Psw — Post-Trump rally analysis
    "fzd1i4w_Psw": {
        606:  "v2_10m06_renoji_pattern_tokyo_drop",
        933:  "v2_15m33_breaker_OB_H1_confirm",
        1532: "v2_25m32_OTE_max_retracement",
        2530: "v2_42m10_timeframe_alignment_rule",
        4462: "v2_74m22_BTC_fib_OTE_retest",
        1174: "v2_19m34_fib_TP_impulse_wave",
        1267: "v2_21m07_V_recovery_rare_pullback",
        4837: "v2_80m37_ICT_is_just_vocabulary",
    },
    # Video 3: rSnYD7734Ww — Gold structure analysis
    "rSnYD7734Ww": {
        1022: "v3_17m02_BOS_fibo_OTE_retracement",
        1071: "v3_17m51_5min_inside_H1_OB",
        1348: "v3_22m28_fibonacci_framework",
        1747: "v3_29m07_CISD_vs_MSS",
        2096: "v3_34m56_granville_200EMA",
        1891: "v3_31m31_TP_nearest_swing",
        2339: "v3_38m58_avoid_wave3_extension",
        1398: "v3_23m18_multitimeframe_OTE",
    },
    # Video 4: ryzcuZxJsCo — 3/14 NY session shorts
    "ryzcuZxJsCo": {
        1427: "v4_23m47_MSS_BOS_entry_logic",
        2112: "v4_35m12_purple_box_breaker_OTE",
        2281: "v4_38m01_breaker_OB_plus_OTE",
        2564: "v4_42m44_15min_candle_confirmation",
        3602: "v4_60m02_1min_CISD_timing",
        4138: "v4_68m58_bearish_thesis_structure",
        2750: "v4_45m50_waiting_is_key",
        577:  "v4_09m37_short_only_until_reversal",
    },
    # Video 5: v21GPbfl7-o — London session
    "v21GPbfl7-o": {
        421:  "v5_07m01_15min_MSS_identification",
        486:  "v5_08m06_fib_OTE_from_swing",
        517:  "v5_08m37_1min_PA_at_OTE",
        720:  "v5_12m00_SSL_taken_higher_low",
        2757: "v5_45m57_5min_structure_shift",
        536:  "v5_08m56_breaker_OB_entry",
        1786: "v5_29m47_BSL_SSL_imbalance",
        3767: "v5_62m47_SL_at_OB_trailing",
    },
}

total = sum(len(v) for v in VIDEOS.values())
done = 0

for vid_id, timestamps in VIDEOS.items():
    url = f"https://www.youtube.com/watch?v={vid_id}"
    for ts, name in sorted(timestamps.items()):
        done += 1
        jpg = os.path.join(OUT_DIR, f"{name}.jpg")
        if os.path.exists(jpg):
            print(f"[{done}/{total}] Skip: {name}")
            continue

        tmp_mp4 = os.path.join(OUT_DIR, f"tmp_{name}.mp4")
        mm, ss = divmod(ts, 60)
        print(f"[{done}/{total}] {name} ({mm:02d}:{ss:02d}) ...")

        # Download 1-second clip at timestamp
        r = subprocess.run([
            "yt-dlp", "--no-warnings",
            "-f", "18",           # 360p mp4
            "--download-sections", f"*{ts}-{ts+1}",
            "--force-keyframes-at-cuts",
            "-o", tmp_mp4,
            url,
        ], capture_output=True, text=True, timeout=180)

        if r.returncode != 0:
            print(f"  yt-dlp FAIL: {r.stderr[:200]}")
            continue

        # Extract first frame as JPEG
        subprocess.run([
            "ffmpeg", "-y", "-i", tmp_mp4,
            "-vframes", "1", "-q:v", "2", jpg,
        ], capture_output=True, timeout=30)

        if os.path.exists(tmp_mp4):
            os.remove(tmp_mp4)

        if os.path.exists(jpg):
            sz = os.path.getsize(jpg)
            print(f"  OK ({sz} bytes)")
        else:
            print(f"  FAIL")

print(f"\nDone! Extracted frames in: {OUT_DIR}")
for f in sorted(os.listdir(OUT_DIR)):
    if f.endswith(".jpg"):
        print(f"  {f}")
