"""Extract specific frames from weinkya's L.05 FX lesson video.

L.05: MTF (Multi-TimeFrame) Entry Method - H1->M5->M1 Cascade
Duration: ~14:50 (approximately 890 seconds)
YouTube: https://www.youtube.com/watch?v=7Gj4jIRYBEU
"""
import subprocess, os, sys

URL = "https://www.youtube.com/watch?v=7Gj4jIRYBEU"
OUT_DIR = os.path.join(os.path.dirname(__file__), "screenshots", "L05")
os.makedirs(OUT_DIR, exist_ok=True)

# Key timestamps: seconds -> filename
# Based on transcript analysis
TIMESTAMPS = {
    30:   "01_00m30_MTF_intro",                # Intro: MTF concept, H1->M5->M1 overview
    75:   "02_01m15_MTF_combos",               # Recommended MTF combinations (H1+M5, H4+M15, M5+10s)
    135:  "03_02m15_H1_trend_setup",           # H1 trend with LL pattern, MSS breakout point
    195:  "04_03m15_dont_buy_immediately",      # Don't buy immediately after MSS - wait for pullback
    270:  "05_04m30_M5_downtrend_analysis",     # M5 downtrend within H1 uptrend - finding the pivot
    360:  "06_06m00_M5_MSS_confirmation",       # M5 MSS confirmed - both H1 and M5 now aligned upward
    440:  "07_07m20_M1_entry_breaker_OB",       # M1 entry: Breaker OB + MSS on M1 for precise long
    540:  "08_09m00_RR4_target_achieved",       # RR4 target hit - trend continuation proven
    630:  "09_10m30_trend_continuation_RR13",   # Trend continuation trade - potential RR13
    780:  "10_13m00_BOS_TP_at_prev_high",       # BOS TP target = previous high, sweep patterns
}

for ts, name in TIMESTAMPS.items():
    jpg = os.path.join(OUT_DIR, f"{name}.jpg")
    if os.path.exists(jpg):
        print(f"Skip (exists): {jpg}")
        continue

    tmp_mp4 = os.path.join(OUT_DIR, f"tmp_{name}.mp4")
    print(f"[{name}] Downloading 1s at {ts}s ...")

    # Download 1-second clip
    r = subprocess.run([
        "yt-dlp", "--no-warnings",
        "-f", "18",           # 360p mp4
        "--download-sections", f"*{ts}-{ts+1}",
        "--force-keyframes-at-cuts",
        "-o", tmp_mp4,
        URL,
    ], capture_output=True, text=True, timeout=120)

    if r.returncode != 0:
        print(f"  yt-dlp FAIL: {r.stderr[:300]}")
        continue

    # Extract first frame
    subprocess.run([
        "ffmpeg", "-y", "-i", tmp_mp4,
        "-vframes", "1", "-q:v", "2", jpg,
    ], capture_output=True, timeout=30)

    if os.path.exists(tmp_mp4):
        os.remove(tmp_mp4)

    if os.path.exists(jpg):
        sz = os.path.getsize(jpg)
        print(f"  OK: {jpg} ({sz} bytes)")
    else:
        print(f"  FAIL: no jpg produced")

print("\nDone. Files:")
for f in sorted(os.listdir(OUT_DIR)):
    print(f"  {f}")
