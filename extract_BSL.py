"""Extract specific frames from weinkya's BSL/SSL 2026 video.

BSL/SSL 2026: Internal vs External Liquidity, TP Targets
Duration: ~17:00 (approximately 1020 seconds)
YouTube: https://www.youtube.com/watch?v=IPGR3GOSM3I
"""
import subprocess, os, sys

URL = "https://www.youtube.com/watch?v=IPGR3GOSM3I"
OUT_DIR = os.path.join(os.path.dirname(__file__), "screenshots", "BSL")
os.makedirs(OUT_DIR, exist_ok=True)

# Key timestamps: seconds -> filename
# Based on transcript analysis (main content ends ~420s, rest is music)
TIMESTAMPS = {
    15:   "01_00m15_BSL_SSL_intro",              # Intro: BSL/SSL as green/red lines, IRL/ERL concept
    50:   "02_00m50_IRL_ERL_definition",          # Internal vs External liquidity definition
    100:  "03_01m40_which_target_BSL_or_SSL",     # Which target to aim: BSL (up) or SSL (down)?
    155:  "04_02m35_uptrend_target_BSL",          # Answer: In uptrend, target BSL (green line above)
    210:  "05_03m30_internal_short_trade",         # Internal BSL/SSL for short-term trades
    280:  "06_04m40_premium_discount_fibo",        # Premium/Discount zones with Fibonacci 50%
    340:  "07_05m40_LL_LL_LH_break_entry",        # LL->LL pattern, LH break = buy signal
    390:  "08_06m30_RR_calculation_example",       # RR calculation: 3.31 to 9.79 examples
    440:  "09_07m20_BSL_reached_take_profit",      # BSL reached -> take profit, don't over-hold
    500:  "10_08m20_short_vs_daytrade_split",      # Short-term (internal) vs Day trade (external) split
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
