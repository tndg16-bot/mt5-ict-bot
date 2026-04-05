"""Extract specific frames from weinkya's L.02 FX lesson video.

L.02: Order Block, Fair Value Gap, Breaker Order Block
Duration: ~11:27 (687 seconds)
"""
import subprocess, os, sys

URL = "https://www.youtube.com/watch?v=3GHsn7daCHA"
OUT_DIR = os.path.join(os.path.dirname(__file__), "screenshots", "L02")
os.makedirs(OUT_DIR, exist_ok=True)

# Key timestamps: seconds -> filename
# Based on transcript analysis of the ~11:27 video
TIMESTAMPS = {
    30:   "01_00m30_intro_3concepts",        # Intro: OB, FVG, Breaker OB overview
    90:   "02_01m30_OB_definition",          # OB definition: last bearish before rally / last bullish before drop
    150:  "03_02m30_OB_chart_zone",          # OB zone on chart - price returns to OB zone
    240:  "04_04m00_FVG_definition",         # FVG: 3 candles, gap between candle 1 high and candle 3 low
    330:  "05_05m30_FVG_small_NG",           # Small FVG doesn't work - NG example
    420:  "06_07m00_breaker_OB_definition",  # Breaker OB: OB broken becomes support/resistance
    510:  "07_08m30_breaker_OB_chart",       # Breaker OB chart example - role reversal
    600:  "08_10m00_summary_3concepts",      # Summary: all 3 concepts essential for trading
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
