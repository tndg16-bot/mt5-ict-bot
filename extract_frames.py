"""Extract specific frames from weinkya's YouTube live stream."""
import subprocess, os, sys

URL = "https://www.youtube.com/watch?v=zvHgpAREo_0"
OUT_DIR = os.path.join(os.path.dirname(__file__), "screenshots")
os.makedirs(OUT_DIR, exist_ok=True)

# Key timestamps: seconds -> filename
TIMESTAMPS = {
    390:  "01_06m30_ICT_SMC_vocabulary",
    510:  "02_08m30_impulse_correction",
    660:  "03_11m00_MTF_combos",
    840:  "04_14m00_sellside_liquidity",
    1020: "05_17m00_trend_continuation",
    1260: "06_21m00_realchart_MTF",
    1440: "07_24m00_OB_quality",
    1680: "08_28m00_OB_realchart",
    1920: "09_32m00_gold_4h_apply",
    2220: "10_37m00_losing_streaks",
    2460: "11_41m00_wait_dont_force",
    3120: "12_52m00_live_entry",
    3960: "13_66m00_weak_PA",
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
