"""Extract additional frames for better visual coverage."""
import subprocess, os

URL = "https://www.youtube.com/watch?v=zvHgpAREo_0"
OUT_DIR = os.path.join(os.path.dirname(__file__), "screenshots")

# Additional timestamps for better coverage
TIMESTAMPS = {
    420:  "01b_07m00_ICT_vocabulary_text",
    570:  "02b_09m30_zigzag_highs_lows",
    750:  "03b_12m30_HTF_LTF_arrows",
    900:  "04b_15m00_confirmed_close_BOS",
    1500: "07b_25m00_OB_small_big_candle",
    1770: "08b_29m30_OB_support_example",
    2700: "10b_45m00_current_gold_position",
    3180: "12b_53m00_entry_SL_detail",
}

for ts, name in TIMESTAMPS.items():
    jpg = os.path.join(OUT_DIR, f"{name}.jpg")
    if os.path.exists(jpg):
        print(f"Skip: {jpg}")
        continue
    tmp = os.path.join(OUT_DIR, f"tmp_{name}.mp4")
    print(f"[{name}] {ts}s ...")
    r = subprocess.run([
        "yt-dlp", "--no-warnings", "-f", "18",
        "--download-sections", f"*{ts}-{ts+1}",
        "--force-keyframes-at-cuts", "-o", tmp, URL,
    ], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        print(f"  FAIL: {r.stderr[:200]}")
        continue
    subprocess.run(["ffmpeg", "-y", "-i", tmp, "-vframes", "1", "-q:v", "2", jpg],
                   capture_output=True, timeout=30)
    if os.path.exists(tmp): os.remove(tmp)
    print(f"  OK" if os.path.exists(jpg) else "  FAIL")
print("Done")
