"""Extract specific frames from weinkya's L.06 FX lesson video.

L.06: Overtrading Cure - Wait for LTF MSS before entry
Duration: ~11:00 (approximately 660 seconds)
YouTube: https://www.youtube.com/watch?v=HYB04K0quyY
"""
import subprocess, os, sys

URL = "https://www.youtube.com/watch?v=HYB04K0quyY"
OUT_DIR = os.path.join(os.path.dirname(__file__), "screenshots", "L06")
os.makedirs(OUT_DIR, exist_ok=True)

# Key timestamps: seconds -> filename
# Based on transcript analysis
TIMESTAMPS = {
    20:   "01_00m20_pojipojibyou_intro",       # Intro: "Medicine for overtraders"
    60:   "02_01m00_NG_counter_trend_long",     # NG example: buying against LTF downtrend (OB逆張り)
    120:  "03_02m00_wait_for_MSS_then_buy",     # Correct: wait for MSS reversal then buy Breaker OB
    195:  "04_03m15_straight_drop_reversal",     # Straight drop = OK to reverse (no LTF structure change)
    270:  "05_04m30_MSS_is_half_the_game",       # MSS accounts for most of the game
    360:  "06_06m00_H1_up_M5_down_wait",         # H1 up but M5 down = WAIT - never counter-trend
    440:  "07_07m20_10s_entry_for_RR",           # 10-second entry for maximum RR improvement
    530:  "08_08m50_MTF_analysis_summary",        # MTF analysis summary: H1->M5->10s flow
    580:  "09_09m40_just_wait_for_MSS",           # "Just wait for MSS" = entire cure for overtrading
    640:  "10_10m40_recommended_combos_final",    # Final recommended combos: H1+M5, M5+10s, H4+M15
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
