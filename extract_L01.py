"""
L.01 FX授業 - Key frame extraction script
Video: https://www.youtube.com/watch?v=ijUXbEfum4M
Duration: 18:20

Strategy: Download video once at 480p, then extract frames with ffmpeg.
"""

import subprocess
import os
import shutil

VIDEO_URL = "https://www.youtube.com/watch?v=ijUXbEfum4M"
OUTPUT_DIR = r"C:\Users\chatg\workspace\mt5-ict-bot\screenshots\L01"
VIDEO_FILE = os.path.join(OUTPUT_DIR, "_full_video.mp4")

# Key timestamps based on transcript analysis (18:20 video, ~360 lines)
# Format: (timestamp_str, filename, description)
FRAMES = [
    ("00:40",  "01_00m40_losing_pattern",        "突っ込みの説明 - 高値でロングして落ちるパターン"),
    ("02:00",  "02_02m00_dont_buy_breakout",      "高値抜けで買うのはNG - 押し目を待て"),
    ("03:30",  "03_03m30_elliott_pushback",       "エリオット波動と押し目 - トレンドは必ず折れる"),
    ("05:10",  "04_05m10_4h_chart_fibo",          "4時間足チャート - フィボナッチと押し目待ち"),
    ("07:00",  "05_07m00_draw_lines_oshime",      "線を引いて押し目買い - 高値超え後の押し目狙い"),
    ("08:30",  "06_08m30_replay_range_break",     "リプレイモード - レンジ相場と安値ブレイク"),
    ("10:30",  "07_10m30_short_rikai_reversal",   "ショート利食い→上昇 - 相場参加者の思考"),
    ("13:00",  "08_13m00_hige_rejection",         "ヒゲの反発パターン - 安値を髭で全部返した場合"),
    ("15:00",  "09_15m00_breakout_trap",          "ブレイクアウトの罠 - 掴みになる典型パターン"),
    ("17:00",  "10_17m00_rr_over_winrate",        "リスクリワード重視 - 勝率よりRRを追求"),
]


def download_video():
    """Download the full video at 480p once."""
    if os.path.exists(VIDEO_FILE) and os.path.getsize(VIDEO_FILE) > 1_000_000:
        print(f"[SKIP] Video already downloaded ({os.path.getsize(VIDEO_FILE):,} bytes)")
        return True

    print("Downloading full video at 480p...")
    cmd = [
        "yt-dlp",
        "-f", "bestvideo[height<=480]+bestaudio/best[height<=480]",
        "--merge-output-format", "mp4",
        "-o", VIDEO_FILE,
        "--no-warnings",
        VIDEO_URL
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        print(f"[ERROR] Download failed: {result.stderr[:500]}")
        # Try simpler format
        cmd2 = [
            "yt-dlp",
            "-f", "best[height<=480]",
            "-o", VIDEO_FILE,
            VIDEO_URL
        ]
        result2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=300)
        if result2.returncode != 0:
            print(f"[ERROR] Fallback download also failed: {result2.stderr[:500]}")
            return False

    if os.path.exists(VIDEO_FILE):
        print(f"[OK] Video downloaded ({os.path.getsize(VIDEO_FILE):,} bytes)")
        return True
    else:
        # Check for webm or other extension
        for f in os.listdir(OUTPUT_DIR):
            if f.startswith("_full_video"):
                actual = os.path.join(OUTPUT_DIR, f)
                if f != "_full_video.mp4":
                    os.rename(actual, VIDEO_FILE)
                print(f"[OK] Video downloaded as {f}")
                return True
        print("[ERROR] Video file not found after download")
        return False


def extract_frames():
    """Extract frames from downloaded video using ffmpeg."""
    for ts, filename, description in FRAMES:
        output_path = os.path.join(OUTPUT_DIR, f"{filename}.jpg")

        if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
            print(f"[SKIP] {filename}.jpg already exists")
            continue

        print(f"\n[{ts}] {description}")

        cmd = [
            "ffmpeg",
            "-ss", ts,
            "-i", VIDEO_FILE,
            "-vframes", "1",
            "-q:v", "2",
            output_path,
            "-y"
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        if result.returncode == 0 and os.path.exists(output_path):
            size = os.path.getsize(output_path)
            print(f"  [OK] {filename}.jpg ({size:,} bytes)")
        else:
            print(f"  [ERROR] {result.stderr[:200]}")


def cleanup():
    """Remove the full video to save space."""
    if os.path.exists(VIDEO_FILE):
        size = os.path.getsize(VIDEO_FILE)
        os.remove(VIDEO_FILE)
        print(f"\n[CLEANUP] Removed full video ({size:,} bytes)")


def main():
    print("=" * 60)
    print("L.01 FX授業 - Key Frame Extraction")
    print(f"Video: {VIDEO_URL}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Frames: {len(FRAMES)}")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not download_video():
        print("\n[FATAL] Could not download video. Aborting.")
        return

    extract_frames()
    cleanup()

    # Summary
    print("\n" + "=" * 60)
    extracted = sorted([f for f in os.listdir(OUTPUT_DIR) if f.endswith(".jpg")])
    for f in extracted:
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
        print(f"  {f} ({size:,} bytes)")
    print(f"\nTotal: {len(extracted)} frames extracted")


if __name__ == "__main__":
    main()
