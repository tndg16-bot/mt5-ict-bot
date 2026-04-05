"""
L.03 FX授業 - Key frame extraction script
Extracts 10 key frames from weinkya's BOS/MSS/Liquidity/BSL/SSL video
YouTube: https://www.youtube.com/watch?v=xZBcKMy6gXQ

Method: Download full video with yt-dlp, then extract frames with ffmpeg -ss
"""

import subprocess
import os
import sys
import shutil
import glob

VIDEO_URL = "https://www.youtube.com/watch?v=xZBcKMy6gXQ"

# Find executables
YTDLP = shutil.which("yt-dlp") or "yt-dlp"
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
print(f"yt-dlp: {YTDLP}")
print(f"ffmpeg: {FFMPEG}")
OUTPUT_DIR = r"C:\Users\chatg\workspace\mt5-ict-bot\screenshots\L03"
VIDEO_FILE = os.path.join(OUTPUT_DIR, "_full_video.mp4")

# Key timestamps based on transcript analysis
# Format: (timestamp_seconds, filename, description)
TIMESTAMPS = [
    (30,   "01_00m30_intro_4concepts",       "イントロ: BOS/MSS/Liquidity Sweep/BSL-SSL の4概念"),
    (95,   "02_01m35_BOS_highs_chart",       "BOS解説: 高値更新パターン (HH = BOS)"),
    (175,  "03_02m55_BOS_key_low",           "BOS重要: 2つのBOS高値間の最安値 = MSS基準線"),
    (260,  "04_04m20_MSS_explanation",        "MSS解説: トレンド転換の兆し (安値を実体で割る)"),
    (380,  "05_06m20_MSS_body_close",         "MSS確定: 実体足でMSSラインを抜けた瞬間"),
    (470,  "06_07m50_liquidity_sweep",        "リクイディティスイープ: 髭で抜けて戻る = 騙し"),
    (530,  "07_08m50_BSL_SSL_targets",        "BSL/SSL: バイストップ・セルストップのターゲット"),
    (620,  "08_10m20_SSL_sweep_long_BSL",     "核心戦略: SSLスイープ後にBSLまでロング"),
    (755,  "09_12m35_MTF_4H_15min",          "マルチタイムフレーム: 4H環境認識 + 15分足執行"),
    (900,  "10_15m00_breaker_OB_entry",       "ブレイカーOBエントリー: RR 1:4 の実例"),
]


def download_video():
    """Download the full video if not already present."""
    if os.path.exists(VIDEO_FILE) and os.path.getsize(VIDEO_FILE) > 1_000_000:
        print(f"[SKIP] Video already downloaded ({os.path.getsize(VIDEO_FILE):,} bytes)")
        return True

    print("[DOWNLOAD] Downloading full video...")
    cmd = [
        YTDLP,
        "-f", "bestvideo[height<=720][ext=mp4]/best[height<=720][ext=mp4]/best[height<=720]",
        "--merge-output-format", "mp4",
        "-o", VIDEO_FILE,
        "--no-playlist",
        VIDEO_URL,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    if result.returncode != 0:
        print(f"[ERROR] Download failed: {result.stderr[-500:]}")
        # Try with different format
        print("[RETRY] Trying with different format selection...")
        cmd2 = [
            YTDLP,
            "-f", "best[height<=720]",
            "-o", VIDEO_FILE,
            "--no-playlist",
            VIDEO_URL,
        ]
        result2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=300)
        if result2.returncode != 0:
            print(f"[ERROR] Retry also failed: {result2.stderr[-500:]}")
            return False

    if os.path.exists(VIDEO_FILE):
        print(f"[OK] Video downloaded ({os.path.getsize(VIDEO_FILE):,} bytes)")
        return True
    else:
        # Check if yt-dlp added a different extension
        for f in glob.glob(os.path.join(OUTPUT_DIR, "_full_video.*")):
            print(f"[INFO] Found: {f}")
            return True
        print("[ERROR] Video file not found after download")
        return False


def find_video_file():
    """Find the downloaded video file (may have different extension)."""
    if os.path.exists(VIDEO_FILE):
        return VIDEO_FILE
    for f in glob.glob(os.path.join(OUTPUT_DIR, "_full_video.*")):
        if not f.endswith('.jpg'):
            return f
    return None


def extract_frames():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not download_video():
        print("[FATAL] Cannot download video. Exiting.")
        return

    video_path = find_video_file()
    if not video_path:
        print("[FATAL] Video file not found. Exiting.")
        return

    print(f"\n[INFO] Using video: {video_path}")
    success_count = 0

    for ts, name, desc in TIMESTAMPS:
        output_path = os.path.join(OUTPUT_DIR, f"{name}.jpg")

        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"[SKIP] {name} already exists")
            success_count += 1
            continue

        print(f"[EXTRACT] {name} @ {ts}s")

        try:
            # Use ffmpeg with -ss before -i for fast seeking
            ff_cmd = [
                FFMPEG,
                "-ss", str(ts),
                "-i", video_path,
                "-frames:v", "1",
                "-q:v", "2",
                "-y",
                output_path,
            ]

            result = subprocess.run(ff_cmd, capture_output=True, text=True, timeout=30)

            if result.returncode != 0:
                print(f"  [ERROR] ffmpeg: {result.stderr[-200:]}")
                continue

            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                size = os.path.getsize(output_path)
                print(f"  [OK] {name}.jpg ({size:,} bytes)")
                success_count += 1
            else:
                print(f"  [ERROR] Output file not created or empty")

        except subprocess.TimeoutExpired:
            print(f"  [ERROR] Timeout")
        except Exception as e:
            print(f"  [ERROR] {e}")

    print(f"\n--- Summary ---")
    files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.jpg')])
    print(f"Total frames extracted: {success_count}/{len(TIMESTAMPS)}")
    for f in files:
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
        print(f"  {f} ({size:,} bytes)")


if __name__ == "__main__":
    extract_frames()
