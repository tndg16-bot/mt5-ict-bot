"""
Extract key frames from weinkya L.04 video
Title: 【L.04 FX 授業】組み合わせとOTEについて！
YouTube: https://www.youtube.com/watch?v=GvdMxTR7Itw
Duration: 15:46

Strategy: Use yt_dlp Python API to download, then ffmpeg to extract frames
"""

import subprocess
import os
import sys
import shutil

VIDEO_URL = "https://www.youtube.com/watch?v=GvdMxTR7Itw"
OUTPUT_DIR = r"C:\Users\chatg\workspace\mt5-ict-bot\screenshots\L04"
FULL_VIDEO = os.path.join(OUTPUT_DIR, "_full_video.mp4")

FFMPEG_PATH = shutil.which("ffmpeg") or r"C:\Users\chatg\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-full_build\bin\ffmpeg.exe"

# Key timestamps based on transcript analysis (15:46 video)
TIMESTAMPS = [
    (45,  "01_00m45_BOS_MSS_trend_basics",      "BOS/MSS基礎 - 上昇トレンドのMSS位置"),
    (120, "02_02m00_OTE_fibonacci_zone",          "OTEゾーン - Fibonacci 0.618-0.786の紫色ゾーン"),
    (195, "03_03m15_OTE_realchart_applied",       "OTEを実チャートに適用 - 反発ポイント"),
    (300, "04_05m00_BOB_OTE_combination",         "Breaker OB + OTE組み合わせエントリー"),
    (390, "05_06m30_risk_reward_example",          "リスクリワード例 - R:R 6.78~20"),
    (480, "06_08m00_MSS_uptrend_pushback",        "MSS転換 - 上昇トレンド押し目買い"),
    (570, "07_09m30_OTE_OB_FVG_entry",            "OTE+OB+FVGの組み合わせエントリー"),
    (690, "08_11m30_loss_example_no_reversal",     "損切り例 - FVGタッチ後の転換なし"),
    (780, "09_13m00_risk_management_2pct",         "資金管理 - 2%ルールと5%上限"),
    (870, "10_14m30_USDJPY_short_pattern",         "ドル円下落 - ショートの逆パターン適用"),
]


def download_full_video():
    """Download full video using yt_dlp Python API."""
    if os.path.exists(FULL_VIDEO):
        size = os.path.getsize(FULL_VIDEO)
        if size > 1_000_000:
            print(f"[SKIP] Full video already downloaded ({size:,} bytes)")
            return True

    print("[DOWNLOAD] Downloading full video via yt_dlp API...")
    import yt_dlp

    ydl_opts = {
        'format': 'bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]',
        'outtmpl': FULL_VIDEO,
        'merge_output_format': 'mp4',
        'quiet': False,
        'no_warnings': True,
        'ffmpeg_location': os.path.dirname(FFMPEG_PATH),
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([VIDEO_URL])
    except Exception as e:
        print(f"[WARN] First attempt failed: {e}")
        # Fallback
        ydl_opts['format'] = 'best[height<=720]'
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([VIDEO_URL])
        except Exception as e2:
            print(f"[FAIL] Download failed: {e2}")
            return False

    if os.path.exists(FULL_VIDEO):
        size = os.path.getsize(FULL_VIDEO)
        print(f"[OK] Downloaded ({size:,} bytes)")
        return True
    return False


def extract_frames():
    """Extract frames from downloaded video using ffmpeg."""
    extracted = 0
    for ts, name, desc in TIMESTAMPS:
        output_path = os.path.join(OUTPUT_DIR, f"{name}.jpg")
        if os.path.exists(output_path):
            size = os.path.getsize(output_path)
            if size > 5000:
                print(f"[SKIP] {name} already exists ({size:,} bytes)")
                extracted += 1
                continue

        mm = ts // 60
        ss = ts % 60
        print(f"[EXTRACT] {name} @ {mm:02d}:{ss:02d} - {desc}")

        cmd = [
            FFMPEG_PATH,
            "-y",
            "-ss", str(ts),
            "-i", FULL_VIDEO,
            "-vframes", "1",
            "-q:v", "2",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        if os.path.exists(output_path):
            size = os.path.getsize(output_path)
            if size > 1000:
                print(f"  [OK] ({size:,} bytes)")
                extracted += 1
            else:
                print(f"  [WARN] File too small ({size} bytes)")
                os.remove(output_path)
        else:
            print(f"  [FAIL] {result.stderr[:300]}")

    return extracted


def cleanup():
    """Remove full video."""
    if os.path.exists(FULL_VIDEO):
        size = os.path.getsize(FULL_VIDEO)
        os.remove(FULL_VIDEO)
        print(f"[CLEANUP] Removed full video ({size:,} bytes)")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not download_full_video():
        print("Cannot proceed without video. Exiting.")
        sys.exit(1)

    extracted = extract_frames()

    cleanup()

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.jpg') and not f.startswith('_')]
    print(f"Total frames: {len(files)} / {len(TIMESTAMPS)}")
    for f in sorted(files):
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
        print(f"  {f} ({size:,} bytes)")


if __name__ == "__main__":
    main()
