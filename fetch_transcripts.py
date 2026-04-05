"""
Fetch YouTube transcripts from weinkya videos.
Uses youtube-transcript-api for transcripts and yt-dlp for video titles.
"""

import os
import subprocess
import sys
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter

VIDEO_IDS = [
    "IPGR3GOSM3I",
    "HYB04K0quyY",
    "7Gj4jIRYBEU",
    "GvdMxTR7Itw",
    "xZBcKMy6gXQ",
    "3GHsn7daCHA",
    "ijUXbEfum4M",
]

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transcripts")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_video_title(video_id: str) -> str:
    """Get video title using yt-dlp."""
    try:
        result = subprocess.run(
            ["yt-dlp", "--get-title", f"https://www.youtube.com/watch?v={video_id}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            return result.stdout.strip()
        else:
            print(f"  [WARN] yt-dlp failed for {video_id}: {result.stderr.strip()}")
            return f"(title unavailable: {video_id})"
    except subprocess.TimeoutExpired:
        print(f"  [WARN] yt-dlp timed out for {video_id}")
        return f"(title unavailable: {video_id})"
    except FileNotFoundError:
        print("  [ERROR] yt-dlp not found in PATH")
        return f"(title unavailable: {video_id})"


def get_transcript(video_id: str) -> str | None:
    """Get transcript with Japanese preferred, fallback to auto-generated."""
    ytt_api = YouTubeTranscriptApi()
    try:
        # Try Japanese first, then auto-generated Japanese, then any available
        transcript = ytt_api.fetch(
            video_id,
            languages=["ja", "ja-auto", "en", "en-auto"],
        )
        formatter = TextFormatter()
        return formatter.format_transcript(transcript)
    except Exception as e1:
        print(f"  [WARN] Preferred languages failed: {e1}")
        # Fallback: try to list available transcripts and pick the first one
        try:
            transcript_list = ytt_api.list(video_id)
            print(f"  Available transcripts: {transcript_list}")
            # Try to find any Japanese transcript
            for t in transcript_list:
                if "ja" in t.language_code:
                    transcript = ytt_api.fetch(video_id, languages=[t.language_code])
                    formatter = TextFormatter()
                    return formatter.format_transcript(transcript)
            # Otherwise take the first available
            if transcript_list:
                first = transcript_list[0]
                transcript = ytt_api.fetch(video_id, languages=[first.language_code])
                formatter = TextFormatter()
                return formatter.format_transcript(transcript)
        except Exception as e2:
            print(f"  [ERROR] Could not get any transcript: {e2}")
            return None


def main():
    print(f"Fetching transcripts for {len(VIDEO_IDS)} videos...\n")

    success_count = 0
    fail_count = 0

    for video_id in VIDEO_IDS:
        print(f"--- {video_id} ---")

        # Get title
        title = get_video_title(video_id)
        print(f"  Title: {title}")

        # Get transcript
        transcript_text = get_transcript(video_id)

        if transcript_text is None:
            print(f"  FAILED: No transcript available\n")
            fail_count += 1
            continue

        # Write to file
        output_path = os.path.join(OUTPUT_DIR, f"{video_id}.txt")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"{title}\n")
            f.write(f"{'=' * len(title)}\n\n")
            f.write(transcript_text)

        line_count = transcript_text.count("\n") + 1
        print(f"  Lines: {line_count}")
        print(f"  Saved: {output_path}\n")
        success_count += 1

    print(f"=== Done: {success_count} succeeded, {fail_count} failed ===")


if __name__ == "__main__":
    main()
