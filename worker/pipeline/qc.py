"""FFprobe quality-control validation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, Dict


def run_quality_check(video_path: Path, subtitle_path: Path) -> Dict[str, Any]:
    """Inspect rendered MP4 with ffprobe and return ULTRON qualityReport."""
    if not video_path.is_file() or video_path.stat().st_size <= 0:
        raise RuntimeError(f"Rendered video missing or empty: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    probe = json.loads(proc.stdout)

    streams = probe.get("streams", [])
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    duration_sec = float(probe.get("format", {}).get("duration") or 0.0)
    size_bytes = video_path.stat().st_size

    passed = has_video and has_audio and duration_sec > 0.5 and size_bytes > 1024
    return {
        "passed": passed,
        "hasVideoStream": has_video,
        "hasAudioStream": has_audio,
        "durationSec": round(duration_sec, 2),
        "sizeBytes": size_bytes,
        "hasSubtitles": subtitle_path.is_file() and subtitle_path.stat().st_size > 0,
        "issues": [] if passed else ["Rendered output failed stream/duration validation."],
    }
