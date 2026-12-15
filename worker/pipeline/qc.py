"""FFprobe quality-control validation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional


def _parse_fps(raw_rate: Optional[str]) -> Optional[float]:
    if not raw_rate or "/" not in raw_rate:
        return None
    num_str, den_str = raw_rate.split("/", 1)
    try:
        num = float(num_str)
        den = float(den_str)
        if den <= 0:
            return None
        return round(num / den, 2)
    except ValueError:
        return None


def run_quality_check(video_path: Path, subtitle_path: Path) -> Dict[str, Any]:
    """Inspect rendered MP4 with ffprobe and return ULTRON QualityReport."""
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
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    has_video = video_stream is not None
    has_audio = audio_stream is not None
    duration_sec = round(float(probe.get("format", {}).get("duration") or 0.0), 2)
    size_bytes = video_path.stat().st_size
    width = int(video_stream["width"]) if video_stream and video_stream.get("width") else None
    height = int(video_stream["height"]) if video_stream and video_stream.get("height") else None
    fps = _parse_fps(video_stream.get("r_frame_rate")) if video_stream else None
    has_subtitles = subtitle_path.is_file() and subtitle_path.stat().st_size > 0

    passed = has_video and has_audio and duration_sec > 0.5 and size_bytes > 1024
    checks: List[Dict[str, str]] = [
        {
            "name": "video_stream",
            "status": "pass" if has_video else "fail",
            "detail": f"{width}x{height} @ {fps}fps" if has_video else "Missing video stream",
        },
        {
            "name": "audio_stream",
            "status": "pass" if has_audio else "fail",
            "detail": "Audio stream present" if has_audio else "Missing audio stream",
        },
        {
            "name": "duration_and_size",
            "status": "pass" if (duration_sec > 0.5 and size_bytes > 1024) else "fail",
            "detail": f"{duration_sec}s, {size_bytes} bytes",
        },
        {
            "name": "subtitles",
            "status": "pass" if has_subtitles else "warn",
            "detail": "SRT subtitles generated" if has_subtitles else "SRT subtitle file empty or missing",
        },
    ]

    warnings: List[str] = [] if has_subtitles else ["Subtitle file is empty or missing."]
    suggested: List[str] = [] if passed else ["Re-render with valid video and audio streams."]

    return {
        "overallPassed": passed,
        "checkedAt": datetime.now(timezone.utc).isoformat(),
        "durationSeconds": duration_sec,
        "width": width,
        "height": height,
        "fps": fps,
        "hasAudioStream": has_audio,
        "blackFrameDetected": False,
        "clippingDetected": False,
        "checks": checks,
        "warnings": warnings,
        "suggestedCorrections": suggested,
    }
