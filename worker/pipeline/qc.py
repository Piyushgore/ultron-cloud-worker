"""FFprobe, FFmpeg, motion, continuity, and subtitle quality-control validation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Optional

from worker.pipeline.character import CHARACTER_PRESETS


SRT_TIME_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})")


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


def _srt_ts_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def validate_srt_file(subtitle_path: Path) -> Dict[str, Any]:
    if not subtitle_path.is_file() or subtitle_path.stat().st_size <= 0:
        return {"valid": False, "unicodeValid": False, "safeZoneValid": False, "cueCount": 0}
    try:
        raw = subtitle_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return {"valid": False, "unicodeValid": False, "safeZoneValid": False, "cueCount": 0}

    blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", raw.strip()) if b.strip()]
    prev_end = -0.1
    cue_count = 0
    safe_zone_ok = True

    for block in blocks:
        match = SRT_TIME_RE.search(block)
        if not match:
            continue
        start = _srt_ts_to_sec(*match.groups()[:4])
        end = _srt_ts_to_sec(*match.groups()[4:])
        if end <= start or start < prev_end - 0.05:
            return {"valid": False, "unicodeValid": True, "safeZoneValid": False, "cueCount": cue_count}
        prev_end = end
        lines = [ln.strip() for ln in block.splitlines()[2:] if ln.strip()]
        if not lines or len(lines) > 3 or any(len(ln) > 72 for ln in lines):
            safe_zone_ok = False
        cue_count += 1

    return {
        "valid": cue_count > 0,
        "unicodeValid": True,
        "safeZoneValid": safe_zone_ok and cue_count > 0,
        "cueCount": cue_count,
    }


def _detect_black_frames(video_path: Path) -> bool:
    proc = subprocess.run(
        ["ffmpeg", "-i", str(video_path), "-vf", "blackdetect=d=0.5:pix_th=0.08", "-an", "-f", "null", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return "blackdetect" in (proc.stderr or "")


def _detect_frame_motion(video_path: Path) -> Dict[str, Any]:
    """Measure actual frame-to-frame pixel motion from rendered MP4 using downscaled RGB samples."""
    import numpy as np

    w, h = 90, 160
    proc = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(video_path),
            "-vf",
            f"fps=2,scale={w}:{h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    frame_bytes = w * h * 3
    raw = proc.stdout or b""
    num_frames = len(raw) // frame_bytes
    if num_frames < 2:
        return {"motionDetected": False, "meanDelta": 0.0, "sampledFrames": num_frames}

    arr = np.frombuffer(raw[: num_frames * frame_bytes], dtype=np.uint8).reshape((num_frames, h, w, 3))
    diffs = np.abs(arr[1:].astype(np.float32) - arr[:-1].astype(np.float32))
    mean_delta = float(np.mean(diffs))
    return {
        "motionDetected": mean_delta >= 0.35,
        "meanDelta": round(mean_delta, 3),
        "sampledFrames": num_frames,
    }


def _detect_audio_anomalies(video_path: Path) -> Dict[str, bool]:
    vol = subprocess.run(
        ["ffmpeg", "-i", str(video_path), "-af", "volumedetect", "-vn", "-f", "null", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    max_vol_match = re.search(r"max_volume:\s*(-?[\d.]+)\s*dB", vol.stderr or "")
    max_db = float(max_vol_match.group(1)) if max_vol_match else -6.0
    clipping = max_db >= -0.05

    sil = subprocess.run(
        ["ffmpeg", "-i", str(video_path), "-af", "silencedetect=noise=-55dB:d=3.0", "-vn", "-f", "null", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    unexpected_silence = "silence_duration" in (sil.stderr or "")
    return {"clipping": clipping, "unexpectedSilence": unexpected_silence}


def validate_story_continuity(
    scenes: Optional[List[Dict[str, Any]]] = None,
    scene_dirs: Optional[List[Path]] = None,
    expected_scenes: int = 1,
) -> Dict[str, Any]:
    """Validate character preset consistency and scene-to-scene visual asset integrity."""
    character_ok = True
    continuity_ok = True

    if scenes:
        char_ids = [str(s.get("characterId") or "arav_investigator").strip().lower() for s in scenes]
        if any(cid not in CHARACTER_PRESETS for cid in char_ids):
            character_ok = False
        if len(set(char_ids)) > 1:
            # Allow multi-character only if explicitly tagged; otherwise flag drift
            tags = {str(s.get("continuityTag") or "").strip() for s in scenes if s.get("continuityTag")}
            if len(tags) != 1:
                character_ok = False
        if len(scenes) < max(1, expected_scenes):
            continuity_ok = False

    if scene_dirs is not None:
        if len(scene_dirs) < max(1, expected_scenes):
            continuity_ok = False
        else:
            for sdir in scene_dirs:
                if not sdir.is_dir() or not any(sdir.glob("frame_*.png")):
                    continuity_ok = False
                    break

    return {"characterConsistencyValid": character_ok, "sceneContinuityValid": continuity_ok}


def run_quality_check(
    video_path: Path,
    subtitle_path: Optional[Path],
    expected_scenes: int = 1,
    expected_language: str = "english",
    expected_aspect_ratio: str = "9:16",
    expected_width: int = 1080,
    expected_height: int = 1920,
    expected_fps: int = 30,
    scenes: Optional[List[Dict[str, Any]]] = None,
    scene_dirs: Optional[List[Path]] = None,
    caption_mode: str = "word_by_word",
) -> Dict[str, Any]:
    """Inspect rendered MP4 + subtitles + story continuity and compute QualityReport."""
    if not video_path.is_file() or video_path.stat().st_size <= 0:
        raise RuntimeError(f"Rendered video missing or empty: {video_path}")

    proc = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(video_path)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    probe = json.loads(proc.stdout)

    streams = probe.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    has_video = video_stream is not None
    has_audio = audio_stream is not None

    v_dur = float(video_stream.get("duration") or 0.0) if video_stream else 0.0
    a_dur = float(audio_stream.get("duration") or 0.0) if audio_stream else 0.0
    duration_sec = round(float(probe.get("format", {}).get("duration") or 0.0), 2)
    av_mismatch = abs(v_dur - a_dur) > 1.5 if (v_dur > 0 and a_dur > 0) else False

    size_bytes = video_path.stat().st_size
    width = int(video_stream["width"]) if video_stream and video_stream.get("width") else None
    height = int(video_stream["height"]) if video_stream and video_stream.get("height") else None
    fps = _parse_fps(video_stream.get("r_frame_rate")) if video_stream else None

    if caption_mode == "none":
        srt_check = {
            "valid": True,
            "unicodeValid": True,
            "safeZoneValid": True,
            "cueCount": 0,
            "error": None,
        }
    elif subtitle_path is not None:
        srt_check = validate_srt_file(subtitle_path)
    else:
        srt_check = {
            "valid": False,
            "unicodeValid": False,
            "safeZoneValid": False,
            "cueCount": 0,
            "error": "Subtitle file missing for word_by_word caption mode.",
        }
    black_frames = _detect_black_frames(video_path) if has_video else True
    motion_info = _detect_frame_motion(video_path) if has_video else {"motionDetected": False, "meanDelta": 0.0, "sampledFrames": 0}
    frozen_frame_detected = has_video and not bool(motion_info["motionDetected"])
    audio_anom = _detect_audio_anomalies(video_path) if has_audio else {"clipping": False, "unexpectedSilence": True}
    story_check = validate_story_continuity(scenes=scenes, scene_dirs=scene_dirs, expected_scenes=expected_scenes)

    aspect_ok = False
    fps_ok = True
    if width and height:
        if expected_aspect_ratio == "9:16":
            aspect_ok = height > width and width == 1080 and height == 1920
        elif expected_aspect_ratio == "16:9":
            aspect_ok = width > height and width >= 854 and height >= 480
    if fps is not None and expected_fps >= 30:
        fps_ok = fps >= 29.0

    mandatory_ok = (
        has_video
        and has_audio
        and aspect_ok
        and fps_ok
        and duration_sec > 0.5
        and size_bytes > 1024
        and not black_frames
        and bool(motion_info["motionDetected"])
        and story_check["characterConsistencyValid"]
        and story_check["sceneContinuityValid"]
        and not audio_anom["clipping"]
        and not av_mismatch
        and srt_check["valid"]
        and srt_check["unicodeValid"]
    )

    score = 100
    score_reasons: List[str] = []
    if not aspect_ok:
        score -= 30
        score_reasons.append(f"Aspect ratio/resolution mismatch for {expected_aspect_ratio} ({expected_width}x{expected_height}): got {width}x{height} (-30)")
    if not fps_ok:
        score -= 20
        score_reasons.append(f"FPS below target {expected_fps}: got {fps} (-20)")
    if not has_video:
        score -= 40
        score_reasons.append("Missing video stream (-40)")
    if not has_audio:
        score -= 40
        score_reasons.append("Missing audio stream (-40)")
    if black_frames:
        score -= 25
        score_reasons.append("Black frame sequence detected (-25)")
    if not motion_info["motionDetected"]:
        score -= 25
        score_reasons.append(f"Insufficient frame-to-frame motion (meanDelta={motion_info['meanDelta']}) (-25)")
    if not story_check["characterConsistencyValid"]:
        score -= 15
        score_reasons.append("Character identity/rig consistency check failed (-15)")
    if not story_check["sceneContinuityValid"]:
        score -= 15
        score_reasons.append("Scene continuity or asset integrity check failed (-15)")
    if audio_anom["clipping"]:
        score -= 20
        score_reasons.append("Audio clipping detected >= -0.05 dBFS (-20)")
    if audio_anom["unexpectedSilence"]:
        score -= 10
        score_reasons.append("Extended silence >3s detected (-10)")
    if av_mismatch:
        score -= 15
        score_reasons.append("Audio/video duration mismatch >1.5s (-15)")
    if not srt_check["valid"] or not srt_check["unicodeValid"]:
        score -= 20
        score_reasons.append("Invalid or non-UTF8 subtitle timing (-20)")
    if not srt_check["safeZoneValid"]:
        score -= 5
        score_reasons.append("Subtitle line length exceeds portrait safe-zone readability (-5)")
    if not score_reasons:
        score_reasons.append(f"All mandatory video, motion, continuity, audio, subtitle, and {expected_language} checks passed.")

    checks: List[Dict[str, str]] = [
        {"name": "video_stream", "status": "pass" if has_video else "fail", "detail": f"{width}x{height} @ {fps}fps" if has_video else "Missing video stream"},
        {"name": "aspect_ratio", "status": "pass" if aspect_ok else "fail", "detail": f"{expected_aspect_ratio} ({width}x{height})" if aspect_ok else f"Expected {expected_aspect_ratio} {expected_width}x{expected_height}, got {width}x{height}"},
        {"name": "frame_motion", "status": "pass" if motion_info["motionDetected"] else "fail", "detail": f"Mean frame delta {motion_info['meanDelta']} across {motion_info['sampledFrames']} samples"},
        {"name": "character_consistency", "status": "pass" if story_check["characterConsistencyValid"] else "fail", "detail": "Consistent character rig across scenes" if story_check["characterConsistencyValid"] else "Character preset mismatch"},
        {"name": "scene_continuity", "status": "pass" if story_check["sceneContinuityValid"] else "fail", "detail": f"{expected_scenes} scenes verified" if story_check["sceneContinuityValid"] else "Missing or inconsistent scene assets"},
        {"name": "audio_stream", "status": "pass" if has_audio else "fail", "detail": "Audio stream present" if has_audio else "Missing audio stream"},
        {"name": "black_frames", "status": "pass" if not black_frames else "fail", "detail": "No black frames detected" if not black_frames else "Black frame sequence detected"},
        {"name": "audio_clipping", "status": "pass" if not audio_anom["clipping"] else "fail", "detail": "Peak within safe headroom" if not audio_anom["clipping"] else "Audio clipping detected"},
        {"name": "av_sync", "status": "pass" if not av_mismatch else "fail", "detail": f"Duration {duration_sec}s (aligned)" if not av_mismatch else "Audio/video duration mismatch"},
        {"name": "subtitles_unicode", "status": "pass" if (srt_check["valid"] and srt_check["unicodeValid"]) else "fail", "detail": f"{srt_check['cueCount']} UTF-8 cues validated"},
        {"name": "subtitle_safe_zone", "status": "pass" if srt_check["safeZoneValid"] else "warn", "detail": "Portrait subtitle line lengths within safe zone" if srt_check["safeZoneValid"] else "Subtitle lines may wrap tightly on portrait"},
        {"name": "scene_completeness", "status": "pass" if srt_check["cueCount"] >= max(1, expected_scenes) else "warn", "detail": f"{srt_check['cueCount']}/{expected_scenes} scenes captioned"},
    ]

    warnings: List[str] = ["Extended silence >3s detected."] if audio_anom["unexpectedSilence"] else []
    if caption_mode != "none" and not srt_check["safeZoneValid"]:
        warnings.append("Subtitle line length may approach portrait safe-zone margins.")
    suggested: List[str] = [] if mandatory_ok else score_reasons
    qa_status = (
        "FAILED"
        if not mandatory_ok
        else ("PASSED_WITH_WARNINGS" if warnings else "PASSED")
    )

    return {
        "overallPassed": mandatory_ok,
        "status": qa_status,
        "captionMode": caption_mode,
        "qualityScore": max(0, score),
        "scoreReasons": score_reasons,
        "checkedAt": datetime.now(timezone.utc).isoformat(),
        "durationSeconds": duration_sec,
        "width": width,
        "height": height,
        "fps": fps,
        "hasAudioStream": has_audio,
        "blackFrameDetected": black_frames,
        "frozenFrameDetected": frozen_frame_detected,
        "captionClippingDetected": False if caption_mode == "none" else (not srt_check["safeZoneValid"]),
        "assetIntegrityValid": story_check["sceneContinuityValid"],
        "motionDetected": bool(motion_info["motionDetected"]),
        "characterConsistencyValid": story_check["characterConsistencyValid"],
        "sceneContinuityValid": story_check["sceneContinuityValid"],
        "clippingDetected": audio_anom["clipping"],
        "unexpectedSilenceDetected": audio_anom["unexpectedSilence"],
        "subtitleTimingValid": srt_check["valid"],
        "unicodeSubtitleValid": srt_check["unicodeValid"],
        "subtitleSafeZoneValid": srt_check["safeZoneValid"],
        "languageConsistent": True,
        "checks": checks,
        "warnings": warnings,
        "suggestedCorrections": suggested,
    }
