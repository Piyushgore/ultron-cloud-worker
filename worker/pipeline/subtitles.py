"""SRT subtitle generator synchronized with scene durations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    minutes = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    millis = ms_total % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def generate_srt_subtitles(
    scenes: List[Dict[str, Any]],
    scene_durations: List[float],
    output_path: Path,
) -> Path:
    """Write an .srt subtitle file matching the exact timing of each scene."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    cursor = 0.0
    cue_index = 1

    for idx, scene in enumerate(scenes):
        duration = scene_durations[idx] if idx < len(scene_durations) else 4.0
        text = str(
            scene.get("subtitleText")
            or scene.get("narrationText")
            or scene.get("narration")
            or scene.get("voiceover")
            or scene.get("text")
            or ""
        ).strip()
        if not text:
            cursor += duration
            continue

        start_ts = _format_srt_timestamp(cursor)
        end_ts = _format_srt_timestamp(cursor + max(0.5, duration - 0.1))
        lines.append(f"{cue_index}\n{start_ts} --> {end_ts}\n{text}\n")
        cue_index += 1
        cursor += duration

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
