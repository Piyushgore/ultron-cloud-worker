"""Subtitle generator supporting Word-by-Word ASS/SRT (default) and Off modes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    minutes = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    millis = ms_total % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _format_ass_timestamp(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hours = cs_total // 360_000
    minutes = (cs_total % 360_000) // 6000
    secs = (cs_total % 6000) // 100
    centis = cs_total % 100
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _chunk_words_for_portrait(text: str, max_words: int = 3) -> List[str]:
    words = [w for w in text.strip().split() if w]
    if not words:
        return []
    chunks: List[str] = []
    idx = 0
    while idx < len(words):
        chunk = words[idx : idx + max_words]
        # Keep lines compact for portrait safe zone (<= 22 chars per cue)
        while len(chunk) > 1 and len(" ".join(chunk)) > 22:
            chunk = chunk[:-1]
        chunks.append(" ".join(chunk))
        idx += len(chunk)
    return chunks


def _allocate_chunk_timings(
    chunks: List[str],
    start_sec: float,
    duration_sec: float,
) -> List[Tuple[float, float, str]]:
    if not chunks:
        return []
    usable = max(0.4, duration_sec - 0.08)
    weights = [max(2, len(c.replace(" ", ""))) for c in chunks]
    total_w = float(sum(weights))
    cursor = start_sec
    out: List[Tuple[float, float, str]] = []
    for c, w in zip(chunks, weights):
        seg = usable * (w / total_w)
        seg_end = min(start_sec + usable, cursor + max(0.18, seg))
        out.append((cursor, seg_end, c))
        cursor = seg_end
    return out


def generate_srt_subtitles(
    scenes: List[Dict[str, Any]],
    scene_durations: List[float],
    output_path: Path,
    caption_mode: str = "word_by_word",
) -> Path:
    """Write an .srt subtitle file (word-by-word chunks by default, empty if 'none')."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if caption_mode == "none":
        output_path.write_text("", encoding="utf-8")
        return output_path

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

        if caption_mode == "word_by_word":
            chunks = _chunk_words_for_portrait(text, max_words=3)
            for c_start, c_end, chunk in _allocate_chunk_timings(chunks, cursor, duration):
                lines.append(
                    f"{cue_index}\n{_format_srt_timestamp(c_start)} --> {_format_srt_timestamp(c_end)}\n{chunk}\n"
                )
                cue_index += 1
        else:
            start_ts = _format_srt_timestamp(cursor)
            end_ts = _format_srt_timestamp(cursor + max(0.5, duration - 0.1))
            lines.append(f"{cue_index}\n{start_ts} --> {end_ts}\n{text}\n")
            cue_index += 1
        cursor += duration

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def generate_word_by_word_ass(
    scenes: List[Dict[str, Any]],
    scene_durations: List[float],
    output_path: Path,
    width: int = 1080,
    height: int = 1920,
    caption_mode: str = "word_by_word",
) -> Optional[Path]:
    """Generate a compact lower-middle portrait ASS subtitle file with active-word highlight.

    Returns None when caption_mode == 'none'.
    """
    if caption_mode == "none":
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # MarginV ~14% from bottom (268px on 1920h) keeps captions cleanly in lower-middle safe zone
    # and compact font size (54px on 1080x1920) ensures height <= ~7% of frame.
    font_size = max(36, int(round(height * 0.028)))
    margin_v = max(140, int(round(height * 0.14)))
    margin_lr = max(72, int(round(width * 0.08)))

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: WordCap,Noto Sans Devanagari,{font_size},&H00FFFFFF,&H0000E5FF,&H000A0E18,&H64000000,-1,0,0,0,100,100,0,0,1,4,2,2,{margin_lr},{margin_lr},{margin_v},1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: List[str] = []
    cursor = 0.0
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

        chunks = _chunk_words_for_portrait(text, max_words=3)
        for c_start, c_end, chunk in _allocate_chunk_timings(chunks, cursor, duration):
            words = chunk.split()
            if len(words) > 1:
                # Subtle active-word highlight on the last/focus word without flashing
                prefix = " ".join(words[:-1])
                focus = words[-1]
                styled = f"{prefix} {{\\c&H0000E5FF&}}{focus}{{\\c&H00FFFFFF&}}"
            else:
                styled = f"{{\\c&H0000E5FF&}}{chunk}{{\\c&H00FFFFFF&}}"
            events.append(
                f"Dialogue: 0,{_format_ass_timestamp(c_start)},{_format_ass_timestamp(c_end)},WordCap,,0,0,0,,{styled}"
            )
        cursor += duration

    output_path.write_text(header + "\n" + "\n".join(events) + "\n", encoding="utf-8")
    return output_path
