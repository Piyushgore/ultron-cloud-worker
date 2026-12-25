"""CPU-friendly FFmpeg video renderer with strict 1080x1920 portrait & caption modes."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional


def _escape_ffmpeg_filter_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace(":", "\\:")


def render_final_video(
    scene_dirs: List[Path],
    scene_durations: List[float],
    narration_wav: Path,
    subtitle_srt: Optional[Path],
    output_mp4: Path,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    crf: int = 22,
    max_threads: int = 2,
    caption_mode: str = "word_by_word",
    subtitle_ass: Optional[Path] = None,
    aspect_ratio: str = "9:16",
) -> Path:
    if aspect_ratio == "9:16" and (width != 1080 or height != 1920):
        raise ValueError(
            f"Portrait 9:16 Shorts must render at 1080x1920; got {width}x{height}."
        )
    if fps < 30:
        raise ValueError(f"Output FPS must be at least 30; got {fps}.")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    clips_dir = output_mp4.parent / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    clip_paths: List[Path] = []
    for idx, scene_dir in enumerate(scene_dirs):
        duration = scene_durations[idx] if idx < len(scene_durations) else 4.0
        frames = sorted(scene_dir.glob("frame_*.png"))
        if not frames:
            raise RuntimeError(f"No PNG frames found in {scene_dir}")

        frame_list = clips_dir / f"frames_{idx:03d}.txt"
        per_frame_dur = max(0.03, duration / float(len(frames)))
        lines: List[str] = []
        for f in frames:
            lines.append(f"file '{f.as_posix()}'")
            lines.append(f"duration {per_frame_dur:.4f}")
        lines.append(f"file '{frames[-1].as_posix()}'")
        frame_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        clip_mp4 = clips_dir / f"clip_{idx:03d}.mp4"
        clip_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(frame_list),
            "-vf",
            f"scale={width}:{height}:flags=lanczos,fps={fps},format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-threads",
            str(max_threads),
            "-an",
            str(clip_mp4),
        ]
        subprocess.run(clip_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        clip_paths.append(clip_mp4)

    concat_list = clips_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in clip_paths) + "\n",
        encoding="utf-8",
    )
    stitched_mp4 = clips_dir / "stitched.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(stitched_mp4),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if caption_mode == "none":
        # Clean full-frame portrait output with zero subtitle overlays
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(stitched_mp4),
            "-i",
            str(narration_wav),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-threads",
            str(max_threads),
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
        subprocess.run(mux_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return output_mp4

    # Word-by-word caption mode: prefer ASS for compact lower-middle safe-zone & active word styling.
    # Never silently drop captions if subtitle burn-in fails.
    if subtitle_ass is not None and subtitle_ass.is_file() and subtitle_ass.stat().st_size > 0:
        escaped_ass = _escape_ffmpeg_filter_path(subtitle_ass)
        vf_sub = f"ass={escaped_ass}"
    elif subtitle_srt is not None and subtitle_srt.is_file() and subtitle_srt.stat().st_size > 0:
        escaped_srt = _escape_ffmpeg_filter_path(subtitle_srt)
        vf_sub = (
            f"subtitles='{escaped_srt}':force_style="
            "'Alignment=2,MarginV=240,FontSize=18,FontName=Noto Sans Devanagari,Bold=1,Outline=2,Shadow=1'"
        )
    else:
        raise RuntimeError(
            "caption_mode is 'word_by_word' but neither ASS nor SRT subtitle file is available."
        )

    final_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(stitched_mp4),
        "-i",
        str(narration_wav),
        "-vf",
        vf_sub,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-threads",
        str(max_threads),
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    subprocess.run(final_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return output_mp4
