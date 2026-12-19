"""FFmpeg sequential video renderer."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import List


from worker.pipeline.scenes import FRAMES_PER_SCENE


def render_final_video(
    scene_dirs: List[Path],
    scene_durations: List[float],
    narration_wav: Path,
    subtitle_srt: Path,
    output_mp4: Path,
    width: int,
    height: int,
    fps: int,
    crf: int,
    max_threads: int = 2,
) -> Path:
    """Assemble scene keyframes, narration+SFX audio, and SRT subtitles into an MP4."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    clips_dir = output_mp4.parent / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    clip_paths: List[Path] = []
    threads = str(max(1, min(4, int(max_threads))))

    for idx, scene_dir in enumerate(scene_dirs):
        duration = max(1.5, float(scene_durations[idx] if idx < len(scene_durations) else 4.0))
        clip_path = clips_dir / f"clip_{idx:03d}.mp4"
        frame_rate_in = float(FRAMES_PER_SCENE) / duration
        cmd = [
            "ffmpeg",
            "-y",
            "-threads",
            threads,
            "-framerate",
            f"{frame_rate_in:.6f}",
            "-i",
            str(scene_dir / "frame_%02d.png"),
            "-t",
            f"{duration:.3f}",
            "-vf",
            f"scale={width}:{height}:flags=lanczos,fps={fps},format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-an",
            str(clip_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        clip_paths.append(clip_path)

    concat_list = clips_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in clip_paths),
        encoding="utf-8",
    )

    is_portrait = height > width
    # Burn in readable centered/lower-safe captions for Shorts & landscape; fall back to stream copy if libass is unavailable
    escaped_srt = subtitle_srt.as_posix().replace("\\", "\\\\").replace(":", "\\:")
    force_style = (
        "Alignment=2,MarginV=45,FontSize=14,FontName=Noto Sans Devanagari,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,Shadow=1"
        if is_portrait
        else "Alignment=2,MarginV=24,FontSize=16,FontName=Noto Sans Devanagari,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,Shadow=1"
    )
    burn_cmd = [
        "ffmpeg",
        "-y",
        "-threads",
        threads,
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-i",
        str(narration_wav),
        "-vf",
        f"subtitles='{escaped_srt}':force_style='{force_style}'",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_mp4),
    ]
    try:
        subprocess.run(burn_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError:
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-threads",
            threads,
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-i",
            str(narration_wav),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_mp4),
        ]
        subprocess.run(mux_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return output_mp4
