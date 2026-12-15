"""Procedural 3D/HUD scene frame generator using Pillow."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List
from PIL import Image, ImageDraw, ImageFont


PALETTE = {
    "bg": (9, 13, 22),
    "grid": (22, 36, 58),
    "accent": (56, 189, 248),
    "accent_dim": (14, 116, 144),
    "text": (241, 245, 249),
    "muted": (148, 163, 184),
}


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _wrap_text(text: str, max_chars: int = 46) -> List[str]:
    words = text.split()
    lines: List[str] = []
    current: List[str] = []
    for word in words:
        trial = " ".join(current + [word])
        if len(trial) <= max_chars or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))
    return lines[:5]


def render_scene_frame(
    width: int,
    height: int,
    scene_index: int,
    total_scenes: int,
    title: str,
    visual_cue: str,
    progress_t: float,
) -> Image.Image:
    """Render a single procedural dark-HUD / 3D wireframe frame."""
    img = Image.new("RGB", (width, height), PALETTE["bg"])
    draw = ImageDraw.Draw(img)

    # Subtle perspective grid
    step = max(48, width // 20)
    for x in range(0, width, step):
        draw.line([(x, 0), (x, height)], fill=PALETTE["grid"], width=1)
    for y in range(0, height, step):
        draw.line([(0, y), (width, y)], fill=PALETTE["grid"], width=1)

    # Rotating 3D-projected icosahedron/ring motif in upper-right or center
    cx = int(width * 0.5)
    cy = int(height * 0.40)
    radius = int(min(width, height) * 0.18)
    angle = progress_t * math.pi * 2.0 + scene_index * 0.7

    for ring in range(3):
        r = int(radius * (0.65 + ring * 0.22))
        pts = []
        sides = 12
        for i in range(sides):
            theta = (i / sides) * math.pi * 2.0 + angle * (1 if ring % 2 == 0 else -1)
            px = cx + int(math.cos(theta) * r)
            py = cy + int(math.sin(theta) * r * 0.55)
            pts.append((px, py))
        color = PALETTE["accent"] if ring == 1 else PALETTE["accent_dim"]
        draw.polygon(pts, outline=color, width=2)

    # HUD header
    small_font = _load_font(max(18, width // 48))
    title_font = _load_font(max(28, width // 28))
    body_font = _load_font(max(20, width // 40))

    margin_x = int(width * 0.08)
    draw.text(
        (margin_x, int(height * 0.06)),
        f"ULTRON STUDIO // SCENE {scene_index + 1:02d}/{max(1, total_scenes):02d}",
        fill=PALETTE["accent"],
        font=small_font,
    )

    # Title + visual cue block
    y_cursor = int(height * 0.64)
    for line in _wrap_text(title, max_chars=38):
        draw.text((margin_x, y_cursor), line, fill=PALETTE["text"], font=title_font)
        y_cursor += int(max(32, width // 24))

    y_cursor += 8
    for line in _wrap_text(visual_cue, max_chars=52):
        draw.text((margin_x, y_cursor), line, fill=PALETTE["muted"], font=body_font)
        y_cursor += int(max(24, width // 34))

    # Bottom progress bar
    bar_y = int(height * 0.92)
    bar_w = width - (margin_x * 2)
    draw.rectangle([margin_x, bar_y, margin_x + bar_w, bar_y + 6], fill=PALETTE["grid"])
    fill_w = max(8, int(bar_w * min(1.0, max(0.05, (scene_index + progress_t) / max(1, total_scenes)))))
    draw.rectangle([margin_x, bar_y, margin_x + fill_w, bar_y + 6], fill=PALETTE["accent"])

    return img


def generate_scene_clips(
    scenes: List[Dict[str, Any]],
    scene_durations: List[float],
    width: int,
    height: int,
    fps: int,
    work_dir: Path,
) -> List[Path]:
    """Generate PNG frame sequences or keyframe images per scene for FFmpeg."""
    scenes_dir = work_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []
    total = len(scenes)

    for idx, scene in enumerate(scenes):
        title = str(scene.get("title") or scene.get("heading") or f"Scene {idx + 1}")
        cue = str(scene.get("visualDescription") or scene.get("visual") or scene.get("narration") or "")
        # Render 4 smooth keyframes per scene to keep CPU usage light while still showing motion
        scene_sub = scenes_dir / f"scene_{idx:03d}"
        scene_sub.mkdir(parents=True, exist_ok=True)
        for k in range(4):
            img = render_scene_frame(
                width=width,
                height=height,
                scene_index=idx,
                total_scenes=total,
                title=title,
                visual_cue=cue,
                progress_t=k / 4.0,
            )
            img.save(scene_sub / f"frame_{k:02d}.png", format="PNG")
        generated.append(scene_sub)
    return generated
