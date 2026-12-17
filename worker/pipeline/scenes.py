"""Procedural 3D/HUD animation templates & Devanagari/Unicode renderer."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Dict, List
from PIL import Image, ImageDraw, ImageFont


PALETTE = {
    "bg": (9, 13, 22),
    "bg_alt": (14, 20, 34),
    "grid": (22, 36, 58),
    "accent": (56, 189, 248),
    "accent_dim": (14, 116, 144),
    "amber": (251, 191, 36),
    "crimson": (244, 63, 94),
    "text": (241, 245, 249),
    "muted": (148, 163, 184),
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
FRAMES_PER_SCENE = 12


def _has_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_RE.search(text or ""))


def find_unicode_font_path(require_devanagari: bool = False) -> str | None:
    """Locate an installed Unicode/Devanagari TrueType font on Ubuntu/Linux."""
    devanagari_candidates = (
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    )
    latin_candidates = (
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    )
    candidates = devanagari_candidates + latin_candidates if require_devanagari else latin_candidates + devanagari_candidates
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    return None


def _load_font(size: int, text: str = "") -> ImageFont.ImageFont:
    need_devanagari = _has_devanagari(text)
    font_path = find_unicode_font_path(require_devanagari=need_devanagari)
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _wrap_text(text: str, max_chars: int = 44) -> List[str]:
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
    return lines[:4]


def _draw_template_layer(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    scene_index: int,
    template: str,
    progress_t: float,
) -> None:
    cx = int(width * 0.5)
    cy = int(height * 0.38)
    radius = int(min(width, height) * 0.19)
    angle = progress_t * math.pi * 2.0 + scene_index * 0.7

    # Parallax background grid shift
    shift_x = int(math.sin(progress_t * math.pi) * 24)
    step = max(48, width // 18)
    for x in range(-step, width + step, step):
        draw.line([(x + shift_x, 0), (x + shift_x, height)], fill=PALETTE["grid"], width=1)
    for y in range(0, height, step):
        draw.line([(0, y), (width, y)], fill=PALETTE["grid"], width=1)

    if template in ("animated_diagram", "object_reveal"):
        # Connected orbital node diagram with progressive link reveal
        nodes = []
        for i in range(5):
            theta = (i / 5.0) * math.pi * 2.0 + angle * 0.35
            nx = cx + int(math.cos(theta) * radius * 1.1)
            ny = cy + int(math.sin(theta) * radius * 0.65)
            nodes.append((nx, ny))
        visible_links = max(1, int(len(nodes) * min(1.0, progress_t * 1.4)))
        for i in range(visible_links):
            p1 = nodes[i]
            p2 = nodes[(i + 1) % len(nodes)]
            draw.line([p1, p2], fill=PALETTE["accent_dim"], width=2)
            draw.line([(cx, cy), p1], fill=PALETTE["accent"], width=1)
        draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=PALETTE["accent"])
        for nx, ny in nodes:
            draw.ellipse([nx - 8, ny - 8, nx + 8, ny + 8], fill=PALETTE["amber"])
    elif template in ("moving_timeline", "animated_stats"):
        # Animated timeline + rising telemetry bars
        bar_count = 6
        bar_area_w = int(width * 0.66)
        start_x = int(width * 0.17)
        base_y = int(height * 0.50)
        bar_w = max(16, bar_area_w // (bar_count * 2))
        for i in range(bar_count):
            bx = start_x + i * (bar_w * 2)
            target_h = int(radius * (0.45 + 0.25 * ((i + scene_index) % 4)))
            anim_h = max(8, int(target_h * min(1.0, progress_t * 1.3 + 0.15)))
            color = PALETTE["accent"] if i % 2 == 0 else PALETTE["amber"]
            draw.rectangle([bx, base_y - anim_h, bx + bar_w, base_y], fill=color)
        # Moving timeline cursor
        draw.line([(start_x, base_y + 12), (start_x + bar_area_w, base_y + 12)], fill=PALETTE["muted"], width=2)
        cursor_x = start_x + int(bar_area_w * progress_t)
        draw.ellipse([cursor_x - 6, base_y + 6, cursor_x + 6, base_y + 18], fill=PALETTE["crimson"])
    elif template == "particle_energy":
        # Expanding energy particles & shockwave ring
        pulse_r = int(radius * (0.4 + 0.9 * progress_t))
        draw.ellipse([cx - pulse_r, cy - pulse_r, cx + pulse_r, cy + pulse_r], outline=PALETTE["accent"], width=2)
        for i in range(18):
            theta = (i / 18.0) * math.pi * 2.0 + scene_index
            dist = int(radius * (0.25 + 1.1 * ((progress_t + i * 0.05) % 1.0)))
            px = cx + int(math.cos(theta) * dist)
            py = cy + int(math.sin(theta) * dist * 0.65)
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=PALETTE["amber"] if i % 3 == 0 else PALETTE["accent"])
    else:
        # cinematic_3d_env / camera_parallax / story_sequence / scene_transition
        zoom = 0.85 + 0.28 * progress_t
        for ring in range(3):
            r = int(radius * zoom * (0.60 + ring * 0.24))
            pts = []
            sides = 12
            for i in range(sides):
                theta = (i / sides) * math.pi * 2.0 + angle * (1 if ring % 2 == 0 else -1)
                px = cx + int(math.cos(theta) * r)
                py = cy + int(math.sin(theta) * r * 0.55)
                pts.append((px, py))
            color = PALETTE["accent"] if ring == 1 else PALETTE["accent_dim"]
            draw.polygon(pts, outline=color, width=2)


def render_scene_frame(
    width: int,
    height: int,
    scene_index: int,
    total_scenes: int,
    title: str,
    visual_cue: str,
    progress_t: float,
    template: str = "cinematic_3d_env",
    on_screen_text: str = "",
) -> Image.Image:
    """Render a single procedural animated HUD/3D frame with Unicode support."""
    img = Image.new("RGB", (width, height), PALETTE["bg"])
    draw = ImageDraw.Draw(img)

    _draw_template_layer(draw, width, height, scene_index, template, progress_t)

    # Opening visual hook accent flash on Scene 1
    if scene_index == 0 and progress_t < 0.35:
        draw.rectangle([0, 0, width, 5], fill=PALETTE["crimson"])

    small_font = _load_font(max(16, width // 50), on_screen_text)
    title_font = _load_font(max(26, width // 28), title)
    body_font = _load_font(max(18, width // 42), visual_cue)

    margin_x = int(width * 0.08)
    header_label = f"ULTRON STUDIO // SCENE {scene_index + 1:02d}/{max(1, total_scenes):02d} [{template.upper()}]"
    draw.text((margin_x, int(height * 0.06)), header_label, fill=PALETTE["accent"], font=small_font)

    if on_screen_text:
        badge_w = min(width - margin_x * 2, max(180, len(on_screen_text) * max(11, width // 80) + 24))
        badge_y = int(height * 0.12)
        draw.rectangle([margin_x, badge_y, margin_x + badge_w, badge_y + 30], fill=PALETTE["bg_alt"], outline=PALETTE["accent_dim"])
        draw.text((margin_x + 10, badge_y + 6), on_screen_text, fill=PALETTE["amber"], font=small_font)

    y_cursor = int(height * 0.62)
    for line in _wrap_text(title, max_chars=36):
        draw.text((margin_x, y_cursor), line, fill=PALETTE["text"], font=title_font)
        y_cursor += int(max(30, width // 24))

    y_cursor += 6
    for line in _wrap_text(visual_cue, max_chars=50):
        draw.text((margin_x, y_cursor), line, fill=PALETTE["muted"], font=body_font)
        y_cursor += int(max(22, width // 36))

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
    """Generate 12-frame procedural animation sequences per scene for FFmpeg."""
    scenes_dir = work_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []
    total = len(scenes)

    for idx, scene in enumerate(scenes):
        title = str(scene.get("title") or scene.get("heading") or f"Scene {idx + 1}")
        cue = str(
            scene.get("visualDescription")
            or scene.get("visual")
            or scene.get("narrationText")
            or scene.get("narration")
            or ""
        )
        template = str(scene.get("animationTemplate") or "cinematic_3d_env")
        on_screen = str(scene.get("onScreenText") or "")
        scene_sub = scenes_dir / f"scene_{idx:03d}"
        scene_sub.mkdir(parents=True, exist_ok=True)
        for k in range(FRAMES_PER_SCENE):
            img = render_scene_frame(
                width=width,
                height=height,
                scene_index=idx,
                total_scenes=total,
                title=title,
                visual_cue=cue,
                progress_t=k / float(FRAMES_PER_SCENE),
                template=template,
                on_screen_text=on_screen,
            )
            img.save(scene_sub / f"frame_{k:02d}.png", format="PNG")
        generated.append(scene_sub)
    return generated


def generate_thumbnail(
    title: str,
    subtitle: str,
    output_path: Path,
    width: int = 720,
    height: int = 1280,
    aspect_ratio: str = "9:16",
) -> Path:
    """Render a clean vertical (9:16) or landscape (16:9) thumbnail draft for user review (never auto-approved)."""
    if aspect_ratio == "16:9" and height > width:
        width, height = 1280, 720
    elif aspect_ratio == "9:16" and width > height:
        width, height = 720, 1280
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = render_scene_frame(
        width=width,
        height=height,
        scene_index=0,
        total_scenes=1,
        title=title,
        visual_cue=subtitle,
        progress_t=0.45,
        template="particle_energy",
        on_screen_text="ULTRON SHORTS DRAFT" if aspect_ratio == "9:16" else "ULTRON STUDIO DRAFT",
    )
    img.save(output_path, format="PNG")
    return output_path
