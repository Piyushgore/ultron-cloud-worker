"""Unbranded animated character & environment storytelling renderer (9:16 1080x1920)."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple
from PIL import Image, ImageDraw, ImageFont


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
FRAMES_PER_SCENE = 24

ENVIRONMENTS: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "midnight_city_rooftop": {
        "sky_top": (8, 12, 28),
        "sky_bottom": (22, 32, 62),
        "ground": (14, 18, 30),
        "rim": (56, 189, 248),
        "accent": (251, 191, 36),
    },
    "dark_server_corridor": {
        "sky_top": (6, 10, 20),
        "sky_bottom": (14, 24, 42),
        "ground": (10, 14, 24),
        "rim": (34, 211, 238),
        "accent": (244, 63, 94),
    },
    "glowing_lab": {
        "sky_top": (10, 14, 28),
        "sky_bottom": (26, 22, 54),
        "ground": (16, 16, 32),
        "rim": (167, 139, 250),
        "accent": (52, 211, 153),
    },
    "stormy_street": {
        "sky_top": (10, 14, 22),
        "sky_bottom": (28, 36, 52),
        "ground": (16, 20, 28),
        "rim": (148, 163, 184),
        "accent": (250, 204, 21),
    },
    "ancient_library": {
        "sky_top": (18, 12, 16),
        "sky_bottom": (38, 24, 24),
        "ground": (24, 16, 16),
        "rim": (251, 191, 36),
        "accent": (248, 113, 113),
    },
}


def _has_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_RE.search(text or ""))


def find_unicode_font_path(require_devanagari: bool = False) -> str | None:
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
    font_path = find_unicode_font_path(require_devanagari=_has_devanagari(text))
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _wrap_text(text: str, max_chars: int = 24) -> List[str]:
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
    return lines[:3]


def _draw_environment(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    env_name: str,
    cam_pan_x: float,
    progress_t: float,
    scene_index: int,
) -> Dict[str, Tuple[int, int, int]]:
    palette = ENVIRONMENTS.get(env_name, ENVIRONMENTS["midnight_city_rooftop"])
    top = palette["sky_top"]
    bot = palette["sky_bottom"]
    # Vertical atmospheric gradient
    bands = 24
    band_h = max(1, h // bands + 1)
    for b in range(bands):
        ratio = b / float(bands - 1)
        r = int(top[0] + (bot[0] - top[0]) * ratio)
        g = int(top[1] + (bot[1] - top[1]) * ratio)
        bl = int(top[2] + (bot[2] - top[2]) * ratio)
        draw.rectangle([0, b * band_h, w, (b + 1) * band_h], fill=(r, g, bl))

    # Parallax background skyline / corridor pillars
    horizon_y = int(h * 0.70)
    parallax = int(cam_pan_x * 60)
    for i in range(-1, 9):
        bx = int(i * (w * 0.16) - parallax)
        bh = int(h * (0.18 + ((i * 37 + scene_index * 13) % 5) * 0.05))
        bw = int(w * 0.13)
        draw.rectangle([bx, horizon_y - bh, bx + bw, horizon_y], fill=(12, 16, 32))
        # Subtle lit windows / rack LEDs
        for wy in range(horizon_y - bh + 18, horizon_y - 16, 26):
            if (wy + i) % 3 == 0:
                draw.rectangle([bx + 14, wy, bx + bw - 14, wy + 6], fill=palette["rim"])

    # Atmospheric particles / embers / rain streaks
    for p in range(16):
        px = int(((p * 97 + progress_t * 140 + scene_index * 41) % w))
        py = int(((p * 173 + progress_t * 220) % horizon_y))
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=palette["accent"])

    # Ground plane
    draw.rectangle([0, horizon_y, w, h], fill=palette["ground"])
    draw.line([(0, horizon_y), (w, horizon_y)], fill=palette["rim"], width=3)
    return palette


def _draw_animated_character(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    palette: Dict[str, Tuple[int, int, int]],
    action: str,
    expression: str,
    progress_t: float,
    zoom: float,
) -> None:
    """Draw an articulated animated storyteller character with continuous coat/silhouette."""
    cx = int(w * 0.5 + math.sin(progress_t * math.pi * 2.0) * 14 * zoom)
    breathe = int(math.sin(progress_t * math.pi * 4.0) * 6)
    base_y = int(h * 0.72) + breathe

    scale = (min(w, h) / 1080.0) * zoom
    torso_w = int(170 * scale)
    torso_h = int(250 * scale)
    head_r = int(68 * scale)

    # Coat / torso silhouette with rim lighting
    coat_top_y = base_y - torso_h
    coat_pts = [
        (cx - torso_w // 2, coat_top_y),
        (cx + torso_w // 2, coat_top_y),
        (cx + int(torso_w * 0.68), base_y + int(120 * scale)),
        (cx - int(torso_w * 0.68), base_y + int(120 * scale)),
    ]
    draw.polygon(coat_pts, fill=(24, 30, 52), outline=palette["rim"], width=4)

    # Animated gesturing arm
    arm_angle = math.sin(progress_t * math.pi * 3.0) * 0.45
    if action == "protagonist_investigates":
        arm_angle = -0.6 + math.sin(progress_t * math.pi * 2.0) * 0.25
    elif action == "reveal_discovery":
        arm_angle = -0.9 + progress_t * 0.4
    shoulder = (cx + torso_w // 2 - 10, coat_top_y + int(30 * scale))
    hand = (
        shoulder[0] + int(math.cos(arm_angle) * 115 * scale),
        shoulder[1] + int(math.sin(arm_angle) * 115 * scale),
    )
    draw.line([shoulder, hand], fill=(36, 46, 78), width=max(10, int(24 * scale)))
    draw.ellipse(
        [hand[0] - int(16 * scale), hand[1] - int(16 * scale), hand[0] + int(16 * scale), hand[1] + int(16 * scale)],
        fill=palette["accent"],
    )

    # Head with subtle expressive tilt
    head_tilt = int(math.sin(progress_t * math.pi * 2.0) * 6 * scale)
    hx = cx + head_tilt
    hy = coat_top_y - head_r - int(12 * scale)
    draw.ellipse(
        [hx - head_r, hy - head_r, hx + head_r, hy + head_r],
        fill=(30, 38, 64),
        outline=palette["rim"],
        width=4,
    )

    # Expressive eyes (periodic blink)
    is_blinking = 0.45 < (progress_t % 0.5) < 0.49
    eye_h = max(2, int((4 if is_blinking else 14) * scale))
    eye_w = int(16 * scale)
    eye_y = hy - int(8 * scale)
    eye_color = palette["accent"] if expression in ("curious", "surprised") else (226, 232, 240)
    draw.ellipse([hx - int(28 * scale) - eye_w // 2, eye_y - eye_h // 2, hx - int(28 * scale) + eye_w // 2, eye_y + eye_h // 2], fill=eye_color)
    draw.ellipse([hx + int(28 * scale) - eye_w // 2, eye_y - eye_h // 2, hx + int(28 * scale) + eye_w // 2, eye_y + eye_h // 2], fill=eye_color)

    # Lip-sync speaking mouth motion
    mouth_open = int((4 + 10 * abs(math.sin(progress_t * math.pi * 8.0))) * scale)
    draw.ellipse(
        [hx - int(14 * scale), hy + int(22 * scale) - mouth_open // 2, hx + int(14 * scale), hy + int(22 * scale) + mouth_open // 2],
        fill=palette["rim"],
    )


def render_scene_frame(
    width: int,
    height: int,
    scene_index: int,
    total_scenes: int,
    title: str,
    visual_cue: str,
    progress_t: float,
    template: str = "story_sequence",
    on_screen_text: str = "",
    environment_setting: str = "midnight_city_rooftop",
    character_action: str = "character_explains",
    character_expression: str = "focused",
    camera_movement: str = "dolly_push_in",
) -> Image.Image:
    """Render an unbranded animated storytelling frame (zero HUD/ULTRON branding)."""
    img = Image.new("RGB", (width, height), (8, 12, 24))
    draw = ImageDraw.Draw(img)

    cam_pan_x = (progress_t - 0.5) if "pan" in camera_movement else 0.0
    zoom = 1.0 + (0.12 * progress_t if "push_in" in camera_movement else -0.08 * progress_t if "zoom_out" in camera_movement else 0.04 * math.sin(progress_t * math.pi))

    palette = _draw_environment(
        draw=draw,
        w=width,
        h=height,
        env_name=environment_setting,
        cam_pan_x=cam_pan_x,
        progress_t=progress_t,
        scene_index=scene_index,
    )

    _draw_animated_character(
        draw=draw,
        w=width,
        h=height,
        palette=palette,
        action=character_action,
        expression=character_expression,
        progress_t=progress_t,
        zoom=zoom,
    )

    # Story-only kinetic emphasis text in upper safe zone (no ULTRON branding)
    emphasis = (on_screen_text or "").strip()
    if emphasis:
        font = _load_font(max(36, width // 18), emphasis)
        y_pos = int(height * 0.14)
        for line in _wrap_text(emphasis, max_chars=22):
            bbox = draw.textbbox((0, 0), line, font=font)
            tw = bbox[2] - bbox[0]
            tx = max(40, (width - tw) // 2)
            draw.text((tx + 3, y_pos + 3), line, fill=(0, 0, 0), font=font)
            draw.text((tx, y_pos), line, fill=(248, 250, 252), font=font)
            y_pos += int(max(44, width // 15))

    return img


def generate_scene_clips(
    scenes: List[Dict[str, Any]],
    scene_durations: List[float],
    width: int,
    height: int,
    fps: int,
    work_dir: Path,
) -> List[Path]:
    """Generate 24-frame smooth animated storytelling sequences per scene."""
    scenes_dir = work_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []
    total = len(scenes)

    for idx, scene in enumerate(scenes):
        title = str(scene.get("title") or f"Scene {idx + 1}")
        cue = str(scene.get("visualDescription") or scene.get("narrationText") or "")
        template = str(scene.get("animationTemplate") or "story_sequence")
        on_screen = str(scene.get("onScreenText") or "")
        env_setting = str(scene.get("environmentSetting") or "midnight_city_rooftop")
        action = str(scene.get("characterAction") or "character_explains")
        expression = str(scene.get("characterExpression") or "focused")
        cam_move = str(scene.get("cameraMovement") or "dolly_push_in")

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
                environment_setting=env_setting,
                character_action=action,
                character_expression=expression,
                camera_movement=cam_move,
            )
            img.save(scene_sub / f"frame_{k:02d}.png", format="PNG")
        generated.append(scene_sub)
    return generated


def generate_thumbnail(
    title: str,
    subtitle: str,
    output_path: Path,
    width: int = 1080,
    height: int = 1920,
    aspect_ratio: str = "9:16",
) -> Path:
    """Render an unbranded portrait (1080x1920) or landscape (1280x720) story thumbnail."""
    if aspect_ratio == "16:9" and height > width:
        width, height = 1280, 720
    elif aspect_ratio == "9:16" and width > height:
        width, height = 1080, 1920
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = render_scene_frame(
        width=width,
        height=height,
        scene_index=0,
        total_scenes=1,
        title=title,
        visual_cue=subtitle,
        progress_t=0.35,
        template="story_sequence",
        on_screen_text=title,
        environment_setting="midnight_city_rooftop",
        character_action="protagonist_investigates",
        character_expression="curious",
        camera_movement="dolly_push_in",
    )
    img.save(output_path, format="PNG")
    return output_path
