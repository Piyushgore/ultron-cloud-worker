"""Unbranded animated character & environment storytelling renderer (9:16 1080x1920)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

from worker.pipeline.character import (
    AnimationAssetError,
    draw_character_rig,
    resolve_character_profile,
)
from worker.pipeline.environment import (
    compute_camera_state,
    draw_environment_layers,
    draw_foreground_layer,
)
from worker.pipeline.visual_engine import (
    infer_visual_subject,
    render_subject_scene,
)


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
FRAMES_PER_SCENE = 30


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


def _clamp_safe_character_pos(pos: Optional[Dict[str, Any]]) -> Tuple[float, float, float, str]:
    raw = pos or {}
    x_norm = max(0.24, min(0.76, float(raw.get("x", 0.50))))
    y_norm = max(0.50, min(0.80, float(raw.get("y", 0.74))))
    scale_mul = max(0.75, min(1.35, float(raw.get("scale", 1.0))))
    facing = "left" if str(raw.get("facing", "right")).lower() == "left" else "right"
    return x_norm, y_norm, scale_mul, facing


def _apply_transition_overlay(
    img: Image.Image,
    transition_type: str,
    progress_t: float,
    w: int,
    h: int,
) -> Image.Image:
    tt = (transition_type or "cut").lower()
    if tt == "dip_to_black" and progress_t < 0.16:
        alpha = int(220 * (1.0 - progress_t / 0.16))
        overlay = Image.new("RGBA", (w, h), (4, 6, 12, alpha))
        return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    if tt == "iris_reveal" and progress_t < 0.22:
        u = progress_t / 0.22
        mask = Image.new("RGBA", (w, h), (4, 6, 12, 235))
        mdraw = ImageDraw.Draw(mask)
        rad = int((max(w, h) * 0.75) * max(0.08, u))
        cx, cy = w // 2, int(h * 0.56)
        mdraw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(0, 0, 0, 0))
        return Image.alpha_composite(img.convert("RGBA"), mask).convert("RGB")
    return img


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
    character_id: str = "arav_investigator",
    character_position: Optional[Dict[str, Any]] = None,
    environment_props: Optional[List[str]] = None,
    transition_type: str = "cut",
    visual_subject: Optional[str] = None,
    show_presenter: bool = False,
) -> Image.Image:
    """Render an unbranded subject-driven cinematic frame (presenter only when explicitly enabled)."""
    if width <= 0 or height <= 0:
        raise AnimationAssetError(f"Invalid render dimensions: {width}x{height}")

    img = Image.new("RGB", (width, height), (8, 12, 24))
    draw = ImageDraw.Draw(img)

    pan_x, zoom, _reveal = compute_camera_state(camera_movement, progress_t)
    if transition_type == "whip_pan" and progress_t < 0.18:
        pan_x += (1.0 - progress_t / 0.18) * 0.9

    if show_presenter:
        profile = resolve_character_profile(character_id)
        palette, horizon_y = draw_environment_layers(
            draw=draw,
            w=width,
            h=height,
            env_name=environment_setting,
            pan_x=pan_x,
            zoom=zoom,
            progress_t=progress_t,
            scene_index=scene_index,
            props=environment_props,
        )

        x_norm, y_norm, scale_mul, facing = _clamp_safe_character_pos(character_position)
        char_cx = width * x_norm - pan_x * 45.0
        char_ground_y = max(float(horizon_y) + 28.0, height * y_norm)
        base_scale = (min(width, height) / 1080.0) * 1.18 * zoom * scale_mul

        draw_character_rig(
            draw=draw,
            center_x=char_cx,
            ground_y=char_ground_y,
            scale=base_scale,
            profile=profile,
            action=character_action,
            expression=character_expression,
            progress_t=progress_t,
            rim_color=palette["rim"],
            facing=facing,
        )
        draw_foreground_layer(draw=draw, w=width, h=height, palette=palette, pan_x=pan_x)
    else:
        subject = infer_visual_subject(visual_subject, title, visual_cue, environment_setting)
        render_subject_scene(
            img=img,
            subject=subject,
            progress_t=progress_t,
            zoom=zoom,
            pan_x=pan_x,
            scene_index=scene_index,
        )
        draw = ImageDraw.Draw(img)

    # Story-only kinetic emphasis text in upper portrait safe zone (no ULTRON branding)
    emphasis = (on_screen_text or "").strip()
    if emphasis:
        font = _load_font(max(36, width // 18), emphasis)
        y_pos = int(height * 0.12)
        for line in _wrap_text(emphasis, max_chars=22):
            bbox = draw.textbbox((0, 0), line, font=font)
            tw = bbox[2] - bbox[0]
            tx = max(48, min(width - tw - 48, (width - tw) // 2))
            draw.text((tx + 3, y_pos + 3), line, fill=(0, 0, 0), font=font)
            draw.text((tx, y_pos), line, fill=(248, 250, 252), font=font)
            y_pos += int(max(44, width // 15))

    return _apply_transition_overlay(img, transition_type, progress_t, width, height)


def generate_scene_clips(
    scenes: List[Dict[str, Any]],
    scene_durations: List[float],
    width: int,
    height: int,
    fps: int,
    work_dir: Path,
) -> List[Path]:
    """Generate 24-frame articulated character & environment sequences per scene (fail-closed)."""
    if not scenes:
        raise AnimationAssetError("Cannot generate scene clips: scenes list is empty.")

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
        char_id = str(scene.get("characterId") or "arav_investigator")
        char_pos = scene.get("characterPosition") if isinstance(scene.get("characterPosition"), dict) else None
        env_props = scene.get("environmentProps") if isinstance(scene.get("environmentProps"), list) else None
        transition_type = str(scene.get("transitionType") or ("iris_reveal" if idx == 0 else "cut"))
        visual_subject = str(scene.get("visualSubject") or "") or None
        show_presenter = bool(scene.get("showPresenter", False))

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
                character_id=char_id,
                character_position=char_pos,
                environment_props=env_props,
                transition_type=transition_type,
                visual_subject=visual_subject,
                show_presenter=show_presenter,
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
    character_id: str = "arav_investigator",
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
        progress_t=0.45,
        template="story_sequence",
        on_screen_text=title,
        environment_setting="midnight_city_rooftop",
        character_action="protagonist_investigates",
        character_expression="curious",
        camera_movement="dolly_push_in",
        character_id=character_id,
        transition_type="cut",
    )
    img.save(output_path, format="PNG")
    return output_path
