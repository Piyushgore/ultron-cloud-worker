"""Reusable 2D articulated character rig, presets, and keyframe interpolation engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
from PIL import ImageDraw


class AnimationAssetError(RuntimeError):
    """Raised when a required character or environment animation asset is invalid or fails."""


@dataclass(frozen=True)
class CharacterProfile:
    character_id: str
    display_name: str
    skin_base: Tuple[int, int, int]
    skin_shadow: Tuple[int, int, int]
    hair_color: Tuple[int, int, int]
    hair_highlight: Tuple[int, int, int]
    coat_base: Tuple[int, int, int]
    coat_shadow: Tuple[int, int, int]
    shirt_color: Tuple[int, int, int]
    pants_color: Tuple[int, int, int]
    boot_color: Tuple[int, int, int]
    eye_color: Tuple[int, int, int]
    hair_style: str = "swept_short"
    shoulder_width_ratio: float = 1.0
    height_scale: float = 1.0


CHARACTER_PRESETS: Dict[str, CharacterProfile] = {
    "arav_investigator": CharacterProfile(
        character_id="arav_investigator",
        display_name="Arav",
        skin_base=(214, 166, 134),
        skin_shadow=(176, 128, 98),
        hair_color=(24, 28, 42),
        hair_highlight=(62, 74, 104),
        coat_base=(28, 44, 78),
        coat_shadow=(16, 26, 48),
        shirt_color=(218, 226, 240),
        pants_color=(22, 26, 38),
        boot_color=(14, 16, 24),
        eye_color=(56, 189, 248),
        hair_style="swept_short",
        shoulder_width_ratio=1.02,
        height_scale=1.0,
    ),
    "mira_analyst": CharacterProfile(
        character_id="mira_analyst",
        display_name="Mira",
        skin_base=(220, 174, 144),
        skin_shadow=(182, 134, 104),
        hair_color=(34, 22, 32),
        hair_highlight=(96, 60, 86),
        coat_base=(58, 32, 74),
        coat_shadow=(36, 18, 48),
        shirt_color=(236, 232, 245),
        pants_color=(26, 22, 36),
        boot_color=(18, 14, 24),
        eye_color=(167, 139, 250),
        hair_style="layered_bob",
        shoulder_width_ratio=0.92,
        height_scale=0.97,
    ),
    "kabir_architect": CharacterProfile(
        character_id="kabir_architect",
        display_name="Kabir",
        skin_base=(198, 148, 114),
        skin_shadow=(158, 110, 80),
        hair_color=(20, 22, 28),
        hair_highlight=(68, 72, 84),
        coat_base=(26, 54, 58),
        coat_shadow=(15, 34, 38),
        shirt_color=(226, 234, 232),
        pants_color=(22, 28, 32),
        boot_color=(14, 18, 22),
        eye_color=(52, 211, 153),
        hair_style="parted_classic",
        shoulder_width_ratio=1.06,
        height_scale=1.03,
    ),
}


@dataclass(frozen=True)
class PoseKeyframe:
    t: float
    hip_dx: float = 0.0
    hip_dy: float = 0.0
    torso_lean: float = 0.0
    head_tilt: float = 0.0
    l_shoulder: float = 1.75
    l_elbow: float = 0.25
    r_shoulder: float = 1.35
    r_elbow: float = -0.35
    l_hip: float = 1.60
    l_knee: float = 0.05
    r_hip: float = 1.54
    r_knee: float = -0.05
    hand_gesture: str = "open"
    turn_scale: float = 1.0


def _ease_in_out(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def interpolate_pose(keyframes: List[PoseKeyframe], progress_t: float) -> PoseKeyframe:
    """Smoothly interpolate articulated pose keyframes over normalized [0, 1] time."""
    if not keyframes:
        raise AnimationAssetError("Pose keyframe track cannot be empty.")
    t = max(0.0, min(1.0, float(progress_t)))
    ordered = sorted(keyframes, key=lambda k: k.t)
    if t <= ordered[0].t:
        return ordered[0]
    if t >= ordered[-1].t:
        return ordered[-1]

    for i in range(len(ordered) - 1):
        k0 = ordered[i]
        k1 = ordered[i + 1]
        if k0.t <= t <= k1.t:
            span = max(1e-6, k1.t - k0.t)
            u = _ease_in_out((t - k0.t) / span)
            return PoseKeyframe(
                t=t,
                hip_dx=_lerp(k0.hip_dx, k1.hip_dx, u),
                hip_dy=_lerp(k0.hip_dy, k1.hip_dy, u),
                torso_lean=_lerp(k0.torso_lean, k1.torso_lean, u),
                head_tilt=_lerp(k0.head_tilt, k1.head_tilt, u),
                l_shoulder=_lerp(k0.l_shoulder, k1.l_shoulder, u),
                l_elbow=_lerp(k0.l_elbow, k1.l_elbow, u),
                r_shoulder=_lerp(k0.r_shoulder, k1.r_shoulder, u),
                r_elbow=_lerp(k0.r_elbow, k1.r_elbow, u),
                l_hip=_lerp(k0.l_hip, k1.l_hip, u),
                l_knee=_lerp(k0.l_knee, k1.l_knee, u),
                r_hip=_lerp(k0.r_hip, k1.r_hip, u),
                r_knee=_lerp(k0.r_knee, k1.r_knee, u),
                hand_gesture=k1.hand_gesture if u >= 0.5 else k0.hand_gesture,
                turn_scale=_lerp(k0.turn_scale, k1.turn_scale, u),
            )
    return ordered[-1]


ACTION_KEYFRAMES: Dict[str, List[PoseKeyframe]] = {
    "idle_breathe": [
        PoseKeyframe(0.0, hip_dy=0.0, torso_lean=0.02, head_tilt=0.0, l_shoulder=1.78, l_elbow=0.20, r_shoulder=1.35, r_elbow=-0.25),
        PoseKeyframe(0.5, hip_dy=-5.0, torso_lean=-0.01, head_tilt=0.04, l_shoulder=1.74, l_elbow=0.28, r_shoulder=1.30, r_elbow=-0.32),
        PoseKeyframe(1.0, hip_dy=0.0, torso_lean=0.02, head_tilt=0.0, l_shoulder=1.78, l_elbow=0.20, r_shoulder=1.35, r_elbow=-0.25),
    ],
    "walking": [
        PoseKeyframe(0.0, hip_dx=-26.0, hip_dy=-4.0, torso_lean=0.08, head_tilt=0.02, l_shoulder=1.95, l_elbow=0.35, r_shoulder=1.18, r_elbow=-0.42, l_hip=1.28, l_knee=0.28, r_hip=1.86, r_knee=0.14),
        PoseKeyframe(0.25, hip_dx=-10.0, hip_dy=3.0, torso_lean=0.06, head_tilt=0.0, l_shoulder=1.62, l_elbow=0.25, r_shoulder=1.52, r_elbow=-0.25, l_hip=1.55, l_knee=0.06, r_hip=1.60, r_knee=0.42),
        PoseKeyframe(0.5, hip_dx=8.0, hip_dy=-4.0, torso_lean=0.08, head_tilt=-0.02, l_shoulder=1.18, l_elbow=0.42, r_shoulder=1.95, r_elbow=-0.35, l_hip=1.86, l_knee=0.14, r_hip=1.28, r_knee=0.28),
        PoseKeyframe(0.75, hip_dx=22.0, hip_dy=3.0, torso_lean=0.06, head_tilt=0.0, l_shoulder=1.52, l_elbow=0.25, r_shoulder=1.62, r_elbow=-0.25, l_hip=1.60, l_knee=0.42, r_hip=1.55, r_knee=0.06),
        PoseKeyframe(1.0, hip_dx=34.0, hip_dy=-4.0, torso_lean=0.08, head_tilt=0.02, l_shoulder=1.95, l_elbow=0.35, r_shoulder=1.18, r_elbow=-0.42, l_hip=1.28, l_knee=0.28, r_hip=1.86, r_knee=0.14),
    ],
    "running": [
        PoseKeyframe(0.0, hip_dx=-42.0, hip_dy=-10.0, torso_lean=0.24, head_tilt=-0.05, l_shoulder=2.25, l_elbow=1.10, r_shoulder=0.85, r_elbow=-1.10, l_hip=1.05, l_knee=0.65, r_hip=2.12, r_knee=0.48, hand_gesture="fist"),
        PoseKeyframe(0.33, hip_dx=-8.0, hip_dy=4.0, torso_lean=0.26, head_tilt=-0.03, l_shoulder=1.45, l_elbow=0.95, r_shoulder=1.65, r_elbow=-0.95, l_hip=1.62, l_knee=0.25, r_hip=1.45, r_knee=0.95, hand_gesture="fist"),
        PoseKeyframe(0.66, hip_dx=24.0, hip_dy=-10.0, torso_lean=0.24, head_tilt=-0.05, l_shoulder=0.85, l_elbow=1.10, r_shoulder=2.25, r_elbow=-1.10, l_hip=2.12, l_knee=0.48, r_hip=1.05, r_knee=0.65, hand_gesture="fist"),
        PoseKeyframe(1.0, hip_dx=48.0, hip_dy=2.0, torso_lean=0.22, head_tilt=-0.03, l_shoulder=2.10, l_elbow=1.05, r_shoulder=0.95, r_elbow=-1.05, l_hip=1.15, l_knee=0.55, r_hip=2.02, r_knee=0.40, hand_gesture="fist"),
    ],
    "turning": [
        PoseKeyframe(0.0, hip_dx=0.0, torso_lean=0.04, head_tilt=-0.12, l_shoulder=1.80, l_elbow=0.25, r_shoulder=1.35, r_elbow=-0.30, turn_scale=0.92),
        PoseKeyframe(0.45, hip_dx=4.0, hip_dy=-4.0, torso_lean=0.0, head_tilt=0.0, l_shoulder=1.65, l_elbow=0.45, r_shoulder=1.48, r_elbow=-0.45, turn_scale=0.38),
        PoseKeyframe(1.0, hip_dx=0.0, torso_lean=-0.03, head_tilt=0.08, l_shoulder=1.74, l_elbow=0.30, r_shoulder=1.10, r_elbow=-0.65, turn_scale=-0.95),
    ],
    "pointing": [
        PoseKeyframe(0.0, torso_lean=0.04, head_tilt=-0.04, l_shoulder=1.82, l_elbow=0.22, r_shoulder=1.28, r_elbow=-0.45, hand_gesture="open"),
        PoseKeyframe(0.45, hip_dy=-4.0, torso_lean=0.10, head_tilt=0.05, l_shoulder=1.90, l_elbow=0.30, r_shoulder=0.15, r_elbow=-0.18, hand_gesture="point"),
        PoseKeyframe(1.0, hip_dy=-2.0, torso_lean=0.08, head_tilt=0.04, l_shoulder=1.88, l_elbow=0.28, r_shoulder=0.22, r_elbow=-0.12, hand_gesture="point"),
    ],
    "reacting": [
        PoseKeyframe(0.0, torso_lean=0.02, head_tilt=0.0, l_shoulder=1.76, l_elbow=0.22, r_shoulder=1.38, r_elbow=-0.22),
        PoseKeyframe(0.35, hip_dx=-14.0, hip_dy=-10.0, torso_lean=-0.14, head_tilt=-0.12, l_shoulder=2.25, l_elbow=-0.85, r_shoulder=0.72, r_elbow=-0.95, l_hip=1.68, l_knee=0.18, r_hip=1.42, r_knee=0.20, hand_gesture="open"),
        PoseKeyframe(1.0, hip_dx=-6.0, hip_dy=-2.0, torso_lean=-0.05, head_tilt=-0.04, l_shoulder=1.95, l_elbow=-0.45, r_shoulder=1.05, r_elbow=-0.65, hand_gesture="open"),
    ],
    "protagonist_investigates": [
        PoseKeyframe(0.0, hip_dx=-10.0, torso_lean=0.08, head_tilt=-0.05, l_shoulder=1.85, l_elbow=0.25, r_shoulder=0.95, r_elbow=-0.72, hand_gesture="open"),
        PoseKeyframe(0.5, hip_dx=4.0, hip_dy=-4.0, torso_lean=0.14, head_tilt=0.07, l_shoulder=1.92, l_elbow=0.35, r_shoulder=0.42, r_elbow=-0.45, hand_gesture="point"),
        PoseKeyframe(1.0, hip_dx=10.0, torso_lean=0.10, head_tilt=0.04, l_shoulder=1.86, l_elbow=0.28, r_shoulder=0.58, r_elbow=-0.55, hand_gesture="open"),
    ],
    "character_explains": [
        PoseKeyframe(0.0, torso_lean=0.03, head_tilt=-0.04, l_shoulder=1.85, l_elbow=0.55, r_shoulder=1.05, r_elbow=-0.78, hand_gesture="open"),
        PoseKeyframe(0.5, hip_dy=-4.0, torso_lean=0.06, head_tilt=0.06, l_shoulder=1.55, l_elbow=-0.62, r_shoulder=0.72, r_elbow=-0.55, hand_gesture="open"),
        PoseKeyframe(1.0, torso_lean=0.03, head_tilt=0.0, l_shoulder=1.82, l_elbow=0.48, r_shoulder=0.98, r_elbow=-0.72, hand_gesture="open"),
    ],
    "reveal_discovery": [
        PoseKeyframe(0.0, torso_lean=-0.02, head_tilt=0.0, l_shoulder=1.80, l_elbow=0.35, r_shoulder=1.20, r_elbow=-0.50, hand_gesture="open"),
        PoseKeyframe(0.55, hip_dy=-8.0, torso_lean=-0.08, head_tilt=-0.06, l_shoulder=2.35, l_elbow=-0.55, r_shoulder=-0.35, r_elbow=-0.40, hand_gesture="open"),
        PoseKeyframe(1.0, hip_dy=-4.0, torso_lean=-0.04, head_tilt=0.02, l_shoulder=2.15, l_elbow=-0.40, r_shoulder=-0.15, r_elbow=-0.32, hand_gesture="open"),
    ],
}


def resolve_character_profile(character_id: Optional[str]) -> CharacterProfile:
    if not character_id:
        return CHARACTER_PRESETS["arav_investigator"]
    key = str(character_id).strip().lower()
    if key in CHARACTER_PRESETS:
        return CHARACTER_PRESETS[key]
    raise AnimationAssetError(f"Unknown character rig preset: {character_id}")


def _draw_tapered_limb(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    r0: float,
    r1: float,
    fill: Tuple[int, int, int],
    outline: Optional[Tuple[int, int, int]] = None,
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    nx = -dy / length
    ny = dx / length
    poly = [
        (p0[0] + nx * r0, p0[1] + ny * r0),
        (p1[0] + nx * r1, p1[1] + ny * r1),
        (p1[0] - nx * r1, p1[1] - ny * r1),
        (p0[0] - nx * r0, p0[1] - ny * r0),
    ]
    draw.polygon(poly, fill=fill, outline=outline)
    draw.ellipse([p0[0] - r0, p0[1] - r0, p0[0] + r0, p0[1] + r0], fill=fill)
    draw.ellipse([p1[0] - r1, p1[1] - r1, p1[0] + r1, p1[1] + r1], fill=fill)


def _draw_hand(
    draw: ImageDraw.ImageDraw,
    wrist: Tuple[float, float],
    angle: float,
    scale: float,
    skin_base: Tuple[int, int, int],
    skin_shadow: Tuple[int, int, int],
    gesture: str,
) -> None:
    palm_r = 10.5 * scale
    px = wrist[0] + math.cos(angle) * 8.0 * scale
    py = wrist[1] + math.sin(angle) * 8.0 * scale
    draw.ellipse([px - palm_r, py - palm_r, px + palm_r, py + palm_r], fill=skin_base, outline=skin_shadow)
    if gesture == "point":
        tip = (px + math.cos(angle) * 20.0 * scale, py + math.sin(angle) * 20.0 * scale)
        _draw_tapered_limb(draw, (px, py), tip, 4.2 * scale, 2.5 * scale, skin_base)
    elif gesture == "open":
        for spread in (-0.38, -0.12, 0.14, 0.40):
            fa = angle + spread
            tip = (px + math.cos(fa) * 16.0 * scale, py + math.sin(fa) * 16.0 * scale)
            _draw_tapered_limb(draw, (px, py), tip, 3.4 * scale, 2.0 * scale, skin_base)


def _draw_boot(
    draw: ImageDraw.ImageDraw,
    ankle: Tuple[float, float],
    facing_sign: float,
    scale: float,
    boot_color: Tuple[int, int, int],
    rim_color: Tuple[int, int, int],
) -> None:
    ax, ay = ankle
    pts = [
        (ax - 12 * scale * facing_sign, ay - 6 * scale),
        (ax + 14 * scale * facing_sign, ay - 4 * scale),
        (ax + 34 * scale * facing_sign, ay + 12 * scale),
        (ax + 32 * scale * facing_sign, ay + 18 * scale),
        (ax - 14 * scale * facing_sign, ay + 18 * scale),
    ]
    draw.polygon(pts, fill=boot_color, outline=rim_color)


def draw_character_rig(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    ground_y: float,
    scale: float,
    profile: CharacterProfile,
    action: str,
    expression: str,
    progress_t: float,
    rim_color: Tuple[int, int, int],
    facing: str = "right",
) -> None:
    """Render an articulated 2D character rig with layered anatomy, clothing, and facial expressions."""
    track = ACTION_KEYFRAMES.get(action, ACTION_KEYFRAMES["character_explains"])
    pose = interpolate_pose(track, progress_t)

    eff_scale = scale * profile.height_scale
    facing_sign = 1.0 if facing == "right" else -1.0
    if pose.turn_scale < 0:
        facing_sign *= -1.0
    horiz_squash = max(0.32, abs(pose.turn_scale))

    hip_x = center_x + pose.hip_dx * eff_scale
    hip_y = ground_y - 165.0 * eff_scale + pose.hip_dy * eff_scale

    # Cast ground shadow
    shadow_w = 88.0 * eff_scale
    shadow_h = 16.0 * eff_scale
    draw.ellipse(
        [hip_x - shadow_w, ground_y - shadow_h * 0.5, hip_x + shadow_w, ground_y + shadow_h],
        fill=(8, 10, 18),
    )

    torso_len = 148.0 * eff_scale
    shoulder_w = 56.0 * eff_scale * profile.shoulder_width_ratio * horiz_squash
    lean = pose.torso_lean * facing_sign
    sh_center_x = hip_x + math.sin(lean) * torso_len
    sh_center_y = hip_y - math.cos(lean) * torso_len

    # Helper to compute limb joints
    thigh_len = 84.0 * eff_scale
    calf_len = 82.0 * eff_scale
    upper_arm_len = 70.0 * eff_scale
    forearm_len = 66.0 * eff_scale

    def _leg(hip_pt: Tuple[float, float], hip_a: float, knee_a: float, shade: Tuple[int, int, int]) -> None:
        a1 = hip_a if facing_sign > 0 else math.pi - hip_a
        knee = (hip_pt[0] + math.cos(a1) * thigh_len, hip_pt[1] + math.sin(a1) * thigh_len)
        a2 = a1 + knee_a * facing_sign
        ankle = (knee[0] + math.cos(a2) * calf_len, knee[1] + math.sin(a2) * calf_len)
        _draw_tapered_limb(draw, hip_pt, knee, 19.0 * eff_scale, 14.0 * eff_scale, shade)
        _draw_tapered_limb(draw, knee, ankle, 13.5 * eff_scale, 10.0 * eff_scale, shade)
        _draw_boot(draw, ankle, facing_sign, eff_scale, profile.boot_color, rim_color)

    def _arm(sh_pt: Tuple[float, float], sh_a: float, el_a: float, coat_col: Tuple[int, int, int], hand_col: Tuple[int, int, int]) -> None:
        a1 = sh_a if facing_sign > 0 else math.pi - sh_a
        elbow = (sh_pt[0] + math.cos(a1) * upper_arm_len, sh_pt[1] + math.sin(a1) * upper_arm_len)
        a2 = a1 + el_a * facing_sign
        wrist = (elbow[0] + math.cos(a2) * forearm_len, elbow[1] + math.sin(a2) * forearm_len)
        _draw_tapered_limb(draw, sh_pt, elbow, 15.0 * eff_scale, 12.0 * eff_scale, coat_col, outline=rim_color)
        _draw_tapered_limb(draw, elbow, wrist, 11.5 * eff_scale, 9.5 * eff_scale, coat_col)
        _draw_hand(draw, wrist, a2, eff_scale, hand_col, profile.skin_shadow, pose.hand_gesture)

    # Back leg & back arm
    l_hip_pt = (hip_x - 18.0 * eff_scale * horiz_squash, hip_y)
    r_hip_pt = (hip_x + 18.0 * eff_scale * horiz_squash, hip_y)
    l_sh_pt = (sh_center_x - shoulder_w * 0.85, sh_center_y + 12.0 * eff_scale)
    r_sh_pt = (sh_center_x + shoulder_w * 0.85, sh_center_y + 12.0 * eff_scale)

    _leg(l_hip_pt, pose.l_hip, pose.l_knee, (max(0, profile.pants_color[0] - 6), max(0, profile.pants_color[1] - 6), max(0, profile.pants_color[2] - 6)))
    _arm(l_sh_pt, pose.l_shoulder, pose.l_elbow, profile.coat_shadow, profile.skin_shadow)

    # Sculpted Torso & Layered Coat
    waist_w = 40.0 * eff_scale * horiz_squash
    hem_w = 64.0 * eff_scale * horiz_squash
    hem_y = hip_y + 52.0 * eff_scale
    coat_poly = [
        (sh_center_x - shoulder_w, sh_center_y + 6 * eff_scale),
        (sh_center_x - shoulder_w * 0.35, sh_center_y - 10 * eff_scale),
        (sh_center_x + shoulder_w * 0.35, sh_center_y - 10 * eff_scale),
        (sh_center_x + shoulder_w, sh_center_y + 6 * eff_scale),
        (hip_x + waist_w, hip_y - 6 * eff_scale),
        (hip_x + hem_w, hem_y),
        (hip_x + 8 * eff_scale * facing_sign, hem_y - 6 * eff_scale),
        (hip_x - hem_w, hem_y),
        (hip_x - waist_w, hip_y - 6 * eff_scale),
    ]
    draw.polygon(coat_poly, fill=profile.coat_base, outline=rim_color)

    # Coat shadow fold & inner V-shirt + lapels
    shadow_poly = [
        (sh_center_x - shoulder_w, sh_center_y + 6 * eff_scale),
        (sh_center_x - 4 * eff_scale, sh_center_y + 18 * eff_scale),
        (hip_x - 6 * eff_scale, hem_y - 4 * eff_scale),
        (hip_x - hem_w, hem_y),
        (hip_x - waist_w, hip_y - 6 * eff_scale),
    ]
    draw.polygon(shadow_poly, fill=profile.coat_shadow)

    shirt_v = [
        (sh_center_x - 16 * eff_scale * horiz_squash, sh_center_y - 6 * eff_scale),
        (sh_center_x + 16 * eff_scale * horiz_squash, sh_center_y - 6 * eff_scale),
        (sh_center_x + 4 * eff_scale * facing_sign, sh_center_y + 62 * eff_scale),
    ]
    draw.polygon(shirt_v, fill=profile.shirt_color)

    # Front leg
    _leg(r_hip_pt, pose.r_hip, pose.r_knee, profile.pants_color)

    # Neck & Sculpted Head
    neck_top = (sh_center_x + math.sin(lean + pose.head_tilt) * 20 * eff_scale, sh_center_y - 26 * eff_scale)
    _draw_tapered_limb(draw, (sh_center_x, sh_center_y - 4 * eff_scale), neck_top, 14 * eff_scale, 12 * eff_scale, profile.skin_shadow)

    hx = neck_top[0] + math.sin(pose.head_tilt) * 10 * eff_scale
    hy = neck_top[1] - 42 * eff_scale
    hw = 40.0 * eff_scale * (0.85 + 0.15 * horiz_squash)
    hh = 50.0 * eff_scale

    head_poly = [
        (hx - hw * 0.85, hy - hh * 0.55),
        (hx, hy - hh * 0.92),
        (hx + hw * 0.88, hy - hh * 0.55),
        (hx + hw * 0.95, hy + hh * 0.10),
        (hx + hw * 0.55, hy + hh * 0.72),
        (hx + 6 * eff_scale * facing_sign, hy + hh * 0.95),
        (hx - hw * 0.62, hy + hh * 0.65),
        (hx - hw * 0.90, hy + hh * 0.08),
    ]
    draw.polygon(head_poly, fill=profile.skin_base, outline=rim_color)

    # Hair silhouette
    if profile.hair_style == "layered_bob":
        hair_poly = [
            (hx - hw * 1.05, hy + hh * 0.35),
            (hx - hw * 1.02, hy - hh * 0.58),
            (hx - hw * 0.25, hy - hh * 1.12),
            (hx + hw * 0.65, hy - hh * 1.02),
            (hx + hw * 1.02, hy - hh * 0.45),
            (hx + hw * 0.95, hy + hh * 0.20),
            (hx + hw * 0.65, hy - hh * 0.48),
            (hx - hw * 0.45, hy - hh * 0.52),
            (hx - hw * 0.82, hy + hh * 0.15),
        ]
    else:
        hair_poly = [
            (hx - hw * 0.96, hy - hh * 0.12),
            (hx - hw * 1.02, hy - hh * 0.66),
            (hx - hw * 0.20, hy - hh * 1.14),
            (hx + hw * 0.72, hy - hh * 1.04),
            (hx + hw * 0.98, hy - hh * 0.52),
            (hx + hw * 0.40, hy - hh * 0.58),
            (hx - hw * 0.15, hy - hh * 0.44),
            (hx - hw * 0.76, hy - hh * 0.48),
        ]
    draw.polygon(hair_poly, fill=profile.hair_color)

    # Facial features (directed toward facing_sign)
    eye_shift = 8.0 * eff_scale * facing_sign
    eye_y = hy - 4.0 * eff_scale
    l_eye_x = hx + eye_shift - 15.0 * eff_scale * horiz_squash
    r_eye_x = hx + eye_shift + 15.0 * eff_scale * horiz_squash

    is_blinking = 0.44 < (progress_t % 0.48) < 0.48
    eye_open = 2.0 if is_blinking else (11.5 if expression == "surprised" else 7.5 if expression in ("focused", "determined") else 9.0)
    eh = eye_open * eff_scale
    ew = 10.5 * eff_scale * horiz_squash

    for ex in (l_eye_x, r_eye_x):
        if not is_blinking:
            draw.ellipse([ex - ew, eye_y - eh, ex + ew, eye_y + eh], fill=(241, 245, 249))
            ir = min(ew, eh) * 0.68
            draw.ellipse([ex - ir + 1.5 * facing_sign, eye_y - ir, ex + ir + 1.5 * facing_sign, eye_y + ir], fill=profile.eye_color)
            pr = ir * 0.45
            draw.ellipse([ex - pr + 1.5 * facing_sign, eye_y - pr, ex + pr + 1.5 * facing_sign, eye_y + pr], fill=(12, 16, 28))
            draw.ellipse([ex - 1.5 * eff_scale, eye_y - ir * 0.5, ex + 1.5 * eff_scale, eye_y - ir * 0.1], fill=(255, 255, 255))
        else:
            draw.line([(ex - ew, eye_y), (ex + ew, eye_y)], fill=profile.hair_color, width=max(2, int(3 * eff_scale)))

    # Expressive eyebrows
    brow_y = eye_y - 14.0 * eff_scale
    brow_tilt = 5.0 * eff_scale if expression in ("determined", "focused") else -4.0 * eff_scale if expression in ("curious", "surprised", "concerned") else 1.0 * eff_scale
    draw.line([(l_eye_x - ew, brow_y - brow_tilt * 0.5), (l_eye_x + ew, brow_y + brow_tilt * 0.5)], fill=profile.hair_color, width=max(2, int(4 * eff_scale)))
    draw.line([(r_eye_x - ew, brow_y + brow_tilt * 0.5), (r_eye_x + ew, brow_y - brow_tilt * 0.5)], fill=profile.hair_color, width=max(2, int(4 * eff_scale)))

    # Nose bridge
    nx = hx + eye_shift + 2.0 * eff_scale * facing_sign
    draw.line([(nx, eye_y + 2 * eff_scale), (nx + 4 * eff_scale * facing_sign, eye_y + 18 * eff_scale), (nx - 2 * eff_scale * facing_sign, eye_y + 20 * eff_scale)], fill=profile.skin_shadow, width=max(2, int(2.5 * eff_scale)))

    # Expressive mouth + lip-sync
    mx = hx + eye_shift
    my = hy + 28.0 * eff_scale
    mouth_open = (2.5 + 6.5 * abs(math.sin(progress_t * math.pi * 8.0))) * eff_scale
    smile_dy = -4.0 * eff_scale if expression == "confident" else 4.0 * eff_scale if expression == "concerned" else 0.0
    if expression == "surprised":
        draw.ellipse([mx - 7 * eff_scale, my - 7 * eff_scale, mx + 7 * eff_scale, my + 7 * eff_scale], fill=(42, 18, 28), outline=profile.skin_shadow)
    else:
        draw.polygon(
            [
                (mx - 12 * eff_scale, my + smile_dy),
                (mx, my - mouth_open * 0.45),
                (mx + 12 * eff_scale, my + smile_dy),
                (mx, my + mouth_open * 0.85),
            ],
            fill=(54, 22, 32),
            outline=profile.skin_shadow,
        )

    # Front arm (drawn over torso for depth)
    _arm(r_sh_pt, pose.r_shoulder, pose.r_elbow, profile.coat_base, profile.skin_base)
