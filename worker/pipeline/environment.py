"""Layered 2.5D cinematic environment, lighting, props, and camera engine."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
from PIL import ImageDraw


ENVIRONMENTS: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "midnight_city_rooftop": {
        "sky_top": (8, 12, 28),
        "sky_bottom": (22, 34, 66),
        "far": (14, 20, 42),
        "mid": (18, 26, 48),
        "ground": (14, 18, 30),
        "rim": (56, 189, 248),
        "accent": (251, 191, 36),
    },
    "dark_server_corridor": {
        "sky_top": (6, 10, 20),
        "sky_bottom": (14, 24, 44),
        "far": (10, 16, 30),
        "mid": (14, 22, 38),
        "ground": (10, 14, 24),
        "rim": (34, 211, 238),
        "accent": (244, 63, 94),
    },
    "glowing_lab": {
        "sky_top": (10, 14, 28),
        "sky_bottom": (28, 22, 58),
        "far": (18, 18, 42),
        "mid": (22, 24, 52),
        "ground": (16, 16, 32),
        "rim": (167, 139, 250),
        "accent": (52, 211, 153),
    },
    "stormy_street": {
        "sky_top": (10, 14, 22),
        "sky_bottom": (28, 38, 56),
        "far": (16, 22, 34),
        "mid": (20, 28, 42),
        "ground": (16, 20, 28),
        "rim": (148, 163, 184),
        "accent": (250, 204, 21),
    },
    "ancient_library": {
        "sky_top": (18, 12, 16),
        "sky_bottom": (42, 26, 24),
        "far": (28, 18, 18),
        "mid": (34, 22, 20),
        "ground": (24, 16, 16),
        "rim": (251, 191, 36),
        "accent": (248, 113, 113),
    },
}


def compute_camera_state(camera_movement: str, progress_t: float) -> Tuple[float, float, float]:
    """Return (pan_x_norm, zoom, vignette_reveal) for the given camera direction."""
    t = max(0.0, min(1.0, float(progress_t)))
    ease = t * t * (3.0 - 2.0 * t)
    move = (camera_movement or "dolly_push_in").lower()

    pan_x = 0.0
    zoom = 1.0
    reveal = 1.0

    if "whip_pan" in move:
        pan_x = (ease - 0.5) * 1.4
        zoom = 1.0 + 0.05 * math.sin(t * math.pi)
    elif "pan_left" in move:
        pan_x = 0.45 - ease * 0.9
        zoom = 1.04
    elif "pan_right" in move or "pan" in move:
        pan_x = -0.45 + ease * 0.9
        zoom = 1.04
    elif "tracking" in move:
        pan_x = (ease - 0.5) * 0.75
        zoom = 1.06 + 0.04 * math.sin(t * math.pi)
    elif "zoom_out" in move or "pull_out" in move:
        zoom = 1.16 - 0.16 * ease
    elif "dramatic_reveal" in move or "reveal" in move:
        zoom = 1.18 - 0.14 * ease
        reveal = min(1.0, 0.35 + ease * 0.85)
    elif "push_in" in move:
        zoom = 0.98 + 0.14 * ease
    else:
        zoom = 1.0 + 0.04 * math.sin(t * math.pi)

    return pan_x, zoom, reveal


def _draw_props(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    horizon_y: int,
    props: List[str],
    palette: Dict[str, Tuple[int, int, int]],
    pan_x: float,
    progress_t: float,
) -> None:
    mid_shift = int(pan_x * 95)
    for prop in props:
        p = prop.lower().strip()
        if p == "hologram_console":
            cx = int(w * 0.74) - mid_shift
            cy = horizon_y - int(h * 0.06)
            draw.polygon([(cx - 42, cy + 48), (cx + 42, cy + 48), (cx + 28, cy), (cx - 28, cy)], fill=palette["mid"], outline=palette["rim"])
            pulse = 10 + int(6 * math.sin(progress_t * math.pi * 6.0))
            draw.polygon([(cx - 34, cy - 8), (cx + 34, cy - 8), (cx + 52, cy - 75 - pulse), (cx - 52, cy - 75 - pulse)], outline=palette["rim"])
        elif p == "warning_beacon":
            bx = int(w * 0.20) - mid_shift
            by = horizon_y - int(h * 0.22)
            glow = int(14 + 8 * abs(math.sin(progress_t * math.pi * 4.0)))
            draw.ellipse([bx - glow, by - glow, bx + glow, by + glow], fill=palette["accent"])
        elif p == "streetlamp":
            lx = int(w * 0.16) - mid_shift
            draw.rectangle([lx - 6, horizon_y - 260, lx + 6, horizon_y], fill=(32, 38, 52))
            draw.polygon([(lx - 4, horizon_y - 260), (lx + 54, horizon_y - 252), (lx + 54, horizon_y - 240), (lx - 4, horizon_y - 246)], fill=palette["rim"])
            draw.polygon([(lx + 24, horizon_y - 240), (lx + 96, horizon_y), (lx - 26, horizon_y)], fill=(38, 46, 68))
        elif p == "rain_streaks":
            for i in range(28):
                rx = int((i * 73 + progress_t * 180) % w)
                ry = int((i * 137 + progress_t * 620) % horizon_y)
                draw.line([(rx, ry), (rx - 10, ry + 28)], fill=palette["rim"], width=2)
        elif p == "floating_data_nodes":
            for i in range(6):
                nx = int(w * (0.2 + 0.12 * i) - mid_shift + math.sin(progress_t * math.pi * 2 + i) * 18)
                ny = int(horizon_y - 120 - (i % 3) * 75 + math.cos(progress_t * math.pi * 2 + i) * 14)
                draw.ellipse([nx - 8, ny - 8, nx + 8, ny + 8], outline=palette["accent"], width=3)


def draw_environment_layers(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    env_name: str,
    pan_x: float,
    zoom: float,
    progress_t: float,
    scene_index: int,
    props: Optional[List[str]] = None,
) -> Tuple[Dict[str, Tuple[int, int, int]], int]:
    """Draw atmospheric sky, far parallax, midground architecture, props, and ground plane."""
    palette = ENVIRONMENTS.get(env_name, ENVIRONMENTS["midnight_city_rooftop"])
    top = palette["sky_top"]
    bot = palette["sky_bottom"]

    bands = 28
    band_h = max(1, h // bands + 1)
    for b in range(bands):
        ratio = b / float(bands - 1)
        r = int(top[0] + (bot[0] - top[0]) * ratio)
        g = int(top[1] + (bot[1] - top[1]) * ratio)
        bl = int(top[2] + (bot[2] - top[2]) * ratio)
        draw.rectangle([0, b * band_h, w, (b + 1) * band_h], fill=(r, g, bl))

    horizon_y = int(h * (0.72 + (zoom - 1.0) * 0.08))

    # Celestial / Volumetric Light Source
    moon_x = int(w * 0.76 - pan_x * 32)
    moon_y = int(h * 0.24)
    draw.ellipse([moon_x - 68, moon_y - 68, moon_x + 68, moon_y + 68], fill=palette["far"])
    draw.ellipse([moon_x - 42, moon_y - 42, moon_x + 42, moon_y + 42], outline=palette["rim"], width=2)

    # Far parallax skyline / vaults (0.35x speed)
    far_shift = int(pan_x * 42)
    for i in range(-1, 10):
        bx = int(i * (w * 0.14) - far_shift)
        bh = int(h * (0.20 + ((i * 31 + scene_index * 11) % 5) * 0.045))
        bw = int(w * 0.11)
        draw.rectangle([bx, horizon_y - bh, bx + bw, horizon_y], fill=palette["far"])

    # Midground architecture (0.75x speed)
    mid_shift = int(pan_x * 95)
    for i in range(-1, 8):
        mx = int(i * (w * 0.18) - mid_shift)
        mh = int(h * (0.13 + ((i * 23 + scene_index * 17) % 4) * 0.05))
        mw = int(w * 0.14)
        draw.polygon(
            [(mx, horizon_y), (mx, horizon_y - mh), (mx + mw, horizon_y - mh - 12), (mx + mw, horizon_y)],
            fill=palette["mid"],
            outline=palette["far"],
        )
        for wy in range(horizon_y - mh + 16, horizon_y - 16, 26):
            if (wy + i) % 3 == 0:
                draw.rectangle([mx + 14, wy, mx + mw - 14, wy + 5], fill=palette["rim"])

    # Dynamic Props
    default_props = (
        ["warning_beacon", "floating_data_nodes"]
        if env_name == "dark_server_corridor"
        else ["hologram_console", "floating_data_nodes"]
        if env_name == "glowing_lab"
        else ["streetlamp", "rain_streaks"]
        if env_name == "stormy_street"
        else ["hologram_console"]
    )
    _draw_props(draw, w, h, horizon_y, props or default_props, palette, pan_x, progress_t)

    # Ambient drifting particles
    for p in range(14):
        px = int((p * 97 + progress_t * 140 + scene_index * 41 - pan_x * 80) % w)
        py = int((p * 173 + progress_t * 200) % horizon_y)
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=palette["accent"])

    # Ground plane with perspective lines
    draw.rectangle([0, horizon_y, w, h], fill=palette["ground"])
    draw.line([(0, horizon_y), (w, horizon_y)], fill=palette["rim"], width=3)
    vp_x = int(w * 0.5 - pan_x * 110)
    for g_i in range(-3, 4):
        draw.line([(vp_x + g_i * 75, horizon_y), (vp_x + g_i * 260, h)], fill=palette["mid"], width=2)

    return palette, horizon_y


def draw_foreground_layer(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    palette: Dict[str, Tuple[int, int, int]],
    pan_x: float,
) -> None:
    """Draw foreground silhouette framing moving at 1.35x parallax for 2.5D depth."""
    fg_shift = int(pan_x * 155)
    # Subtle side silhouette pillar / railing edge
    lx = -int(w * 0.04) - fg_shift
    draw.polygon([(lx, 0), (lx + int(w * 0.07), 0), (lx + int(w * 0.04), h), (lx, h)], fill=(6, 8, 16))
    rx = int(w * 0.96) - fg_shift
    draw.polygon([(rx, 0), (rx + int(w * 0.08), 0), (rx + int(w * 0.08), h), (rx + int(w * 0.03), h)], fill=(6, 8, 16))
