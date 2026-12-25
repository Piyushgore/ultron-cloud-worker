"""Subject-driven 2.5D cinematic visual engine for portrait 1080x1920 Shorts.

Generates rich, animated, topic-relevant scenes (space, AI/tech, science,
history, business, storytelling) with smooth parallax, volumetric lighting,
and procedural hero subjects — without defaulting to a cartoon presenter.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image, ImageDraw


SUBJECT_PALETTES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "space": {
        "sky_top": (4, 7, 18),
        "sky_bottom": (14, 24, 52),
        "nebula": (56, 40, 110),
        "ground": (10, 14, 28),
        "rim": (56, 189, 248),
        "accent": (251, 191, 36),
    },
    "ai_tech": {
        "sky_top": (5, 10, 22),
        "sky_bottom": (12, 28, 48),
        "nebula": (14, 64, 92),
        "ground": (8, 14, 26),
        "rim": (0, 229, 255),
        "accent": (244, 63, 94),
    },
    "science": {
        "sky_top": (8, 12, 26),
        "sky_bottom": (20, 22, 54),
        "nebula": (68, 44, 120),
        "ground": (12, 14, 30),
        "rim": (167, 139, 250),
        "accent": (52, 211, 153),
    },
    "history": {
        "sky_top": (18, 10, 14),
        "sky_bottom": (48, 26, 22),
        "nebula": (88, 42, 28),
        "ground": (22, 14, 14),
        "rim": (251, 191, 36),
        "accent": (248, 113, 113),
    },
    "business": {
        "sky_top": (7, 12, 20),
        "sky_bottom": (18, 32, 46),
        "nebula": (20, 60, 76),
        "ground": (10, 16, 24),
        "rim": (52, 211, 153),
        "accent": (251, 191, 36),
    },
    "storytelling": {
        "sky_top": (8, 12, 26),
        "sky_bottom": (24, 34, 64),
        "nebula": (46, 54, 96),
        "ground": (12, 16, 28),
        "rim": (96, 165, 250),
        "accent": (250, 204, 21),
    },
}


def infer_visual_subject(
    explicit_subject: Optional[str],
    title: str,
    visual_cue: str,
    env_setting: str,
) -> str:
    if explicit_subject and explicit_subject in SUBJECT_PALETTES:
        return explicit_subject
    text = f"{title} {visual_cue} {env_setting}".lower()
    if any(k in text for k in ("space", "orbit", "voyager", "planet", "galaxy", "nasa", "isro", "satellite", "moon", "mars")):
        return "space"
    if any(k in text for k in ("ai", "neural", "server", "cyber", "algorithm", "gpu", "quantum", "model", "robot")):
        return "ai_tech"
    if any(k in text for k in ("atom", "molecule", "dna", "lab", "physics", "science", "optics", "experiment")):
        return "science"
    if any(k in text for k in ("history", "ancient", "empire", "monument", "library", "mahabharata", "king", "war")):
        return "history"
    if any(k in text for k in ("market", "business", "revenue", "startup", "economy", "finance", "growth")):
        return "business"
    return "storytelling"


def _lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _draw_sky_and_atmosphere(
    img: Image.Image,
    palette: Dict[str, Tuple[int, int, int]],
    progress_t: float,
    pan_x: float,
    scene_index: int,
) -> None:
    w, h = img.size
    draw = ImageDraw.Draw(img, "RGBA")
    top = palette["sky_top"]
    bot = palette["sky_bottom"]
    # Step by 4px bands for fast gradient
    for y in range(0, h, 4):
        frac = y / float(max(1, h))
        col = _lerp_color(top, bot, frac)
        draw.rectangle([(0, y), (w, min(h, y + 4))], fill=(col[0], col[1], col[2], 255))

    # Volumetric nebula / light glow
    neb = palette["nebula"]
    rim = palette["rim"]
    glow_cx = int(w * (0.5 + 0.14 * math.sin(progress_t * math.pi + scene_index))) - int(pan_x * 40)
    glow_cy = int(h * 0.34)
    for r_mul, alpha in ((0.52, 28), (0.36, 42), (0.20, 56)):
        r = int(min(w, h) * r_mul)
        draw.ellipse(
            [glow_cx - r, glow_cy - r, glow_cx + r, glow_cy + r],
            fill=(neb[0], neb[1], neb[2], alpha),
        )

    # Subtle animated stars / floating motes
    for i in range(42):
        sx = int(((i * 197 + scene_index * 73) % w - pan_x * (12 + (i % 5) * 6)) % w)
        sy = int(((i * 313 + scene_index * 41) % int(h * 0.72) - progress_t * (10 + (i % 4) * 5)) % int(h * 0.72))
        twinkle = 90 + int(120 * abs(math.sin(progress_t * math.pi * 2.0 + i)))
        radius = 1 if i % 3 else 2
        draw.ellipse([sx - radius, sy - radius, sx + radius, sy + radius], fill=(rim[0], rim[1], rim[2], twinkle))


def _draw_space_subject(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    palette: Dict[str, Tuple[int, int, int]],
    progress_t: float,
    zoom: float,
    pan_x: float,
) -> None:
    rim = palette["rim"]
    accent = palette["accent"]
    cx = int(w * 0.5 - pan_x * 55)
    cy = int(h * 0.44)

    # Curved planetary horizon at lower third
    planet_r = int(w * 1.15 * zoom)
    planet_cy = int(h * 0.76 + planet_r * 0.86)
    draw.ellipse(
        [cx - planet_r, planet_cy - planet_r, cx + planet_r, planet_cy + planet_r],
        fill=(14, 24, 52, 255),
        outline=(rim[0], rim[1], rim[2], 190),
        width=5,
    )

    # Orbital trajectory arcs
    for idx, arc_r in enumerate((int(w * 0.36 * zoom), int(w * 0.48 * zoom))):
        draw.arc(
            [cx - arc_r, cy - int(arc_r * 0.45), cx + arc_r, cy + int(arc_r * 0.45)],
            start=190,
            end=355,
            fill=(rim[0], rim[1], rim[2], 110 - idx * 30),
            width=3,
        )

    # Animated deep-space probe / satellite gliding along trajectory
    probe_x = int(cx - w * 0.22 + progress_t * w * 0.44)
    probe_y = int(cy - math.sin(progress_t * math.pi) * h * 0.08)
    s = int(min(w, h) * 0.055 * zoom)

    # Solar wings
    draw.rectangle([probe_x - s * 3, probe_y - s // 3, probe_x - s, probe_y + s // 3], fill=(30, 64, 175, 235), outline=(rim[0], rim[1], rim[2], 220), width=2)
    draw.rectangle([probe_x + s, probe_y - s // 3, probe_x + s * 3, probe_y + s // 3], fill=(30, 64, 175, 235), outline=(rim[0], rim[1], rim[2], 220), width=2)
    # Probe core & dish
    draw.polygon(
        [(probe_x, probe_y - s), (probe_x + s, probe_y), (probe_x, probe_y + s), (probe_x - s, probe_y)],
        fill=(226, 232, 240, 245),
        outline=(accent[0], accent[1], accent[2], 240),
    )
    # Pulsing telemetry signal rings
    pulse_r = int(s * (1.4 + ((progress_t * 3.0) % 1.0) * 2.4))
    pulse_alpha = int(200 * (1.0 - ((progress_t * 3.0) % 1.0)))
    draw.ellipse([probe_x - pulse_r, probe_y - pulse_r, probe_x + pulse_r, probe_y + pulse_r], outline=(accent[0], accent[1], accent[2], pulse_alpha), width=3)


def _draw_ai_tech_subject(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    palette: Dict[str, Tuple[int, int, int]],
    progress_t: float,
    zoom: float,
    pan_x: float,
) -> None:
    rim = palette["rim"]
    accent = palette["accent"]
    cx = int(w * 0.5 - pan_x * 45)
    horizon_y = int(h * 0.68)

    # Perspective 3D cyber grid on floor
    for i in range(-6, 7):
        x_top = cx + int(i * w * 0.055)
        x_bot = cx + int(i * w * 0.19)
        draw.line([(x_top, horizon_y), (x_bot, h)], fill=(rim[0], rim[1], rim[2], 70), width=2)
    for row in range(1, 8):
        ry = horizon_y + int(((row / 8.0) ** 1.7) * (h - horizon_y))
        draw.line([(0, ry), (w, ry)], fill=(rim[0], rim[1], rim[2], 65), width=2)

    # Multi-layer neural network constellation in center
    layers = [3, 5, 5, 3]
    nodes: List[List[Tuple[int, int]]] = []
    start_x = int(w * 0.18 - pan_x * 35)
    end_x = int(w * 0.82 - pan_x * 35)
    top_y = int(h * 0.25)
    bot_y = int(h * 0.58)

    for li, count in enumerate(layers):
        lx = int(start_x + (end_x - start_x) * (li / float(len(layers) - 1)))
        col_nodes: List[Tuple[int, int]] = []
        for ni in range(count):
            ny = int(top_y + (bot_y - top_y) * ((ni + 0.5) / float(count)))
            ny += int(10 * math.sin(progress_t * math.pi * 2.0 + li + ni))
            col_nodes.append((lx, ny))
        nodes.append(col_nodes)

    # Synapses + travelling activation pulse
    for li in range(len(nodes) - 1):
        for a_idx, (x1, y1) in enumerate(nodes[li]):
            for b_idx, (x2, y2) in enumerate(nodes[li + 1]):
                draw.line([(x1, y1), (x2, y2)], fill=(rim[0], rim[1], rim[2], 65), width=2)
                if (a_idx + b_idx + li) % 3 == 0:
                    pt = (progress_t * 1.6 + 0.25 * li) % 1.0
                    px = int(x1 + (x2 - x1) * pt)
                    py = int(y1 + (y2 - y1) * pt)
                    draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(accent[0], accent[1], accent[2], 235))

    for li, col_nodes in enumerate(nodes):
        for ni, (nx, ny) in enumerate(col_nodes):
            r = int((14 + 4 * math.sin(progress_t * math.pi * 2.0 + ni)) * zoom)
            draw.ellipse([nx - r - 6, ny - r - 6, nx + r + 6, ny + r + 6], fill=(rim[0], rim[1], rim[2], 55))
            draw.ellipse([nx - r, ny - r, nx + r, ny + r], fill=(15, 23, 42, 245), outline=(rim[0], rim[1], rim[2], 235), width=3)


def _draw_science_subject(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    palette: Dict[str, Tuple[int, int, int]],
    progress_t: float,
    zoom: float,
    pan_x: float,
) -> None:
    rim = palette["rim"]
    accent = palette["accent"]
    cx = int(w * 0.5 - pan_x * 40)
    cy = int(h * 0.43)
    base_r = int(min(w, h) * 0.24 * zoom)

    # Rotating orbital rings
    for idx in range(3):
        rx = int(base_r * (0.65 + idx * 0.22))
        ry = int(base_r * (0.28 + idx * 0.10))
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=(rim[0], rim[1], rim[2], 170 - idx * 35), width=3)
        ang = progress_t * math.pi * 2.0 + idx * 2.1
        ex = int(cx + math.cos(ang) * rx)
        ey = int(cy + math.sin(ang) * ry)
        draw.ellipse([ex - 10, ey - 10, ex + 10, ey + 10], fill=(accent[0], accent[1], accent[2], 240))

    # Glowing nucleus core
    core_r = int(34 * zoom + 6 * math.sin(progress_t * math.pi * 4.0))
    draw.ellipse([cx - core_r * 2, cy - core_r * 2, cx + core_r * 2, cy + core_r * 2], fill=(rim[0], rim[1], rim[2], 50))
    draw.ellipse([cx - core_r, cy - core_r, cx + core_r, cy + core_r], fill=(accent[0], accent[1], accent[2], 235))

    # Live waveform scope below
    wave_y = int(h * 0.68)
    pts: List[Tuple[int, int]] = []
    for x in range(int(w * 0.14), int(w * 0.86), 12):
        frac = (x - w * 0.14) / max(1.0, w * 0.72)
        amp = math.sin(frac * math.pi) * 44.0
        wy = int(wave_y + math.sin(frac * 14.0 - progress_t * math.pi * 4.0) * amp)
        pts.append((x, wy))
    if len(pts) > 1:
        draw.line(pts, fill=(accent[0], accent[1], accent[2], 220), width=4)


def _draw_history_subject(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    palette: Dict[str, Tuple[int, int, int]],
    progress_t: float,
    zoom: float,
    pan_x: float,
) -> None:
    rim = palette["rim"]
    accent = palette["accent"]
    cx = int(w * 0.5 - pan_x * 45)
    base_y = int(h * 0.72)

    # Grand architectural monument silhouette / columns
    col_w = int(w * 0.06 * zoom)
    col_h = int(h * 0.34 * zoom)
    for offset in (-3, -1.6, 1.6, 3):
        kx = int(cx + offset * w * 0.11)
        draw.rectangle([kx - col_w // 2, base_y - col_h, kx + col_w // 2, base_y], fill=(28, 16, 18, 245), outline=(rim[0], rim[1], rim[2], 140), width=2)
    # Architrave / temple pediment
    draw.polygon(
        [(cx - int(w * 0.42), base_y - col_h), (cx, base_y - col_h - int(h * 0.11)), (cx + int(w * 0.42), base_y - col_h)],
        fill=(34, 18, 20, 245),
        outline=(rim[0], rim[1], rim[2], 180),
    )

    # Rising golden embers
    for i in range(20):
        ex = int(w * 0.15 + ((i * 137) % int(w * 0.7)))
        ey = int(base_y - ((progress_t * 280 + i * 35) % int(h * 0.45)))
        draw.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=(accent[0], accent[1], accent[2], 190))


def _draw_business_subject(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    palette: Dict[str, Tuple[int, int, int]],
    progress_t: float,
    zoom: float,
    pan_x: float,
) -> None:
    rim = palette["rim"]
    accent = palette["accent"]
    left = int(w * 0.14 - pan_x * 30)
    right = int(w * 0.86 - pan_x * 30)
    bottom = int(h * 0.66)
    top = int(h * 0.28)

    # Subtle chart grid
    for g in range(5):
        gy = int(top + (bottom - top) * (g / 4.0))
        draw.line([(left, gy), (right, gy)], fill=(rim[0], rim[1], rim[2], 55), width=2)

    # Animated ascending trajectory curve
    steps = 18
    max_step = max(2, int(round(steps * (0.25 + 0.75 * progress_t))))
    pts: List[Tuple[int, int]] = []
    for i in range(max_step):
        f = i / float(steps - 1)
        px = int(left + (right - left) * f)
        py = int(bottom - (bottom - top) * (f ** 1.35) - 18 * math.sin(f * 6.0))
        pts.append((px, py))
    if len(pts) >= 2:
        draw.line(pts, fill=(rim[0], rim[1], rim[2], 240), width=6)
        lx, ly = pts[-1]
        draw.ellipse([lx - 12, ly - 12, lx + 12, ly + 12], fill=(accent[0], accent[1], accent[2], 245))


def _draw_storytelling_subject(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    palette: Dict[str, Tuple[int, int, int]],
    progress_t: float,
    zoom: float,
    pan_x: float,
) -> None:
    rim = palette["rim"]
    accent = palette["accent"]
    cx = int(w * 0.5 - pan_x * 40)
    horizon_y = int(h * 0.66)

    # Layered parallax mountain silhouettes
    peaks = [
        (0, horizon_y + 40),
        (int(w * 0.24 - pan_x * 20), int(h * 0.48)),
        (int(w * 0.52 - pan_x * 30), int(h * 0.54)),
        (int(w * 0.78 - pan_x * 20), int(h * 0.44)),
        (w, horizon_y + 40),
        (w, h),
        (0, h),
    ]
    draw.polygon(peaks, fill=(14, 20, 38, 250), outline=(rim[0], rim[1], rim[2], 120))

    # Dramatic glowing horizon portal / beacon
    orb_r = int(min(w, h) * 0.14 * zoom)
    orb_y = int(h * 0.38 - progress_t * 16)
    draw.ellipse([cx - orb_r * 2, orb_y - orb_r * 2, cx + orb_r * 2, orb_y + orb_r * 2], fill=(rim[0], rim[1], rim[2], 42))
    draw.ellipse([cx - orb_r, orb_y - orb_r, cx + orb_r, orb_y + orb_r], fill=(accent[0], accent[1], accent[2], 225), outline=(255, 255, 255, 180), width=3)


def render_subject_scene(
    img: Image.Image,
    subject: str,
    progress_t: float,
    zoom: float,
    pan_x: float,
    scene_index: int,
) -> Dict[str, Tuple[int, int, int]]:
    palette = SUBJECT_PALETTES.get(subject, SUBJECT_PALETTES["storytelling"])
    _draw_sky_and_atmosphere(img, palette, progress_t, pan_x, scene_index)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size

    if subject == "space":
        _draw_space_subject(draw, w, h, palette, progress_t, zoom, pan_x)
    elif subject == "ai_tech":
        _draw_ai_tech_subject(draw, w, h, palette, progress_t, zoom, pan_x)
    elif subject == "science":
        _draw_science_subject(draw, w, h, palette, progress_t, zoom, pan_x)
    elif subject == "history":
        _draw_history_subject(draw, w, h, palette, progress_t, zoom, pan_x)
    elif subject == "business":
        _draw_business_subject(draw, w, h, palette, progress_t, zoom, pan_x)
    else:
        _draw_storytelling_subject(draw, w, h, palette, progress_t, zoom, pan_x)

    return palette
