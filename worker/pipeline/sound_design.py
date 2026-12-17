"""Original procedural sound effects & ambient bed mixer (zero copyrighted audio)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional


def _generate_sfx(effect_type: str, sample_rate: int, duration_sec: float = 0.65):
    import numpy as np

    n = max(1, int(sample_rate * duration_sec))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    env = np.sin(np.pi * (t / duration_sec)) ** 1.5

    if effect_type == "riser":
        freq = np.linspace(110.0, 520.0, n, dtype=np.float32)
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
        return (0.14 * np.sin(phase) * env).astype(np.float32)
    if effect_type == "impact":
        freq = np.linspace(140.0, 42.0, n, dtype=np.float32)
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
        decay = np.exp(-t * 6.5).astype(np.float32)
        return (0.22 * np.sin(phase) * decay).astype(np.float32)
    if effect_type == "chime":
        tone = 0.10 * np.sin(2.0 * np.pi * 528.0 * t) + 0.06 * np.sin(2.0 * np.pi * 792.0 * t)
        decay = np.exp(-t * 3.8).astype(np.float32)
        return (tone * decay).astype(np.float32)
    if effect_type == "reveal":
        tone = 0.11 * np.sin(2.0 * np.pi * 440.0 * t) + 0.07 * np.sin(2.0 * np.pi * 660.0 * t)
        return (tone * env).astype(np.float32)
    if effect_type in ("whoosh", "transition"):
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 0.08, n).astype(np.float32)
        # Simple 5-tap smoothing for warm filtered whoosh
        kernel = np.ones(16, dtype=np.float32) / 16.0
        filtered = np.convolve(noise, kernel, mode="same")
        return (filtered * env).astype(np.float32)
    return np.zeros(n, dtype=np.float32)


def _generate_ambient_pad(bed_style: str, total_samples: int, sample_rate: int):
    import numpy as np

    if bed_style == "none" or total_samples <= 0:
        return np.zeros(total_samples, dtype=np.float32)

    t = np.linspace(0.0, total_samples / float(sample_rate), total_samples, endpoint=False, dtype=np.float32)
    base_hz = 65.41 if bed_style == "dark_cyber_pad" else 73.42
    pad = (
        0.045 * np.sin(2.0 * np.pi * base_hz * t)
        + 0.030 * np.sin(2.0 * np.pi * (base_hz * 1.5) * t)
        + 0.018 * np.sin(2.0 * np.pi * (base_hz * 2.0) * t)
    )
    lfo = 0.75 + 0.25 * np.sin(2.0 * np.pi * 0.12 * t)
    return (pad * lfo).astype(np.float32)


def apply_sound_design_mix(
    narration_wav: Path,
    scene_durations: List[float],
    sound_plan: Optional[Dict[str, Any]],
    output_wav: Path,
) -> Dict[str, Any]:
    """Mix procedural ambient bed and SFX under narration with ducking and clipping prevention."""
    import numpy as np
    import soundfile as sf

    voice, sr = sf.read(str(narration_wav), dtype="float32")
    if voice.ndim > 1:
        voice = voice.mean(axis=1)

    if not sound_plan or not sound_plan.get("enabled", True):
        peak = float(np.max(np.abs(voice))) if len(voice) else 0.0
        sf.write(str(output_wav), voice, int(sr), subtype="PCM_16")
        return {"mixed": False, "peakAmplitude": round(peak, 4), "clipped": peak >= 0.99}

    total_samples = len(voice)
    bed_style = str(sound_plan.get("ambientBed") or "dark_cyber_pad")
    bg = _generate_ambient_pad(bed_style, total_samples, int(sr))

    # Overlay optional procedural SFX cues at scene boundaries
    cues = sound_plan.get("sceneCues") or []
    scene_offsets: List[float] = []
    cursor = 0.0
    for dur in scene_durations:
        scene_offsets.append(cursor)
        cursor += dur

    for cue in cues:
        effect = str(cue.get("effectType") or "none")
        if effect == "none":
            continue
        s_idx = max(0, int(cue.get("sceneIndex", 1)) - 1)
        if s_idx >= len(scene_offsets):
            continue
        timing = str(cue.get("timing") or "start")
        dur = scene_durations[s_idx] if s_idx < len(scene_durations) else 3.0
        offset_sec = scene_offsets[s_idx] + (dur * 0.45 if timing == "mid" else max(0.0, dur - 0.65) if timing == "end" else 0.0)
        start_sample = int(offset_sec * sr)
        sfx = _generate_sfx(effect, int(sr))
        end_sample = min(total_samples, start_sample + len(sfx))
        if end_sample > start_sample:
            bg[start_sample:end_sample] += sfx[: end_sample - start_sample]

    # Automatic ducking: lower background whenever narration amplitude is active
    abs_voice = np.abs(voice)
    window = max(1, int(sr * 0.08))
    kernel = np.ones(window, dtype=np.float32) / float(window)
    speech_env = np.convolve(abs_voice, kernel, mode="same")
    ducking_db = float(sound_plan.get("duckingDb") or -12.0)
    duck_gain = 10.0 ** (ducking_db / 20.0)
    gain_curve = np.where(speech_env > 0.015, duck_gain, 0.75).astype(np.float32)

    mixed = voice + (bg * gain_curve)

    # Normalize to safe -1 dBFS ceiling (0.891) to prevent clipping
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
    if peak > 0.891:
        mixed = (mixed * (0.891 / peak)).astype(np.float32)
        peak = float(np.max(np.abs(mixed)))

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), mixed, int(sr), subtype="PCM_16")
    return {
        "mixed": True,
        "ambientBed": bed_style,
        "peakAmplitude": round(peak, 4),
        "clipped": peak >= 0.99,
    }
