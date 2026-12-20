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
    if effect_type == "footstep":
        step_dur = int(min(n, sample_rate * 0.14))
        out = np.zeros(n, dtype=np.float32)
        for idx, offset in enumerate((0, int(sample_rate * 0.28))):
            if offset + step_dur <= n:
                st = np.linspace(0.0, 0.14, step_dur, endpoint=False, dtype=np.float32)
                freq = np.linspace(115.0 - idx * 8.0, 48.0, step_dur, dtype=np.float32)
                phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
                out[offset : offset + step_dur] += (0.18 * np.sin(phase) * np.exp(-st * 18.0)).astype(np.float32)
        return out
    if effect_type == "heartbeat":
        out = np.zeros(n, dtype=np.float32)
        pulse_len = int(min(n, sample_rate * 0.18))
        for offset in (0, int(sample_rate * 0.22)):
            if offset + pulse_len <= n:
                pt = np.linspace(0.0, 0.18, pulse_len, endpoint=False, dtype=np.float32)
                out[offset : offset + pulse_len] += (0.20 * np.sin(2.0 * np.pi * 58.0 * pt) * np.exp(-pt * 14.0)).astype(np.float32)
        return out
    if effect_type == "data_blip":
        tone = 0.09 * np.sin(2.0 * np.pi * 980.0 * t) + 0.05 * np.sin(2.0 * np.pi * 1470.0 * t)
        return (tone * np.exp(-t * 11.0)).astype(np.float32)
    if effect_type == "thunder":
        rng = np.random.default_rng(99)
        noise = rng.normal(0.0, 0.14, n).astype(np.float32)
        kernel = np.ones(48, dtype=np.float32) / 48.0
        rumble = np.convolve(noise, kernel, mode="same")
        return (rumble * np.exp(-t * 2.4)).astype(np.float32)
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


def _read_wav_mono(path: Path):
    import numpy as np

    try:
        import soundfile as sf

        voice, sr = sf.read(str(path), dtype="float32")
        if voice.ndim > 1:
            voice = voice.mean(axis=1)
        return voice, int(sr)
    except ImportError:
        import wave

        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        return arr, int(sr)


def _write_wav_pcm16(path: Path, samples, sr: int) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf

        sf.write(str(path), samples, int(sr), subtype="PCM_16")
    except ImportError:
        import wave

        clipped = np.clip(samples, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm.tobytes())


def apply_sound_design_mix(
    narration_wav: Path,
    scene_durations: List[float],
    sound_plan: Optional[Dict[str, Any]],
    output_wav: Path,
) -> Dict[str, Any]:
    """Mix procedural ambient bed and SFX under narration with ducking and clipping prevention."""
    import numpy as np

    voice, sr = _read_wav_mono(narration_wav)

    if not sound_plan or not sound_plan.get("enabled", True):
        peak = float(np.max(np.abs(voice))) if len(voice) else 0.0
        _write_wav_pcm16(output_wav, voice, int(sr))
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
        if isinstance(cue.get("offsetRatio"), (int, float)):
            ratio = max(0.0, min(0.95, float(cue["offsetRatio"])))
            offset_sec = scene_offsets[s_idx] + dur * ratio
        else:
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

    _write_wav_pcm16(output_wav, mixed, int(sr))
    return {
        "mixed": True,
        "ambientBed": bed_style,
        "peakAmplitude": round(peak, 4),
        "clipped": peak >= 0.99,
    }
