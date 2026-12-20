"""Exclusive ElevenLabs Hindi/Hinglish/English video narration (zero Kokoro/Piper fallback)."""

from __future__ import annotations

import base64
from pathlib import Path
import subprocess
from typing import Any, Dict, List


SAMPLE_RATE = 24000


class NarrationPausedError(RuntimeError):
    """Raised when ElevenLabs narration cannot proceed and the job must pause."""


def synthesize_narration(
    scenes: List[Dict[str, Any]],
    client: Any,
    job_id: str,
    work_dir: Path,
    narration_provider: str = "elevenlabs",
    narration_voice_id: str | None = None,
) -> Dict[str, Any]:
    """Synthesize per-scene narration using the explicitly selected provider (no silent fallback)."""
    provider = (narration_provider or "elevenlabs").strip().lower()
    if provider != "elevenlabs":
        raise NarrationPausedError(
            f"Selected narration provider '{provider}' is a local runtime and is not installed on this cloud worker. Automatic fallback is disabled; select ElevenLabs or run locally."
        )

    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    narration_wav = audio_dir / "narration.wav"

    scene_audio = []
    scene_durations: List[float] = []
    sample_rate = SAMPLE_RATE

    for idx, scene in enumerate(scenes):
        text = str(
            scene.get("narrationText")
            or scene.get("narration")
            or scene.get("voiceover")
            or scene.get("text")
            or ""
        ).strip()
        if not text:
            raise NarrationPausedError(f"Scene {idx + 1} is missing narration text.")

        try:
            resp = client.synthesize_narration(job_id=job_id, scene_index=idx + 1, text=text)
        except Exception as exc:
            raise NarrationPausedError(
                f"ElevenLabs narration failed at scene {idx + 1}: {exc}"
            ) from exc

        audio_b64 = resp.get("audioBase64")
        if not isinstance(audio_b64, str) or not audio_b64:
            raise NarrationPausedError(
                "ElevenLabs narration returned empty audio; pausing job without fallback."
            )

        import numpy as np
        import soundfile as sf

        raw_mp3 = audio_dir / f"scene_{idx:03d}.mp3"
        raw_wav = audio_dir / f"scene_{idx:03d}.wav"
        raw_mp3.write_bytes(base64.b64decode(audio_b64))

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_mp3),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                str(raw_wav),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        samples, file_sr = sf.read(str(raw_wav), dtype="float32")
        sample_rate = int(file_sr)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)

        # Add brief 0.25s dramatic beat pause between scenes
        pause = np.zeros(int(sample_rate * 0.25), dtype=np.float32)
        scene_clip = np.concatenate([samples, pause])
        dur = max(1.5, float(len(scene_clip)) / float(sample_rate))
        scene_audio.append(scene_clip)
        scene_durations.append(dur)

    import numpy as np
    import soundfile as sf

    combined = np.concatenate(scene_audio) if scene_audio else np.zeros(sample_rate, dtype=np.float32)
    sf.write(str(narration_wav), combined, sample_rate, subtype="PCM_16")

    return {
        "wavPath": narration_wav,
        "providerUsed": "elevenlabs",
        "sampleRate": sample_rate,
        "sceneDurations": scene_durations,
        "totalDurationSec": sum(scene_durations),
    }
