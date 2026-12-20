"""YouTube Studio narration synthesis: ElevenLabs, Kokoro Cloud (ONNX INT8), and Piper Cloud."""

from __future__ import annotations

import base64
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import time
import wave
from typing import Any, Dict, List, Optional

from worker.runtime.models import ensure_kokoro_models, ensure_piper_models


SAMPLE_RATE = 24000
KOKORO_ENGLISH_VOICES = {"am_michael", "bm_george", "bm_lewis", "bm_daniel", "am_adam"}
KOKORO_HINDI_VOICES = {"hm_omega", "hm_psi"}


class NarrationPausedError(RuntimeError):
    """Raised when narration cannot proceed with the selected provider and the job must pause."""


def _split_sentences(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", text.strip()) if p.strip()]
    return parts or [text.strip()]


def _write_wav_pcm16(path: Path, samples, sr: int) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


def _read_wav_mono(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return arr, int(sr)


def _synthesize_kokoro_cloud(
    scenes: List[Dict[str, Any]],
    work_dir: Path,
    models_dir: Path,
    language: str,
    voice_id: Optional[str],
) -> Dict[str, Any]:
    import numpy as np

    lang_norm = (language or "english").strip().lower()
    if lang_norm == "hinglish":
        raise NarrationPausedError(
            "Kokoro Cloud does not support Hinglish narration cleanly; select ElevenLabs for Hinglish."
        )

    is_hindi = lang_norm == "hindi"
    selected_voice = (voice_id or ("hm_omega" if is_hindi else "am_michael")).strip()
    if is_hindi and selected_voice not in KOKORO_HINDI_VOICES:
        raise NarrationPausedError(
            f"Kokoro voice '{selected_voice}' is not a verified Hindi voice (use hm_omega or hm_psi)."
        )
    if not is_hindi and selected_voice not in KOKORO_ENGLISH_VOICES:
        raise NarrationPausedError(
            f"Kokoro voice '{selected_voice}' is not an approved English voice."
        )

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("ORT_NUM_THREADS", "2")

    try:
        import kokoro_onnx
    except ImportError as exc:
        raise NarrationPausedError(
            f"kokoro-onnx is not installed in this worker environment: {exc}"
        ) from exc

    t_start = time.perf_counter()
    paths = ensure_kokoro_models(models_dir)
    kokoro = kokoro_onnx.Kokoro(str(paths["model"]), str(paths["voices"]))
    load_sec = round(time.perf_counter() - t_start, 3)

    kokoro_lang = "hi" if is_hindi else "en-us"
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    narration_wav = audio_dir / "narration.wav"

    scene_audio = []
    scene_durations: List[float] = []
    inf_total = 0.0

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

        t_inf = time.perf_counter()
        chunks = []
        for sentence in _split_sentences(text):
            try:
                samples, sr = kokoro.create(
                    sentence, voice=selected_voice, speed=0.88, lang=kokoro_lang
                )
            except Exception as exc:
                raise NarrationPausedError(
                    f"Kokoro Cloud synthesis failed at scene {idx + 1}: {exc}"
                ) from exc
            arr = np.asarray(samples, dtype=np.float32)
            if int(sr) != SAMPLE_RATE and len(arr) > 0:
                target_len = max(1, int(round(len(arr) * (SAMPLE_RATE / float(sr)))))
                arr = np.interp(
                    np.linspace(0, len(arr) - 1, target_len),
                    np.arange(len(arr)),
                    arr,
                ).astype(np.float32)
            chunks.append(arr)
            chunks.append(np.zeros(int(SAMPLE_RATE * 0.18), dtype=np.float32))
        inf_total += time.perf_counter() - t_inf

        pause = np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32)
        scene_clip = np.concatenate(chunks + [pause])
        dur = max(1.5, float(len(scene_clip)) / float(SAMPLE_RATE))
        scene_audio.append(scene_clip)
        scene_durations.append(dur)

    combined = np.concatenate(scene_audio) if scene_audio else np.zeros(SAMPLE_RATE, dtype=np.float32)
    _write_wav_pcm16(narration_wav, combined, SAMPLE_RATE)

    total_dur = float(sum(scene_durations))
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    return {
        "wavPath": narration_wav,
        "providerUsed": "kokoro_cloud",
        "sampleRate": SAMPLE_RATE,
        "sceneDurations": scene_durations,
        "totalDurationSec": round(total_dur, 3),
        "benchmark": {
            "provider": "kokoro_cloud",
            "language": lang_norm,
            "voiceId": selected_voice,
            "loadSec": load_sec,
            "inferenceSec": round(inf_total, 3),
            "rtf": round(inf_total / max(0.001, total_dur), 3),
            "peakRssMb": peak_rss_mb,
            "audioBytes": narration_wav.stat().st_size,
        },
    }


def _synthesize_piper_cloud(
    scenes: List[Dict[str, Any]],
    work_dir: Path,
    models_dir: Path,
    language: str,
) -> Dict[str, Any]:
    import numpy as np

    lang_norm = (language or "english").strip().lower()
    t_start = time.perf_counter()
    bundle = ensure_piper_models(models_dir)
    meta = bundle["metadata"]
    model_family = str(meta.get("languageFamily") or "").lower()
    if lang_norm != "english" or model_family != "en":
        raise NarrationPausedError(
            f"Piper Cloud model '{bundle['model'].name}' only supports language '{meta.get('languageCode')}' (not '{lang_norm}'). Do not substitute an incompatible voice."
        )

    piper_bin = shutil.which("piper")
    if not piper_bin:
        raise NarrationPausedError("Piper executable is not installed in this worker environment.")

    load_sec = round(time.perf_counter() - t_start, 3)
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    narration_wav = audio_dir / "narration.wav"

    scene_audio = []
    scene_durations: List[float] = []
    inf_total = 0.0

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

        raw_wav = audio_dir / f"piper_scene_{idx:03d}.wav"
        norm_wav = audio_dir / f"piper_scene_{idx:03d}_24k.wav"
        t_inf = time.perf_counter()
        try:
            subprocess.run(
                [piper_bin, "--model", str(bundle["model"]), "--output_file", str(raw_wav)],
                input=text.encode("utf-8"),
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            raise NarrationPausedError(
                f"Piper Cloud synthesis failed at scene {idx + 1}: {exc}"
            ) from exc
        inf_total += time.perf_counter() - t_inf

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_wav), "-ar", str(SAMPLE_RATE), "-ac", "1", str(norm_wav)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        samples, _sr = _read_wav_mono(norm_wav)
        pause = np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32)
        scene_clip = np.concatenate([samples, pause])
        dur = max(1.5, float(len(scene_clip)) / float(SAMPLE_RATE))
        scene_audio.append(scene_clip)
        scene_durations.append(dur)

    combined = np.concatenate(scene_audio) if scene_audio else np.zeros(SAMPLE_RATE, dtype=np.float32)
    _write_wav_pcm16(narration_wav, combined, SAMPLE_RATE)

    total_dur = float(sum(scene_durations))
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    return {
        "wavPath": narration_wav,
        "providerUsed": "piper_cloud",
        "sampleRate": SAMPLE_RATE,
        "sceneDurations": scene_durations,
        "totalDurationSec": round(total_dur, 3),
        "benchmark": {
            "provider": "piper_cloud",
            "language": lang_norm,
            "voiceId": "en_GB-northern_english_male-medium",
            "loadSec": load_sec,
            "inferenceSec": round(inf_total, 3),
            "rtf": round(inf_total / max(0.001, total_dur), 3),
            "peakRssMb": peak_rss_mb,
            "audioBytes": narration_wav.stat().st_size,
        },
    }


def synthesize_narration(
    scenes: List[Dict[str, Any]],
    client: Any,
    job_id: str,
    work_dir: Path,
    narration_provider: str = "elevenlabs",
    narration_voice_id: Optional[str] = None,
    models_dir: Optional[Path] = None,
    language: str = "hindi",
) -> Dict[str, Any]:
    """Synthesize per-scene narration using the explicitly selected provider (no silent fallback)."""
    provider = (narration_provider or "elevenlabs").strip().lower()
    resolved_models_dir = models_dir or Path(os.environ.get("ULTRON_MODELS_DIR", "./models"))

    if provider == "kokoro_cloud":
        return _synthesize_kokoro_cloud(
            scenes=scenes,
            work_dir=work_dir,
            models_dir=resolved_models_dir,
            language=language,
            voice_id=narration_voice_id,
        )

    if provider == "piper_cloud":
        return _synthesize_piper_cloud(
            scenes=scenes,
            work_dir=work_dir,
            models_dir=resolved_models_dir,
            language=language,
        )

    if provider != "elevenlabs":
        raise NarrationPausedError(
            f"Selected narration provider '{provider}' is not supported on cloud workers. Automatic fallback is disabled; select ElevenLabs, Kokoro Cloud, or Piper Cloud."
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

        samples, file_sr = _read_wav_mono(raw_wav)
        sample_rate = int(file_sr)
        pause = np.zeros(int(sample_rate * 0.25), dtype=np.float32)
        scene_clip = np.concatenate([samples, pause])
        dur = max(1.5, float(len(scene_clip)) / float(sample_rate))
        scene_audio.append(scene_clip)
        scene_durations.append(dur)

    import numpy as np

    combined = np.concatenate(scene_audio) if scene_audio else np.zeros(sample_rate, dtype=np.float32)
    _write_wav_pcm16(narration_wav, combined, sample_rate)

    return {
        "wavPath": narration_wav,
        "providerUsed": "elevenlabs",
        "sampleRate": sample_rate,
        "sceneDurations": scene_durations,
        "totalDurationSec": float(sum(scene_durations)),
    }
