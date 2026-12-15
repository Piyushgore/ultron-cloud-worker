"""Local neural narration using Kokoro ONNX (am_michael) with Piper fallback."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple
import wave

from worker.runtime.models import ensure_kokoro_models, ensure_piper_models


KOKORO_VOICE = "am_michael"
KOKORO_LANG = "en-us"
KOKORO_SPEED = 0.88
SENTENCE_PAUSE_SEC = 0.4
CLAUSE_PAUSE_SEC = 0.18
SAMPLE_RATE = 24000


def _split_clauses(text: str) -> List[Tuple[str, float]]:
    """Split text into clauses with trailing pause durations (0.4s sentence, 0.18s clause)."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return []
    parts = re.split(r"([.!?;:,])", cleaned)
    result: List[Tuple[str, float]] = []
    buf = ""
    for part in parts:
        if not part:
            continue
        if part in ".!?":
            buf += part
            result.append((buf.strip(), SENTENCE_PAUSE_SEC))
            buf = ""
        elif part in ";:,":
            buf += part
            result.append((buf.strip(), CLAUSE_PAUSE_SEC))
            buf = ""
        else:
            buf += part
    if buf.strip():
        result.append((buf.strip(), SENTENCE_PAUSE_SEC))
    return result


def _synthesize_with_kokoro(
    clauses: List[Tuple[str, float]],
    models_dir: Path,
):
    import numpy as np
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    paths = ensure_kokoro_models(models_dir)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1

    kokoro = Kokoro(str(paths["model"]), str(paths["voices"]))
    # Apply thread limits to underlying ONNX session if exposed
    if hasattr(kokoro, "sess") and kokoro.sess is not None:
        try:
            kokoro.sess = ort.InferenceSession(
                str(paths["model"]),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
        except Exception:
            pass

    chunks: List[np.ndarray] = []
    sr = SAMPLE_RATE
    for clause_text, pause_sec in clauses:
        samples, clause_sr = kokoro.create(
            clause_text,
            voice=KOKORO_VOICE,
            speed=KOKORO_SPEED,
            lang=KOKORO_LANG,
        )
        sr = int(clause_sr)
        chunks.append(np.asarray(samples, dtype=np.float32))
        pause_samples = int(sr * pause_sec)
        if pause_samples > 0:
            chunks.append(np.zeros(pause_samples, dtype=np.float32))

    if not chunks:
        return np.zeros(sr, dtype=np.float32), sr
    return np.concatenate(chunks), sr


def _synthesize_with_piper(
    clauses: List[Tuple[str, float]],
    models_dir: Path,
    tmp_wav: Path,
):
    import numpy as np
    import soundfile as sf
    from piper.voice import PiperVoice

    paths = ensure_piper_models(models_dir)
    voice = PiperVoice.load(str(paths["model"]), config_path=str(paths["config"]))
    sr = int(voice.config.sample_rate)
    chunks: List[np.ndarray] = []

    for clause_text, pause_sec in clauses:
        with wave.open(str(tmp_wav), "wb") as wf:
            voice.synthesize(clause_text, wf)
        data, file_sr = sf.read(str(tmp_wav), dtype="float32")
        sr = int(file_sr)
        chunks.append(np.asarray(data, dtype=np.float32))
        pause_samples = int(sr * pause_sec)
        if pause_samples > 0:
            chunks.append(np.zeros(pause_samples, dtype=np.float32))

    if tmp_wav.exists():
        tmp_wav.unlink(missing_ok=True)

    if not chunks:
        return np.zeros(sr, dtype=np.float32), sr
    return np.concatenate(chunks), sr


def synthesize_narration(
    scenes: List[Dict[str, Any]],
    models_dir: Path,
    work_dir: Path,
) -> Dict[str, Any]:
    """Synthesize narration for all scenes using Kokoro am_michael, falling back to Piper."""
    import numpy as np
    import soundfile as sf

    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    narration_wav = audio_dir / "narration.wav"
    tmp_wav = audio_dir / "_piper_tmp.wav"

    provider_used = "kokoro_local"
    scene_audio = []
    scene_durations: List[float] = []
    sample_rate = SAMPLE_RATE

    for idx, scene in enumerate(scenes):
        text = str(
            scene.get("narrationText")
            or scene.get("narration")
            or scene.get("voiceover")
            or scene.get("text")
            or f"Scene {idx + 1}."
        )
        clauses = _split_clauses(text)
        if not clauses:
            clauses = [(f"Scene {idx + 1}.", SENTENCE_PAUSE_SEC)]

        if provider_used == "kokoro_local":
            try:
                samples, sample_rate = _synthesize_with_kokoro(clauses, models_dir)
            except Exception:
                provider_used = "piper_local"
                samples, sample_rate = _synthesize_with_piper(clauses, models_dir, tmp_wav)
        else:
            samples, sample_rate = _synthesize_with_piper(clauses, models_dir, tmp_wav)

        dur = max(1.5, float(len(samples)) / float(sample_rate))
        scene_audio.append(samples)
        scene_durations.append(dur)

    combined = np.concatenate(scene_audio) if scene_audio else np.zeros(sample_rate, dtype=np.float32)
    sf.write(str(narration_wav), combined, sample_rate, subtype="PCM_16")

    return {
        "wavPath": narration_wav,
        "providerUsed": provider_used,
        "sampleRate": sample_rate,
        "sceneDurations": scene_durations,
        "totalDurationSec": sum(scene_durations),
    }
