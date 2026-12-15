"""Downloads and verifies Kokoro ONNX and Piper voice models."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable, Dict, Optional
import requests


KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

PIPER_MODEL_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium.onnx"
PIPER_CONFIG_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium.onnx.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(
    url: str,
    dest: Path,
    expected_sha256: Optional[str] = None,
    http_get: Callable[..., requests.Response] = requests.get,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_sha256 is None or _sha256_file(dest) == expected_sha256:
            return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with http_get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 512):
                if chunk:
                    fh.write(chunk)

    if expected_sha256 is not None:
        actual = _sha256_file(tmp_path)
        if actual != expected_sha256:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Checksum mismatch for {dest.name}: expected {expected_sha256}, got {actual}")

    os.replace(tmp_path, dest)
    return dest


def ensure_kokoro_models(models_dir: Path) -> Dict[str, Path]:
    """Ensure Kokoro ONNX int8 model and voices bundle exist locally."""
    kokoro_dir = models_dir / "kokoro"
    model_path = _download_file(KOKORO_MODEL_URL, kokoro_dir / "kokoro-v1.0.int8.onnx")
    voices_path = _download_file(KOKORO_VOICES_URL, kokoro_dir / "voices-v1.0.bin")
    return {"model": model_path, "voices": voices_path}


def ensure_piper_models(models_dir: Path) -> Dict[str, Path]:
    """Ensure Piper fallback ONNX model and config exist locally."""
    piper_dir = models_dir / "piper"
    model_path = _download_file(PIPER_MODEL_URL, piper_dir / "en_GB-northern_english_male-medium.onnx")
    config_path = _download_file(PIPER_CONFIG_URL, piper_dir / "en_GB-northern_english_male-medium.onnx.json")
    return {"model": model_path, "config": config_path}
