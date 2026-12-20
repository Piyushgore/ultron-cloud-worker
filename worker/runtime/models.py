"""Downloads, caches, and checksum-verifies Kokoro ONNX and Piper voice models."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional
import requests


KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
KOKORO_MODEL_SHA256 = "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb"
KOKORO_VOICES_SHA256 = "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"

PIPER_MODEL_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium.onnx"
PIPER_CONFIG_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium.onnx.json"
PIPER_MODEL_SHA256 = "41199d55776c142c151e018cf77bea80ca5f01b7b834f81cd781df5b751bf2fb"
PIPER_CONFIG_SHA256 = "0159d481609238e47e31114496d004b86d7b49d1f95a81adfb6e5ff758d99013"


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
        # Corrupted or incomplete cached file: remove safely before re-downloading
        dest.unlink(missing_ok=True)

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    tmp_path.unlink(missing_ok=True)
    with http_get(url, stream=True, timeout=180) as resp:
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


def inspect_piper_model_metadata(config_path: Path) -> Dict[str, Any]:
    """Read and validate Piper .onnx.json language and sample rate metadata."""
    if not config_path.is_file():
        raise RuntimeError(f"Piper model config missing: {config_path}")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    lang = data.get("language") or {}
    return {
        "languageCode": str(lang.get("code") or ""),
        "languageFamily": str(lang.get("family") or ""),
        "sampleRate": int((data.get("audio") or {}).get("sample_rate") or 22050),
    }


def ensure_kokoro_models(
    models_dir: Path,
    http_get: Callable[..., requests.Response] = requests.get,
) -> Dict[str, Path]:
    """Ensure Kokoro ONNX int8 model and voices bundle exist locally with verified SHA-256."""
    kokoro_dir = models_dir / "kokoro"
    model_path = _download_file(
        KOKORO_MODEL_URL,
        kokoro_dir / "kokoro-v1.0.int8.onnx",
        expected_sha256=KOKORO_MODEL_SHA256,
        http_get=http_get,
    )
    voices_path = _download_file(
        KOKORO_VOICES_URL,
        kokoro_dir / "voices-v1.0.bin",
        expected_sha256=KOKORO_VOICES_SHA256,
        http_get=http_get,
    )
    return {"model": model_path, "voices": voices_path}


def ensure_piper_models(
    models_dir: Path,
    http_get: Callable[..., requests.Response] = requests.get,
) -> Dict[str, Any]:
    """Ensure Piper English male ONNX model and config exist locally with verified SHA-256."""
    piper_dir = models_dir / "piper"
    model_path = _download_file(
        PIPER_MODEL_URL,
        piper_dir / "en_GB-northern_english_male-medium.onnx",
        expected_sha256=PIPER_MODEL_SHA256,
        http_get=http_get,
    )
    config_path = _download_file(
        PIPER_CONFIG_URL,
        piper_dir / "en_GB-northern_english_male-medium.onnx.json",
        expected_sha256=PIPER_CONFIG_SHA256,
        http_get=http_get,
    )
    meta = inspect_piper_model_metadata(config_path)
    return {"model": model_path, "config": config_path, "metadata": meta}
