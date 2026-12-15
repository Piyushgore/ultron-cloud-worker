"""Resumable Google Drive uploader with SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import requests


DRIVE_UPLOAD_ENDPOINT = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id,name,size,md5Checksum"


class DriveUploadError(RuntimeError):
    """Raised when uploading an artifact to Google Drive fails."""


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GoogleDriveUploader:
    """Uploads files directly to Google Drive using a short-lived drive.file access token."""

    def __init__(
        self,
        access_token_getter: Callable[[], str],
        http_post: Callable[..., requests.Response] = requests.post,
        http_put: Callable[..., requests.Response] = requests.put,
        chunk_size_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        self._get_access_token = access_token_getter
        self._http_post = http_post
        self._http_put = http_put
        self.chunk_size_bytes = chunk_size_bytes

    def upload_file(
        self,
        local_path: Path,
        parent_folder_id: str,
        subfolder_name: str,
        mime_type: str,
        remote_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not local_path.is_file():
            raise DriveUploadError(f"Local artifact not found: {local_path}")

        size_bytes = local_path.stat().st_size
        if size_bytes <= 0:
            raise DriveUploadError(f"Refusing to upload empty artifact: {local_path}")

        sha256_hex = compute_sha256(local_path)
        target_name = remote_name or local_path.name
        access_token = self._get_access_token()

        metadata = {
            "name": target_name,
            "parents": [parent_folder_id],
            "mimeType": mime_type,
        }

        init_resp = self._http_post(
            DRIVE_UPLOAD_ENDPOINT,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(size_bytes),
            },
            data=json.dumps(metadata),
            timeout=30,
        )
        if not init_resp.ok:
            raise DriveUploadError(
                f"Drive resumable session init failed ({init_resp.status_code}): {init_resp.text[:300]}"
            )

        upload_url = init_resp.headers.get("Location")
        if not upload_url:
            raise DriveUploadError("Drive resumable session did not return a Location header.")

        uploaded_payload: Optional[Dict[str, Any]] = None
        offset = 0
        with local_path.open("rb") as fh:
            while offset < size_bytes:
                chunk = fh.read(self.chunk_size_bytes)
                if not chunk:
                    break
                end_byte = offset + len(chunk) - 1
                put_resp = self._http_put(
                    upload_url,
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end_byte}/{size_bytes}",
                    },
                    data=chunk,
                    timeout=120,
                )
                if put_resp.status_code in (200, 201):
                    uploaded_payload = put_resp.json()
                    break
                if put_resp.status_code == 308:
                    offset += len(chunk)
                    continue
                raise DriveUploadError(
                    f"Drive chunk upload failed ({put_resp.status_code}): {put_resp.text[:300]}"
                )

        if not uploaded_payload or not uploaded_payload.get("id"):
            raise DriveUploadError("Drive upload completed without a file ID.")

        return {
            "filename": target_name,
            "driveFileId": str(uploaded_payload["id"]),
            "subfolder": subfolder_name,
            "sha256": sha256_hex,
            "sizeBytes": size_bytes,
        }
