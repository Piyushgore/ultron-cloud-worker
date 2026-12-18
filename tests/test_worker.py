"""Unit tests for ULTRON Cloud Production Worker."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from worker.auth.oidc import GitHubOidcTokenProvider, OidcTokenError
from worker.client.ultron_api import UltronApiError, UltronWorkerClient
from worker.main import JobCancelledError, run_job
from worker.pipeline.narration import NarrationPausedError, synthesize_narration
from worker.pipeline.qc import validate_srt_file
from worker.pipeline.scenes import generate_scene_clips, generate_thumbnail
from worker.pipeline.subtitles import generate_srt_subtitles
from worker.storage.drive_uploader import DriveUploadError, GoogleDriveUploader


class _FakeResponse:
    def __init__(self, status_code: int = 200, json_data=None, headers=None, text: str = ""):
        self.status_code = status_code
        self._json_data = json_data if json_data is not None else {}
        self.headers = headers or {}
        self.text = text or (json.dumps(self._json_data) if json_data is not None else "")
        self.reason = "OK" if status_code < 400 else "ERROR"

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def raise_for_status(self) -> None:
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json_data


class WorkerTests(unittest.TestCase):
    def test_oidc_requires_env(self) -> None:
        provider = GitHubOidcTokenProvider(request_url="", request_token="")
        with self.assertRaises(OidcTokenError):
            provider.get_token()

    def test_oidc_caches_and_refreshes(self) -> None:
        calls = []

        def fake_get(url, headers=None, timeout=15):
            calls.append((url, headers))
            return _FakeResponse(200, {"value": f"jwt-{len(calls)}"})

        provider = GitHubOidcTokenProvider(
            audience="ultron-cloud-worker",
            request_url="https://token.actions.githubusercontent.com/id?api-version=2.0",
            request_token="req-secret",
            http_get=fake_get,
        )
        t1 = provider.get_token()
        t2 = provider.get_token()
        t3 = provider.get_token(force_refresh=True)
        self.assertEqual(t1, "jwt-1")
        self.assertEqual(t2, "jwt-1")
        self.assertEqual(t3, "jwt-2")
        self.assertIn("audience=ultron-cloud-worker", calls[0][0])

    def test_ultron_client_attaches_bearer_and_retries_on_401(self) -> None:
        tokens = iter(["expired-jwt", "fresh-jwt"])
        mock_oidc = MagicMock()
        mock_oidc.get_token.side_effect = lambda force_refresh=False: next(tokens)

        seen_auth = []

        def fake_post(url, json=None, headers=None, timeout=30):
            seen_auth.append(headers["Authorization"])
            if len(seen_auth) == 1:
                return _FakeResponse(401, {"error": "expired"})
            return _FakeResponse(200, {"ok": True, "cancelled": False})

        client = UltronWorkerClient(
            base_url="https://ultron.example.com/",
            oidc_provider=mock_oidc,
            http_post=fake_post,
        )
        res = client.heartbeat("job-123")
        self.assertTrue(res["ok"])
        self.assertEqual(seen_auth, ["Bearer expired-jwt", "Bearer fresh-jwt"])

    def test_drive_uploader_resumable_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "video.mp4"
            payload = b"0123456789abcdef" * 16
            sample.write_bytes(payload)
            expected_sha = hashlib.sha256(payload).hexdigest()

            def fake_post(url, headers=None, data=None, timeout=30):
                return _FakeResponse(200, {}, headers={"Location": "https://upload.drive.test/session-1"})

            def fake_put(url, headers=None, data=None, timeout=120):
                return _FakeResponse(200, {"id": "drive-file-999", "name": "video.mp4"})

            uploader = GoogleDriveUploader(
                access_token_getter=lambda: "ya29.test-token",
                http_post=fake_post,
                http_put=fake_put,
                chunk_size_bytes=128,
            )
            result = uploader.upload_file(
                local_path=sample,
                parent_folder_id="folder-1",
                subfolder_name="01 - Generated Videos",
                mime_type="video/mp4",
            )
            self.assertEqual(result["driveFileId"], "drive-file-999")
            self.assertEqual(result["sha256"], expected_sha)
            self.assertEqual(result["sizeBytes"], len(payload))

    def test_drive_uploader_rejects_missing_file(self) -> None:
        uploader = GoogleDriveUploader(access_token_getter=lambda: "tok")
        with self.assertRaises(DriveUploadError):
            uploader.upload_file(Path("/nonexistent/file.mp4"), "f1", "01", "video/mp4")

    def test_subtitles_and_scene_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            scenes = [
                {
                    "title": "प्रारंभिक हुक",
                    "visualDescription": "HUD grid",
                    "narrationText": "ULTRON में आपका स्वागत है।",
                    "subtitleText": "ULTRON में आपका स्वागत है।",
                    "animationTemplate": "particle_energy",
                    "onScreenText": "हिंदी परीक्षण",
                },
                {
                    "title": "Core",
                    "visualDescription": "Node graph",
                    "narrationText": "Systems are nominal.",
                    "subtitleText": "Systems are nominal.",
                    "animationTemplate": "moving_timeline",
                },
            ]
            srt_path = work / "test.srt"
            generate_srt_subtitles(scenes, [2.0, 3.0], srt_path)
            content = srt_path.read_text(encoding="utf-8")
            self.assertIn("00:00:00,000 --> 00:00:01,900", content)
            self.assertIn("ULTRON में आपका स्वागत है।", content)
            srt_validation = validate_srt_file(srt_path)
            self.assertTrue(srt_validation["valid"])
            self.assertTrue(srt_validation["unicodeValid"])
            self.assertEqual(srt_validation["cueCount"], 2)

            clips = generate_scene_clips(scenes, [2.0, 3.0], 640, 360, 30, work)
            self.assertEqual(len(clips), 2)
            self.assertTrue((clips[0] / "frame_00.png").is_file())
            self.assertTrue((clips[0] / "frame_23.png").is_file())

            thumb = generate_thumbnail("Test Title", "Hook line", work / "thumb.png", aspect_ratio="9:16")
            self.assertTrue(thumb.is_file())
            from PIL import Image
            with Image.open(thumb) as im:
                self.assertEqual(im.size, (1080, 1920))

            # Verify 9:16 portrait scene frame size (1080x1920 final)
            clips_916 = generate_scene_clips(scenes[:1], [2.0], 1080, 1920, 30, work / "p916")
            with Image.open(clips_916[0] / "frame_00.png") as im:
                self.assertEqual(im.size, (1080, 1920))

    def test_narration_pauses_on_elevenlabs_failure_without_fallback(self) -> None:
        client = MagicMock()
        client.synthesize_narration.side_effect = RuntimeError("429 quota exceeded")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NarrationPausedError):
                synthesize_narration(
                    scenes=[{"narrationText": "रात के तीन बजे"}],
                    client=client,
                    job_id="job-pause",
                    work_dir=Path(tmp),
                )

    def test_run_job_cancelled_raises_and_stops_pipeline(self) -> None:
        client = MagicMock()
        client.claim_job.return_value = {
            "job": {
                "id": "job-cancel",
                "ideaTitle": "Test",
                "presetSpec": {"width": 640, "height": 360, "fps": 24, "crf": 24, "maxThreads": 2},
                "script": {"scenes": [{"title": "S1", "narration": "Hello."}]},
            },
            "driveConfig": {"parentFolderId": "root", "subfolders": {}},
        }
        client.heartbeat.return_value = {"ok": True, "cancelled": True}

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(JobCancelledError):
                run_job(client, "job-cancel", Path(tmp) / "models", Path(tmp) / "work")

    def test_run_job_completes_with_mocked_media_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_file = root / "narration.wav"
            wav_file.write_bytes(b"RIFFfakewav")

            client = MagicMock()
            client.claim_job.return_value = {
                "job": {
                    "id": "job-ok",
                    "ideaTitle": "Architecture",
                    "aspectRatio": "9:16",
                    "presetSpec": {"width": 1080, "height": 1920, "fps": 30, "crf": 22, "maxThreads": 2},
                    "script": {"scenes": [{"title": "S1", "narrationText": "Systems online.", "subtitleText": "Systems online."}]},
                },
                    "driveConfig": {
                    "parentFolderId": "root-folder",
                    "subfolders": {
                        "01 - Generated Videos": "vid-folder",
                        "05 - Subtitles": "sub-folder",
                        "06 - Assets": "assets-folder",
                    },
                },
            }
            client.heartbeat.return_value = {"ok": True, "cancelled": False}
            client.get_drive_token.return_value = {"accessToken": "ya29.short-lived"}
            client.complete_job.return_value = {"ok": True, "status": "READY_FOR_REVIEW"}

            def fake_render(scene_dirs, scene_durations, narration_wav, subtitle_srt, output_mp4, **kwargs):
                output_mp4.parent.mkdir(parents=True, exist_ok=True)
                output_mp4.write_bytes(b"mp4-binary-content" * 100)
                return output_mp4

            with (
                patch("worker.main.synthesize_narration", return_value={
                    "wavPath": wav_file,
                    "providerUsed": "elevenlabs",
                    "sampleRate": 24000,
                    "sceneDurations": [2.5],
                    "totalDurationSec": 2.5,
                }),
                patch("worker.main.apply_sound_design_mix", return_value={"mixed": True, "clipped": False}),
                patch("worker.main.render_final_video", side_effect=fake_render),
                patch("worker.main.run_quality_check", return_value={
                    "overallPassed": True,
                    "qualityScore": 98,
                    "scoreReasons": ["All checks passed"],
                    "checkedAt": "2026-12-15T00:00:00Z",
                    "durationSeconds": 2.5,
                    "width": 1080,
                    "height": 1920,
                    "fps": 30.0,
                    "hasAudioStream": True,
                    "blackFrameDetected": False,
                    "clippingDetected": False,
                    "checks": [],
                    "warnings": [],
                    "suggestedCorrections": [],
                }),
                patch("worker.main.GoogleDriveUploader.upload_file", side_effect=[
                    {"filename": "job-ok.mp4", "driveFileId": "d-vid", "subfolder": "01 - Generated Videos", "sha256": "abc", "sizeBytes": 1800},
                    {"filename": "job-ok.srt", "driveFileId": "d-srt", "subfolder": "05 - Subtitles", "sha256": "def", "sizeBytes": 40},
                    {"filename": "job-ok-thumb.png", "driveFileId": "d-thm", "subfolder": "06 - Assets", "sha256": "ghi", "sizeBytes": 900},
                ]),
            ):
                res = run_job(client, "job-ok", root / "models", root / "work")

            self.assertEqual(res["status"], "READY_FOR_REVIEW")
            client.complete_job.assert_called_once()
            call_kwargs = client.complete_job.call_args.kwargs
            self.assertEqual(call_kwargs["video_ref"], "job-ok.mp4")
            self.assertEqual(call_kwargs["subtitle_ref"], "job-ok.srt")
            self.assertEqual(call_kwargs["narration_provider_used"], "elevenlabs")


if __name__ == "__main__":
    unittest.main()
