"""Unit tests for ULTRON Cloud Production Worker."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from worker.auth.oidc import GitHubOidcTokenProvider, OidcTokenError
from worker.client.ultron_api import (
    JobAlreadyCancelledError,
    UltronApiError,
    UltronWorkerClient,
)
from worker.main import JobCancelledError, main, run_job
from worker.pipeline.character import (
    ACTION_KEYFRAMES,
    AnimationAssetError,
    CHARACTER_PRESETS,
    interpolate_pose,
    resolve_character_profile,
)
from worker.pipeline.narration import NarrationPausedError, synthesize_narration
from worker.pipeline.qc import run_quality_check, validate_srt_file, validate_story_continuity
from worker.pipeline.render import render_final_video
from worker.pipeline.scenes import generate_scene_clips, generate_thumbnail, render_scene_frame
from worker.pipeline.sound_design import apply_sound_design_mix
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

    def test_claim_reports_already_cancelled_job_as_terminal(self) -> None:
        mock_oidc = MagicMock()
        mock_oidc.get_token.return_value = "jwt"
        client = UltronWorkerClient(
            base_url="https://ultron.example.com",
            oidc_provider=mock_oidc,
            http_post=lambda *args, **kwargs: _FakeResponse(
                400,
                {"error": "Production job cannot be claimed in status CANCELLED."},
            ),
        )

        with self.assertRaises(JobAlreadyCancelledError):
            client.claim_job("job-cancelled")

    def test_claim_keeps_other_api_errors_failing(self) -> None:
        mock_oidc = MagicMock()
        mock_oidc.get_token.return_value = "jwt"
        client = UltronWorkerClient(
            base_url="https://ultron.example.com",
            oidc_provider=mock_oidc,
            http_post=lambda *args, **kwargs: _FakeResponse(
                400, {"error": "Invalid production job."}
            ),
        )

        with self.assertRaises(UltronApiError) as raised:
            client.claim_job("job-invalid")
        self.assertNotIsInstance(raised.exception, JobAlreadyCancelledError)

    def test_main_succeeds_when_job_was_cancelled_before_claim(self) -> None:
        with (
            patch.dict(
                "os.environ",
                {"ULTRON_APP_URL": "https://ultron.example.com", "ULTRON_JOB_ID": "job-cancelled"},
            ),
            patch("worker.main.GitHubOidcTokenProvider"),
            patch("worker.main.UltronWorkerClient") as client_class,
            patch("worker.main.run_job", side_effect=JobAlreadyCancelledError("already cancelled")),
        ):
            self.assertEqual(main(), 0)
            client_class.return_value.cancel_job.assert_not_called()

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

    def test_character_keyframe_interpolation_and_presets(self) -> None:
        self.assertIn("arav_investigator", CHARACTER_PRESETS)
        self.assertIn("mira_analyst", CHARACTER_PRESETS)
        self.assertIn("kabir_architect", CHARACTER_PRESETS)
        p0 = interpolate_pose(ACTION_KEYFRAMES["walking"], 0.0)
        p_mid = interpolate_pose(ACTION_KEYFRAMES["walking"], 0.5)
        self.assertNotEqual(p0.hip_dx, p_mid.hip_dx)
        self.assertNotEqual(p0.l_hip, p_mid.l_hip)
        with self.assertRaises(AnimationAssetError):
            resolve_character_profile("nonexistent_rig")

    def test_phase7_motion_and_continuity_rendering(self) -> None:
        import numpy as np

        f1 = render_scene_frame(
            width=540,
            height=960,
            scene_index=0,
            total_scenes=2,
            title="Hook",
            visual_cue="Walk",
            progress_t=0.1,
            character_id="arav_investigator",
            character_action="walking",
            character_expression="curious",
            environment_setting="stormy_street",
            environment_props=["streetlamp", "rain_streaks"],
            camera_movement="tracking_shot",
            transition_type="iris_reveal",
        )
        f2 = render_scene_frame(
            width=540,
            height=960,
            scene_index=0,
            total_scenes=2,
            title="Hook",
            visual_cue="Walk",
            progress_t=0.6,
            character_id="arav_investigator",
            character_action="walking",
            character_expression="curious",
            environment_setting="stormy_street",
            environment_props=["streetlamp", "rain_streaks"],
            camera_movement="tracking_shot",
            transition_type="iris_reveal",
        )
        diff = float(np.mean(np.abs(np.asarray(f2, dtype=np.float32) - np.asarray(f1, dtype=np.float32))))
        self.assertGreater(diff, 1.5)

        ok_cont = validate_story_continuity(
            scenes=[
                {"characterId": "arav_investigator", "continuityTag": "arc-1"},
                {"characterId": "arav_investigator", "continuityTag": "arc-1"},
            ],
            expected_scenes=2,
        )
        self.assertTrue(ok_cont["characterConsistencyValid"])
        self.assertTrue(ok_cont["sceneContinuityValid"])

        bad_cont = validate_story_continuity(
            scenes=[{"characterId": "invalid_rig"}],
            expected_scenes=1,
        )
        self.assertFalse(bad_cont["characterConsistencyValid"])

    def test_phase7_sfx_timing_and_qc_end_to_end(self) -> None:
        import shutil
        import wave
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 24000
            t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
            voice = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
            raw_wav = root / "raw.wav"
            mixed_wav = root / "mixed.wav"
            with wave.open(str(raw_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes((voice * 32767.0).astype(np.int16).tobytes())

            mix_res = apply_sound_design_mix(
                narration_wav=raw_wav,
                scene_durations=[2.0],
                sound_plan={
                    "enabled": True,
                    "ambientBed": "dark_cyber_pad",
                    "duckingDb": -12,
                    "sceneCues": [
                        {"sceneIndex": 1, "effectType": "footstep", "timing": "start"},
                        {"sceneIndex": 1, "effectType": "heartbeat", "offsetRatio": 0.5},
                    ],
                },
                output_wav=mixed_wav,
            )
            self.assertTrue(mix_res["mixed"])
            self.assertFalse(mix_res["clipped"])

            scenes = [
                {
                    "title": "Scene 1",
                    "narrationText": "रात के तीन बजे सिस्टम जागा।",
                    "characterId": "mira_analyst",
                    "characterAction": "running",
                    "characterExpression": "determined",
                    "environmentSetting": "dark_server_corridor",
                    "environmentProps": ["warning_beacon", "floating_data_nodes"],
                    "cameraMovement": "dolly_push_in",
                    "transitionType": "iris_reveal",
                    "continuityTag": "mira-01",
                }
            ]
            scene_dirs = generate_scene_clips(scenes, [2.0], 540, 960, 30, root)
            srt_path = root / "sub.srt"
            generate_srt_subtitles(scenes, [2.0], srt_path)
            self.assertTrue(validate_srt_file(srt_path)["valid"])

            mp4_path = root / "out.mp4"
            if shutil.which("ffmpeg") and shutil.which("ffprobe"):
                scene_dirs_hd = generate_scene_clips(scenes, [2.0], 1080, 1920, 30, root / "hd")
                render_final_video(
                    scene_dirs=scene_dirs_hd,
                    scene_durations=[2.0],
                    narration_wav=mixed_wav,
                    subtitle_srt=srt_path,
                    output_mp4=mp4_path,
                    width=1080,
                    height=1920,
                    fps=30,
                    crf=26,
                    max_threads=2,
                )
                qc = run_quality_check(
                    mp4_path,
                    srt_path,
                    expected_scenes=1,
                    expected_language="hindi",
                    expected_aspect_ratio="9:16",
                    expected_width=1080,
                    expected_height=1920,
                    expected_fps=30,
                    scenes=scenes,
                    scene_dirs=scene_dirs_hd,
                )
            else:
                mp4_path.write_bytes(b"\x00" * 4096)
                probe_json = json.dumps({
                    "format": {"duration": "2.0"},
                    "streams": [
                        {"codec_type": "video", "width": 1080, "height": 1920, "r_frame_rate": "30/1", "duration": "2.0"},
                        {"codec_type": "audio", "duration": "2.0"},
                    ],
                })
                motion_frame_a = np.zeros((160, 90, 3), dtype=np.uint8)
                motion_frame_b = np.full((160, 90, 3), 24, dtype=np.uint8)
                raw_motion = motion_frame_a.tobytes() + motion_frame_b.tobytes()

                def fake_subprocess(cmd, **kwargs):
                    res = MagicMock()
                    res.returncode = 0
                    if cmd[0] == "ffprobe":
                        res.stdout = probe_json
                        res.stderr = ""
                    elif "rgb24" in cmd:
                        res.stdout = raw_motion
                        res.stderr = b""
                    elif "volumedetect" in cmd:
                        res.stdout = ""
                        res.stderr = "max_volume: -4.2 dB"
                    else:
                        res.stdout = ""
                        res.stderr = ""
                    return res

                with patch("worker.pipeline.qc.subprocess.run", side_effect=fake_subprocess):
                    qc = run_quality_check(
                        mp4_path,
                        srt_path,
                        expected_scenes=1,
                        expected_language="hindi",
                        expected_aspect_ratio="9:16",
                        expected_width=1080,
                        expected_height=1920,
                        expected_fps=30,
                        scenes=scenes,
                        scene_dirs=scene_dirs,
                    )

            self.assertTrue(qc["overallPassed"], msg=str(qc))
            self.assertEqual(qc["width"], 1080)
            self.assertEqual(qc["height"], 1920)
            self.assertGreaterEqual(qc["fps"], 29.0)
            self.assertTrue(qc["motionDetected"])
            self.assertTrue(qc["characterConsistencyValid"])
            self.assertTrue(qc["sceneContinuityValid"])

    def test_narration_pauses_when_local_provider_selected_on_cloud_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NarrationPausedError):
                synthesize_narration(
                    scenes=[{"narrationText": "Hello"}],
                    client=MagicMock(),
                    job_id="job-local-prov",
                    work_dir=Path(tmp),
                    narration_provider="kokoro_local",
                )

    def test_phase8_model_cache_checksum_and_corrupt_recovery(self) -> None:
        import hashlib
        from worker.runtime.models import _download_file

        payload = b"verified-onnx-model-bytes"
        expected_sha = hashlib.sha256(payload).hexdigest()
        downloads = []

        class _StreamResp:
            def __init__(self, data: bytes):
                self._data = data
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def raise_for_status(self):
                return None
            def iter_content(self, chunk_size=1024):
                yield self._data

        def fake_get(url, stream=True, timeout=180):
            downloads.append(url)
            return _StreamResp(payload)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "kokoro.onnx"
            dest.write_bytes(b"corrupted-cache-bytes")
            _download_file("https://example.test/kokoro.onnx", dest, expected_sha256=expected_sha, http_get=fake_get)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertEqual(len(downloads), 1)
            # Second call with valid cache must not re-download
            _download_file("https://example.test/kokoro.onnx", dest, expected_sha256=expected_sha, http_get=fake_get)
            self.assertEqual(len(downloads), 1)

    def test_phase8_piper_metadata_language_guard_and_no_fallback(self) -> None:
        from worker.runtime.models import inspect_piper_model_metadata

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "en_GB.onnx.json"
            cfg.write_text(json.dumps({"language": {"code": "en_GB", "family": "en"}, "audio": {"sample_rate": 22050}}), encoding="utf-8")
            meta = inspect_piper_model_metadata(cfg)
            self.assertEqual(meta["languageCode"], "en_GB")
            self.assertEqual(meta["languageFamily"], "en")

            fake_bundle = {"model": root / "en_GB.onnx", "config": cfg, "metadata": meta}
            with patch("worker.pipeline.narration.ensure_piper_models", return_value=fake_bundle):
                with self.assertRaises(NarrationPausedError):
                    synthesize_narration(
                        scenes=[{"narrationText": "नमस्ते दुनिया"}],
                        client=MagicMock(),
                        job_id="job-piper-hi",
                        work_dir=root,
                        narration_provider="piper_cloud",
                        language="hindi",
                    )

    def test_phase8_kokoro_cloud_synthesis_and_benchmark(self) -> None:
        import sys
        import types
        import wave
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            (models_dir / "kokoro").mkdir(parents=True, exist_ok=True)
            fake_model = models_dir / "kokoro" / "kokoro-v1.0.int8.onnx"
            fake_voices = models_dir / "kokoro" / "voices-v1.0.bin"
            fake_model.write_bytes(b"m")
            fake_voices.write_bytes(b"v")

            class _FakeKokoro:
                def __init__(self, m, v):
                    self.m = m
                def create(self, text, voice="hm_omega", speed=0.88, lang="hi"):
                    t = np.linspace(0.0, 0.5, 12000, endpoint=False, dtype=np.float32)
                    return (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), 24000

            fake_mod = types.SimpleNamespace(Kokoro=_FakeKokoro)
            with (
                patch.dict(sys.modules, {"kokoro_onnx": fake_mod}),
                patch("worker.pipeline.narration.ensure_kokoro_models", return_value={"model": fake_model, "voices": fake_voices}),
            ):
                res = synthesize_narration(
                    scenes=[{"narrationText": "रात के तीन बजे सिस्टम जागा।"}],
                    client=MagicMock(),
                    job_id="job-kokoro-hi",
                    work_dir=root / "work",
                    narration_provider="kokoro_cloud",
                    narration_voice_id="hm_omega",
                    models_dir=models_dir,
                    language="hindi",
                )
            self.assertEqual(res["providerUsed"], "kokoro_cloud")
            self.assertEqual(res["sampleRate"], 24000)
            self.assertTrue(res["wavPath"].is_file())
            self.assertIn("rtf", res["benchmark"])
            with wave.open(str(res["wavPath"]), "rb") as wf:
                self.assertEqual(wf.getframerate(), 24000)
                self.assertEqual(wf.getnchannels(), 1)


if __name__ == "__main__":
    unittest.main()
