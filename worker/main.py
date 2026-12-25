"""Main entry point for the ULTRON GitHub Actions cloud production worker."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List

from worker.auth.oidc import GitHubOidcTokenProvider
from worker.client.ultron_api import UltronWorkerClient
from worker.pipeline.narration import NarrationPausedError, synthesize_narration
from worker.pipeline.qc import run_quality_check
from worker.pipeline.render import render_final_video
from worker.pipeline.scenes import generate_scene_clips, generate_thumbnail
from worker.pipeline.sound_design import apply_sound_design_mix
from worker.pipeline.subtitles import (
    generate_srt_subtitles,
    generate_word_by_word_ass,
)
from worker.storage.drive_uploader import GoogleDriveUploader


class JobCancelledError(RuntimeError):
    """Raised when the operator cancels the job mid-flight."""


def _check_heartbeat(client: UltronWorkerClient, job_id: str) -> None:
    hb = client.heartbeat(job_id)
    if hb.get("cancelled"):
        raise JobCancelledError(f"Job {job_id} was cancelled by the operator.")


def run_job(
    client: UltronWorkerClient,
    job_id: str,
    models_dir: Path,
    work_dir: Path,
) -> Dict[str, Any]:
    """Execute a complete cloud production job end-to-end."""
    claimed = client.claim_job(job_id)
    job = claimed["job"]
    drive_cfg = claimed["driveConfig"]
    subfolders: Dict[str, str] = drive_cfg.get("subfolders") or {}

    script = job.get("script") or {}
    scenes: List[Dict[str, Any]] = script.get("scenes") or [
        {
            "title": job.get("ideaTitle") or "ULTRON Production",
            "visualDescription": "Futuristic analytical interface",
            "narration": f"{job.get('ideaTitle', 'ULTRON Studio production')} is now ready.",
        }
    ]

    aspect_ratio = str(job.get("aspectRatio") or "9:16")
    preset_spec = job.get("presetSpec") or {}
    width = int(preset_spec.get("width") or (1080 if aspect_ratio == "9:16" else 1920))
    height = int(preset_spec.get("height") or (1920 if aspect_ratio == "9:16" else 1080))
    fps = int(preset_spec.get("fps") or 30)
    crf = int(preset_spec.get("crf") or 22)
    max_threads = int(preset_spec.get("maxThreads") or 2)

    job_work_dir = work_dir / job_id
    job_work_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Exclusive ElevenLabs Narration (no Kokoro/Piper fallback)
    _check_heartbeat(client, job_id)
    client.update_progress(
        job_id,
        status="NARRATION",
        progress_pct=35,
        current_stage_label="Synthesizing ElevenLabs Hindi/multilingual narration",
    )
    lang_cfg = job.get("languageStrategy") or {}
    narration_lang = str(lang_cfg.get("narrationLanguage") or "hindi")
    narration_provider = str(job.get("narrationProvider") or "elevenlabs")
    narration_voice_id = job.get("narrationVoiceId")
    narration_res = synthesize_narration(
        scenes,
        client=client,
        job_id=job_id,
        work_dir=job_work_dir,
        narration_provider=narration_provider,
        narration_voice_id=narration_voice_id,
        models_dir=models_dir,
        language=narration_lang,
    )
    provider_used = str(narration_res["providerUsed"])

    # Stage 1b: Procedural Sound Design Mix (ducking + normalization)
    mixed_wav_path = job_work_dir / "audio" / "narration_mixed.wav"
    apply_sound_design_mix(
        narration_wav=narration_res["wavPath"],
        scene_durations=narration_res["sceneDurations"],
        sound_plan=job.get("soundDesignPlan"),
        output_wav=mixed_wav_path,
    )

    # Stage 2: Scene frames + thumbnail draft
    _check_heartbeat(client, job_id)
    client.update_progress(
        job_id,
        status="ASSET_GENERATION",
        progress_pct=55,
        current_stage_label="Rendering articulated 2D character & environment animation",
        last_successful_stage="NARRATION",
        narration_provider_used=provider_used,
    )
    scene_dirs = generate_scene_clips(
        scenes=scenes,
        scene_durations=narration_res["sceneDurations"],
        width=width,
        height=height,
        fps=fps,
        work_dir=job_work_dir,
    )
    thumb_path = generate_thumbnail(
        title=str(job.get("ideaTitle") or "ULTRON Draft"),
        subtitle=str(script.get("hook") or ""),
        output_path=job_work_dir / f"{job_id}-thumb.png",
        aspect_ratio=aspect_ratio,
    )

    # Stage 3: Subtitles (word_by_word default or none)
    caption_mode = str(job.get("captionMode") or "word_by_word")
    if aspect_ratio == "9:16":
        width, height, fps = 1080, 1920, max(30, fps)

    srt_path: Optional[Path] = job_work_dir / f"{job_id}.srt"
    ass_path: Optional[Path] = job_work_dir / f"{job_id}.ass"
    if caption_mode == "none":
        srt_path = None
        ass_path = None
    else:
        generate_srt_subtitles(
            scenes,
            narration_res["sceneDurations"],
            srt_path,
            caption_mode=caption_mode,
        )
        ass_path = generate_word_by_word_ass(
            scenes,
            narration_res["sceneDurations"],
            ass_path,
            width=width,
            height=height,
            caption_mode=caption_mode,
        )

    # Stage 4: FFmpeg Render
    _check_heartbeat(client, job_id)
    client.update_progress(
        job_id,
        status="RENDERING",
        progress_pct=75,
        current_stage_label="Rendering MP4 video with FFmpeg",
        last_successful_stage="ASSET_GENERATION",
        narration_provider_used=provider_used,
    )
    mp4_path = job_work_dir / f"{job_id}.mp4"
    render_final_video(
        scene_dirs=scene_dirs,
        scene_durations=narration_res["sceneDurations"],
        narration_wav=mixed_wav_path,
        subtitle_srt=srt_path,
        output_mp4=mp4_path,
        width=width,
        height=height,
        fps=fps,
        crf=crf,
        max_threads=max_threads,
        caption_mode=caption_mode,
        subtitle_ass=ass_path,
        aspect_ratio=aspect_ratio,
    )

    # Stage 5: Quality Control
    _check_heartbeat(client, job_id)
    client.update_progress(
        job_id,
        status="QUALITY_CHECK",
        progress_pct=88,
        current_stage_label="Verifying video, audio, and Unicode subtitle QC",
        last_successful_stage="RENDERING",
        narration_provider_used=provider_used,
    )
    lang_cfg = job.get("languageStrategy") or {}
    qc_report = run_quality_check(
        mp4_path,
        srt_path,
        expected_scenes=len(scenes),
        expected_language=str(lang_cfg.get("narrationLanguage") or "english"),
        expected_aspect_ratio=aspect_ratio,
        expected_width=width,
        expected_height=height,
        expected_fps=fps,
        scenes=scenes,
        scene_dirs=scene_dirs,
        caption_mode=caption_mode,
    )
    if not qc_report.get("overallPassed"):
        raise RuntimeError(f"Quality control failed: {qc_report.get('suggestedCorrections')}")

    # Stage 6: Upload artifacts to Google Drive
    _check_heartbeat(client, job_id)
    client.update_progress(
        job_id,
        status="QUALITY_CHECK",
        progress_pct=94,
        current_stage_label="Uploading finished artifacts to Google Drive",
        last_successful_stage="QUALITY_CHECK",
        narration_provider_used=provider_used,
    )

    def _fresh_drive_token() -> str:
        tok = client.get_drive_token(job_id)
        return str(tok["accessToken"])

    uploader = GoogleDriveUploader(access_token_getter=_fresh_drive_token)
    video_folder_id = subfolders.get("01 - Generated Videos") or drive_cfg["parentFolderId"]
    subtitle_folder_id = subfolders.get("05 - Subtitles") or drive_cfg["parentFolderId"]
    assets_folder_id = subfolders.get("06 - Assets") or drive_cfg["parentFolderId"]

    video_artifact = uploader.upload_file(
        local_path=mp4_path,
        parent_folder_id=video_folder_id,
        subfolder_name="01 - Generated Videos",
        mime_type="video/mp4",
    )
    drive_artifacts = [video_artifact]
    subtitle_ref = ""
    if srt_path is not None and srt_path.is_file():
        subtitle_artifact = uploader.upload_file(
            local_path=srt_path,
            parent_folder_id=subtitle_folder_id,
            subfolder_name="05 - Subtitles",
            mime_type="application/x-subrip",
        )
        drive_artifacts.append(subtitle_artifact)
        subtitle_ref = str(subtitle_artifact["filename"])

    thumb_artifact = uploader.upload_file(
        local_path=thumb_path,
        parent_folder_id=assets_folder_id,
        subfolder_name="06 - Assets",
        mime_type="image/png",
    )
    drive_artifacts.append(thumb_artifact)

    # Stage 7: Mark READY_FOR_REVIEW
    return client.complete_job(
        job_id=job_id,
        video_ref=str(video_artifact["filename"]),
        subtitle_ref=subtitle_ref,
        quality_report=qc_report,
        drive_artifacts=drive_artifacts,
        script=script,
        narration_provider_used=provider_used,
    )


def main() -> int:
    app_url = os.environ.get("ULTRON_APP_URL", "").strip()
    job_id = os.environ.get("ULTRON_JOB_ID", "").strip()
    audience = os.environ.get("ULTRON_WORKER_OIDC_AUDIENCE", "ultron-cloud-worker").strip()
    models_dir = Path(os.environ.get("ULTRON_MODELS_DIR", "./models"))
    work_dir = Path(os.environ.get("ULTRON_WORK_DIR", "./work"))

    if not app_url or not job_id:
        print("ULTRON_APP_URL and ULTRON_JOB_ID must be set.", file=sys.stderr)
        return 2

    oidc = GitHubOidcTokenProvider(audience=audience)
    client = UltronWorkerClient(base_url=app_url, oidc_provider=oidc)

    try:
        run_job(client=client, job_id=job_id, models_dir=models_dir, work_dir=work_dir)
        return 0
    except JobCancelledError:
        try:
            client.cancel_job(job_id)
        except Exception:
            pass
        return 0
    except NarrationPausedError as exc:
        try:
            client.fail_job(
                job_id=job_id,
                error=str(exc),
                failure_category="narration_error",
                retry_eligible=True,
                pause_job=True,
            )
        except Exception:
            pass
        print(f"Worker job {job_id} paused: {exc}", file=sys.stderr)
        return 0
    except Exception as exc:
        try:
            client.fail_job(
                job_id=job_id,
                error=str(exc),
                failure_category="render_error",
                retry_eligible=True,
            )
        except Exception:
            pass
        print(f"Worker job {job_id} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
