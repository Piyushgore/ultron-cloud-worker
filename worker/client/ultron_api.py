"""Authenticated client for ULTRON Studio worker endpoints."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
import requests

from worker.auth.oidc import GitHubOidcTokenProvider


class UltronApiError(RuntimeError):
    """Raised when the ULTRON control plane rejects or fails a worker request."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class JobAlreadyCancelledError(UltronApiError):
    """Raised when the control plane rejects claiming a cancelled job."""


class UltronWorkerClient:
    """Communicates with ULTRON's /api/youtube-studio/worker/* endpoints using OIDC."""

    def __init__(
        self,
        base_url: str,
        oidc_provider: GitHubOidcTokenProvider,
        http_post: Callable[..., requests.Response] = requests.post,
        timeout_seconds: int = 30,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned:
            raise ValueError("ULTRON_APP_URL must be configured.")
        self.base_url = cleaned
        self.oidc_provider = oidc_provider
        self._http_post = http_post
        self.timeout_seconds = timeout_seconds

    def _post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_error: Optional[Exception] = None

        for attempt in range(2):
            token = self.oidc_provider.get_token(force_refresh=(attempt > 0))
            try:
                response = self._http_post(
                    url,
                    json=body,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                last_error = exc
                continue

            if response.status_code == 401 and attempt == 0:
                continue

            if not response.ok:
                if path == "/api/youtube-studio/worker/claim" and response.status_code == 400:
                    try:
                        error_data = response.json()
                    except ValueError:
                        error_data = {}
                    if (
                        isinstance(error_data, dict)
                        and error_data.get("error")
                        == "Production job cannot be claimed in status CANCELLED."
                    ):
                        raise JobAlreadyCancelledError(
                            f"ULTRON API {path} rejected a cancelled job.",
                            status_code=response.status_code,
                        )
                detail = response.text[:400] if response.text else response.reason
                raise UltronApiError(
                    f"ULTRON API {path} failed ({response.status_code}): {detail}",
                    status_code=response.status_code,
                )

            data = response.json()
            if not isinstance(data, dict):
                raise UltronApiError(f"ULTRON API {path} returned non-object JSON.")
            return data

        raise UltronApiError(f"ULTRON API {path} failed after retry: {last_error}")

    def claim_job(self, job_id: str) -> Dict[str, Any]:
        return self._post("/api/youtube-studio/worker/claim", {"jobId": job_id})

    def update_progress(
        self,
        job_id: str,
        status: str,
        progress_pct: int,
        current_stage_label: str,
        last_successful_stage: Optional[str] = None,
        script: Optional[Dict[str, Any]] = None,
        narration_provider_used: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "jobId": job_id,
            "status": status,
            "progressPct": progress_pct,
            "currentStageLabel": current_stage_label,
        }
        if last_successful_stage is not None:
            payload["lastSuccessfulStage"] = last_successful_stage
        if script is not None:
            payload["script"] = script
        if narration_provider_used is not None:
            payload["narrationProviderUsed"] = narration_provider_used
        return self._post("/api/youtube-studio/worker/progress", payload)

    def heartbeat(self, job_id: str) -> Dict[str, Any]:
        return self._post("/api/youtube-studio/worker/heartbeat", {"jobId": job_id})

    def get_drive_token(self, job_id: str) -> Dict[str, Any]:
        return self._post("/api/youtube-studio/worker/drive-token", {"jobId": job_id})

    def synthesize_narration(
        self, job_id: str, scene_index: int, text: str
    ) -> Dict[str, Any]:
        return self._post(
            "/api/youtube-studio/worker/narrate",
            {"jobId": job_id, "sceneIndex": scene_index, "text": text},
        )

    def complete_job(
        self,
        job_id: str,
        video_ref: str,
        subtitle_ref: str,
        quality_report: Dict[str, Any],
        drive_artifacts: List[Dict[str, Any]],
        script: Dict[str, Any],
        narration_provider_used: str,
    ) -> Dict[str, Any]:
        return self._post(
            "/api/youtube-studio/worker/complete",
            {
                "jobId": job_id,
                "videoRef": video_ref,
                "subtitleRef": subtitle_ref,
                "qualityReport": quality_report,
                "driveArtifacts": drive_artifacts,
                "script": script,
                "narrationProviderUsed": narration_provider_used,
            },
        )

    def fail_job(
        self,
        job_id: str,
        error: str,
        failure_category: str = "render_error",
        retry_eligible: bool = True,
        pause_job: bool = False,
    ) -> Dict[str, Any]:
        return self._post(
            "/api/youtube-studio/worker/fail",
            {
                "jobId": job_id,
                "error": error[:1500],
                "failureCategory": failure_category,
                "retryEligible": retry_eligible,
                "pauseJob": pause_job,
            },
        )

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        return self._post("/api/youtube-studio/worker/cancelled", {"jobId": job_id})
