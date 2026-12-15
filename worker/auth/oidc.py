"""GitHub Actions OIDC token acquisition and caching."""

from __future__ import annotations

import os
import time
from typing import Callable, Optional
from urllib.parse import urlencode

import requests


class OidcTokenError(RuntimeError):
    """Raised when a GitHub Actions OIDC token cannot be obtained."""


class GitHubOidcTokenProvider:
    """Fetches short-lived GitHub Actions OIDC JWTs for ULTRON API calls."""

    def __init__(
        self,
        audience: str = "ultron-cloud-worker",
        request_url: Optional[str] = None,
        request_token: Optional[str] = None,
        http_get: Callable[..., requests.Response] = requests.get,
        ttl_seconds: int = 180,
    ) -> None:
        self.audience = audience
        self.request_url = request_url if request_url is not None else os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")
        self.request_token = request_token if request_token is not None else os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "")
        self._http_get = http_get
        self._ttl_seconds = ttl_seconds
        self._cached_token: Optional[str] = None
        self._cached_at: float = 0.0

    def get_token(self, force_refresh: bool = False) -> str:
        """Return a cached or freshly minted GitHub Actions OIDC JWT."""
        now = time.monotonic()
        if (
            not force_refresh
            and self._cached_token
            and (now - self._cached_at) < self._ttl_seconds
        ):
            return self._cached_token

        if not self.request_url or not self.request_token:
            raise OidcTokenError(
                "Missing ACTIONS_ID_TOKEN_REQUEST_URL or ACTIONS_ID_TOKEN_REQUEST_TOKEN. "
                "Ensure GitHub Actions workflow permissions include 'id-token: write'."
            )

        separator = "&" if "?" in self.request_url else "?"
        url = f"{self.request_url}{separator}{urlencode({'audience': self.audience})}"

        try:
            response = self._http_get(
                url,
                headers={
                    "Authorization": f"bearer {self.request_token}",
                    "Accept": "application/json",
                },
                timeout=15,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise OidcTokenError(f"Failed to acquire GitHub OIDC token: {exc}") from exc

        token = payload.get("value")
        if not isinstance(token, str) or not token.strip():
            raise OidcTokenError("GitHub OIDC endpoint returned an empty token.")

        self._cached_token = token.strip()
        self._cached_at = now
        return self._cached_token
