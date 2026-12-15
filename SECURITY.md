# Security Policy

## Architecture Guarantees
1. This repository is designed to be **public** and must never contain secrets, tokens, private keys, or user data.
2. `workflow_dispatch` accepts only an opaque `job_id` input.
3. All communication with the ULTRON control plane is authenticated via GitHub Actions OIDC (`ACTIONS_ID_TOKEN_REQUEST_URL`) and verified against GitHub's JWKS, `repository`, `event_name == "workflow_dispatch"`, `ref`, `job_workflow_ref`, and `aud`.
4. The worker never receives Google OAuth refresh tokens or YouTube upload credentials; it receives only a short-lived `drive.file` access token and never publishes to YouTube.
5. Voice model downloads are verified against pinned SHA-256 checksums before execution.
