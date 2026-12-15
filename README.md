# ULTRON Cloud Production Worker

Public GitHub Actions worker repository for ULTRON Studio video rendering.

## Security Model
- **Public repository, zero secrets stored here**: No API keys, Google refresh tokens, YouTube credentials, or private scripts are stored in this repository or workflow inputs.
- **Opaque dispatch**: `workflow_dispatch` accepts only `job_id`.
- **GitHub OIDC authentication**: Every callback to the private ULTRON control plane uses a short-lived GitHub Actions OIDC JWT (`id-token: write`).
- **Short-lived Drive access token**: The worker requests a scoped `drive.file` access token from ULTRON only for the duration of the job and uploads finished artifacts directly to the user's `ULTRON Studio` Google Drive folder.

## Required Repository Variables (GitHub Actions -> Settings -> Variables)
- `ULTRON_APP_URL`: Base URL of your ULTRON Vercel deployment (e.g. `https://your-ultron-app.vercel.app`)
- `ULTRON_WORKER_OIDC_AUDIENCE`: Expected OIDC audience (default: `ultron-cloud-worker`)

## Local Testing
```bash
python3 -m unittest discover -s tests
```
