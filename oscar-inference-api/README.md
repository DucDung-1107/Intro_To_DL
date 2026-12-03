# OSCAR inference service

This is the real inference service for the frozen validation-selected `gated`
checkpoint. It accepts one processed row for each modality and validates the
exact training feature schema before inference.

Run locally from the repository root:

```powershell
$env:OSCAR_ROOT = (Get-Location).Path
python -m uvicorn app:app --app-dir oscar-inference-api --port 8123
```

The service exposes `GET /health`, `GET /schema/{clinical|mrna|mirna|cnv}` and
`POST /predict` (multipart fields: `clinical`, `mrna`, `mirna`, `cnv`).

Artifacts and processed feature schemas are deliberately mounted from the
repository; they are not copied into the image by default because the RSF
artifact is large and deployment storage has to be provisioned explicitly.
