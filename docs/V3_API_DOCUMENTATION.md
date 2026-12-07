# V3.0 REST API Documentation

All prediction, explainability, reliability, report, and audit endpoints enforce `verify_api_key` (`X-API-Key` header or `api_key` query param when `AUTH_REQUIRED=true`), security headers, request tracing (`X-Request-ID`), and per-IP rate limiting.

## Key Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health`, `/health/liveness`, `/health/readiness` | API, engine, and SQLite readiness telemetry |
| `GET` | `/api/v2/health` | V2/V3 checkpoint availability across all 7 modalities |
| `GET` | `/api/v2/capabilities` | Supported modalities, classes, OOD methods, quality gate states |
| `POST` | `/predict` | Legacy-compatible endpoint now routed through `V2InferencePipeline` |
| `POST` | `/api/v2/predict` | Full V3.0 inference (classification, calibration, quality, OOD, anomaly, Grad-CAM) |
| `POST` | `/api/v2/gradcam` | Dedicated Grad-CAM V3.0 generation (`original`, `heatmap`, `overlay`, `comparison`) |
| `GET` | `/api/v2/gradcam/{request_id}/{kind}` | Download Grad-CAM PNG artifact (`original`, `heatmap`, `overlay`, `comparison`) |
| `GET` | `/api/v2/reliability` | Phase 6/7 calibration (ECE, Brier, NLL) & evaluation metrics |
| `POST` | `/api/v2/explain` | Medical AI Explanation (validated Gemini or deterministic fallback) |
| `POST` | `/api/v2/report` | Two-layer medical draft report generation + PDF export |
| `GET` | `/api/v2/report/{report_id}/pdf` | Download generated styled PDF report |
| `GET` | `/api/v2/audit` | De-identified JSONL inference audit records |
| `GET` | `/history`, `/benchmark` | SQLite prediction history and real V2 benchmark metrics |
