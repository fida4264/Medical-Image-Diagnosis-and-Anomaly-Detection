# V3.0 Test & Validation Report

**Execution Date:** 2026-12-07  
**Command:** `python -m pytest tests/ -q`  
**Result:** **952 passed, 0 failed** (69 warnings, 148.54s)

---

## 1. Baseline Comparison

| Stage | Command | Passed | Failed | Notes |
|---|---|---:|---:|---|
| Phase 0 (V2.0 Baseline) | `python -m pytest tests/ -q` | 910 | 1 | Pre-existing `test_api_security.py::test_01_security_headers_present` (`Server` header mismatch) |
| Phase 8 (V3.0 Final) | `python -m pytest tests/ -q` | **952** | **0** | Fixed baseline failure + 41 new V3 tests across 5 new test suites |

---

## 2. V3.0 Test Suites Added & Verified

| Test Suite | Tests | Scope Verified |
|---|---:|---|
| `tests/test_v3_gradcam.py` | 11 | All 7 real trained ResNet-18 models, EfficientNet-B0, 1-ch/4-ch inputs, unsupported MLP graceful `available=False`, PNG dimension/variance validation, `/api/v2/gradcam` & `/api/v2/gradcam/{id}/{kind}`, dynamic opacity reblending |
| `tests/test_v3_anomaly_assessment.py` | 7 | External threshold provenance (`configs/v3_anomaly_thresholds.json`), Retina weak detector flag, image quality separation (sharp vs uniform blur), missing scores never coerced to `0.0`, Brain CT sharpened temperature caution, `V2InferencePipeline` & `/api/v2/predict` |
| `tests/test_v3_confidence_reliability.py` | 7 | Class mapping consistency, all 7 checkpoint forward passes, ECE/Brier/NLL/diagram/confusion matrix summaries, Brain CT `T < 1.0` runtime clamping (`sharpening_prevented=True`), low-confidence `<0.50` review flag, `GET /api/v2/reliability` |
| `tests/test_v3_gemini_assistant.py` | 7 | Missing API key deterministic fallback, mocked valid JSON response, malformed JSON fallback, prohibited prescribing/fake URL sanitization, fabricated numeric score rejection, 429 rate-limit retry & API key redaction, verified reference registry |
| `tests/test_v3_reports.py` | 9 | All 7 modality templates, missing patient/exam fields marked `"Not supplied"`, abstained report + embedded Original/Grad-CAM PNGs in ReportLab PDF, mandatory disclaimer verification, `POST /api/v2/explain`, `POST /api/v2/report`, `GET /api/v2/report/{id}/pdf` |

---

## 3. Existing Suites Verified (All Passing)

- `tests/test_api.py` (15/15 passed — now routing `/predict` & `/batch-predict` through `V2InferencePipeline`)
- `tests/test_api_security.py` (10/10 passed)
- `tests/test_ui.py` (6/6 passed)
- `tests/test_v2_baseline.py` (18/18), `tests/test_v2_label_reconstruction.py` (18/18), `tests/test_v2_phase6.py` (8/8), `tests/test_v2_phase7.py` (15/15), `tests/test_v2_phase8.py` (23/23), `tests/test_v2_phase9.py` (68/68).
