# Medical Image Diagnosis and Anomaly Detection Platform — V2.0 to V3.0 Project Audit

> **RESEARCH PROTOTYPE DISCLAIMER:**
> This platform is an AI research and clinical decision-support prototype. It does not provide clinically confirmed diagnoses, replace qualified medical professionals, prescribe medication, or independently recommend surgery or procedures.

**Audit Date:** 2026-12-07  
**Auditor:** Senior AI/ML Systems Architect (Phase 0 Pre-Upgrade Audit)  
**Repository Root:** `d:\Medical Image Diagnosis and Anomaly Detection`  
**Baseline Test Run:** `python -m pytest tests/ -q` — **910 passed, 1 failed** (72 warnings, 155.07s); V2-specific suites (`tests/test_v2_*.py`): **150 passed, 0 failed**.

---

## 1. Existing Project Architecture & Directory Map

The repository currently contains **two coexisting generations** of the platform:

1. **V1 Legacy Stack (`medical_ai_engine/`, `api/`, `ui/`, `saved_models/`, `brain_ct/`, `brain_mri/`, `chest_xray/`, `histopathology/`, `retina/`, `skin/`, `ultrasound/`):**
   - Built around `MedicalAIEngine` (`medical_ai_engine/core/medical_ai_engine.py`), a 9-stage sequential pipeline (`PipelineStageFactory.create_default_pipeline()`), SQLite `DatabaseManager` (`medical_ai.db`), basic `ReportGenerator` / `ReportExporter`, FastAPI (`api/main.py`), and Gradio 6.22.0 UI (`app.py`, `ui/`).
2. **V2 Hardened Stack (`pipeline_v2/`, `training/v2_baseline/`, `evaluation/v2_phase6/`, `calibration/v2_phase7/`, `ood_detection/`, `anomaly_detection/`, `models/v2_*`, `data/manifests/`):**
   - Built around `V2InferencePipeline` (`pipeline_v2/inference_pipeline.py`), which executes ResNet-18 baseline models (`models/v2_baseline/`), Phase 7 temperature scaling / Retina F1 thresholds (`outputs/v2_phase7/`), Phase 8 OOD detectors and normal-reference anomaly scorers (`models/v2_ood/*.npz`), multi-stage quality gates (`pipeline_v2/quality_gates.py`), and JSONL privacy-preserving audit logging (`outputs/v2_phase9/audit/inference_audit.jsonl`).

### Project Directory Map

```text
.
├── app.py                              # Gradio 6.22.0 web dashboard entry point (port 7860)
├── requirements.txt                    # Incomplete dependency list (missing fastapi, gradio, reportlab, google-genai)
├── .env.example                        # Production env template (missing GEMINI_API_KEY, GEMINI_MODEL)
├── medical_ai.db                       # SQLite database (WAL mode)
├── api/                                # FastAPI REST API (V1 routes + mounts V2 router)
│   ├── main.py                         # App factory, lifespan, middleware, router registration
│   ├── settings.py                     # Env-based settings (AUTH_REQUIRED, CORS, rate limits, upload limits)
│   ├── dependencies.py                 # Singletons (V1 engine, DB) and constant-time verify_api_key
│   ├── middleware.py                   # SecurityHeaders, RequestTracing, RateLimiter, Timing/Logging
│   ├── schemas.py                      # Pydantic V2 schemas for V1 endpoints
│   └── routes/                         # /health, /predict, /batch-predict, /history, /reports, /benchmark
├── ui/                                 # Gradio frontend
│   ├── backend_bridge.py               # Glue layer (contains V1 run_prediction & unused V2 run_v2_hardened_prediction)
│   ├── ui_configuration.py             # Modality maps, labels, risk colors
│   ├── theme.py                        # Custom dark medical CSS theme
│   └── components/                     # home_dashboard, prediction_tab, demo_mode, history_tab, benchmark_tab, about_tab
├── pipeline_v2/                        # V2.0 Phase 9 Hardened Inference Pipeline
│   ├── config.py                       # Canonical 7 modality settings, checkpoints, disclaimers
│   ├── schemas.py                      # StructuredInferenceResponse, QualityGateState, QualityGateResult
│   ├── validator.py                    # InputValidator (bytes/path/PIL, size<=20MB, dim 16..10000, RGB)
│   ├── quality_gates.py                # 7-gate evaluator with abstention precedence
│   ├── audit_logger.py                 # Thread-safe JSONL logger (SHA-256 image hash, hashed patient ID)
│   ├── inference_pipeline.py           # V2InferencePipeline (10-stage inference + calibration + OOD + anomaly)
│   └── api_router.py                   # /api/v2/{health,capabilities,predict,audit}
├── medical_ai_engine/                  # V1 Modular Engine (Core, Adapters, Explainability, Anomaly, Benchmark, Reporting, DB)
├── training/v2_baseline/               # V2 ResNet-18 / EfficientNet-B0 training framework & transforms
├── evaluation/v2_phase6/               # Phase 6 evaluation, error analysis, CV gap analyzer
├── calibration/v2_phase7/              # Phase 7 temperature scaling, Retina F1 thresholds, offline Grad-CAM
├── ood_detection/                      # Phase 8 OOD scorers (MSP, Entropy, Energy, Mahalanobis, KNN) & ModalityAdapter
├── anomaly_detection/                  # Phase 8 ReferenceDistributionAnomalyScorer (normal-class Mahalanobis)
├── models/
│   ├── v2_baseline/                    # Trained ResNet-18 checkpoints for all 7 modalities
│   ├── v2_calibrated/                  # Copies of baseline weights + temperature.json files
│   └── v2_ood/                         # 21 fitted .npz files (knn, mahalanobis, normal_anomaly per modality)
├── data/manifests/splits/              # Reproducible split manifests (5 fixed splits + 2 5-fold CV manifests)
├── outputs/                            # Phase 5–9 JSON/CSV/PNG/MD artifacts and audit logs
├── docs/                               # Module docs, API reference, deployment guide
└── tests/                              # 45 test modules (911 collected pytest items)
```

---

## 2. Important Source Files & Traced Workflows

### 2.1 Existing Prediction Workflow

- **V1 Path (`ui/components/prediction_tab.py` -> `ui/backend_bridge.py:run_prediction` -> `medical_ai_engine/core/medical_ai_engine.py` -> `api/routes/prediction.py`):**
  - `PipelineStageFactory.create_default_pipeline()` executes 9 stages:
    1. `InputValidationStage`
    2. `ImageQualityAssessmentStage` (simple resolution check: `<16px` -> `0.40`, else `0.95`)
    3. `ModalityClassificationStage` (auto-detects modality unless overridden)
    4. `RoutingStage`
    5. `AdapterPredictionStage` (loads legacy V1 `saved_models/<modality>/best_model.pt` adapters)
    6. `ConfidenceAssessmentStage`
    7. `ClinicalReportHookStage`
    8. `ResponsePreparationStage`
    9. `LoggingStage`
  - **Critical Finding:** Neither Grad-CAM nor Anomaly Detection stages are registered in `create_default_pipeline()`. Therefore `ctx.gradcam_result` is always `None` and `ctx.anomaly_result` is always `None`.

- **V2 Path (`pipeline_v2/inference_pipeline.py:V2InferencePipeline.predict` -> `pipeline_v2/api_router.py`):**
  - Validates image & explicit modality via `InputValidator` (disables cross-modality guessing; requires explicit modality).
  - Loads ResNet-18 V2 checkpoint via `ood_detection.modality_adapter.ModalityAdapter` (`224x224` RGB, ImageNet normalization).
  - Applies Phase 7 calibration: temperature scaling for 6 multiclass/binary modalities, or 8 independent sigmoids with F1-optimized per-label thresholds for Retina (`multilabel`).
  - Runs Phase 8 OOD scoring (`knn` default, plus `mahalanobis`, `msp`, `entropy`, `energy`) against frozen validation thresholds (`outputs/v2_phase8/thresholds/ood_thresholds.json`).
  - Runs Phase 8 within-distribution reference anomaly scoring (`ReferenceDistributionAnomalyScorer` loaded from `models/v2_ood/<modality>_normal_anomaly.npz`) against 90%-specificity validation thresholds.
  - Evaluates 7 quality gates (`QualityGateEvaluator`), abstaining on invalid input, unsupported modality, inference error, or OOD rejection, and flagging for review on anomaly deviation or missing calibration.
  - Logs SHA-256 image digest and hashed patient pseudonym to `outputs/v2_phase9/audit/inference_audit.jsonl`.

### 2.2 Existing Grad-CAM Workflow

- **V1 Subsystem (`medical_ai_engine/explainability/`):** Implements `ExplainabilityEngine`, `ExplainabilityPipeline`, `GradGAMEngine`, `TargetLayerManager`, `HeatmapGenerator`, and `OverlayGenerator`. However, **it is not wired into `PipelineStageFactory.create_default_pipeline()`**, so V1 `/predict` and Gradio UI always receive `gradcam_heatmap=None` and `gradcam.generated=False`.
- **UI Rendering Bug (`ui/components/prediction_tab.py` lines 486–503):**
  - When `heatmap_path` is `None`, `prediction_tab.py` sets `overlay_src = img_path` (showing the raw original image in the "GradCAM Overlay" panel) and prints the misleading message `"GradCAM visualization generated on prediction execution (displayed above)."` even when NO heatmap was generated.
  - There is no separate Heatmap panel (only Original + Overlay), no opacity slider, no zoom, and no Grad-CAM download button.
- **V2 Subsystem (`calibration/v2_phase7/gradcam.py`):** Implements `GradCAMEngine` targeting `model.backbone[-1]` (`layer4`, `(1, 512, 7, 7)`) for `V2BaselineModel` (ResNet-18) and supports both multiclass and multilabel (`generate_multilabel`). It successfully generated 85 offline PNGs in `outputs/v2_phase7/gradcam/`, **but it is completely disconnected from `pipeline_v2/inference_pipeline.py` and `/api/v2/predict`**.

### 2.3 Existing Anomaly & OOD Workflow

- **Why V1 Anomaly Outputs Were `0.0`:**
  - `medical_ai_engine/anomaly/anomaly_detection_engine.py` exists, **but is never invoked in `PipelineStageFactory.create_default_pipeline()`**, leaving `ctx.anomaly_result = None`.
  - Both `api/routes/prediction.py` (line 167: `float(anom_info.get("anomaly_score", 0.0))`) and `ui/backend_bridge.py` (line 117: `(ctx.anomaly_result or {}).get("anomaly_score", 0.0)`) **silently convert the missing `None` anomaly score into `0.0`** and display `"NORMAL IN-DISTRIBUTION SCAN (0.000)"`!
  - Furthermore, `prediction_tab.py` line 558 hardcodes `"Detection Method: Mahalanobis + Reconstruction Fusion"` even when no detector ran.
- **V2 Anomaly & OOD (`pipeline_v2` + `ood_detection` + `anomaly_detection`):**
  - Properly separates OOD detection (`OODScorer`) from within-distribution normal-reference deviation (`ReferenceDistributionAnomalyScorer`) and avoids silently converting missing scores to `0.0` (uses `None` and `"UNAVAILABLE"`).
  - **Remaining Gaps in V2:**
    - `pipeline_v2` does not assess image quality metrics (blur/Laplacian variance, contrast/dynamic range, exposure saturation, resolution adequacy) as a distinct signal.
    - Calibration temperature for `brain_ct` in `outputs/v2_phase7/calibration_parameters.json` is `0.445331` (`T < 1.0`), which sharpens logits (increases confidence) rather than softening overconfidence, and `V2InferencePipeline` sets `calibrated = True` unconditionally even if `clean_modality` is missing from `self._calibration_params` (defaulting `temperature_used = 1.0`).
    - Retina normal-reference anomaly separation is empirically weak (AUROC `0.5903`, sensitivity `26.1%` at 90% specificity) and needs explicit technical warning/abstention metadata rather than unflagged reliance.
    - Hardcoded `_anomaly_thresholds` dictionary in `pipeline_v2/inference_pipeline.py` (lines 95–103) instead of loading from a versioned JSON artifact with threshold provenance.

### 2.4 Existing Frontend/Backend Connections

- **Frontend -> Legacy V1 Wiring:**
  - `ui/components/prediction_tab.py` line 19 imports `run_prediction` (V1) instead of `run_v2_hardened_prediction` (V2).
  - `ui/components/demo_mode.py` line 151 calls `run_prediction` (V1) instead of V2.
  - `api/routes/prediction.py` (`/predict`, `/batch-predict`) calls V1 `MedicalAIEngine` instead of `V2InferencePipeline`.
- **Silent Broken Glue in `ui/backend_bridge.py`:**
  - `_store_to_db()` (line 149) calls `repo.save_prediction(ctx)`, which does not exist (`PredictionRepository` defines `save(record: PredictionRecord)`). Caught by `except Exception: pass`.
  - `generate_report()` (line 163) calls `gen.generate_from_dict(result)`, which does not exist (`ReportGenerator` defines `generate_report(...)`). Caught and falls back to `_build_fallback_report()`.
  - `get_prediction_history()` (line 282) calls `mgr.get_recent(limit=limit)`, which does not exist (`HistoryManager` defines `get_history(...)`), and field names in `history_tab.py` (`request_id`, `timestamp`, `predicted_class`, `confidence_score`, `total_ms`) mismatch `PredictionRecord` (`prediction_id`, `created_at`, `predicted_disease`, `confidence`, `processing_time_ms`). Caught and returns hardcoded `_sample_history()`.
  - `get_db_statistics()` (line 338) calls `stats.get_summary()`, which does not exist (`StatisticsEngine` defines `compute_statistics()`). Caught and returns hardcoded fake metrics (`total_predictions: 127`).
  - `get_benchmark_summary()` (line 360) calls `runner.get_summary()`, which does not exist (`BenchmarkRunner` has `run_all_modalities()` with synthetic data). Caught and returns hardcoded `_demo_benchmark()` with fake accuracies/models (`DenseNet-121`, `ViT-B/16`, etc.) instead of actual V2 evaluation results.
  - `export_report(..., fmt="pdf")` (line 213) passes a `dict` to `ReportExporter.export_pdf()`, which expects a `MedicalReportData` dataclass, causing an `AttributeError` and silently writing a `.md` file instead of a PDF!

### 2.5 Existing Report Generation Functionality

- `medical_ai_engine/reporting/report_generator.py` and `report_templates.py` provide a minimal single-layer template (`PatientInfo`, `ClinicalSummary`, `ClinicalRecommendation`, `ProcessingStats`) with hardcoded default architecture `"DenseNet-121"` and static boilerplate strings.
- `medical_ai_engine/reporting/report_exporter.py` attempts `import reportlab` (which is **not installed** in the environment) and falls back to `_generate_pure_python_pdf()`, a rudimentary single-page PDF-1.4 writer truncated at 50 lines (`text_lines[:50]`) with no page wrapping, no images/Grad-CAM embedding, no modality-specific sections, no educational layer, and no verified references.
- In `api/routes/reports.py` (lines 180–188), PDF export failure silently falls back to returning Markdown.

---

## 3. Verification of Specific V2.0 Checklist Items

| Checklist Item | Verified Status in Codebase |
| :--- | :--- |
| Frontend prediction interface still uses legacy V1 function | **CONFIRMED** — `ui/components/prediction_tab.py` and `ui/components/demo_mode.py` call `run_prediction` (V1). `run_v2_hardened_prediction` exists in `ui/backend_bridge.py` but is unused. |
| V2 inference pipeline as primary prediction route | **INCOMPLETE** — Mounted at `/api/v2/predict`, while primary `/predict` and UI still use V1 `MedicalAIEngine`. |
| Grad-CAM exists, but heatmaps not appearing in website | **CONFIRMED** — V1 default pipeline omits Grad-CAM stage (`gradcam_heatmap=None`), causing UI to render original image as overlay. V2 `calibration/v2_phase7/gradcam.py` is offline-only and not wired into `pipeline_v2`. |
| Brain CT single-class evaluation problem | **RESOLVED in V2, STILL BROKEN in V1** — V2 Phase 2–6 repaired labels (`normal` vs `hemorrhage`, 200 images, 5-fold CV mean F1 = `0.9449`). Legacy V1 `saved_models/brain_ct/` retains the broken single-class `"head_ct"` model. |
| Retina anomaly detection weak AUROC | **CONFIRMED** — Phase 8 within-distribution normal-reference anomaly AUROC for Retina is `0.5903` (26.1% sensitivity at 90% specificity). Requires explicit limitation/abstention handling. |
| Insufficient independent test samples on some models | **CONFIRMED** — Brain CT ($N=200$ total; 40/fold) and Ultrasound ($N=780$ total; 156/fold) use 5-fold CV (`fold_0` deployed) with no separate held-out external test set. Retina low-support labels (`hypertension` $N=24$, `pathological_myopia` $N=23$) have wide variance. |
| Authentication and API security | **PARTIALLY BROKEN** — `api/routes/*` enforces `verify_api_key`, constant-time comparison, security headers, rate limiting, and upload checks; **however**, `/api/v2/*` (`pipeline_v2/api_router.py`) has **zero authentication**, `RateLimiterMiddleware` does not apply the stricter `/predict` rate limit to `/api/v2/predict`, and `api/middleware.py` fails `test_01_security_headers_present` (`MedicalAI-Engine/1.0.0` vs `0.21.0`). |
| Ultrasound missing/invalid labels | **RESOLVED in V2** — `V2.0_LABEL_RECONSTRUCTION_REPORT.md` confirms 780 valid BUSI images (`benign`: 437, `malignant`: 210, `normal`: 133) with all 798 `*_mask*.png` files quarantined in `data/manifests/v2_quarantine.csv`. |
| Histopathology patient/slide-level leakage | **CONFIRMED LIMITATION** — LC25000 (25,000 768x768 tiles) has 0 path overlap across V2 splits, **but** source dataset lacks slide/patient IDs; tiles from ~50 WSIs per class create latent slide-level correlation across splits (documented in Phase 6 audit). |

---

## 4. Audit Summary Across the 12 Required Dimensions

1. **Existing Project Architecture:** Dual-stack (V1 `medical_ai_engine` + V2 `pipeline_v2`). V2 contains the scientifically validated models, splits, calibration, and OOD/anomaly artifacts; V1 owns the UI, FastAPI `/predict`, DB, and basic reporting.
2. **Existing Working Features:** V2 7-modality ResNet-18 inference, Phase 7 calibration/thresholds, Phase 8 OOD/anomaly scorers, V2 quality gates & JSONL audit logger, FastAPI V1 auth/rate-limiting/security headers, SQLite `DatabaseManager`/`QueryEngine`, and 150/150 V2 tests passing.
3. **Existing Incomplete Features:** V2 runtime Grad-CAM, V2 UI integration, V2 API auth, real PDF report generation with embedded visuals, modality-specific clinical report templates, Gemini AI explanation/report assistant, image quality metrics, and calibration reliability reporting in UI/API.
4. **Existing Bugs:**
   - `ui/backend_bridge.py`: 6 broken method/schema mismatches (`save_prediction`, `generate_from_dict`, `get_recent`, `get_summary`, `export_pdf` dict vs dataclass, DB-to-UI key mismatch) masked by `except Exception`.
   - `ui/components/prediction_tab.py`: Displays original image when `gradcam_heatmap` is `None` with false success text; hardcodes anomaly method string.
   - `api/routes/prediction.py` & `ui/backend_bridge.py`: Silently coerce missing `anomaly_score` (`None`) to `0.0`.
   - `api/middleware.py`: `Server` header mismatch (`1.0.0` vs `0.21.0`) breaking `test_api_security.py`.
   - `pipeline_v2/inference_pipeline.py`: Sets `calibrated = True` unconditionally in multiclass branch even if modality missing from `_calibration_params`; hardcodes `_anomaly_thresholds`.
   - `app.py`: Gradio 6.0 deprecation warning for `css` and `theme` passed to `gr.Blocks()` instead of `launch()`.
5. **Duplicate Implementations:** Two parallel inference engines (`medical_ai_engine` vs `pipeline_v2`), two sets of model checkpoints (`saved_models/` vs `models/v2_baseline/`), two Grad-CAM engines (`medical_ai_engine/explainability` vs `calibration/v2_phase7/gradcam.py`), two anomaly modules (`medical_ai_engine/anomaly` vs `anomaly_detection/` + `ood_detection/`).
6. **Broken Integrations:** UI -> V1 instead of V2; `/predict` -> V1 instead of V2; `backend_bridge` -> DB/Report/Benchmark; V2 `api_router` -> missing `verify_api_key`; `pipeline_v2` -> no Grad-CAM.
7. **Missing Dependencies:** `requirements.txt` omits `fastapi`, `uvicorn`, `gradio`, `pydantic`, `reportlab`, `google-genai`, `python-dotenv`, `python-multipart`. Environment check confirmed `reportlab=False`, `google.genai=False`.
8. **Model Availability:** All 7 V2 ResNet-18 checkpoints (`models/v2_baseline/`) and 21 OOD/anomaly `.npz` files (`models/v2_ood/`) are present and verified.
9. **Dataset Limitations:** Brain CT ($N=200$, CV Fold 0), Ultrasound ($N=780$, CV Fold 0), Histopathology (LC25000 lacks slide IDs), Retina (low support on hypertension/AMD/cataract/myopia, weak normal-reference anomaly AUROC `0.5903`), Skin (58.3:1 imbalance, melanoma test recall `0.5902`), Brain MRI (scanner domain shift Val->Test `-0.0463` F1).
10. **Existing Test Results:**
    - Full `tests/` run: **910 passed, 1 failed** (`tests/test_api_security.py::TestAPISecurity::test_01_security_headers_present`).
    - V2 test suites (`test_v2_*.py`): **150 passed, 0 failed**.
11. **Security Problems:**
    - `/api/v2/predict` and `/api/v2/audit` lack `verify_api_key` dependency.
    - `/api/v2/predict` bypasses `RateLimiterMiddleware`'s stricter `RATE_LIMIT_PREDICT_PER_MIN` check (`path.startswith("/predict")` only).
    - `.env.example` lacks `GEMINI_API_KEY` and `GEMINI_MODEL`.
    - `docs/PROJECT_REPORT.md` line 64 contains legacy unhedged claim *"for direct clinical use"*.
12. **Recommended V3.0 Upgrade Plan:** Execute Phases 1–9 sequentially while preserving all `models/v2_baseline/`, `models/v2_calibrated/`, `models/v2_ood/`, and `data/manifests/` artifacts unchanged.

---

## 5. V3.0 Phased Upgrade Plan

| Phase | Title | Core Deliverables |
| :---: | :--- | :--- |
| **1** | **Existing Integration Repairs** | Fix `api/middleware.py` server header test failure; attach `verify_api_key` & rate limiting to `/api/v2/*`; route primary `/predict` and `ui/backend_bridge.py` through `V2InferencePipeline`; fix DB, history, benchmark, and Gradio 6.0 `launch()` wiring; update `requirements.txt` & `.env.example`; fix unhedged claim in `docs/PROJECT_REPORT.md`. |
| **2** | **Grad-CAM V3.0** | Build unified `explainability/` module supporting V2 ResNet-18 & EfficientNet-B0 (`layer4` / `features[-1]`), multiclass & Retina multilabel, returning original, heatmap, and overlay PNGs with validation (no blank/fake heatmaps) + `/api/v2/gradcam` and UI side-by-side comparison, opacity slider, zoom, and download. |
| **3** | **Anomaly & OOD V3.0** | Separate Classification Confidence, Image Quality (blur/contrast/exposure/resolution), OOD Score, Reference Anomaly Score, Calibration Status, and Overall Technical Assessment; eliminate `0.0` silent defaults; add Retina anomaly reliability caveat; externalize threshold metadata JSON. |
| **4** | **Confidence & Reliability** | Fix `calibrated` flag check and inspect `brain_ct` temperature (`0.445` vs `1.0` safeguard/reporting); expose ECE, Brier, NLL, per-class metrics, reliability diagrams, and confusion matrices from Phase 6/7 artifacts; support honest abstention on low-confidence/OOD inputs. |
| **5** | **Gemini API Integration** | Install `google-genai`; create `gemini_assistant/` (`client.py`, `explanation_engine.py`, `report_generator.py`, `medical_knowledge.py`, `prompts.py`, `response_validator.py`) with timeout, retry, rate-limit handling, deterministic numeric-claim validator, zero PHI leakage, and graceful fallback when key/service is unavailable. |
| **6** | **Comprehensive Medical Reports & PDF** | Create `report_generation/` with Layer 1 (conventional modality-specific medical imaging report) + Layer 2 (AI-assisted medical explanation, verified WHO/NIH/peer-reviewed references, mandatory disclaimer) + ReportLab styled white/navy/teal PDF export embedding original + Grad-CAM images. |
| **7** | **Frontend V3.0 Redesign** | Upgrade `ui/` dashboard, prediction screen (V2 calibrated probs, quality, OOD, anomaly, gates), explainability screen (Original / Heatmap / Overlay / opacity / zoom / download), AI explanation & conventional report tabs, PDF download, and real SQLite history + real V2 benchmarks without exposing Gemini provider details. |
| **8** | **Testing & Validation** | Add comprehensive unit and integration tests for dataset/validation, V2 models, Grad-CAM across modalities, anomaly/OOD & missing scores, Gemini (mocked connection/timeout/malformed JSON/hallucinated numbers/fallback), reports/PDF/disclaimer, and UI/API end-to-end; run full suite. |
| **9** | **Documentation & Review Guide** | Author all 12 required documents under `docs/` (`V3_ARCHITECTURE.md`, `V3_IMPLEMENTATION_LOG.md`, `V3_GRADCAM.md`, `V3_ANOMALY_ASSESSMENT.md`, `V3_CONFIDENCE_CALIBRATION.md`, `V3_GEMINI_INTEGRATION.md`, `V3_MEDICAL_REPORTS.md`, `V3_API_DOCUMENTATION.md`, `V3_TEST_REPORT.md`, `V3_LIMITATIONS.md`, `V3_REVIEW_GUIDE.md`). |
