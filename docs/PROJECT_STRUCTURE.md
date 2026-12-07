# Project Structure — Medical Image Diagnosis and Anomaly Detection Platform (V3.0)

## 1. Repository Layout

```text
Medical Image Diagnosis and Anomaly Detection/
│
├── app.py                              # Gradio 6 web dashboard entry point (port 7860)
├── requirements.txt                    # Python dependencies
├── Makefile                            # Developer build, test, run, and Docker targets
├── .env.example                        # Environment configuration template (copy to .env)
├── .gitignore                          # Git ignore rules (caches, logs, .env)
├── README.md                           # Project overview, modalities, and quick start
│
├── api/                                # FastAPI REST API (port 8000)
│   ├── main.py                         # FastAPI app factory, lifespan, middleware, routers
│   ├── settings.py                     # Environment-based security, CORS, upload & rate limits
│   ├── dependencies.py                 # Auth (`verify_api_key`) & singleton providers
│   ├── middleware.py                   # Security headers, request tracing, rate limiting
│   ├── exceptions.py                   # Standardized JSON error handlers
│   ├── schemas.py                      # Pydantic V2 API schemas
│   └── routes/                         # /health, /predict, /batch-predict, /history, /benchmark, /reports
│
├── ui/                                 # Gradio frontend components & backend bridge
│   ├── backend_bridge.py               # Connects UI to V2/V3 pipeline, SQLite, reports & benchmarks
│   ├── ui_configuration.py             # UI constants, modality mappings, icons
│   ├── theme.py                        # Custom dark medical CSS theme
│   └── components/                     # home_dashboard, prediction_tab, demo_mode, history_tab, benchmark_tab, about_tab
│
├── pipeline_v2/                        # Core V2/V3 hardened inference pipeline
│   ├── config.py                       # Canonical 7 modality configs, checkpoints, disclaimers
│   ├── schemas.py                      # StructuredInferenceResponse, GradCAMOutput, QualityGateResult
│   ├── validator.py                    # Image & modality input validation/sanitization
│   ├── quality_gates.py                # Multi-stage quality gates & abstention policy
│   ├── inference_pipeline.py           # V2InferencePipeline (10-stage inference + Grad-CAM + assessment)
│   ├── audit_logger.py                 # Privacy-preserving SHA-256 JSONL audit logger
│   └── api_router.py                   # /api/v2/{health,capabilities,predict,gradcam,reliability,explain,report,audit}
│
├── explainability/                     # Grad-CAM V3.0 visual explainability engine
├── anomaly_detection/                  # Separated 6-dimension technical assessment + normal-reference Mahalanobis scorer
├── ood_detection/                      # OOD scorers (KNN, Mahalanobis, MSP, Entropy, Energy) & ModalityAdapter
├── calibration/                        # Phase 7 temperature scaling, Retina thresholds & V3 reliability summary
├── evaluation/                         # Phase 6 evaluation, error analysis & CV gap analyzers
├── gemini_assistant/                   # Optional internal Google Gemini SDK assistant + validator + deterministic fallback
├── report_generation/                  # Two-layer medical draft reports, disease highlighting & ReportLab PDF export
├── training/                           # V2 baseline ResNet-18 / EfficientNet-B0 training framework
│
├── medical_ai_engine/                  # V1 modular engine (retained for DB, legacy adapters & compatibility)
├── dataset_manager/                    # Dataset scanning, validation & statistics
├── metadata_manager/                   # Canonical V2 metadata & label reconstruction
├── preprocessing/                      # Modality-specific image preprocessing pipelines
├── augmentation/                       # Albumentations-based augmentation policies
├── eda/                                # Exploratory data analysis & visualizations
│
├── brain_ct/, brain_mri/, chest_xray/, # Legacy modality modules & predictors
├── histopathology/, retina/, skin/,    # (retained for existing test coverage)
├── ultrasound/, modality_classifier/
│
├── configs/                            # YAML & JSON configs (`v3_anomaly_thresholds.json`, `v2_baseline/*.yaml`)
├── datasets/                           # Raw medical imaging datasets (7 modalities)
├── data/manifests/                     # Reproducible V2 split manifests & quarantine CSVs
├── models/                             # Trained V2 ResNet-18 checkpoints (`v2_baseline/`, `v2_calibrated/`, `v2_ood/*.npz`)
├── saved_models/                       # Legacy V1 saved models
├── outputs/                            # Phase 5–9 evaluation metrics, calibration params, OOD thresholds, audit logs
├── logs/                               # Runtime logs (gitignored)
│
├── scripts/
│   ├── train_all_modalities.py         # Master V2 training orchestrator
│   ├── v2_pipeline/                    # V2 audit & phase runner scripts (`run_v2_*.py`, `v2_audit_*.py`)
│   └── legacy_v1/                      # Archived V1 CLI `run_*.py` and `predict_*.py` scripts
│
├── tests/                              # Full pytest test suite (V1, V2, API, Security, UI, V3)
├── docs/                               # V3.0 technical docs, cleanup audit, and `v2_reports/`
└── deployment/ & docker/               # Dockerfiles, docker-compose, Kubernetes templates, launch scripts
```

---

## 2. Key Entry Points & Storage Locations

- **Gradio Web Dashboard:** `python app.py` (`http://127.0.0.1:7860`)
- **FastAPI REST API:** `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`
- **Datasets:** `datasets/` (raw images) and `data/manifests/splits/` (canonical train/val/test/fold CSVs)
- **Trained Models:** `models/v2_baseline/` (ResNet-18 weights), `models/v2_ood/` (21 `.npz` OOD & anomaly detectors)
- **Generated Reports & Visuals:** `outputs/reports/` (PDF/JSON/MD exports) and `outputs/v3_gradcam/` (Original/Heatmap/Overlay/Comparison PNGs)
- **SQLite History DB:** `medical_ai.db`
- **Tests:** `python -m pytest tests/ -q`
- **Training & Evaluation:** `python scripts/train_all_modalities.py` and `python scripts/v2_pipeline/run_v2_phase6.py`
