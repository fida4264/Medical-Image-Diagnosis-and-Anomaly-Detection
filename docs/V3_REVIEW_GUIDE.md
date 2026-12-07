# V3.0 Project Review & Demonstration Guide

## 1. Key Modules & Entry Points

- **Gradio Web Dashboard:** `app.py` -> `ui/backend_bridge.py` -> `ui/components/` (`prediction_tab.py`, `demo_mode.py`, `home_dashboard.py`, `history_tab.py`, `benchmark_tab.py`, `about_tab.py`).
- **FastAPI REST API:** `api/main.py` -> `api/routes/` + `pipeline_v2/api_router.py`.
- **Hardened Inference Engine:** `pipeline_v2/inference_pipeline.py` (`V2InferencePipeline.predict`), `pipeline_v2/quality_gates.py` (`QualityGateEvaluator`).
- **Grad-CAM V3.0:** `explainability/gradcam_v3.py` (`GradCAMV3Engine.generate_for_image`).
- **Separated Anomaly/OOD/Quality:** `anomaly_detection/assessment_v3.py` (`assess_image_quality`, `build_technical_assessment`), `configs/v3_anomaly_thresholds.json`.
- **Confidence & Calibration:** `calibration/reliability_summary.py`, `outputs/v2_phase7/calibration_parameters.json`, `outputs/v2_phase7/retina_thresholds.json`.
- **Internal AI Assistance:** `gemini_assistant/` (`client.py`, `prompts.py`, `medical_knowledge.py`, `response_validator.py`, `explanation_engine.py`, `report_generator.py`).
- **Two-Layer Reports & PDF:** `report_generation/` (`templates.py`, `report_builder.py`, `pdf_exporter.py`).

## 2. How to Run Locally

1. **Install dependencies:** `pip install -r requirements.txt`
2. **Configure environment (optional for AI prose):** Copy `.env.example` to `.env` and optionally set `GEMINI_API_KEY` and `API_KEYS`. (The platform works fully offline with deterministic fallback if `GEMINI_API_KEY` is blank.)
3. **Launch Gradio Web Dashboard:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:7860`.
4. **Launch FastAPI REST API:**
   ```bash
   python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
   Swagger docs (when `ENABLE_DOCS=true`): `http://127.0.0.1:8000/docs`.

## 3. Academic Demonstration Workflow

1. **Overview & Global Benchmark Tabs:** Show real V2 ResNet-18 evaluation metrics across all 7 modalities (`8,860` evaluated scans) and live SQLite telemetry.
2. **Diagnostic Analysis Tab:**
   - Upload a scan (or use **Automated Demo** tab) and select modality (e.g. `Brain MRI` or `Chest X-Ray`).
   - Optionally enter Patient ID / Clinical Indication / Exam Date.
   - Click **Run Complete Diagnostic Analysis**.
   - **Primary Diagnosis:** Point out calibrated probability, distinction from clinical certainty, Image Quality, OOD status, Anomaly status, Calibration status, and Overall Technical Assessment.
   - **Explainability (GradCAM):** Show `ORIGINAL MEDICAL IMAGE | GRAD-CAM HEATMAP | IMAGE + HEATMAP OVERLAY`, adjust the **Overlay Opacity** slider, and click **Download Grad-CAM Comparison**.
   - **Anomaly & Risk Assessment:** Highlight separated OOD vs within-distribution reference anomaly scores (and `UNAVAILABLE` handling when missing—never `0.0`).
   - **Medical AI Explanation:** Show plain-language condition education, precautions, and verified WHO/NIH/NHS references.
   - **Medical Report:** Show Layer 1 + Layer 2 + Mandatory Disclaimer and click **Export PDF** to download the styled ReportLab PDF.
3. **OOD / Abstention Demo:** Upload a non-medical or blank image to demonstrate `REJECTED_OOD` / `POOR_QUALITY` abstention.
