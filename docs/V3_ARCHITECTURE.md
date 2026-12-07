# V3.0 System Architecture — Medical Image Diagnosis & Anomaly Detection Platform

> **RESEARCH PROTOTYPE NOTICE:** This platform is an investigational AI research and clinical decision-support prototype. It is not cleared for direct clinical diagnosis or treatment decisions.

## 1. High-Level Architecture

V3.0 upgrades the dual-stack V1/V2 repository by unifying all web UI (`app.py`, `ui/`) and REST API (`api/`, `pipeline_v2/`) prediction flows onto the hardened `V2InferencePipeline` (`pipeline_v2/inference_pipeline.py`), while adding:

- **`explainability/`**: Real-time Grad-CAM V3.0 engine (`GradCAMV3Engine`) generating validated Original, Heatmap, Overlay, and Comparison PNGs.
- **`anomaly_detection/assessment_v3.py`**: Separated 6-dimension technical assessment (Classification Confidence, Image Quality, OOD Score, Reference Anomaly Score, Calibration Status, Overall Technical Assessment).
- **`calibration/reliability_summary.py`**: Exposes ECE, Brier, NLL, MCE, per-class metrics, reliability diagrams, and confusion matrices, plus runtime temperature clamping (`T >= 1.0`) to prevent artificial confidence sharpening.
- **`gemini_assistant/`**: Internal backend AI assistance layer using the official `google-genai` SDK with strict prompt guardrails, response validation, timeout/retry, and deterministic fallback.
- **`report_generation/`**: Two-layer conventional + AI-assisted medical draft reports for all 7 modalities and styled ReportLab PDF export.

## 2. End-to-End Inference Flow

```text
Image Upload (UI / FastAPI)
  ├── InputValidator (format, size <= 20MB, dim 16..10000, RGB)
  ├── ImageQualityResult (resolution, Laplacian sharpness, contrast, clipping)
  ├── ModalityAdapter (ResNet-18, 224x224 ImageNet normalization)
  ├── Calibration (T >= 1.0 temperature scaling or Retina 8-head sigmoid thresholds)
  ├── OODScorer (KNN / Mahalanobis / MSP / Entropy / Energy vs validation TPR95)
  ├── ReferenceDistributionAnomalyScorer (normal-class Mahalanobis vs 90% spec)
  ├── QualityGateEvaluator (7+ gates; abstention on invalid/OOD/error; flag on low conf/anomaly)
  ├── GradCAMV3Engine (layer4 spatial attribution + validation)
  ├── AuditLogger (SHA-256 image digest + hashed patient pseudonym -> JSONL)
  ├── MedicalExplanationEngine (internal Gemini SDK + validator + deterministic fallback)
  └── V3ReportBuilder + ReportLab PDF Exporter
```
