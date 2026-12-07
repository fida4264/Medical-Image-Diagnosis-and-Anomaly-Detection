# V3.0 Comprehensive Medical Report Generation (`report_generation/`)

## 1. Two-Layer Report Architecture

1. **Layer 1: Conventional Medical Imaging Report (`report_builder.py`, `templates.py`):**
   - Report ID, Request ID, UTC timestamp, `AI-GENERATED DRAFT (UNCONFIRMED)` status.
   - Patient & examination details (explicitly `"Not supplied"` if omitted; never fabricated).
   - Modality-specific templates for all 7 modalities (including Ultrasound's explicit still-image vs. dynamic cine video limitation).
   - Separated Image Quality, OOD, Anomaly, Calibration, Findings, Impression for Qualified Professional Review, Limitations, and Specialist Recommendations.
2. **Layer 2: AI-Assisted Medical Explanation & Disease Education (`gemini_assistant/`):**
   - 10 validated educational sections + curated **Verified Medical References** (`medical_knowledge.py`: WHO, NIH/NCI/NINDS/NEI, NHS).

## 2. Styled PDF Export (`pdf_exporter.py`)

Uses ReportLab to render a clean white/navy/teal PDF featuring:
- Top draft warning banner and Report ID header
- Page numbers on every page
- Structured metadata & observation tables
- Embedded Original Image and Grad-CAM Overlay PNGs (when available)
- Mandatory non-diagnostic disclaimer box
- Zero fabricated hospital names, doctor names, signatures, or clinical measurements.
