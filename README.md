<div align="center">

# 🏥 Medical Image Diagnosis & Anomaly Detection Platform (V3.0)

### Multi-Modality Deep Learning Research & Decision-Support Prototype

[![Version](https://img.shields.io/badge/version-3.0.0-blue.svg)](docs/V3_ARCHITECTURE.md)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green.svg)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](deployment/Dockerfile)
[![Modules](https://img.shields.io/badge/modules-23%2F23-brightgreen.svg)](PROJECT_STATE.md)

**B.Tech Final Year Project — Medical AI Research Platform**

[📖 Documentation](docs/) · [🔬 Paper Assets](paper/) · [📐 Diagrams](diagrams/) · [🚀 Quick Start](#-quick-start) · [🔌 API Reference](docs/API_REFERENCE.md)

</div>

---

## 🔬 Overview

The **Medical Image Diagnosis & Anomaly Detection Platform (V3.0)** is an investigational research and clinical decision-support prototype unifying seven medical imaging modalities under a calibrated, quality-gated deep learning pipeline. It delivers:

- 🧠 **Calibrated Modality-Specific Classification** across 7 imaging modalities (ResNet-18 V2/V3 checkpoints)
- 🗺️ **Grad-CAM V3.0 Visual Explanations** — validated Original, Heatmap, Overlay & Comparison PNGs with opacity control
- 🛡️ **Separated Technical Assessment** — independent Image Quality, OOD Detection (`knn`/`mahalanobis`/`msp`/`entropy`/`energy`), and Within-Distribution Reference Anomaly Scoring
- 💡 **Medical AI Explanation** — optional internal Google Gemini SDK integration with deterministic fallback (no provider details exposed in UI)
- 📄 **Two-Layer Medical Draft Reports & Styled PDFs** — conventional modality-specific imaging drafts + verified references (WHO, NIH, NHS)
- 🌐 **Authenticated FastAPI REST API** (`/predict`, `/api/v2/*`) & **Gradio 6 Web Dashboard** (Dark/Light themes with `localStorage` persistence, centered responsive layout, and reduced-motion-aware opening animations)

> ⚕️ **Research Prototype Disclaimer**: This platform is an AI research and decision-support prototype only. It is NOT cleared for direct clinical diagnosis, does not replace qualified medical professionals, and does not prescribe medication or recommend surgery.

---

## 🎯 Supported Modalities (Verified V2/V3 Models)

| # | Modality | Task | Classes |
|---|---|---|---|
| 1 | 🧠 Brain MRI | Multiclass (4) | `glioma`, `meningioma`, `no_tumor`, `pituitary` |
| 2 | 🧠 Brain CT | Binary (2, 5-Fold CV) | `normal`, `hemorrhage` |
| 3 | 🫁 Chest X-Ray | Multiclass (4) | `covid`, `lung_opacity`, `normal`, `viral_pneumonia` |
| 4 | 🔬 Histopathology | Multiclass (5) | `colon_adenocarcinoma`, `colon_normal`, `lung_adenocarcinoma`, `lung_normal`, `lung_squamous_cell_carcinoma` |
| 5 | 👁️ Retina | Multi-Label (8) | `normal`, `diabetic_retinopathy`, `glaucoma`, `cataract`, `amd`, `hypertension`, `pathological_myopia`, `other_abnormality` |
| 6 | 🩺 Skin Lesion | Multiclass (7) | `melanocytic_nevus`, `melanoma`, `benign_keratosis`, `basal_cell_carcinoma`, `actinic_keratosis`, `vascular_lesion`, `dermatofibroma` |
| 7 | 📡 Ultrasound | Multiclass (3, 5-Fold CV) | `benign`, `malignant`, `normal` |

**V3.0 Documentation:** [Audit](docs/V3_PROJECT_AUDIT.md) · [Architecture](docs/V3_ARCHITECTURE.md) · [Grad-CAM](docs/V3_GRADCAM.md) · [Anomaly/OOD](docs/V3_ANOMALY_ASSESSMENT.md) · [Calibration](docs/V3_CONFIDENCE_CALIBRATION.md) · [Gemini](docs/V3_GEMINI_INTEGRATION.md) · [Reports](docs/V3_MEDICAL_REPORTS.md) · [API](docs/V3_API_DOCUMENTATION.md) · [Limitations](docs/V3_LIMITATIONS.md) · [Review Guide](docs/V3_REVIEW_GUIDE.md)

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│              Presentation Layer                              │
│   Gradio Web Dashboard (port 7860) │ FastAPI REST (port 8000)│
├─────────────────────────────────────────────────────────────┤
│              Orchestration Layer                             │
│              MedicalAIEngine — 8-Stage Pipeline              │
├──────────────┬─────────────────────┬────────────────────────┤
│  Prediction  │   Explainability    │   Anomaly Detection    │
│  (7 CNNs)    │   (GradCAM Engine)  │   (OOD Engine)         │
├──────────────┴─────────────────────┴────────────────────────┤
│              Persistence & Reporting Layer                   │
│         SQLite Database │ Medical Report Generator           │
└─────────────────────────────────────────────────────────────┘
```

**Full diagrams:** [diagrams/system_architecture.md](diagrams/system_architecture.md)

---

## 🚀 Quick Start

### Option 1: One-Command Launch (Windows)

```bat
run.bat
```

### Option 2: One-Command Launch (Linux / macOS)

```bash
chmod +x run.sh && ./run.sh
```

### Option 3: Docker (Recommended for Production)

```bash
# Configure environment
cp .env.example .env

# Launch production stack
docker compose --profile production up --build -d
```

| Service | URL |
|---|---|
| 💻 Web Dashboard | http://localhost:7860 |
| 🔌 REST API | http://localhost:8000 |
| 📚 API Docs (Swagger) | http://localhost:8000/docs |

---

## 🔌 API Usage

```bash
# Analyze a medical image
curl -X POST http://localhost:8000/predict \
  -H "X-API-Key: YOUR_API_KEY" \
  -F "file=@brain_mri.jpg" \
  -F "modality=brain_mri" \
  -F "patient_id=PAT-001"
```

**Response:**
```json
{
  "predicted_class": "Glioma",
  "confidence_score": 0.9412,
  "risk_level": "LOW",
  "anomaly_score": 0.124,
  "gradcam_heatmap_b64": "data:image/png;base64,...",
  "processing_time_ms": 127.4
}
```

Full API reference: [docs/API_REFERENCE.md](docs/API_REFERENCE.md)

---

## 📁 Repository Structure

```
Medical Image Diagnosis and Anomaly Detection/
├── api/                    # FastAPI REST API (Module 21)
│   ├── main.py             # ASGI app + middleware
│   ├── routes/             # Endpoint handlers
│   ├── schemas.py          # Pydantic models
│   └── middleware.py       # Security, tracing, rate limiting
├── core/                   # AI Engine (Modules 1–20)
│   ├── engine.py           # MedicalAIEngine orchestrator
│   ├── models/             # 7 modality specialist CNNs
│   ├── xai/                # GradCAM explainability
│   ├── anomaly/            # OOD detection engine
│   └── report_generator.py # PDF/MD/JSON medical reports
├── deployment/             # Docker & Kubernetes (Module 22)
│   ├── Dockerfile          # Multi-stage build
│   ├── docker-compose.yml  # Production orchestration
│   └── kubernetes/         # K8s manifests
├── docs/                   # Documentation (Module 23)
│   ├── USER_MANUAL.md
│   ├── DEVELOPER_MANUAL.md
│   ├── TECHNICAL_DOCUMENTATION.md
│   ├── API_REFERENCE.md
│   └── PROJECT_REPORT.md
├── paper/                  # IEEE Paper Assets (Module 23)
│   ├── ABSTRACT.md
│   ├── PROBLEM_STATEMENT.md
│   ├── LITERATURE_REVIEW.md
│   ├── PROPOSED_METHODOLOGY.md
│   ├── RESULTS_AND_DISCUSSION.md
│   └── REFERENCES_TEMPLATE.md
├── diagrams/               # Architecture Diagrams (Module 23)
│   ├── system_architecture.md
│   ├── prediction_pipeline.md
│   ├── api_and_db_architecture.md
│   └── workflows_and_flowcharts.md
├── app.py                  # Gradio web dashboard
├── config.py               # Configuration management
├── requirements.txt        # Python dependencies
├── Makefile                # Developer commands
├── run.bat                 # Windows quick-launch
├── run.sh                  # Linux/macOS quick-launch
└── PROJECT_STATE.md        # Module completion tracker
```

---

## 🧪 Development

```bash
# Install in development mode
pip install -r requirements.txt

# Run all tests
make test

# Run benchmark
make benchmark

# Start development servers
make dev
```

---

## 📊 Module Completion Status

| Module | Name | Status |
|---|---|---|
| 1–5 | Core Engine & AI Models | ✅ Complete |
| 6–12 | Preprocessing & Modality Models | ✅ Complete |
| 13–14 | GradCAM Explainability | ✅ Complete |
| 15–16 | OOD Anomaly Detection | ✅ Complete |
| 17–18 | Database & Report Generation | ✅ Complete |
| 19–20 | Gradio Web Dashboard | ✅ Complete |
| 21 | FastAPI REST API | ✅ Complete |
| 22 | Docker & Deployment | ✅ Complete |
| 23 | Documentation & Research Assets | ✅ Complete |

**Current Version:** `v0.22.1.0` — All 23 modules complete ✅

---

## 📚 Documentation Index

| Document | Description |
|---|---|
| [User Manual](docs/USER_MANUAL.md) | End-user guide for the platform |
| [Developer Manual](docs/DEVELOPER_MANUAL.md) | Architecture and developer guide |
| [Project Structure](docs/PROJECT_STRUCTURE.md) | Clean V3.0 directory layout, run/test/train entrypoints |
| [Project Cleanup Audit](docs/PROJECT_CLEANUP_AUDIT.md) | V3.0 repository cleanup & organization audit |
| [Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md) | System specs and API reference |
| [API Reference](docs/API_REFERENCE.md) | Full endpoint documentation |
| [Project Report](docs/PROJECT_REPORT.md) | FYP academic submission report |
| [Abstract](paper/ABSTRACT.md) | IEEE paper abstract |
| [Methodology](paper/PROPOSED_METHODOLOGY.md) | Technical methodology document |
| [Literature Review](paper/LITERATURE_REVIEW.md) | Related work survey |
| [System Diagrams](diagrams/system_architecture.md) | Architecture Mermaid diagrams |

---

## 🛡️ Security

This project follows responsible security practices. See [SECURITY.md](SECURITY.md) for the vulnerability reporting policy.

**Production security features:**
- API key authentication (timing-safe comparison)
- Security headers (HSTS, CSP, X-Frame-Options)
- Rate limiting per endpoint
- Non-root container execution
- Read-only container filesystem
- All capabilities dropped

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

---

## 🤝 Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting a pull request.

---

<div align="center">

**Built with ❤️ for clinical AI research**

*Medical Image Diagnosis and Anomaly Detection Platform — v0.22.1.0*

</div>
