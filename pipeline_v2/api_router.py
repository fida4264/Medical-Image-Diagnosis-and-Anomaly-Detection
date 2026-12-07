"""
pipeline_v2/api_router.py
=========================
FastAPI routes for Phase 9 V2 Hardened Inference Pipeline.
Exposes endpoints for:
- GET  /api/v2/health        : Health, ready status, checkpoint availability
- GET  /api/v2/capabilities  : Modality configurations, classes, and frozen thresholds
- POST /api/v2/predict       : Hardened single-image inference with quality gates
- GET  /api/v2/audit         : Privacy-conscious provenance and audit log retrieval
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse

from api.dependencies import verify_api_key
from api.settings import settings
from pipeline_v2.config import (
    LEGAL_LIMITATIONS_NOTICE,
    MODALITY_SETTINGS,
    PIPELINE_VERSION,
    ROOT,
    SUPPORTED_MODALITIES,
)
from pipeline_v2.inference_pipeline import get_pipeline_v2
from pipeline_v2.schemas import GradCAMOutput, QualityGateState, StructuredInferenceResponse

router = APIRouter(prefix="/api/v2", tags=["V2 Hardened Pipeline"])


@router.get("/health", summary="Pipeline Health & Readiness")
async def get_health(
    _auth: Optional[str] = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Returns pipeline readiness and checkpoint health across all 7 modalities."""
    pipeline = get_pipeline_v2()
    modality_health = {}
    all_ready = True

    for mod in SUPPORTED_MODALITIES:
        cfg = MODALITY_SETTINGS[mod]
        ckpt_exists = cfg["checkpoint"].exists()
        if not ckpt_exists:
            all_ready = False
        modality_health[mod] = {
            "task": cfg["task"],
            "classes": cfg["classes"],
            "checkpoint_available": ckpt_exists,
            "status": "READY" if ckpt_exists else "MISSING_CHECKPOINT",
        }

    return {
        "status": "HEALTHY" if all_ready else "DEGRADED",
        "pipeline_version": PIPELINE_VERSION,
        "ready": all_ready,
        "modalities": modality_health,
        "disclaimer": LEGAL_LIMITATIONS_NOTICE,
    }


@router.get("/capabilities", summary="Pipeline Capabilities & Frozen Thresholds")
async def get_capabilities() -> Dict[str, Any]:
    """Returns supported modalities, class maps, calibration info, and frozen OOD thresholds."""
    pipeline = get_pipeline_v2()
    return {
        "pipeline_version": PIPELINE_VERSION,
        "supported_modalities": SUPPORTED_MODALITIES,
        "modality_settings": {
            m: {
                "display_name": c["display_name"],
                "task": c["task"],
                "num_classes": c["num_classes"],
                "classes": c["classes"],
                "normal_reference": c["normal_class"],
                "cv_limitation": c.get("cv_limitation"),
            }
            for m, c in MODALITY_SETTINGS.items()
        },
        "supported_ood_methods": ["knn", "mahalanobis", "msp", "entropy", "energy"],
        "primary_ood_method": pipeline.primary_ood_method,
        "quality_gate_states": [s.value for s in QualityGateState],
        "disclaimer": LEGAL_LIMITATIONS_NOTICE,
    }


@router.post(
    "/predict",
    response_model=StructuredInferenceResponse,
    summary="Hardened Inference with Quality Gates",
)
async def predict_image(
    file: UploadFile = File(..., description="Medical imaging scan file"),
    modality: str = Form(..., description="Target imaging modality (one of 7 supported)"),
    patient_id: Optional[str] = Form(None, description="Optional patient pseudonym for audit tracking"),
    ood_method: Optional[str] = Form("knn", description="OOD detection method override (default: knn)"),
    include_gradcam: bool = Form(True, description="Generate V3.0 Grad-CAM explainability artifacts"),
    gradcam_alpha: float = Form(0.45, description="Grad-CAM overlay opacity (0.05-0.95)"),
    _auth: Optional[str] = Depends(verify_api_key),
) -> StructuredInferenceResponse:
    """
    Executes the Phase 9 hardened inference pipeline:
    1. Multi-stage input validation & sanitization
    2. Modality configuration verification
    3. Baseline ResNet-18 forward pass
    4. Phase 7 calibration (or Retina per-label thresholding)
    5. Phase 8 OOD scoring against frozen validation threshold
    6. Phase 8 normal reference anomaly scoring
    7. Multi-stage quality-gate decision (accepts, flags, or abstains)
    8. Privacy-conscious audit logging
    """
    pipeline = get_pipeline_v2()

    # Read uploaded bytes
    try:
        raw_bytes = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read file payload: {e}",
        )

    if len(raw_bytes) > settings.MAX_UPLOAD_SIZE_BYTES:
        max_mb = settings.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum allowed size of {max_mb:.1f} MB.",
        )

    # Execute pipeline
    response = pipeline.predict(
        image_input=raw_bytes,
        modality=modality,
        patient_id=patient_id,
        ood_method_override=ood_method,
        include_gradcam=include_gradcam,
        gradcam_alpha=gradcam_alpha,
    )

    return response


@router.post(
    "/gradcam",
    response_model=GradCAMOutput,
    summary="Generate V3.0 Grad-CAM Explainability Visualizations",
)
async def generate_gradcam(
    file: UploadFile = File(..., description="Medical imaging scan file"),
    modality: str = Form(..., description="Target imaging modality (one of 7 supported)"),
    target_class_idx: Optional[int] = Form(None, description="Optional target class index"),
    alpha: float = Form(0.45, description="Overlay opacity in [0.05, 0.95]"),
    _auth: Optional[str] = Depends(verify_api_key),
) -> GradCAMOutput:
    """Dedicated Grad-CAM endpoint generating original, heatmap, overlay, and comparison PNGs."""
    pipeline = get_pipeline_v2()
    try:
        raw_bytes = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read file payload: {e}",
        )
    if len(raw_bytes) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 20 MB limit.")

    resp = pipeline.predict(
        image_input=raw_bytes,
        modality=modality,
        include_gradcam=True,
        gradcam_target_class=target_class_idx,
        gradcam_alpha=alpha,
    )
    if resp.gradcam is None:
        return GradCAMOutput(
            available=False,
            unavailable_reason="; ".join(resp.rejection_or_review_reasons) or "Grad-CAM unavailable.",
            explanation="Grad-CAM could not be generated for this input.",
        )
    return resp.gradcam


@router.get(
    "/gradcam/{request_id}/{kind}",
    summary="Download Grad-CAM Image Artifact",
)
async def download_gradcam_artifact(
    request_id: str,
    kind: str,
    _auth: Optional[str] = Depends(verify_api_key),
):
    """Download original, heatmap, overlay, or comparison PNG for a request ID."""
    allowed_kinds = {"original", "heatmap", "overlay", "comparison"}
    kind_clean = kind.lower().strip()
    if kind_clean not in allowed_kinds:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid kind '{kind}'. Must be one of {sorted(allowed_kinds)}.",
        )
    safe_req = "".join(ch for ch in request_id if ch.isalnum() or ch in ("-", "_"))
    img_path = ROOT / "outputs" / "v3_gradcam" / safe_req / f"{kind_clean}.png"
    if not img_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Grad-CAM artifact '{kind_clean}' not found for request '{safe_req}'.",
        )
    return FileResponse(path=str(img_path), filename=f"gradcam_{safe_req[:8]}_{kind_clean}.png", media_type="image/png")


@router.get("/audit", summary="Recent Privacy-Preserved Audit Records")
async def get_audit_records(
    limit: int = 50,
    _auth: Optional[str] = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Retrieves recent inference audit records without raw pixel data or PHI."""
    pipeline = get_pipeline_v2()
    records = pipeline.audit_logger.get_recent_records(limit=limit)
    return {
        "pipeline_version": PIPELINE_VERSION,
        "record_count": len(records),
        "records": records,
    }


@router.get("/reliability", summary="Model Calibration & Reliability Metrics")
async def get_reliability_metrics(
    modality: Optional[str] = None,
    _auth: Optional[str] = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Returns Phase 6/7 calibration metrics (ECE, Brier, NLL), confusion matrix paths, and limitations."""
    from calibration.reliability_summary import get_full_reliability_report
    if modality and modality.lower().strip() not in SUPPORTED_MODALITIES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY if hasattr(status, "HTTP_422_UNPROCESSABLE_ENTITY") else 422,
            detail=f"Unsupported modality '{modality}'.",
        )
    mod_clean = modality.lower().strip() if modality else None
    return get_full_reliability_report(modality=mod_clean)


@router.post("/explain", summary="Generate Medical AI Explanation")
async def explain_prediction(
    payload: Dict[str, Any],
    _auth: Optional[str] = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Generate validated educational explanation from structured prediction output."""
    from gemini_assistant.explanation_engine import MedicalExplanationEngine
    tech = payload.get("technical_assessment") or {}
    facts = tech.get("gemini_structured_input") or payload
    engine = MedicalExplanationEngine()
    return engine.explain(facts)


@router.post("/report", summary="Generate Two-Layer Comprehensive Medical Draft Report")
async def create_v3_report(
    payload: Dict[str, Any],
    _auth: Optional[str] = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Build two-layer conventional + AI-assisted report and export downloadable PDF."""
    from report_generation.pdf_exporter import export_v3_report_pdf
    from report_generation.report_builder import V3ReportBuilder

    prediction_payload = payload.get("prediction", payload)
    patient_info = payload.get("patient_info")
    exam_info = payload.get("exam_info")

    builder = V3ReportBuilder()
    report = builder.build_report(
        prediction_payload=prediction_payload,
        patient_info=patient_info,
        exam_info=exam_info,
    )
    pdf_path = ROOT / "outputs" / "reports" / f"{report['report_id']}.pdf"
    export_v3_report_pdf(report, pdf_path)
    report["pdf_download_url"] = f"/api/v2/report/{report['report_id']}/pdf"
    return report


@router.get("/report/{report_id}/pdf", summary="Download Generated V3 PDF Report")
async def download_v3_report_pdf(
    report_id: str,
    _auth: Optional[str] = Depends(verify_api_key),
):
    """Download generated V3.0 styled PDF report."""
    safe_id = "".join(ch for ch in report_id if ch.isalnum() or ch in ("-", "_"))
    pdf_path = ROOT / "outputs" / "reports" / f"{safe_id}.pdf"
    if not pdf_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report PDF '{safe_id}' not found.",
        )
    return FileResponse(path=str(pdf_path), filename=f"{safe_id}.pdf", media_type="application/pdf")
