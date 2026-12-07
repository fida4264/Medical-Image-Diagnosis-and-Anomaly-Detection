"""
api/routes/prediction.py — Module 21: Production REST API
Prediction endpoints with strict file upload security and input validation.
"""

from __future__ import annotations

import os
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from PIL import Image, ImageOps

from api.dependencies import get_engine, verify_api_key
from api.exceptions import (
    FileTooLargeException,
    InvalidImageException,
    PredictionFailedException,
    UnsupportedModalityException,
)
from api.schemas import (
    AnomalyResultSchema,
    BatchPredictionResponse,
    ExecutionTimingsSchema,
    GradCAMMetadata,
    PredictionResponse,
    TopPredictionItem,
)
from api.settings import settings
from medical_ai_engine import MedicalAIEngine
from pipeline_v2.inference_pipeline import get_pipeline_v2
from pipeline_v2.schemas import StructuredInferenceResponse

router = APIRouter(prefix="", tags=["Prediction Engine"])

SUPPORTED_MODALITIES = {
    "brain_mri", "chest_xray", "brain_ct",
    "histopathology", "retina", "skin", "ultrasound"
}


def _validate_and_sanitize_image_file(file: UploadFile) -> str:
    """
    Strict multi-stage security validation for uploaded medical scans:
      1. Filename & extension check
      2. MIME type whitelist verification
      3. File size limit enforcement (max 20MB)
      4. PIL image header decoding & corruption check
    """
    if not file.filename:
        raise InvalidImageException("Uploaded file name is missing.")

    # 1. Extension Check
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise InvalidImageException(
            f"File extension '{ext}' is unallowed. Allowed extensions: {', '.join(sorted(settings.ALLOWED_EXTENSIONS))}"
        )

    # 2. Content Read & Size Check
    contents = file.file.read()
    file_size = len(contents)
    if file_size == 0:
        raise InvalidImageException("Uploaded medical scan file is 0 bytes (empty).")

    if file_size > settings.MAX_UPLOAD_SIZE_BYTES:
        max_mb = settings.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
        raise FileTooLargeException(max_mb=max_mb)

    # 3. MIME Type Check
    content_type = (file.content_type or "").lower()
    if content_type and content_type not in settings.ALLOWED_MIME_TYPES and content_type != "application/octet-stream":
        raise InvalidImageException(
            f"MIME type '{content_type}' is unallowed. Allowed image formats: PNG, JPEG, BMP, TIFF, DICOM."
        )

    # 4. Save & PIL Decoding Check
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        with Image.open(tmp_path) as img:
            img.verify()  # Header verification
        with Image.open(tmp_path) as img2:
            img2.load()    # Pixel decoding check
    except Exception as exc:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise InvalidImageException(
            f"File header or pixel data is corrupted and cannot be decoded: {exc}"
        ) from exc

    return tmp_path


def _detect_modality_advisory(image_path: str) -> str:
    """Best-effort advisory modality detection when legacy /predict omits modality."""
    try:
        from modality_classifier.inference.predict_modality import ModalityPredictor
        predictor = ModalityPredictor()
        with Image.open(image_path) as img:
            res = predictor.predict(img.convert("RGB"))
        detected = str(res.get("predicted_modality", "")).lower().strip()
        if detected in SUPPORTED_MODALITIES:
            return detected
    except Exception:
        pass
    raise UnsupportedModalityException(
        "missing (please specify one of: " + ", ".join(sorted(SUPPORTED_MODALITIES)) + ")"
    )


def _build_prediction_response_from_v2(
    v2_resp: StructuredInferenceResponse,
    patient_id: Optional[str] = None,
    routing_mode: str = "explicit",
    total_ms: float = 0.0,
) -> PredictionResponse:
    """Convert a V2 StructuredInferenceResponse into legacy PredictionResponse schema."""
    probs = v2_resp.calibrated_probabilities or {}
    sorted_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_items = [
        TopPredictionItem(disease=str(cls_name), confidence=float(prob))
        for cls_name, prob in sorted_probs[:5]
    ]

    conf_score = float(v2_resp.confidence_score) if v2_resp.confidence_score is not None else 0.0
    if v2_resp.is_abstained:
        predicted_cls = f"ABSTAINED ({v2_resp.prediction_status.value})"
        reliability = "LOW"
        req_review = True
    else:
        predicted_cls = v2_resp.predicted_class or "unknown"
        if conf_score >= 0.85 and v2_resp.prediction_status.value == "ACCEPTED_FOR_MODEL_OUTPUT":
            reliability = "HIGH"
            req_review = False
        elif conf_score >= 0.65:
            reliability = "MODERATE"
            req_review = True
        else:
            reliability = "LOW"
            req_review = True

    is_ood = v2_resp.ood_status == "POTENTIALLY_OOD"
    is_anom_dev = v2_resp.anomaly_status == "POTENTIAL_ABNORMALITY"
    is_anomaly = bool(is_ood or is_anom_dev)

    if is_ood:
        anomaly_status = "OUT_OF_DISTRIBUTION"
        risk_level = "CRITICAL"
    elif is_anom_dev:
        anomaly_status = "POTENTIAL_ABNORMALITY"
        risk_level = "HIGH"
    elif v2_resp.anomaly_score is None:
        anomaly_status = "UNAVAILABLE"
        risk_level = "HIGH" if req_review else "LOW"
    else:
        anomaly_status = "NORMAL_REFERENCE_ALIGNED"
        risk_level = "LOW" if reliability == "HIGH" and not req_review else (
            "MODERATE" if reliability == "MODERATE" else "HIGH"
        )

    anom_score_val = (
        round(float(v2_resp.anomaly_score), 4)
        if v2_resp.anomaly_score is not None
        else None
    )
    anom_thresh_val = (
        round(float(v2_resp.anomaly_threshold), 4)
        if v2_resp.anomaly_threshold is not None
        else None
    )

    reasons = "; ".join(v2_resp.rejection_or_review_reasons or [])
    note = (
        f"V2 Hardened Pipeline ({v2_resp.pipeline_version}) — Status: {v2_resp.prediction_status.value}. "
        f"OOD: {v2_resp.ood_status}; Anomaly: {v2_resp.anomaly_status}."
    )
    if reasons:
        note += f" Notes: {reasons}"

    return PredictionResponse(
        request_id=v2_resp.request_id,
        patient_id=str(patient_id or "PT-ANON-001"),
        modality=v2_resp.modality,
        modality_confidence=1.0 if routing_mode == "explicit" else 0.8,
        routing_mode=routing_mode,
        predicted_class=predicted_cls,
        confidence_score=round(conf_score, 4),
        reliability=reliability,
        requires_review=req_review,
        risk_level=risk_level,
        primary_diagnosis=predicted_cls,
        clinical_note=note,
        differential_diagnoses=[item.disease for item in top_items[1:4]],
        top_predictions=top_items,
        gradcam=GradCAMMetadata(
            generated=bool(v2_resp.gradcam and v2_resp.gradcam.available),
            heatmap_path=v2_resp.gradcam.overlay_path if (v2_resp.gradcam and v2_resp.gradcam.available) else None,
            target_layer=v2_resp.gradcam.target_layer if v2_resp.gradcam else None,
        ),
        anomaly=AnomalyResultSchema(
            anomaly_score=round(anom_score_val, 4),
            anomaly_threshold=round(anom_thresh_val, 4),
            is_anomaly=is_anomaly,
            anomaly_status=anomaly_status,
        ),
        timings=ExecutionTimingsSchema(
            total_execution_ms=round(total_ms, 2),
        ),
        created_at=v2_resp.inference_timestamp,
    )


def _store_record_in_db(resp: PredictionResponse) -> None:
    """Best-effort database storage in Module 19 repository."""
    try:
        from medical_ai_engine.database.database_manager import DatabaseManager
        from medical_ai_engine.database.prediction_repository import PredictionRecord, PredictionRepository
        db = DatabaseManager()
        repo = PredictionRepository(db)
        record = PredictionRecord(
            prediction_id=resp.request_id,
            patient_id=resp.patient_id,
            case_id=f"CASE-{resp.request_id[:8]}",
            modality=resp.modality,
            predicted_disease=resp.predicted_class,
            confidence=resp.confidence_score,
            explainability_summary=f"GradCAM layer {resp.gradcam.target_layer or 'default'}",
            heatmap_path=resp.gradcam.heatmap_path or "",
            anomaly_status=resp.anomaly.anomaly_status,
            risk_level=resp.risk_level,
            risk_score=resp.anomaly.anomaly_score,
            recommended_action="CLINICAL_REVIEW" if resp.requires_review else "ROUTINE_FOLLOW_UP",
            report_path="",
            processing_time_ms=resp.timings.total_execution_ms,
        )
        repo.save(record)
    except Exception:
        pass


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Run Diagnostic Analysis on a Medical Image",
    description=(
        "Upload a medical scan image to run automated modality classification, "
        "disease diagnosis, GradCAM visual explainability, and out-of-distribution "
        "anomaly detection."
    ),
)
async def predict_single(
    file: UploadFile = File(..., description="Medical image file (PNG, JPG, BMP, TIFF)"),
    modality: Optional[str] = Form(None, description="Optional target modality override"),
    patient_id: Optional[str] = Form(None, description="Optional patient / case identifier"),
    engine: MedicalAIEngine = Depends(get_engine),
    _auth: Optional[str] = Depends(verify_api_key),
) -> PredictionResponse:
    if modality and modality.lower() not in SUPPORTED_MODALITIES and modality != "Auto Detect":
        raise UnsupportedModalityException(modality)

    tmp_path = _validate_and_sanitize_image_file(file)

    try:
        t0 = time.perf_counter()
        if not modality or modality == "Auto Detect":
            target_modality = _detect_modality_advisory(tmp_path)
            routing_mode = "auto_detected_advisory"
        else:
            target_modality = modality.lower()
            routing_mode = "explicit"

        pipeline = get_pipeline_v2()
        v2_resp = pipeline.predict(
            image_input=tmp_path,
            modality=target_modality,
            patient_id=patient_id,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        resp = _build_prediction_response_from_v2(
            v2_resp,
            patient_id=patient_id,
            routing_mode=routing_mode,
            total_ms=total_ms,
        )
        _store_record_in_db(resp)
        return resp
    except (InvalidImageException, FileTooLargeException, UnsupportedModalityException, PredictionFailedException):
        raise
    except Exception as exc:
        raise PredictionFailedException(str(exc)) from exc
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


@router.post(
    "/batch-predict",
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Run Batch Diagnostic Analysis on Multiple Images",
    description=(
        "Upload multiple medical scans to execute automated diagnosis, "
        "explainability, and anomaly detection across all images."
    ),
)
async def predict_batch(
    files: List[UploadFile] = File(..., description="List of medical scan images"),
    modality: Optional[str] = Form(None, description="Optional modality override for all images"),
    engine: MedicalAIEngine = Depends(get_engine),
    _auth: Optional[str] = Depends(verify_api_key),
) -> BatchPredictionResponse:
    if not files:
        raise InvalidImageException("At least one image file must be uploaded for batch prediction.")

    if modality and modality.lower() not in SUPPORTED_MODALITIES and modality != "Auto Detect":
        raise UnsupportedModalityException(modality)

    start_batch = time.perf_counter()
    results: List[PredictionResponse] = []
    errors: List[Dict[str, Any]] = []
    override = None if (not modality or modality == "Auto Detect") else modality.lower()

    pipeline = get_pipeline_v2()
    for f in files:
        tmp_path = None
        try:
            t_item = time.perf_counter()
            tmp_path = _validate_and_sanitize_image_file(f)
            if override is None:
                target_modality = _detect_modality_advisory(tmp_path)
                routing_mode = "auto_detected_advisory"
            else:
                target_modality = override
                routing_mode = "explicit"

            v2_resp = pipeline.predict(
                image_input=tmp_path,
                modality=target_modality,
            )
            item_ms = (time.perf_counter() - t_item) * 1000.0
            resp = _build_prediction_response_from_v2(
                v2_resp,
                routing_mode=routing_mode,
                total_ms=item_ms,
            )
            _store_record_in_db(resp)
            results.append(resp)
        except Exception as exc:
            errors.append({"filename": f.filename, "error": str(exc)})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    total_ms = (time.perf_counter() - start_batch) * 1000.0

    return BatchPredictionResponse(
        total_images=len(files),
        successful=len(results),
        failed=len(errors),
        total_ms=round(total_ms, 2),
        results=results,
        errors=errors,
    )
