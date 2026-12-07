"""
anomaly_detection/assessment_v3.py
==================================
V3.0 Separated Technical Assessment & Image Quality Framework.

Strictly separates six independent signals (never combined into a single
arbitrary score):
  A. Classification confidence
  B. Image quality
  C. Out-of-distribution (OOD) score
  D. Within-distribution reference anomaly score
  E. Calibration status
  F. Overall technical assessment status

Never silently converts a missing score into 0.0.
Never labels algorithmic outputs as a patient's confirmed clinical disease risk.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
ANOMALY_THRESHOLDS_CONFIG_PATH = ROOT / "configs" / "v3_anomaly_thresholds.json"

VALID_OVERALL_CATEGORIES = (
    "Reliable technical assessment",
    "Uncertain assessment",
    "Image quality concern",
    "Out-of-distribution input",
    "Potential anomaly detected",
    "Analysis unavailable",
)


def load_anomaly_threshold_provenance(
    config_path: Path = ANOMALY_THRESHOLDS_CONFIG_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Load validated anomaly thresholds and empirical reliability provenance."""
    if not config_path.exists():
        logger.warning(f"Anomaly threshold config missing at {config_path}")
        return {}
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("modalities", {})
    except Exception as exc:
        logger.warning(f"Failed to load anomaly threshold config: {exc}")
        return {}


@dataclass
class ImageQualityResult:
    """Objective technical image quality metrics (distinct from ML confidence or OOD)."""
    status: str  # "ADEQUATE", "SUBOPTIMAL_QUALITY", "POOR_QUALITY", "UNAVAILABLE"
    width: Optional[int] = None
    height: Optional[int] = None
    sharpness_laplacian: Optional[float] = None
    contrast_std: Optional[float] = None
    mean_brightness: Optional[float] = None
    clipped_fraction: Optional[float] = None
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def assess_image_quality(image: Optional[Image.Image]) -> ImageQualityResult:
    """
    Evaluate technical image quality (resolution, sharpness, contrast, clipping).
    Does NOT alter model weights or predict pathology.
    """
    if image is None:
        return ImageQualityResult(status="UNAVAILABLE", issues=["No image provided."])

    try:
        rgb = image.convert("RGB")
        w, h = rgb.size
        gray = np.asarray(rgb.convert("L"), dtype=np.float32)

        # Laplacian variance for sharpness/blur estimation
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        contrast_std = float(gray.std())
        mean_bright = float(gray.mean())
        clipped = float(np.mean((gray <= 1.0) | (gray >= 254.0)))

        issues: List[str] = []
        severe = False

        if min(w, h) < 64:
            issues.append(f"Very low spatial resolution ({w}x{h} px < 64 px minimum recommended).")
            severe = True
        elif min(w, h) < 128:
            issues.append(f"Low spatial resolution ({w}x{h} px < 128 px recommended).")

        if contrast_std < 5.0:
            issues.append(f"Nearly uniform/flat intensity (contrast std={contrast_std:.2f}).")
            severe = True
        elif contrast_std < 15.0:
            issues.append(f"Low contrast dynamic range (std={contrast_std:.2f}).")

        if lap_var < 5.0:
            issues.append(f"Severe blur or flat texture (Laplacian variance={lap_var:.2f}).")
            severe = True
        elif lap_var < 20.0:
            issues.append(f"Moderate blur / soft focus (Laplacian variance={lap_var:.2f}).")

        if clipped > 0.85:
            issues.append(f"Extreme intensity clipping ({clipped * 100:.1f}% saturated pixels).")
            severe = True
        elif clipped > 0.65:
            issues.append(f"High intensity clipping ({clipped * 100:.1f}% extreme dark/bright pixels).")

        if severe:
            status = "POOR_QUALITY"
        elif issues:
            status = "SUBOPTIMAL_QUALITY"
        else:
            status = "ADEQUATE"

        return ImageQualityResult(
            status=status,
            width=w,
            height=h,
            sharpness_laplacian=round(lap_var, 2),
            contrast_std=round(contrast_std, 2),
            mean_brightness=round(mean_bright, 2),
            clipped_fraction=round(clipped, 4),
            issues=issues,
        )
    except Exception as exc:
        logger.warning(f"Image quality check failed: {exc}")
        return ImageQualityResult(
            status="UNAVAILABLE",
            issues=[f"Image quality calculation failed: {exc}"],
        )


def compute_predictive_entropy(probs: Optional[Dict[str, float]], task: str = "multiclass") -> Optional[float]:
    """Compute Shannon entropy (or mean binary entropy for multilabel) from probabilities."""
    if not probs:
        return None
    p = np.clip(np.asarray(list(probs.values()), dtype=np.float64), 1e-12, 1.0 - 1e-12)
    if task == "multilabel":
        ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
        return round(float(np.mean(ent)), 4)
    p = p / np.sum(p)
    ent = -np.sum(p * np.log(p))
    return round(float(ent), 4)


def build_technical_assessment(
    modality: str,
    task: str,
    predicted_class: Optional[str],
    raw_top_score: Optional[float],
    calibrated_top_score: Optional[float],
    calibrated_probs: Optional[Dict[str, float]],
    calibration_applied: bool,
    temperature: Optional[float],
    image_quality: ImageQualityResult,
    ood_method: str,
    ood_score: Optional[float],
    ood_threshold: Optional[float],
    ood_status: str,
    anomaly_method: Optional[str],
    anomaly_score: Optional[float],
    anomaly_threshold: Optional[float],
    anomaly_status: str,
    anomaly_provenance: Optional[Dict[str, Any]] = None,
    is_abstained: bool = False,
    gradcam_available: bool = False,
    limitations: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Assemble the separated 6-dimension technical assessment and structured payload.
    """
    entropy = compute_predictive_entropy(calibrated_probs, task=task)
    anom_prov = anomaly_provenance or {}
    anom_reliable = bool(anom_prov.get("reliable_detector", anomaly_score is not None))

    # A. Classification confidence
    if is_abstained or calibrated_top_score is None:
        conf_level = "ABSTAINED_OR_UNAVAILABLE"
    elif calibrated_top_score >= 0.85:
        conf_level = "HIGH_NUMERICAL_CONFIDENCE"
    elif calibrated_top_score >= 0.65:
        conf_level = "MODERATE_NUMERICAL_CONFIDENCE"
    else:
        conf_level = "LOW_NUMERICAL_CONFIDENCE"

    classification_confidence = {
        "raw_top_score": round(float(raw_top_score), 4) if raw_top_score is not None else None,
        "calibrated_top_score": round(float(calibrated_top_score), 4) if calibrated_top_score is not None else None,
        "predictive_entropy": entropy,
        "confidence_level": conf_level,
        "distinction_note": "Numerical prediction confidence reflects model softmax/sigmoid output, not clinical diagnostic certainty.",
    }

    # B. Image quality
    image_quality_dict = image_quality.to_dict()

    # C. Out-of-distribution score
    ood_assessment = {
        "method": ood_method,
        "score": round(float(ood_score), 4) if ood_score is not None else None,
        "threshold": round(float(ood_threshold), 4) if ood_threshold is not None else None,
        "threshold_strategy": "validation_tpr95",
        "status": ood_status,
        "score_orientation": "higher_is_more_ood",
    }

    # D. Reference anomaly score
    anomaly_assessment = {
        "method": anomaly_method if anomaly_score is not None else None,
        "score": round(float(anomaly_score), 4) if anomaly_score is not None else None,
        "threshold": round(float(anomaly_threshold), 4) if anomaly_threshold is not None else None,
        "threshold_strategy": "validation_90pct_specificity",
        "status": anomaly_status,
        "reference_class": anom_prov.get("reference_class"),
        "empirical_auroc": anom_prov.get("empirical_auroc"),
        "empirical_sensitivity_at_90_spec": anom_prov.get("empirical_sensitivity_at_90_spec"),
        "reliable_detector": anom_reliable,
        "caveat": anom_prov.get("caveat"),
        "score_orientation": "higher_is_more_anomalous",
    }

    # E. Calibration status
    caution_note = None
    if task == "multilabel":
        cal_status = "CALIBRATED_PER_LABEL_THRESHOLDS" if calibration_applied else "UNAVAILABLE"
    elif not calibration_applied:
        cal_status = "UNCALIBRATED_OR_MISSING"
        caution_note = "Validation calibration parameters unavailable for this modality; unscaled logits used."
    elif temperature is not None and temperature < 1.0:
        cal_status = "CALIBRATED_SHARPENED_CAUTION"
        caution_note = (
            f"Validation temperature T={temperature:.4f} < 1.0 sharpens probabilities relative to raw softmax; "
            "interpret high confidence cautiously (e.g. small validation cohort)."
        )
    else:
        cal_status = "CALIBRATED_TEMPERATURE_SCALING"

    calibration_status = {
        "status": cal_status,
        "calibrated": calibration_applied,
        "method": "per_label_f1_thresholding" if task == "multilabel" else "temperature_scaling",
        "temperature": round(float(temperature), 6) if (temperature is not None and task != "multilabel") else None,
        "caution_note": caution_note,
    }

    # F. Overall technical assessment category (transparent validated rule priority)
    reasons: List[str] = []
    if is_abstained and ood_status != "POTENTIALLY_OOD":
        overall_category = "Analysis unavailable"
        reasons.append("Pipeline abstained due to validation or inference unavailability.")
    elif ood_status == "POTENTIALLY_OOD":
        overall_category = "Out-of-distribution input"
        reasons.append(f"OOD score ({ood_score}) exceeds validation threshold ({ood_threshold}).")
    elif image_quality.status == "POOR_QUALITY":
        overall_category = "Image quality concern"
        reasons.extend(image_quality.issues)
    elif anomaly_status == "POTENTIAL_ABNORMALITY":
        overall_category = "Potential anomaly detected"
        reasons.append(
            f"Reference anomaly score ({anomaly_score}) exceeds validation normal-reference threshold ({anomaly_threshold})."
        )
        if not anom_reliable:
            reasons.append("Note: anomaly detector has weak empirical sensitivity for this modality.")
    elif (
        image_quality.status == "SUBOPTIMAL_QUALITY"
        or not calibration_applied
        or (calibrated_top_score is not None and calibrated_top_score < 0.65)
        or (not anom_reliable and anomaly_score is not None)
    ):
        overall_category = "Uncertain assessment"
        if image_quality.status == "SUBOPTIMAL_QUALITY":
            reasons.extend(image_quality.issues)
        if not calibration_applied:
            reasons.append("Calibration parameters missing.")
        if calibrated_top_score is not None and calibrated_top_score < 0.65:
            reasons.append(f"Low calibrated prediction confidence ({calibrated_top_score:.2f} < 0.65).")
        if not anom_reliable and anomaly_score is not None:
            reasons.append("Within-distribution anomaly detector has limited empirical sensitivity for this modality.")
    else:
        overall_category = "Reliable technical assessment"
        reasons.append("Input quality adequate, within-distribution OOD check passed, and calibrated output available.")

    # Structured payload for downstream reporting and AI explanation engine
    known_limitations = list(limitations or [])
    if anom_prov.get("caveat"):
        known_limitations.append(anom_prov["caveat"])
    if caution_note:
        known_limitations.append(caution_note)

    return {
        "classification_confidence": classification_confidence,
        "image_quality": image_quality_dict,
        "ood_assessment": ood_assessment,
        "anomaly_assessment": anomaly_assessment,
        "calibration_status": calibration_status,
        "overall_assessment": {
            "category": overall_category,
            "reasons": reasons,
            "is_clinical_diagnosis": False,
        },
        "gemini_structured_input": {
            "modality": modality,
            "task": task,
            "predicted_class": predicted_class if not is_abstained else "ABSTAINED (UNAVAILABLE)",
            "raw_prediction_score": round(float(raw_top_score), 4) if raw_top_score is not None else "UNAVAILABLE",
            "calibrated_probability": round(float(calibrated_top_score), 4) if (not is_abstained and calibrated_top_score is not None) else "UNAVAILABLE",
            "calibration_status": cal_status,
            "image_quality_result": image_quality_dict,
            "anomaly_score": round(float(anomaly_score), 4) if anomaly_score is not None else "UNAVAILABLE",
            "anomaly_method": anomaly_method if anomaly_score is not None else "UNAVAILABLE",
            "anomaly_threshold": round(float(anomaly_threshold), 4) if anomaly_threshold is not None else "UNAVAILABLE",
            "ood_score": round(float(ood_score), 4) if ood_score is not None else "UNAVAILABLE",
            "ood_method": ood_method,
            "ood_threshold": round(float(ood_threshold), 4) if ood_threshold is not None else "UNAVAILABLE",
            "ood_status": ood_status,
            "anomaly_status": anomaly_status,
            "overall_assessment_category": overall_category,
            "gradcam_available": gradcam_available,
            "known_limitations": known_limitations,
        },
    }
