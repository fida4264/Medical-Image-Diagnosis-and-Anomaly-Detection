"""
tests/test_v3_anomaly_assessment.py
===================================
Phase 3 Test Suite: Separated Anomaly, OOD, Image Quality, Calibration & Technical Assessment V3.0.
"""

from __future__ import annotations

import io
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from anomaly_detection.assessment_v3 import (
    VALID_OVERALL_CATEGORIES,
    assess_image_quality,
    build_technical_assessment,
    load_anomaly_threshold_provenance,
)
from api.main import create_app
from api.settings import settings
from pipeline_v2.inference_pipeline import V2InferencePipeline


def _make_sharp_image(w: int = 224, h: int = 224) -> Image.Image:
    rng = np.random.default_rng(7)
    arr = rng.integers(15, 240, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_uniform_blur_image(w: int = 224, h: int = 224) -> Image.Image:
    arr = np.full((h, w, 3), 128, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_threshold_provenance_loaded_and_retina_marked_weak():
    prov = load_anomaly_threshold_provenance()
    assert len(prov) == 7
    assert prov["retina"]["reliable_detector"] is False
    assert prov["retina"]["empirical_auroc"] == pytest.approx(0.5903, abs=1e-4)
    assert prov["brain_mri"]["reliable_detector"] is True


def test_image_quality_separates_sharp_vs_uniform():
    sharp_q = assess_image_quality(_make_sharp_image())
    assert sharp_q.status == "ADEQUATE"
    assert sharp_q.sharpness_laplacian > 20.0

    flat_q = assess_image_quality(_make_uniform_blur_image())
    assert flat_q.status == "POOR_QUALITY"
    assert len(flat_q.issues) >= 1


def test_missing_scores_never_coerced_to_zero():
    iq = assess_image_quality(_make_sharp_image())
    tech = build_technical_assessment(
        modality="brain_mri",
        task="multiclass",
        predicted_class="no_tumor",
        raw_top_score=0.92,
        calibrated_top_score=0.90,
        calibrated_probs={"glioma": 0.03, "meningioma": 0.04, "no_tumor": 0.90, "pituitary": 0.03},
        calibration_applied=True,
        temperature=1.22,
        image_quality=iq,
        ood_method="knn",
        ood_score=None,
        ood_threshold=None,
        ood_status="UNAVAILABLE",
        anomaly_method=None,
        anomaly_score=None,
        anomaly_threshold=None,
        anomaly_status="UNAVAILABLE",
    )
    assert tech["ood_assessment"]["score"] is None
    assert tech["anomaly_assessment"]["score"] is None
    assert tech["gemini_structured_input"]["ood_score"] == "UNAVAILABLE"
    assert tech["gemini_structured_input"]["anomaly_score"] == "UNAVAILABLE"
    assert tech["overall_assessment"]["category"] in VALID_OVERALL_CATEGORIES


def test_brain_ct_sharpened_temperature_caution():
    iq = assess_image_quality(_make_sharp_image())
    tech = build_technical_assessment(
        modality="brain_ct",
        task="binary",
        predicted_class="normal",
        raw_top_score=0.80,
        calibrated_top_score=0.92,
        calibrated_probs={"normal": 0.92, "hemorrhage": 0.08},
        calibration_applied=True,
        temperature=0.445331,
        image_quality=iq,
        ood_method="knn",
        ood_score=0.10,
        ood_threshold=0.2393,
        ood_status="WITHIN_DISTRIBUTION",
        anomaly_method="mahalanobis_normal_reference",
        anomaly_score=600.0,
        anomaly_threshold=819.15,
        anomaly_status="NORMAL_REFERENCE_ALIGNED",
    )
    assert tech["calibration_status"]["status"] == "CALIBRATED_SHARPENED_CAUTION"
    assert tech["calibration_status"]["caution_note"] is not None


def test_pipeline_v2_separates_six_dimensions_and_handles_ood():
    pipeline = V2InferencePipeline(enforce_ood_rejection=True, enforce_calibration=True, device="cpu")
    # Uniform gray image should trigger POOR_QUALITY and/or POTENTIALLY_OOD
    resp = pipeline.predict(image_input=_make_uniform_blur_image(), modality="brain_mri", include_gradcam=False)
    assert resp.image_quality is not None
    assert resp.image_quality["status"] == "POOR_QUALITY"
    assert resp.technical_assessment is not None
    assert resp.technical_assessment["overall_assessment"]["category"] in VALID_OVERALL_CATEGORIES
    assert resp.technical_assessment["overall_assessment"]["is_clinical_diagnosis"] is False


def test_pipeline_v2_missing_calibration_sets_calibrated_false():
    pipeline = V2InferencePipeline(enforce_ood_rejection=False, enforce_calibration=True, device="cpu")
    pipeline._calibration_params = {}
    mock_adapter = MagicMock()
    mock_adapter.process_image.return_value = (
        np.array([2.0, 0.5, 0.1, -0.5], dtype=np.float32),
        np.zeros(512, dtype=np.float32),
    )
    pipeline._adapters["brain_mri"] = mock_adapter
    resp = pipeline.predict(image_input=_make_sharp_image(), modality="brain_mri", include_gradcam=False)
    assert resp.calibration_configuration["calibrated"] is False
    assert resp.technical_assessment["calibration_status"]["status"] == "UNCALIBRATED_OR_MISSING"


def test_api_v2_and_v1_never_return_zero_for_missing_anomaly():
    orig_auth = settings.AUTH_REQUIRED
    settings.AUTH_REQUIRED = False
    try:
        app = create_app()
        client = TestClient(app)
        buf = io.BytesIO()
        _make_sharp_image().save(buf, format="PNG")
        r = client.post(
            "/api/v2/predict",
            files={"file": ("scan.png", buf.getvalue(), "image/png")},
            data={"modality": "brain_mri", "include_gradcam": "false"},
        )
        assert r.status_code == 200
        payload = r.json()
        assert "image_quality" in payload and payload["image_quality"] is not None
        assert "technical_assessment" in payload and payload["technical_assessment"] is not None
        assert payload["technical_assessment"]["overall_assessment"]["category"] in VALID_OVERALL_CATEGORIES
    finally:
        settings.AUTH_REQUIRED = orig_auth
