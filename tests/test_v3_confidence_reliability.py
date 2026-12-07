"""
tests/test_v3_confidence_reliability.py
=======================================
Phase 4 Test Suite: Model Confidence, Calibration, Class Mappings & Reliability Reporting.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from unittest.mock import MagicMock

from api.main import create_app
from api.settings import settings
from calibration.reliability_summary import (
    get_calibration_metrics,
    get_full_reliability_report,
    get_modality_evaluation_summary,
)
from ood_detection.modality_adapter import ModalityAdapter
from pipeline_v2.config import MODALITY_SETTINGS, SUPPORTED_MODALITIES
from pipeline_v2.inference_pipeline import V2InferencePipeline
from pipeline_v2.schemas import QualityGateState
from training.v2_baseline.config import MODALITY_METADATA


def test_class_mappings_consistent_across_training_and_pipeline():
    """Verify training MODALITY_METADATA and pipeline_v2 MODALITY_SETTINGS match exactly."""
    for mod in SUPPORTED_MODALITIES:
        assert mod in MODALITY_METADATA
        p_cfg = MODALITY_SETTINGS[mod]
        t_cfg = MODALITY_METADATA[mod]
        assert p_cfg["num_classes"] == t_cfg["num_classes"]
        assert p_cfg["classes"] == t_cfg["class_names"]
        assert p_cfg["task"] == t_cfg["task"]
        assert p_cfg["checkpoint"].exists()


def test_all_seven_checkpoints_load_and_predict_valid_shape():
    """Verify every V2 checkpoint loads cleanly and produces finite logits of expected shape."""
    img = Image.fromarray(np.random.default_rng(1).integers(30, 220, (224, 224, 3), dtype=np.uint8))
    for mod in SUPPORTED_MODALITIES:
        adapter = ModalityAdapter(modality=mod, device="cpu", use_calibrated=True)
        logits, feats = adapter.process_image(img)
        assert logits.shape == (MODALITY_SETTINGS[mod]["num_classes"],)
        assert feats.shape == (512,)
        assert np.all(np.isfinite(logits))
        assert np.all(np.isfinite(feats))


def test_calibration_summary_has_ece_brier_nll_and_diagrams():
    cal = get_calibration_metrics()
    assert len(cal) == 6  # 6 multiclass/binary modalities
    for mod, info in cal.items():
        assert info["val"]["ece_after"] is not None
        assert info["val"]["brier_after"] is not None
        assert info["val"]["nll_after"] is not None
        assert info["reliability_diagram_path"] is not None
    assert cal["brain_ct"]["sharpening_prevented"] is True
    assert cal["brain_ct"]["effective_runtime_temperature"] == 1.0


def test_evaluation_summary_has_confusion_matrices_and_class_metrics():
    ev = get_modality_evaluation_summary()
    assert len(ev) == 7
    assert "per_class_metrics" in ev["retina"]
    assert "per_class_metrics" in ev["skin"]
    assert len(ev["retina"]["per_class_metrics"]) == 8
    assert len(ev["skin"]["per_class_metrics"]) == 7


def test_brain_ct_does_not_sharpen_confidence_at_runtime():
    pipeline = V2InferencePipeline(enforce_ood_rejection=False, enforce_calibration=True, device="cpu")
    mock_adapter = MagicMock()
    mock_adapter.process_image.return_value = (
        np.array([1.2, 0.2], dtype=np.float32),
        np.zeros(512, dtype=np.float32),
    )
    pipeline._adapters["brain_ct"] = mock_adapter
    img = Image.fromarray(np.random.default_rng(5).integers(30, 220, (224, 224, 3), dtype=np.uint8))
    resp = pipeline.predict(image_input=img, modality="brain_ct", include_gradcam=False)
    assert resp.calibration_configuration["sharpening_prevented"] is True
    assert resp.calibration_configuration["temperature"] == 1.0
    assert resp.calibration_configuration["fitted_temperature"] < 1.0


def test_low_confidence_triggers_uncertainty_review_flag():
    pipeline = V2InferencePipeline(enforce_ood_rejection=False, enforce_calibration=True, device="cpu")
    mock_adapter = MagicMock()
    # Near-uniform logits across 4 classes -> max softmax ~ 0.26 < 0.50
    mock_adapter.process_image.return_value = (
        np.array([0.1, 0.05, 0.0, -0.05], dtype=np.float32),
        np.zeros(512, dtype=np.float32),
    )
    pipeline._adapters["brain_mri"] = mock_adapter
    img = Image.fromarray(np.random.default_rng(9).integers(30, 220, (224, 224, 3), dtype=np.uint8))
    resp = pipeline.predict(image_input=img, modality="brain_mri", include_gradcam=False)
    assert resp.prediction_status in (
        QualityGateState.FLAGGED_FOR_REVIEW,
        QualityGateState.REVIEW_REQUIRED_ANOMALY,
    )
    assert "GATE_CONFIDENCE_UNCERTAINTY" in resp.quality_gate_results.gate_outcomes
    assert resp.quality_gate_results.gate_outcomes["GATE_CONFIDENCE_UNCERTAINTY"].passed is False


def test_api_reliability_endpoint():
    orig_auth = settings.AUTH_REQUIRED
    settings.AUTH_REQUIRED = False
    try:
        client = TestClient(create_app())
        r = client.get("/api/v2/reliability")
        assert r.status_code == 200
        data = r.json()
        assert "calibration" in data and "evaluation" in data and "notes" in data

        r_mod = client.get("/api/v2/reliability?modality=retina")
        assert r_mod.status_code == 200
        assert "evaluation" in r_mod.json()
    finally:
        settings.AUTH_REQUIRED = orig_auth
