"""
tests/test_v3_gemini_assistant.py
=================================
Phase 5 Test Suite: Internal Gemini Assistance Service, Safety Validation & Fallback.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from gemini_assistant.client import GeminiClient, GeminiResponse
from gemini_assistant.explanation_engine import MedicalExplanationEngine
from gemini_assistant.medical_knowledge import get_condition_knowledge, get_verified_references
from gemini_assistant.response_validator import REQUIRED_KEYS, validate_and_sanitize_response


def _sample_facts(anomaly_score="UNAVAILABLE"):
    return {
        "modality": "brain_mri",
        "task": "multiclass",
        "predicted_class": "glioma",
        "raw_prediction_score": 0.91,
        "calibrated_probability": 0.88,
        "calibration_status": "CALIBRATED_TEMPERATURE_SCALING",
        "image_quality_result": {"status": "ADEQUATE", "width": 224, "height": 224},
        "anomaly_score": anomaly_score,
        "anomaly_method": "UNAVAILABLE" if anomaly_score == "UNAVAILABLE" else "mahalanobis_normal_reference",
        "anomaly_threshold": 153.55,
        "ood_score": 0.04,
        "ood_method": "knn",
        "ood_threshold": 0.1091,
        "ood_status": "WITHIN_DISTRIBUTION",
        "anomaly_status": "UNAVAILABLE" if anomaly_score == "UNAVAILABLE" else "NORMAL_REFERENCE_ALIGNED",
        "overall_assessment_category": "Reliable technical assessment",
        "gradcam_available": True,
        "known_limitations": ["Research prototype only."],
    }


def test_missing_api_key_uses_deterministic_fallback():
    client = GeminiClient(api_key="")
    assert client.is_configured is False
    engine = MedicalExplanationEngine(client=client)
    res = engine.explain(_sample_facts())
    assert res["mode"] == "deterministic_fallback"
    for k in REQUIRED_KEYS:
        assert k in res["sections"] and len(res["sections"][k]) > 10
    assert len(res["verified_references"]) >= 1
    assert "UNAVAILABLE" in res["sections"]["anomaly_and_ood_explanation"]


def test_valid_mocked_gemini_response_accepted():
    mock_payload = {k: f"Educational explanation for {k} regarding glioma." for k in REQUIRED_KEYS}
    client = GeminiClient(api_key="dummy-key-123")
    with patch.object(
        client,
        "generate_text",
        return_value=GeminiResponse(success=True, text=json.dumps(mock_payload), attempts=1, latency_ms=120.0),
    ):
        engine = MedicalExplanationEngine(client=client)
        res = engine.explain(_sample_facts(anomaly_score=110.2))
        assert res["mode"] == "ai_assisted"
        assert res["sections"]["condition_education"].startswith("Educational explanation")
        assert len(res["verified_references"]) >= 1


def test_malformed_json_triggers_safe_fallback():
    client = GeminiClient(api_key="dummy-key-123")
    with patch.object(
        client,
        "generate_text",
        return_value=GeminiResponse(success=True, text="not valid {json at all", attempts=1),
    ):
        engine = MedicalExplanationEngine(client=client)
        res = engine.explain(_sample_facts())
        assert res["mode"] == "deterministic_fallback"


def test_prohibited_prescribing_and_fake_urls_sanitized():
    bad_payload = {k: "Normal educational text." for k in REQUIRED_KEYS}
    bad_payload["treatment_categories"] = "I prescribe you take 500mg ibuprofen and visit https://fake-med.example.com"
    bad_payload["prediction_summary"] = "This is a confirmed clinical diagnosis of glioma."
    ok, validated, warnings = validate_and_sanitize_response(json.dumps(bad_payload), _sample_facts())
    assert ok is True
    assert "https://fake-med.example.com" not in validated["treatment_categories"]
    assert "take 500mg" not in validated["treatment_categories"].lower()
    assert "confirmed clinical diagnosis" not in validated["prediction_summary"].lower()
    assert len(warnings) >= 3


def test_fabricated_numeric_anomaly_score_rejected():
    bad_payload = {k: "Text." for k in REQUIRED_KEYS}
    bad_payload["anomaly_and_ood_explanation"] = "The anomaly score is 0.92 indicating high risk."
    ok, _, warnings = validate_and_sanitize_response(json.dumps(bad_payload), _sample_facts(anomaly_score="UNAVAILABLE"))
    assert ok is False
    assert any("fabricated" in w.lower() for w in warnings)


def test_retry_on_rate_limit_and_api_key_redacted_in_errors():
    client = GeminiClient(api_key="SECRET_KEY_XYZ_999", max_retries=1, timeout_seconds=5)
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = [
        RuntimeError("429 quota exceeded for key SECRET_KEY_XYZ_999"),
        MagicMock(text=json.dumps({k: "Ok glioma." for k in REQUIRED_KEYS})),
    ]
    client._client = mock_sdk
    resp = client.generate_text("hello")
    assert resp.success is True
    assert resp.attempts == 2

    # Failure path also redacts API key
    mock_sdk2 = MagicMock()
    mock_sdk2.models.generate_content.side_effect = RuntimeError("Auth failed SECRET_KEY_XYZ_999")
    client2 = GeminiClient(api_key="SECRET_KEY_XYZ_999", max_retries=0)
    client2._client = mock_sdk2
    resp2 = client2.generate_text("hello")
    assert resp2.success is False
    assert "SECRET_KEY_XYZ_999" not in (resp2.error or "")
    assert "***REDACTED***" in (resp2.error or "")


def test_verified_references_all_seven_modalities():
    for mod in ("brain_mri", "brain_ct", "chest_xray", "histopathology", "retina", "skin", "ultrasound"):
        refs = get_verified_references(mod)
        assert len(refs) >= 1
        for r in refs:
            assert r["url"].startswith("https://")
            assert r["organization"]
    assert get_verified_references("unknown_mod") == []
    kn = get_condition_knowledge("unknown_condition", "brain_mri")
    assert "research classification estimate" in kn["overview"]
