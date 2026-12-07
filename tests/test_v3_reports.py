"""
tests/test_v3_reports.py
=========================
Phase 6 Test Suite: Two-Layer Medical Report Generation & Styled PDF Export.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app
from api.settings import settings
from pipeline_v2.config import SUPPORTED_MODALITIES
from report_generation.highlighter import (
    format_condition_label,
    highlight_html,
    highlight_reportlab_xml,
)
from report_generation.html_renderer import render_v3_report_html
from report_generation.pdf_exporter import export_v3_report_pdf
from report_generation.report_builder import MANDATORY_DISCLAIMER, V3ReportBuilder
from ui.backend_bridge import export_report, generate_report


def _mock_prediction_payload(modality: str = "brain_mri", abstained: bool = False):
    return {
        "request_id": f"req-{modality}-001",
        "modality": modality,
        "prediction_status": "REJECTED_OOD" if abstained else "ACCEPTED_FOR_MODEL_OUTPUT",
        "is_abstained": abstained,
        "predicted_class": None if abstained else "normal",
        "confidence_score": None if abstained else 0.87,
        "calibrated_probabilities": {"normal": 0.87, "abnormal": 0.13} if not abstained else None,
        "ood_method": "knn",
        "ood_score": 0.05,
        "ood_threshold": 0.11,
        "ood_status": "POTENTIALLY_OOD" if abstained else "WITHIN_DISTRIBUTION",
        "anomaly_method": "mahalanobis_normal_reference",
        "anomaly_score": 110.0,
        "anomaly_threshold": 153.55,
        "anomaly_status": "NORMAL_REFERENCE_ALIGNED",
        "image_quality": {"status": "ADEQUATE", "width": 224, "height": 224},
        "rejection_or_review_reasons": ["OOD rejected"] if abstained else [],
    }


@pytest.mark.parametrize("modality", SUPPORTED_MODALITIES)
def test_v3_report_all_seven_modalities_and_missing_patient_fields(tmp_path: Path, modality: str):
    builder = V3ReportBuilder()
    report = builder.build_report(_mock_prediction_payload(modality=modality))

    l1 = report["layer1_conventional_report"]
    l2 = report["layer2_ai_explanation"]

    assert l1["patient_information"]["patient_id"] == "Not supplied"
    assert l1["patient_information"]["age"] == "Not supplied"
    assert l1["examination_information"]["examination_date"] == "Not supplied"
    assert l1["examination_information"]["clinical_indication"] == "Not supplied"
    assert report["mandatory_disclaimer"] == MANDATORY_DISCLAIMER
    assert len(l2["sections"]) == 10
    assert len(l2["verified_references"]) >= 1

    if modality == "ultrasound":
        assert any("cine video" in lim.lower() or "dynamic" in lim.lower() for lim in l1["limitations"])

    pdf_path = tmp_path / f"report_{modality}.pdf"
    export_v3_report_pdf(report, pdf_path)
    assert pdf_path.exists()
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-") and len(raw) > 2000


def test_v3_report_abstained_and_embedded_images(tmp_path: Path):
    orig = tmp_path / "orig.png"
    ov = tmp_path / "overlay.png"
    Image.fromarray(np.full((128, 128, 3), 120, dtype=np.uint8)).save(orig)
    Image.fromarray(np.full((128, 128, 3), 180, dtype=np.uint8)).save(ov)

    payload = _mock_prediction_payload("chest_xray", abstained=True)
    payload["gradcam"] = {"available": True, "original_path": str(orig), "overlay_path": str(ov), "explanation": "Attended to center."}

    builder = V3ReportBuilder()
    report = builder.build_report(payload, patient_info={"patient_id": "PT-99"}, exam_info={"clinical_indication": "Cough"})
    assert report["layer1_conventional_report"]["patient_information"]["patient_id"] == "PT-99"
    assert "ABSTAINED" in report["layer1_conventional_report"]["findings"]

    pdf_path = tmp_path / "abstained_with_imgs.pdf"
    export_v3_report_pdf(report, pdf_path)
    assert pdf_path.exists() and pdf_path.stat().st_size > 2500


def test_v3_report_unsupported_modality_and_api_endpoints():
    orig_auth = settings.AUTH_REQUIRED
    settings.AUTH_REQUIRED = False
    try:
        client = TestClient(create_app())
        r_exp = client.post("/api/v2/explain", json=_mock_prediction_payload("unknown_mod"))
        assert r_exp.status_code == 200
        assert "sections" in r_exp.json()

        r_rep = client.post("/api/v2/report", json={"prediction": _mock_prediction_payload("brain_mri")})
        assert r_rep.status_code == 200
        rep_data = r_rep.json()
        assert "pdf_download_url" in rep_data
        assert rep_data["mandatory_disclaimer"] == MANDATORY_DISCLAIMER

        r_pdf = client.get(rep_data["pdf_download_url"])
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"] == "application/pdf"
        assert r_pdf.content.startswith(b"%PDF-")
    finally:
        settings.AUTH_REQUIRED = orig_auth


def test_highlighter_html_and_reportlab_distinguish_primary_vs_alternative():
    text = "Primary finding is glioma, while meningioma and no_tumor are less likely. <script>alert(1)</script>"
    html_out = highlight_html(text, primary_condition="glioma", alternative_conditions=["meningioma", "no_tumor"])
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert 'class="ai-pred-highlight"' in html_out
    assert "#FEF3C7" in html_out
    assert 'class="ai-alt-highlight"' in html_out
    assert "#E0F2FE" in html_out
    assert html_out.count('class="ai-pred-highlight"') == 1
    assert html_out.count('class="ai-alt-highlight"') == 2

    xml_out = highlight_reportlab_xml(text, primary_condition="glioma", alternative_conditions=["meningioma", "no_tumor"])
    assert "&lt;script&gt;" in xml_out
    assert 'backColor="#FEF3C7"' in xml_out
    assert 'backColor="#E0F2FE"' in xml_out


@pytest.mark.parametrize(
    "modality,primary,alt",
    [
        ("brain_mri", "glioma", "meningioma"),
        ("brain_ct", "hemorrhage", "normal"),
        ("chest_xray", "lung_opacity", "viral_pneumonia"),
        ("histopathology", "lung_adenocarcinoma", "colon_normal"),
        ("retina", "diabetic_retinopathy", "glaucoma"),
        ("skin", "melanoma", "melanocytic_nevus"),
        ("ultrasound", "malignant", "benign"),
    ],
)
def test_disease_highlighting_in_html_and_pdf_all_modalities(tmp_path: Path, modality: str, primary: str, alt: str):
    payload = _mock_prediction_payload(modality=modality, abstained=False)
    payload["predicted_class"] = primary
    payload["confidence_score"] = 0.84
    payload["calibrated_probabilities"] = {primary: 0.84, alt: 0.16}
    payload["differential_diagnoses"] = [{"disease": alt, "confidence": 0.16}]

    ok, rpt, err = generate_report(payload)
    assert ok is True and err == ""
    assert rpt["prediction_summary"]["primary_predicted_condition"] == primary
    assert rpt["prediction_summary"]["confidence_score"] == 0.84
    assert rpt["prediction_summary"]["safety_label"] == "AI-PREDICTED CONDITION (Not a Confirmed Diagnosis)"

    html_out = render_v3_report_html(rpt)
    disp = format_condition_label(primary)
    assert f"AI-PREDICTED CONDITION: {disp}" in html_out
    assert "NOT A CLINICAL DIAGNOSIS" in html_out
    assert 'class="ai-pred-highlight"' in html_out
    assert 'class="ai-alt-highlight"' in html_out
    assert 'class="ai-alt-badge"' in html_out

    pdf_path = tmp_path / f"highlighted_{modality}.pdf"
    export_v3_report_pdf(rpt, pdf_path)
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF-")

    ok_exp, fpath, exp_err = export_report(rpt, "pdf")
    assert ok_exp is True and exp_err == ""
    assert Path(fpath).exists() and Path(fpath).suffix == ".pdf"
