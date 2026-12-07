"""
report_generation/report_builder.py
===================================
Assembles the V3.0 Two-Layer Comprehensive Medical-Style Draft Report:
  - Layer 1: Conventional Medical Imaging Report (strictly factual, no invented fields)
  - Layer 2: AI-Assisted Medical Explanation & Disease Education (validated via GeminiReportAssistant)
  - Mandatory Research & Decision-Support Disclaimer
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from gemini_assistant.report_generator import GeminiReportAssistant
from report_generation.highlighter import format_condition_label
from report_generation.templates import get_modality_template

MANDATORY_DISCLAIMER = (
    "This document is an AI-generated research and decision-support draft based on the image "
    "and information supplied. It is not a confirmed diagnosis, a signed radiology/pathology "
    "report or a treatment prescription. AI predictions may be incorrect or incomplete. "
    "A qualified healthcare professional must interpret the findings alongside the patient's "
    "clinical history, examination and other relevant investigations. Do not start, stop or "
    "change medication, or decide on a procedure or operation, based solely on this report. "
    "Seek urgent medical care for emergency symptoms regardless of the AI result."
)


class V3ReportBuilder:
    """Builds validated two-layer medical reports from structured V2/V3 pipeline outputs."""

    def __init__(self, assistant: Optional[GeminiReportAssistant] = None) -> None:
        self.assistant = assistant or GeminiReportAssistant()

    def build_report(
        self,
        prediction_payload: Dict[str, Any],
        patient_info: Optional[Dict[str, Any]] = None,
        exam_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Assemble complete two-layer report dictionary.
        Missing patient/exam fields are explicitly marked 'Not supplied' (never fabricated).
        """
        p_info = patient_info or {}
        e_info = exam_info or {}

        modality = str(prediction_payload.get("modality", "unknown")).lower().strip()
        tpl = get_modality_template(modality)

        report_id = f"RPT-{uuid.uuid4().hex[:10].upper()}"
        generated_at = datetime.now(timezone.utc).isoformat()
        request_id = str(prediction_payload.get("request_id", "N/A"))

        is_abstained = bool(prediction_payload.get("is_abstained", False))
        pred_class = prediction_payload.get("predicted_class") or f"ABSTAINED ({prediction_payload.get('prediction_status', 'UNAVAILABLE')})"
        conf_score = prediction_payload.get("confidence_score")
        cal_probs = prediction_payload.get("calibrated_probabilities") or {}
        sorted_probs = sorted(cal_probs.items(), key=lambda kv: kv[1], reverse=True)

        tech = prediction_payload.get("technical_assessment") or {}
        iq = prediction_payload.get("image_quality") or tech.get("image_quality") or {}
        ood = tech.get("ood_assessment") or {
            "method": prediction_payload.get("ood_method", "knn"),
            "score": prediction_payload.get("ood_score"),
            "threshold": prediction_payload.get("ood_threshold"),
            "status": prediction_payload.get("ood_status", "UNAVAILABLE"),
        }
        anom = tech.get("anomaly_assessment") or {
            "method": prediction_payload.get("anomaly_method"),
            "score": prediction_payload.get("anomaly_score"),
            "threshold": prediction_payload.get("anomaly_threshold"),
            "status": prediction_payload.get("anomaly_status", "UNAVAILABLE"),
        }
        overall = tech.get("overall_assessment") or {"category": "Uncertain assessment", "reasons": []}
        cal_status = tech.get("calibration_status") or prediction_payload.get("calibration_configuration") or {}

        gcam = prediction_payload.get("gradcam") or {}
        gcam_avail = bool(gcam.get("available", prediction_payload.get("gradcam_available", False)))
        gcam_expl = gcam.get("explanation") or prediction_payload.get("gradcam_explanation") or (
            "Grad-CAM saliency visualization unavailable."
        )

        # Layer 1: Conventional Medical Imaging Report (strictly grounded)
        supplied_patient = {
            "patient_id": p_info.get("patient_id") or prediction_payload.get("patient_id") or "Not supplied",
            "age": p_info.get("age") or "Not supplied",
            "sex": p_info.get("sex") or "Not supplied",
        }
        supplied_exam = {
            "examination_date": e_info.get("examination_date") or "Not supplied",
            "clinical_indication": e_info.get("clinical_indication") or "Not supplied",
            "comparison_prior_studies": e_info.get("comparison_prior_studies") or "None supplied",
            "projection_or_laterality": e_info.get("projection_or_laterality") or "Not supplied",
            "specimen_details": e_info.get("specimen_details") or "Not supplied",
            "technique": e_info.get("technique") or tpl["technique_note"],
        }

        if is_abstained:
            findings_summary = (
                f"Automated classification ABSTAINED ({prediction_payload.get('prediction_status', 'UNAVAILABLE')}). "
                f"Reasons: {'; '.join(prediction_payload.get('rejection_or_review_reasons') or ['Quality gate abstention'])}"
            )
            impression = (
                f"AI pipeline abstained from generating a primary finding. "
                f"Qualified {tpl['specialist_role']} evaluation is required."
            )
        else:
            conf_str = f"{float(conf_score) * 100:.1f}%" if conf_score is not None else "UNAVAILABLE"
            alt_str = ", ".join(f"{format_condition_label(c)} ({p * 100:.1f}%)" for c, p in sorted_probs[1:4]) or "None"
            disp_primary = format_condition_label(pred_class)
            findings_summary = (
                f"Primary AI-predicted condition: {disp_primary} (calibrated score: {conf_str}). "
                f"Alternative predicted classes: {alt_str}."
            )
            if modality == "retina" and prediction_payload.get("retina_label_predictions"):
                pos_labels = [format_condition_label(k) for k, v in prediction_payload["retina_label_predictions"].items() if v == 1]
                findings_summary += f" Positive multi-label flags: {', '.join(pos_labels) if pos_labels else 'None'}."

            impression = (
                f"AI-generated draft impression: AI-predicted condition '{disp_primary}' ({overall.get('category', 'Uncertain assessment')}). "
                f"This is not a confirmed diagnosis and requires formal interpretation by a qualified {tpl['specialist_role']}."
            )

        all_limitations: List[str] = list(tpl["modality_limitations"])
        if prediction_payload.get("rejection_or_review_reasons"):
            all_limitations.extend(prediction_payload["rejection_or_review_reasons"])
        if anom.get("caveat") and anom["caveat"] not in all_limitations:
            all_limitations.append(anom["caveat"])

        layer1 = {
            "report_identification": {
                "report_id": report_id,
                "request_id": request_id,
                "generated_at_utc": generated_at,
                "draft_status": "AI-GENERATED DRAFT (UNCONFIRMED)",
            },
            "patient_information": supplied_patient,
            "examination_information": {
                "imaging_modality": tpl["display_name"],
                "body_region": tpl["body_region"],
                **supplied_exam,
            },
            "image_quality": iq,
            "ai_observations": {
                "overall_technical_assessment": overall.get("category", "Uncertain assessment"),
                "calibration_status": cal_status.get("status", "UNAVAILABLE"),
                "ood_status": ood.get("status", "UNAVAILABLE"),
                "ood_score": ood.get("score"),
                "ood_threshold": ood.get("threshold"),
                "anomaly_status": anom.get("status", "UNAVAILABLE"),
                "anomaly_score": anom.get("score"),
                "anomaly_threshold": anom.get("threshold"),
                "gradcam_available": gcam_avail,
                "gradcam_note": gcam_expl,
            },
            "findings": findings_summary,
            "class_probabilities": [{"class": c, "probability": p} for c, p in sorted_probs],
            "impression_for_review": impression,
            "limitations": all_limitations,
            "recommendations": (
                f"Refer findings to a qualified {tpl['specialist_role']} for clinical correlation, "
                "physical examination, and confirmatory diagnostic workup."
            ),
        }

        # Layer 2: AI-Assisted Explanation & Condition Education
        gemini_facts = tech.get("gemini_structured_input") or {
            "modality": modality,
            "task": "multilabel" if modality == "retina" else "multiclass",
            "predicted_class": pred_class,
            "raw_prediction_score": conf_score if conf_score is not None else "UNAVAILABLE",
            "calibrated_probability": conf_score if (not is_abstained and conf_score is not None) else "UNAVAILABLE",
            "calibration_status": cal_status.get("status", "UNAVAILABLE"),
            "image_quality_result": iq,
            "anomaly_score": anom.get("score") if anom.get("score") is not None else "UNAVAILABLE",
            "anomaly_method": anom.get("method") or "UNAVAILABLE",
            "anomaly_threshold": anom.get("threshold") if anom.get("threshold") is not None else "UNAVAILABLE",
            "ood_score": ood.get("score") if ood.get("score") is not None else "UNAVAILABLE",
            "ood_method": ood.get("method", "knn"),
            "ood_threshold": ood.get("threshold") if ood.get("threshold") is not None else "UNAVAILABLE",
            "ood_status": ood.get("status", "UNAVAILABLE"),
            "anomaly_status": anom.get("status", "UNAVAILABLE"),
            "overall_assessment_category": overall.get("category", "Uncertain assessment"),
            "gradcam_available": gcam_avail,
            "known_limitations": all_limitations,
        }
        layer2_res = self.assistant.build_layer2_explanation(gemini_facts)

        return {
            "report_id": report_id,
            "request_id": request_id,
            "generated_at": generated_at,
            "report_title": tpl["report_title"],
            "modality": modality,
            "prediction_summary": {
                "safety_label": "AI-PREDICTED CONDITION (Not a Confirmed Diagnosis)",
                "primary_predicted_condition": pred_class,
                "primary_predicted_display": format_condition_label(pred_class),
                "confidence_score": conf_score,
                "confidence_display": (
                    f"{float(conf_score) * 100:.1f}%"
                    if (not is_abstained and conf_score is not None)
                    else "UNAVAILABLE (Abstained)"
                ),
                "alternative_predicted_classes": [
                    {
                        "class": c,
                        "display": format_condition_label(c),
                        "probability": p,
                    }
                    for c, p in sorted_probs[1:4]
                ],
                "technical_assessment_status": overall.get("category", "Uncertain assessment"),
                "uncertainty_status": cal_status.get("status", "UNAVAILABLE"),
            },
            "layer1_conventional_report": layer1,
            "layer2_ai_explanation": {
                "assistant_mode": layer2_res["mode"],
                "sections": layer2_res["sections"],
                "verified_references": layer2_res["verified_references"],
            },
            "visual_artifacts": {
                "original_path": gcam.get("original_path") or prediction_payload.get("gradcam_original"),
                "heatmap_path": gcam.get("heatmap_path") or prediction_payload.get("gradcam_heatmap"),
                "overlay_path": gcam.get("overlay_path") or prediction_payload.get("gradcam_overlay"),
            },
            "mandatory_disclaimer": MANDATORY_DISCLAIMER,
        }
