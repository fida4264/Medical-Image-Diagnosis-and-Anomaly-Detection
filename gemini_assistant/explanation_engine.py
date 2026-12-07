"""
gemini_assistant/explanation_engine.py
======================================
Orchestrates internal AI-assisted explanation with deterministic fallback.
Never exposes provider names, API keys, or prompts to the frontend.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from gemini_assistant.client import GeminiClient
from gemini_assistant.medical_knowledge import get_condition_knowledge
from gemini_assistant.prompts import SYSTEM_INSTRUCTION, build_explanation_prompt
from gemini_assistant.response_validator import validate_and_sanitize_response

logger = logging.getLogger("MedicalAI.ExplanationEngine")


class MedicalExplanationEngine:
    """
    Generates structured, plain-language explanations of model predictions,
    confidence/calibration, OOD/anomaly results, Grad-CAM, and condition education.
    """

    def __init__(self, client: Optional[GeminiClient] = None) -> None:
        self.client = client or GeminiClient()

    def explain(self, structured_facts: Dict[str, Any]) -> Dict[str, Any]:
        """
        Produce validated explanation sections from `structured_facts`.
        Falls back gracefully to deterministic explanations if AI service is unavailable.
        """
        modality = str(structured_facts.get("modality", "unknown"))
        pred_cls = str(structured_facts.get("predicted_class", "UNAVAILABLE"))
        knowledge = get_condition_knowledge(pred_cls, modality)

        if self.client.is_configured:
            prompt = build_explanation_prompt(structured_facts)
            resp = self.client.generate_text(
                prompt=prompt,
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
            )
            if resp.success:
                ok, validated, val_warnings = validate_and_sanitize_response(
                    resp.text,
                    structured_facts=structured_facts,
                )
                if ok:
                    return {
                        "mode": "ai_assisted",
                        "sections": validated,
                        "verified_references": knowledge["references"],
                        "validation_warnings": val_warnings,
                        "latency_ms": resp.latency_ms,
                    }
                logger.warning(f"AI explanation failed validation, using fallback: {val_warnings}")

        # Deterministic safe fallback (no external API required)
        return {
            "mode": "deterministic_fallback",
            "sections": self._build_deterministic_sections(structured_facts, knowledge),
            "verified_references": knowledge["references"],
            "validation_warnings": [],
            "latency_ms": 0.0,
        }

    @staticmethod
    def _build_deterministic_sections(
        facts: Dict[str, Any],
        knowledge: Dict[str, Any],
    ) -> Dict[str, str]:
        modality = str(facts.get("modality", "unknown")).replace("_", " ").title()
        pred_cls = str(facts.get("predicted_class", "UNAVAILABLE"))
        raw_score = facts.get("raw_prediction_score", "UNAVAILABLE")
        cal_prob = facts.get("calibrated_probability", "UNAVAILABLE")
        cal_status = facts.get("calibration_status", "UNAVAILABLE")
        iq = facts.get("image_quality_result") or {}
        iq_status = iq.get("status", "UNAVAILABLE")
        ood_status = facts.get("ood_status", "UNAVAILABLE")
        ood_score = facts.get("ood_score", "UNAVAILABLE")
        ood_thresh = facts.get("ood_threshold", "UNAVAILABLE")
        anom_status = facts.get("anomaly_status", "UNAVAILABLE")
        anom_score = facts.get("anomaly_score", "UNAVAILABLE")
        anom_thresh = facts.get("anomaly_threshold", "UNAVAILABLE")
        gcam_avail = bool(facts.get("gradcam_available", False))
        overall_cat = facts.get("overall_assessment_category", "Uncertain assessment")
        lims = facts.get("known_limitations") or []

        lim_text = " ".join(str(x) for x in lims[:3]) if lims else "Standard research prototype limitations apply."

        return {
            "prediction_summary": (
                f"For the supplied {modality} scan, the model output is '{pred_cls}' "
                f"(overall technical assessment: {overall_cat}). This is an algorithmic estimate, not a clinical diagnosis."
            ),
            "confidence_and_uncertainty": (
                f"Raw prediction score: {raw_score}; calibrated probability: {cal_prob} "
                f"(calibration status: {cal_status}). Numerical confidence reflects model score distribution "
                f"and does not establish clinical certainty. {lim_text}"
            ),
            "anomaly_and_ood_explanation": (
                f"Image quality: {iq_status}. Out-of-distribution ({facts.get('ood_method', 'knn')}): "
                f"{ood_status} (score={ood_score}, threshold={ood_thresh}). "
                f"Reference anomaly ({facts.get('anomaly_method', 'UNAVAILABLE')}): "
                f"{anom_status} (score={anom_score}, threshold={anom_thresh})."
            ),
            "gradcam_explanation": (
                "Grad-CAM saliency maps highlight regions that most influenced the model's numerical prediction; "
                "they do not independently confirm disease presence or lesion boundaries."
                if gcam_avail
                else "Grad-CAM visualization is unavailable for this run or architecture."
            ),
            "condition_education": knowledge["overview"],
            "symptoms_and_risk_factors": knowledge["symptoms"],
            "potential_complications": knowledge["complications"],
            "general_precautions": knowledge["precautions"],
            "treatment_categories": knowledge["treatments"],
            "procedures_education": knowledge["procedures"],
        }
