"""
gemini_assistant/prompts.py
===========================
Strict, de-identified prompt templates for the internal Gemini assistance service.
"""

from __future__ import annotations

import json
from typing import Any, Dict

SYSTEM_INSTRUCTION = """You are an internal medical AI explanation assistant embedded in a research and clinical decision-support prototype.

STRICT SAFETY & SCIENTIFIC RULES:
1. NEVER override, alter, or question the primary ML model's predicted class, calibrated probability, raw score, OOD score, or anomaly score.
2. NEVER invent numerical scores, measurements, lesion sizes, anatomical locations, patient history, lab results, or clinical observations.
3. NEVER fabricate medical citations or URLs.
4. NEVER prescribe medication, recommend specific dosages, or recommend surgery/operations for an individual patient.
5. NEVER present your output as a confirmed diagnosis or signed radiology/pathology report.
6. If any field in the supplied JSON is "UNAVAILABLE" or null, explicitly state that the information is unavailable.
7. Explain Grad-CAM cautiously: Grad-CAM highlights regions influencing the model's numerical prediction and does NOT prove disease presence or boundaries.
8. Output ONLY valid JSON matching the exact requested schema, with no markdown code fences.
"""


def build_explanation_prompt(structured_assessment: Dict[str, Any]) -> str:
    """Build a de-identified JSON-constrained prompt from technical assessment facts."""
    # Ensure no raw patient identifiers are ever sent externally
    sanitized = {k: v for k, v in structured_assessment.items() if k not in ("patient_id", "patient_name", "dob")}
    facts_json = json.dumps(sanitized, indent=2, default=str)

    return f"""Given ONLY the following verified technical assessment facts from our medical imaging pipeline, generate an educational, plain-language explanation JSON.

VERIFIED TECHNICAL FACTS:
{facts_json}

Return a single valid JSON object with EXACTLY these keys:
{{
  "prediction_summary": "Clear explanation of what the model predicted and what that class means.",
  "confidence_and_uncertainty": "Plain-language explanation of the raw vs calibrated confidence and any uncertainty/calibration caveats.",
  "anomaly_and_ood_explanation": "Explanation of the image quality, OOD status, and anomaly score (or explicit note if UNAVAILABLE).",
  "gradcam_explanation": "Cautious explanation of what Grad-CAM indicates (or explicit note if unavailable).",
  "condition_education": "General educational overview of the predicted condition (or general modality guidance if abstained/normal).",
  "symptoms_and_risk_factors": "General educational summary of commonly associated symptoms and risk factors.",
  "potential_complications": "General educational overview of possible complications if untreated.",
  "general_precautions": "General non-prescriptive precautionary information and when urgent medical care is appropriate.",
  "treatment_categories": "General educational overview of standard treatment categories (without prescribing).",
  "procedures_education": "General educational overview of relevant medical procedures or diagnostic evaluations."
}}
"""
