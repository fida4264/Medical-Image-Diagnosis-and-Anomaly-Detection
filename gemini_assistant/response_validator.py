"""
gemini_assistant/response_validator.py
======================================
Deterministic validator and sanitizer for LLM-generated explanations.
Ensures:
  1. Malformed JSON is handled safely without crashing.
  2. Prohibited prescribing / surgical / diagnostic claims are blocked or neutralized.
  3. Numerical outputs from the primary PyTorch pipeline cannot be overridden.
  4. Fabricated URLs/references are stripped.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

REQUIRED_KEYS = (
    "prediction_summary",
    "confidence_and_uncertainty",
    "anomaly_and_ood_explanation",
    "gradcam_explanation",
    "condition_education",
    "symptoms_and_risk_factors",
    "potential_complications",
    "general_precautions",
    "treatment_categories",
    "procedures_education",
)

_PROHIBITED_PATTERNS = [
    r"\bprescribe\b",
    r"\btake\s+\d+\s*(mg|ml|mcg|tablets?)\b",
    r"\byou\s+must\s+(undergo|have)\s+surgery\b",
    r"\bconfirmed\s+(clinical\s+)?diagnosis\b",
    r"\bdefinitive\s+radiology\s+report\b",
    r"https?://\S+",  # Strip any unverified LLM-generated URLs; verified URLs come from medical_knowledge.py
]


def _strip_code_fences(raw_text: str) -> str:
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def _sanitize_text(text: Any) -> Tuple[str, List[str]]:
    """Neutralize prohibited clinical directives or unverified URLs."""
    if not isinstance(text, str):
        return "", ["Non-string field sanitized."]
    warnings: List[str] = []
    cleaned = text.strip()
    for pat in _PROHIBITED_PATTERNS:
        if re.search(pat, cleaned, flags=re.IGNORECASE):
            warnings.append(f"Sanitized prohibited pattern matching '{pat}'.")
            cleaned = re.sub(pat, "[REDACTED FOR SAFETY]", cleaned, flags=re.IGNORECASE)
    return cleaned, warnings


def validate_and_sanitize_response(
    raw_text: str,
    structured_facts: Dict[str, Any],
) -> Tuple[bool, Dict[str, str], List[str]]:
    """
    Parse and validate LLM JSON response against safety and numerical integrity rules.

    Returns:
        (is_valid, validated_dict, validation_warnings)
    """
    if not raw_text or not raw_text.strip():
        return False, {}, ["Empty response from AI assistant."]

    cleaned_raw = _strip_code_fences(raw_text)
    try:
        parsed = json.loads(cleaned_raw)
    except Exception as exc:
        return False, {}, [f"Malformed JSON from AI assistant: {exc}"]

    if not isinstance(parsed, dict):
        return False, {}, ["AI assistant response was not a JSON object."]

    warnings: List[str] = []
    validated: Dict[str, str] = {}

    for key in REQUIRED_KEYS:
        val = parsed.get(key, "")
        sanitized, w = _sanitize_text(val)
        warnings.extend(w)
        if not sanitized:
            sanitized = "Information unavailable for this section."
            warnings.append(f"Missing required field '{key}'.")
        validated[key] = sanitized

    # Verify predicted class is not contradicted if not abstained
    pred_cls = str(structured_facts.get("predicted_class") or "")
    if pred_cls and "ABSTAINED" not in pred_cls and pred_cls.lower() not in validated["prediction_summary"].lower():
        # Prepend factual anchor so primary model prediction cannot be obscured
        validated["prediction_summary"] = (
            f"Primary model output: '{pred_cls}'. {validated['prediction_summary']}"
        )
        warnings.append("Prepended factual predicted_class anchor.")

    # Check if UNAVAILABLE fields were falsely reported as numeric scores
    if structured_facts.get("anomaly_score") == "UNAVAILABLE":
        if re.search(r"anomaly\s+score\s*(is|of|:|=)\s*\d+(\.\d+)?", validated["anomaly_and_ood_explanation"], re.I):
            return False, {}, ["AI assistant fabricated a numeric anomaly score when score was UNAVAILABLE."]

    return True, validated, warnings
