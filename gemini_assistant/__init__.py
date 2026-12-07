"""
gemini_assistant — Internal AI Assistance Layer (V3.0).

Uses Google Gemini (via official `google-genai` SDK) strictly as an internal
backend explanation and draft-report assistance service.
- Never overrides PyTorch model predictions or numerical scores.
- Never exposes provider names, prompts, or API keys to the frontend UI.
- Falls back gracefully to deterministic explanations if unavailable.
"""

from gemini_assistant.client import GeminiClient, GeminiResponse
from gemini_assistant.explanation_engine import MedicalExplanationEngine
from gemini_assistant.medical_knowledge import get_condition_knowledge, get_verified_references
from gemini_assistant.report_generator import GeminiReportAssistant
from gemini_assistant.response_validator import validate_and_sanitize_response

__all__ = [
    "GeminiClient",
    "GeminiResponse",
    "MedicalExplanationEngine",
    "GeminiReportAssistant",
    "get_condition_knowledge",
    "get_verified_references",
    "validate_and_sanitize_response",
]
