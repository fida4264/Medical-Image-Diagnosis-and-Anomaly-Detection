"""
gemini_assistant/report_generator.py
====================================
Generates validated Layer 2 educational/explanatory narrative sections
for comprehensive medical-style draft reports.
"""

from __future__ import annotations

from typing import Any, Dict

from gemini_assistant.explanation_engine import MedicalExplanationEngine


class GeminiReportAssistant:
    """
    Facade over `MedicalExplanationEngine` for report-generation pipelines.
    """

    def __init__(self, engine: MedicalExplanationEngine | None = None) -> None:
        self.engine = engine or MedicalExplanationEngine()

    def build_layer2_explanation(self, structured_facts: Dict[str, Any]) -> Dict[str, Any]:
        """Return validated Layer 2 narrative sections + verified references."""
        return self.engine.explain(structured_facts)
