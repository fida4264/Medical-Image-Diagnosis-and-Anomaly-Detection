"""
report_generation — V3.0 Two-Layer Conventional Medical-Style Draft Report & PDF Engine.
"""

from report_generation.highlighter import (
    format_condition_label,
    highlight_html,
    highlight_reportlab_xml,
)
from report_generation.html_renderer import render_v3_report_html
from report_generation.pdf_exporter import export_v3_report_pdf
from report_generation.report_builder import MANDATORY_DISCLAIMER, V3ReportBuilder
from report_generation.templates import MODALITY_REPORT_TEMPLATES, get_modality_template

__all__ = [
    "MANDATORY_DISCLAIMER",
    "MODALITY_REPORT_TEMPLATES",
    "V3ReportBuilder",
    "export_v3_report_pdf",
    "format_condition_label",
    "get_modality_template",
    "highlight_html",
    "highlight_reportlab_xml",
    "render_v3_report_html",
]
