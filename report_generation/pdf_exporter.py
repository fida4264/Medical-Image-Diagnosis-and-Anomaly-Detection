"""
report_generation/pdf_exporter.py
=================================
Professional white/navy/teal ReportLab PDF exporter for V3.0 Two-Layer Medical Reports.
Includes Report ID, AI-generated draft banner, page numbers, embedded Original & Grad-CAM
images (when available), structured tables, verified references, and mandatory disclaimer.
Never fabricates hospital names, doctor names, signatures, or measurements.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Union
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from report_generation.highlighter import format_condition_label, highlight_reportlab_xml

NAVY = colors.HexColor("#0F172A")
TEAL = colors.HexColor("#0D9488")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_BORDER = colors.HexColor("#D97706")


def _draw_header_footer(canvas, doc, report_id: str) -> None:
    canvas.saveState()
    w, h = letter
    # Header bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, h - 28, w, 28, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 8.5)
    canvas.drawString(36, h - 18, "AI-GENERATED RESEARCH DRAFT — REQUIRES QUALIFIED MEDICAL PROFESSIONAL REVIEW")
    canvas.drawRightString(w - 36, h - 18, f"Report ID: {report_id}")

    # Footer with page number
    canvas.setStrokeColor(BORDER)
    canvas.line(36, 36, w - 36, 36)
    canvas.setFillColor(colors.HexColor("#475569"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(36, 22, "Medical Image Diagnosis & Anomaly Detection Platform (V3.0 Research Prototype)")
    canvas.drawRightString(w - 36, 22, f"Page {doc.page}")
    canvas.restoreState()


def export_v3_report_pdf(report: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """Render a V3 two-layer report dictionary into a styled ReportLab PDF."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report_id = str(report.get("report_id", "RPT-UNKNOWN"))
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("V3Title", parent=styles["Heading1"], textColor=NAVY, fontSize=16, spaceAfter=6)
    h2_style = ParagraphStyle("V3H2", parent=styles["Heading2"], textColor=TEAL, fontSize=12, spaceBefore=10, spaceAfter=4)
    h3_style = ParagraphStyle("V3H3", parent=styles["Heading3"], textColor=NAVY, fontSize=10, spaceBefore=6, spaceAfter=2)
    body_style = ParagraphStyle("V3Body", parent=styles["Normal"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1E293B"))
    warn_style = ParagraphStyle("V3Warn", parent=styles["Normal"], fontSize=8.5, leading=12, textColor=colors.HexColor("#78350F"))

    story: List[Any] = []

    # Title & Draft Banner
    story.append(Paragraph(escape(str(report.get("report_title", "AI-Assisted Medical Imaging Draft Report"))), title_style))
    banner_tbl = Table(
        [[Paragraph("<b>AI-GENERATED DRAFT:</b> For research and clinical decision support only. Not a confirmed diagnosis or signed medical report.", warn_style)]],
        colWidths=[7.3 * inch],
    )
    banner_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, WARN_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(banner_tbl)
    story.append(Spacer(1, 8))

    l1 = report.get("layer1_conventional_report") or {}
    pred_sum = report.get("prediction_summary") or {}
    primary_raw = pred_sum.get("primary_predicted_condition") or report.get("predicted_disease") or "Unavailable"
    primary_disp = pred_sum.get("primary_predicted_display") or format_condition_label(primary_raw)
    conf_disp = pred_sum.get("confidence_display") or report.get("confidence") or "UNAVAILABLE"
    alt_items = pred_sum.get("alternative_predicted_classes") or []
    alt_names = [str(a.get("class", "")) for a in alt_items if a.get("class")]
    tech_status = pred_sum.get("technical_assessment_status") or (l1.get("ai_observations") or {}).get("overall_technical_assessment", "Uncertain assessment")
    unc_status = pred_sum.get("uncertainty_status") or (l1.get("ai_observations") or {}).get("calibration_status", "UNAVAILABLE")

    # Prominent AI-Predicted Condition Header Badge
    pred_badge_style = ParagraphStyle(
        "V3PredBadge", parent=styles["Normal"], fontSize=12, leading=16, textColor=NAVY
    )
    pred_sub_style = ParagraphStyle(
        "V3PredSub", parent=styles["Normal"], fontSize=8, leading=11, textColor=colors.HexColor("#475569")
    )
    badge_tbl = Table(
        [
            [Paragraph(f'<b>AI-PREDICTED CONDITION:</b> <font backColor="#FEF3C7" color="#0F172A"><b> {escape(primary_disp)} </b></font>', pred_badge_style)],
            [Paragraph("AI-generated research prediction only — NOT a confirmed medical diagnosis.", pred_sub_style)],
        ],
        colWidths=[7.3 * inch],
    )
    badge_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFBEB")),
        ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#F59E0B")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(badge_tbl)
    story.append(Spacer(1, 8))

    # Prediction Summary Table
    alt_xml = ", ".join(
        f'<font backColor="#E0F2FE" color="#0F172A"><b> {escape(str(a.get("display") or format_condition_label(a.get("class"))))} </b></font> ({float(a.get("probability", 0.0)) * 100:.1f}%)'
        for a in alt_items
    ) or "None listed"
    sum_rows = [
        [Paragraph("<b>Primary Predicted Condition</b>", body_style), Paragraph(f'<font backColor="#FEF3C7" color="#0F172A"><b> {escape(primary_disp)} </b></font>', body_style)],
        [Paragraph("<b>Prediction Confidence</b>", body_style), Paragraph(escape(str(conf_disp)), body_style)],
        [Paragraph("<b>Alternative Predicted Classes</b>", body_style), Paragraph(alt_xml, body_style)],
        [Paragraph("<b>Technical Assessment &amp; Uncertainty</b>", body_style), Paragraph(escape(f"{tech_status} (Calibration: {unc_status})"), body_style)],
    ]
    sum_tbl = Table(sum_rows, colWidths=[2.3 * inch, 5.0 * inch])
    sum_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(sum_tbl)
    story.append(Spacer(1, 8))

    rid_info = l1.get("report_identification") or {}
    p_info = l1.get("patient_information") or {}
    e_info = l1.get("examination_information") or {}
    ai_obs = l1.get("ai_observations") or {}
    iq = l1.get("image_quality") or {}

    # Layer 1 Metadata Table
    story.append(Paragraph("LAYER 1: CONVENTIONAL MEDICAL IMAGING REPORT (AI DRAFT)", h2_style))
    meta_rows = [
        ["Report ID", report_id, "Request ID", str(rid_info.get("request_id", "N/A"))],
        ["Patient ID", str(p_info.get("patient_id", "Not supplied")), "Exam Date", str(e_info.get("examination_date", "Not supplied"))],
        ["Modality", str(e_info.get("imaging_modality", "Unknown")), "Body Region", str(e_info.get("body_region", "Not specified"))],
        ["Indication", str(e_info.get("clinical_indication", "Not supplied")), "Prior Studies", str(e_info.get("comparison_prior_studies", "None supplied"))],
        ["Image Quality", str(iq.get("status", "UNAVAILABLE")), "Assessment", str(ai_obs.get("overall_technical_assessment", "Uncertain"))],
    ]
    meta_tbl = Table(meta_rows, colWidths=[1.15 * inch, 2.5 * inch, 1.15 * inch, 2.5 * inch])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
        ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 6))

    story.append(Paragraph("Examination Technique", h3_style))
    story.append(Paragraph(escape(str(e_info.get("technique", ""))), body_style))

    story.append(Paragraph("Findings & AI Observations", h3_style))
    story.append(Paragraph(highlight_reportlab_xml(str(l1.get("findings", "")), primary_raw, alt_names), body_style))
    story.append(Paragraph(
        escape(
            f"OOD Status: {ai_obs.get('ood_status', 'UNAVAILABLE')} (score={ai_obs.get('ood_score', 'UNAVAILABLE')}, "
            f"threshold={ai_obs.get('ood_threshold', 'UNAVAILABLE')}) | "
            f"Anomaly Status: {ai_obs.get('anomaly_status', 'UNAVAILABLE')} (score={ai_obs.get('anomaly_score', 'UNAVAILABLE')}, "
            f"threshold={ai_obs.get('anomaly_threshold', 'UNAVAILABLE')}) | "
            f"Calibration: {ai_obs.get('calibration_status', 'UNAVAILABLE')}"
        ),
        body_style,
    ))

    story.append(Paragraph("Impression for Qualified Professional Review", h3_style))
    story.append(Paragraph(highlight_reportlab_xml(str(l1.get("impression_for_review", "")), primary_raw, alt_names), body_style))

    story.append(Paragraph("Recommendations", h3_style))
    story.append(Paragraph(escape(str(l1.get("recommendations", ""))), body_style))

    # Visual Artifacts (Original + Grad-CAM Overlay if present)
    vis = report.get("visual_artifacts") or {}
    orig_p = vis.get("original_path")
    ov_p = vis.get("overlay_path")
    img_cells = []
    if orig_p and Path(orig_p).exists():
        img_cells.append([Paragraph("<b>Original Image</b>", body_style), RLImage(str(orig_p), width=2.4 * inch, height=2.0 * inch)])
    if ov_p and Path(ov_p).exists():
        img_cells.append([Paragraph("<b>Grad-CAM Overlay</b>", body_style), RLImage(str(ov_p), width=2.4 * inch, height=2.0 * inch)])
    if img_cells:
        story.append(Spacer(1, 6))
        story.append(Paragraph("Visual Explainability Artifacts", h3_style))
        if len(img_cells) == 2:
            vis_tbl = Table([[img_cells[0][0], img_cells[1][0]], [img_cells[0][1], img_cells[1][1]]], colWidths=[3.5 * inch, 3.5 * inch])
        else:
            vis_tbl = Table([[img_cells[0][0]], [img_cells[0][1]]], colWidths=[3.5 * inch])
        vis_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("BOX", (0, 0), (-1, -1), 0.4, BORDER)]))
        story.append(vis_tbl)

    # Layer 2: AI-Assisted Educational Explanation
    l2 = report.get("layer2_ai_explanation") or {}
    sections = l2.get("sections") or {}
    story.append(Spacer(1, 10))
    story.append(Paragraph("LAYER 2: AI-ASSISTED MEDICAL EXPLANATION & EDUCATION", h2_style))
    sec_labels = [
        ("prediction_summary", "Predicted Condition Summary"),
        ("confidence_and_uncertainty", "Confidence & Uncertainty"),
        ("anomaly_and_ood_explanation", "Anomaly & OOD Technical Explanation"),
        ("gradcam_explanation", "Grad-CAM Explanation"),
        ("condition_education", "Condition Education"),
        ("symptoms_and_risk_factors", "Symptoms & Risk Factors"),
        ("potential_complications", "Potential Complications"),
        ("general_precautions", "General Precautions"),
        ("treatment_categories", "General Treatment Categories (Educational)"),
        ("procedures_education", "Relevant Procedures & Diagnostic Evaluations"),
    ]
    for key, label in sec_labels:
        if key in sections:
            story.append(Paragraph(label, h3_style))
            story.append(Paragraph(highlight_reportlab_xml(str(sections[key]), primary_raw, alt_names), body_style))

    # Verified References
    refs = l2.get("verified_references") or []
    story.append(Paragraph("Verified Medical References", h3_style))
    if refs:
        for r in refs:
            story.append(Paragraph(
                escape(f"- {r.get('title', '')} | {r.get('organization', '')} ({r.get('source_type', '')}, {r.get('review_date', '')}) — {r.get('url', '')}"),
                body_style,
            ))
    else:
        story.append(Paragraph("No verified condition-specific reference available in the local registry.", body_style))

    # Limitations & Mandatory Disclaimer
    story.append(Paragraph("Technical & Dataset Limitations", h3_style))
    for lim in l1.get("limitations") or []:
        story.append(Paragraph(escape(f"- {lim}"), body_style))

    story.append(Spacer(1, 8))
    disc_tbl = Table(
        [[Paragraph(f"<b>MANDATORY DISCLAIMER:</b> {escape(str(report.get('mandatory_disclaimer', '')))}", warn_style)]],
        colWidths=[7.3 * inch],
    )
    disc_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, WARN_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(disc_tbl)

    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_header_footer(c, d, report_id),
        onLaterPages=lambda c, d: _draw_header_footer(c, d, report_id),
    )
    return out_path
