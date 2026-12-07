"""
report_generation/html_renderer.py
==================================
Renders a V3.0 two-layer report dictionary into styled, accessible HTML
with consistent disease-name highlighting matching the PDF output.
"""

from __future__ import annotations

import html
from typing import Any, Dict, List

from report_generation.highlighter import format_condition_label, highlight_html


def render_v3_report_html(report: Dict[str, Any]) -> str:
    """Render V3.0 report dict to styled HTML with disease-name highlighting."""
    l1 = report.get("layer1_conventional_report") or {}
    pred_sum = report.get("prediction_summary") or {}

    primary_raw = pred_sum.get("primary_predicted_condition") or report.get("predicted_disease") or "Unavailable"
    primary_disp = pred_sum.get("primary_predicted_display") or format_condition_label(primary_raw)
    conf_disp = pred_sum.get("confidence_display") or report.get("confidence") or "UNAVAILABLE"
    tech_status = pred_sum.get("technical_assessment_status") or (l1.get("ai_observations") or {}).get("overall_technical_assessment", "Uncertain assessment")
    unc_status = pred_sum.get("uncertainty_status") or (l1.get("ai_observations") or {}).get("calibration_status", "UNAVAILABLE")

    alt_items: List[Dict[str, Any]] = pred_sum.get("alternative_predicted_classes") or []
    alt_names = [str(a.get("class", "")) for a in alt_items if a.get("class")]

    modality_disp = (l1.get("examination_information") or {}).get("imaging_modality") or str(report.get("modality", "Unknown")).replace("_", " ").title()
    report_id = str(report.get("report_id") or report.get("case_id") or "N/A")
    findings_raw = l1.get("findings") or report.get("clinical_note") or "—"
    impression_raw = l1.get("impression_for_review") or report.get("clinical_note") or "—"
    disclaimer = report.get("mandatory_disclaimer") or (
        "This document is an AI-generated research and decision-support draft. "
        "It is not a confirmed diagnosis. All findings must be reviewed by a qualified medical specialist."
    )

    findings_hl = highlight_html(findings_raw, primary_raw, alt_names)
    impression_hl = highlight_html(impression_raw, primary_raw, alt_names)

    alt_badges_html = "".join(
        f'<span class="ai-alt-badge" style="display:inline-block;background:#E0F2FE;color:#0F172A;'
        f'border:1px solid #7DD3FC;border-radius:6px;padding:3px 9px;margin:2px 6px 2px 0;'
        f'font-size:12px;font-weight:600;">'
        f"{html.escape(str(a.get('display') or format_condition_label(a.get('class'))))} "
        f"({float(a.get('probability', 0.0)) * 100:.1f}%)</span>"
        for a in alt_items
    ) or '<span style="color:#94a3b8;font-size:12px;">None listed.</span>'

    return f"""
    <div class="result-card v3-report-card">
      <div class="result-card-header">
        <span style="font-size:22px;">📋</span>
        <span class="result-card-title">{html.escape(str(report.get('report_title', 'Medical AI Draft Report')))} — #{html.escape(report_id[:12])}</span>
      </div>

      <!-- 1. Prominent AI-Predicted Condition Header Badge -->
      <div class="ai-predicted-banner" style="background:var(--report-banner-bg, linear-gradient(90deg,#0F172A,#1E293B));border:1.5px solid #F59E0B;border-radius:10px;padding:14px 18px;margin:10px 0 16px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;">
        <div>
          <div style="font-size:10px;font-weight:700;color:var(--report-banner-label, #FBBF24);letter-spacing:1.2px;text-transform:uppercase;">
            AI-PREDICTED CONDITION (UNCONFIRMED DRAFT — NOT A CLINICAL DIAGNOSIS)
          </div>
          <div style="margin-top:6px;display:inline-block;background:#FEF3C7;color:#0F172A;font-size:20px;font-weight:800;padding:4px 12px;border-radius:6px;border:1px solid #F59E0B;">
            AI-PREDICTED CONDITION: {html.escape(primary_disp)}
          </div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:10px;color:var(--text-muted, #94A3B8);text-transform:uppercase;font-weight:700;">Modality</div>
          <div style="font-size:15px;font-weight:700;color:var(--report-banner-value, #F8FAFC);">{html.escape(str(modality_disp))}</div>
        </div>
      </div>

      <!-- 2. Prediction Summary Grid -->
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:4px 0 16px;">
        <div class="v3-report-box" style="background:var(--bg-elevated, #0F172A);border-radius:10px;padding:14px;">
          <div style="font-size:10px;color:var(--text-muted, #94a3b8);font-weight:700;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">Primary Predicted Disease</div>
          <div><span class="ai-pred-highlight" style="background:#FEF3C7;color:#0F172A;font-weight:700;padding:2px 8px;border-radius:4px;border:1px solid #F59E0B;font-size:15px;">{html.escape(primary_disp)}</span></div>
        </div>
        <div class="v3-report-box" style="background:var(--bg-elevated, #0F172A);border-radius:10px;padding:14px;">
          <div style="font-size:10px;color:var(--text-muted, #94a3b8);font-weight:700;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">Prediction Confidence</div>
          <div style="font-size:17px;font-weight:800;color:var(--accent-light, #38BDF8);">{html.escape(str(conf_disp))}</div>
        </div>
        <div class="v3-report-box" style="background:var(--bg-elevated, #0F172A);border-radius:10px;padding:14px;">
          <div style="font-size:10px;color:var(--text-muted, #94a3b8);font-weight:700;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">Technical Assessment &amp; Uncertainty</div>
          <div style="font-size:13px;font-weight:700;color:var(--text-primary, #F8FAFC);">{html.escape(str(tech_status))}</div>
          <div style="font-size:11px;color:var(--text-muted, #94a3b8);margin-top:2px;">Calibration: {html.escape(str(unc_status))}</div>
        </div>
        <div class="v3-report-box" style="background:var(--bg-elevated, #0F172A);border-radius:10px;padding:14px;">
          <div style="font-size:10px;color:var(--text-muted, #94a3b8);font-weight:700;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">Alternative Predicted Classes</div>
          <div>{alt_badges_html}</div>
        </div>
      </div>

      <!-- 3. Highlighted Findings & Impression -->
      <div style="margin-bottom:12px;">
        <div style="font-size:11px;color:#94a3b8;font-weight:700;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">AI-Generated Findings</div>
        <div style="font-size:13px;color:#e2e8f0;line-height:1.75;background:var(--navy-800);border-radius:10px;padding:14px;">{findings_hl}</div>
      </div>

      <div style="margin-bottom:12px;">
        <div style="font-size:11px;color:#94a3b8;font-weight:700;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">Impression for Qualified Professional Review</div>
        <div style="font-size:13px;color:#e2e8f0;line-height:1.75;background:var(--navy-800);border-radius:10px;padding:14px;">{impression_hl}</div>
      </div>

      <div class="alert-warning" style="margin-top:16px;">
        ⚠️ <strong>Mandatory Disclaimer:</strong> {html.escape(str(disclaimer))}
      </div>
    </div>
    """
