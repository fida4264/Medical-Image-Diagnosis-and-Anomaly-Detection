"""
about_tab.py — Platform Architecture & Documentation UI tab
"""
import gradio as gr
from ui.ui_configuration import (
    PLATFORM_NAME,
    PLATFORM_VERSION,
    APP_DESCRIPTION,
    DEVELOPER_NAME,
    INSTITUTION,
    DEPARTMENT,
    TECH_STACK,
)


def build_about_tab():
    """Build about page displaying platform architecture, technology stack, and developer credits."""
    with gr.Column():
        gr.HTML(
            f"""
            <div class="about-hero">
                <div class="about-hero-title">{PLATFORM_NAME}</div>
                <div class="about-hero-sub">Production-Grade Medical AI Engine & Anomaly Detection Framework</div>
                <div style="margin-top: 12px;">
                    <span class="badge badge-info">{PLATFORM_VERSION}</span>
                    <span class="badge badge-success">Architecture Locked</span>
                    <span class="badge badge-low">20 Modules Verified</span>
                </div>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### 📖 Executive Overview")
                gr.Markdown(APP_DESCRIPTION)

                gr.Markdown("### 🏗️ Core Architecture Principles (V3.0)")
                gr.Markdown(
                    """
                    1. **Validated V2/V3 Inference**: 7 modality-specific ResNet-18 models with deterministic preprocessing (`224x224` RGB).
                    2. **Confidence & Calibration**: Temperature scaling (clamped `T >= 1.0` to prevent artificial sharpening) and per-label Retina sigmoid thresholds.
                    3. **Separated Technical Assessment**: Independent evaluation of Classification Confidence, Image Quality, OOD Score, Reference Anomaly Score, and Calibration Status.
                    4. **Grad-CAM Explainability**: Layer-specific saliency maps (`Original | Heatmap | Overlay`) with opacity control and download.
                    5. **Intelligent Report Generation**: Two-layer conventional medical-style draft reports + validated educational explanations + styled PDF export.
                    """
                )

            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ Technology Stack")
                stack_html = "<div style='display: flex; flex-wrap: wrap; gap: 8px;'>"
                for name, icon in TECH_STACK:
                    stack_html += f"""
                    <span class="badge badge-info" style="font-size: 13px; padding: 6px 14px;">
                        {icon} {name}
                    </span>
                    """
                stack_html += "</div>"
                gr.HTML(stack_html)

                gr.HTML("<div style='height: 20px;'></div>")

                gr.Markdown("### 👨‍💻 Developer & Project Credits")
                gr.HTML(
                    f"""
                    <div class="chart-card">
                        <div class="info-row">
                            <span class="info-label">Developer</span>
                            <span class="info-value">{DEVELOPER_NAME}</span>
                        </div>
                        <div class="info-row">
                            <span class="info-label">Department</span>
                            <span class="info-value">{DEPARTMENT}</span>
                        </div>
                        <div class="info-row">
                            <span class="info-label">Institution</span>
                            <span class="info-value">{INSTITUTION}</span>
                        </div>
                        <div class="info-row">
                            <span class="info-label">License</span>
                            <span class="info-value">MIT / Academic Research</span>
                        </div>
                    </div>
                    """
                )
