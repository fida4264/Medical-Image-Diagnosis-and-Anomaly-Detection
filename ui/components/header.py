"""
header.py — Header component for Medical AI Web App
"""
import gradio as gr
from ui.ui_configuration import PLATFORM_NAME, PLATFORM_SUBTITLE, PLATFORM_VERSION


def build_header():
    """Build sticky medical dashboard header with theme toggle."""
    gr.HTML(
        f"""
        <header class="med-header med-anim-header">
            <div class="med-header-inner">
                <div class="med-header-logo">🏥</div>
                <div class="med-header-text">
                    <h1>{PLATFORM_NAME}</h1>
                    <p>{PLATFORM_SUBTITLE}</p>
                </div>
                <div class="med-header-actions">
                    <button id="med-theme-toggle" class="med-theme-toggle" type="button"
                            onclick="window.__toggleMedTheme && window.__toggleMedTheme()"
                            aria-label="Toggle color theme" aria-pressed="false"
                            title="Switch to Light Mode">
                        <span class="theme-toggle-icon">☀️</span>
                        <span class="theme-toggle-label">Light Mode</span>
                    </button>
                    <div class="med-header-badge">
                        {PLATFORM_VERSION} • System Active
                    </div>
                </div>
            </div>
        </header>
        """
    )
