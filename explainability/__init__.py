"""
explainability — V3.0 Visual Explainability Subsystem (Grad-CAM).
Provides validated, architecture-aware Grad-CAM heatmaps, overlays,
side-by-side comparison exports, and non-diagnostic attention summaries.
"""

from explainability.gradcam_v3 import (
    GradCAMResultV3,
    GradCAMV3Engine,
    blend_heatmap_overlay,
    resolve_target_conv_layer,
)

__all__ = [
    "GradCAMResultV3",
    "GradCAMV3Engine",
    "blend_heatmap_overlay",
    "resolve_target_conv_layer",
]
