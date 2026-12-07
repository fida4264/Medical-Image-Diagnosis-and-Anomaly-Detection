# V3.0 Grad-CAM Explainability (`explainability/gradcam_v3.py`)

## 1. Overview

In V2.0, Grad-CAM existed only as an offline batch script (`calibration/v2_phase7/gradcam.py`), and the V1 UI displayed the original image as a fallback when `heatmap_path` was `None`. V3.0 introduces `GradCAMV3Engine` (`explainability/gradcam_v3.py`), wired directly into `V2InferencePipeline` and exposed via `/api/v2/predict`, `/api/v2/gradcam`, `/api/v2/gradcam/{request_id}/{kind}`, and the Gradio Explainability tab.

## 2. Pipeline Steps

1. **Architecture-Aware Layer Resolution (`resolve_target_conv_layer`)**: Targets `backbone[-1]` (`layer4` for ResNet-18, final MBConv block for EfficientNet-B0), `layer4`, `.features[-1]`, or the last `nn.Conv2d`. Non-spatial architectures (e.g., MLPs) gracefully return `available=False`.
2. **Channel & Tensor Handling**: Normalizes 1-channel grayscale and 4-channel RGBA inputs cleanly to 3 channels.
3. **Gradient Capture**: Uses RAII `register_forward_hook` and `register_full_backward_hook` with `finally` cleanup.
4. **Channel Weighting & Normalization**: Global-average-pools gradients (`alpha`), computes weighted activation map, applies ReLU (with relative spatial fallback if ReLU yields zero while raw weighted map has spatial variance), and rejects degenerate/flat maps (`span < 1e-8`).
5. **Validation & Export**: Renders `original.png`, `heatmap.png` (`jet`), `overlay.png` (configurable `alpha`), and 3-panel `comparison.png`, verifying exact `(W, H)` dimensions and non-blank pixel variance before returning paths.

## 3. Scientific Limitation

Grad-CAM highlights spatial regions that most strongly influenced the model's numerical prediction; it does **not** independently prove the presence, boundary, or absence of pathology.
