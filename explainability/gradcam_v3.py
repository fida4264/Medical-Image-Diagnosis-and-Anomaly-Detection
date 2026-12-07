"""
explainability/gradcam_v3.py
============================
V3.0 Production Grad-CAM Explainability Engine.

Generates validated, non-blank visual saliency maps for compatible PyTorch CNN
architectures (ResNet-18, EfficientNet-B0, DenseNet, custom conv backbones):
  A. Original sanitized image
  B. Colormapped Grad-CAM heatmap
  C. Alpha-blended Original + Heatmap overlay
  D. Side-by-side downloadable comparison figure
  E. Cautious, non-diagnostic attention explanation

Scientific & Safety Guardrails:
  - Grad-CAM indicates spatial regions influencing the model's numerical prediction.
  - It does NOT independently prove the presence or anatomical boundary of disease.
  - Unsupported architectures (e.g., non-spatial/transformer models lacking conv maps)
    gracefully return available=False without fabricating decorative heatmaps.
"""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)

GRADCAM_LIMITATIONS_NOTE = (
    "Grad-CAM highlights image regions that most strongly influenced the model's "
    "numerical output for the selected class. It is an algorithmic attention aid "
    "and does not independently prove the presence, extent, or absence of pathology."
)


@dataclass
class GradCAMResultV3:
    """Structured result for V3.0 Grad-CAM generation."""
    available: bool
    target_layer: Optional[str] = None
    target_class_idx: Optional[int] = None
    target_class_name: Optional[str] = None
    alpha: float = 0.45
    colormap: str = "jet"
    original_path: Optional[str] = None
    heatmap_path: Optional[str] = None
    overlay_path: Optional[str] = None
    comparison_path: Optional[str] = None
    original_size: Optional[Tuple[int, int]] = None
    heatmap_min: Optional[float] = None
    heatmap_max: Optional[float] = None
    heatmap_mean: Optional[float] = None
    center_focus_ratio: Optional[float] = None
    explanation: str = ""
    unavailable_reason: Optional[str] = None
    limitations_notice: str = GRADCAM_LIMITATIONS_NOTE
    validation_passed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_target_conv_layer(model: nn.Module) -> Tuple[Optional[nn.Module], Optional[str]]:
    """
    Resolve the final spatial convolutional layer for supported PyTorch models.

    Returns:
        (layer_module, human_readable_name) or (None, None) if unsupported.
    """
    if model is None or not isinstance(model, nn.Module):
        return None, None

    # 1. V2BaselineModel (ResNet-18 or EfficientNet-B0)
    if hasattr(model, "backbone") and isinstance(model.backbone, nn.Sequential) and len(model.backbone) > 0:
        last_block = model.backbone[-1]
        if _contains_conv2d(last_block):
            model_name = getattr(model, "model_name", "backbone")
            return last_block, f"{model_name}.backbone[-1]"

    # 2. Standard torchvision ResNet
    if hasattr(model, "layer4") and isinstance(model.layer4, nn.Module) and _contains_conv2d(model.layer4):
        return model.layer4, "layer4"

    # 3. Standard torchvision DenseNet / EfficientNet / VGG / MobileNet (.features)
    if hasattr(model, "features") and isinstance(model.features, nn.Module):
        if isinstance(model.features, nn.Sequential) and len(model.features) > 0:
            return model.features[-1], "features[-1]"
        if _contains_conv2d(model.features):
            return model.features, "features"

    # 4. Generic fallback: last Conv2d module in named_modules()
    last_conv_name: Optional[str] = None
    last_conv_mod: Optional[nn.Module] = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            last_conv_name = name
            last_conv_mod = mod
    if last_conv_mod is not None:
        return last_conv_mod, last_conv_name

    return None, None


def _contains_conv2d(module: nn.Module) -> bool:
    return any(isinstance(m, nn.Conv2d) for m in module.modules())


def _get_colormap(name: str):
    import matplotlib
    try:
        return matplotlib.colormaps[name]
    except (AttributeError, KeyError):
        import matplotlib.cm as cm
        return cm.get_cmap(name)


def blend_heatmap_overlay(
    original_image: Image.Image,
    heatmap_norm: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> Tuple[Image.Image, Image.Image]:
    """
    Render colormapped heatmap PIL image and alpha-blended overlay PIL image
    matching the exact (W, H) dimensions of `original_image`.

    Returns:
        (heatmap_pil_rgb, overlay_pil_rgb)
    """
    alpha = float(max(0.05, min(0.95, alpha)))
    orig_rgb = original_image.convert("RGB")
    w, h = orig_rgb.size

    hm_uint8 = np.clip(heatmap_norm * 255.0, 0, 255).astype(np.uint8)
    hm_resized = np.asarray(
        Image.fromarray(hm_uint8, mode="L").resize((w, h), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    cmap = _get_colormap(colormap)
    colored = (cmap(hm_resized)[:, :, :3] * 255.0).astype(np.uint8)
    heatmap_pil = Image.fromarray(colored, mode="RGB")
    overlay_pil = Image.blend(orig_rgb, heatmap_pil, alpha=alpha)
    return heatmap_pil, overlay_pil


def build_comparison_image(
    original_pil: Image.Image,
    heatmap_pil: Image.Image,
    overlay_pil: Image.Image,
    title_text: str = "Grad-CAM Visual Explainability",
) -> Image.Image:
    """Create a 3-panel side-by-side comparison PNG for clean download/export."""
    w, h = original_pil.size
    # Normalize display height to max 512px while keeping aspect ratio
    scale = min(1.0, 448.0 / max(w, h))
    pw, ph = max(128, int(w * scale)), max(128, int(h * scale))

    p_orig = original_pil.convert("RGB").resize((pw, ph), Image.BILINEAR)
    p_hm = heatmap_pil.convert("RGB").resize((pw, ph), Image.BILINEAR)
    p_ov = overlay_pil.convert("RGB").resize((pw, ph), Image.BILINEAR)

    pad = 16
    header_h = 44
    label_h = 26
    canvas_w = pad * 4 + pw * 3
    canvas_h = header_h + label_h + ph + pad * 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 14), title_text, fill=(248, 250, 252))

    panels = [
        ("ORIGINAL IMAGE", p_orig),
        ("GRAD-CAM HEATMAP", p_hm),
        ("IMAGE + OVERLAY", p_ov),
    ]
    for idx, (lbl, panel) in enumerate(panels):
        x = pad + idx * (pw + pad)
        draw.text((x, header_h + 4), lbl, fill=(148, 163, 184))
        canvas.paste(panel, (x, header_h + label_h))

    return canvas


def validate_generated_image(img: Image.Image, expected_size: Tuple[int, int]) -> bool:
    """Verify generated image has exact expected dimensions and non-empty variance."""
    if img is None or img.size != expected_size:
        return False
    arr = np.asarray(img, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return False
    if float(arr.std()) < 1e-4:
        return False
    return True


def image_to_base64_png(img: Image.Image) -> str:
    """Encode PIL Image to base64 PNG string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class GradCAMV3Engine:
    """
    Architecture-aware Grad-CAM generator with strict validation and file export.
    """

    def __init__(self, output_root: Optional[Path] = None, device: str = "cpu") -> None:
        root = Path(__file__).resolve().parent.parent
        self.output_root = Path(output_root) if output_root else (root / "outputs" / "v3_gradcam")
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)

    @torch.enable_grad()
    def generate_for_image(
        self,
        model: nn.Module,
        original_image: Image.Image,
        input_tensor: torch.Tensor,
        request_id: str,
        class_names: Optional[List[str]] = None,
        target_class_idx: Optional[int] = None,
        alpha: float = 0.45,
        colormap: str = "jet",
        task: str = "multiclass",
    ) -> GradCAMResultV3:
        """
        Compute Grad-CAM heatmap, validate outputs, and save Original/Heatmap/Overlay/Comparison PNGs.
        """
        target_layer, layer_name = resolve_target_conv_layer(model)
        if target_layer is None:
            return GradCAMResultV3(
                available=False,
                unavailable_reason="Model architecture does not expose a spatial convolutional layer compatible with Grad-CAM.",
                explanation="Grad-CAM explainability is unavailable for this model architecture.",
            )

        if input_tensor is None or not isinstance(input_tensor, torch.Tensor):
            return GradCAMResultV3(
                available=False,
                target_layer=layer_name,
                unavailable_reason="Invalid input tensor for Grad-CAM computation.",
                explanation="Grad-CAM explainability could not be computed due to missing input tensor.",
            )

        orig_rgb = original_image.convert("RGB")
        orig_w, orig_h = orig_rgb.size

        tensor = input_tensor.to(self.device)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.shape[1] == 1:
            tensor = tensor.repeat(1, 3, 1, 1)
        elif tensor.shape[1] > 3:
            tensor = tensor[:, :3, :, :]
        tensor = tensor.detach().clone().requires_grad_(True)

        model = model.to(self.device)
        model.eval()

        activations_box: Dict[str, Optional[torch.Tensor]] = {"val": None}
        gradients_box: Dict[str, Optional[torch.Tensor]] = {"val": None}

        def _fwd_hook(_mod, _inp, out):
            activations_box["val"] = out.detach()

        def _bwd_hook(_mod, _grad_in, grad_out):
            if grad_out and grad_out[0] is not None:
                gradients_box["val"] = grad_out[0].detach()

        fwd_handle = target_layer.register_forward_hook(_fwd_hook)
        bwd_handle = target_layer.register_full_backward_hook(_bwd_hook)

        try:
            model.zero_grad(set_to_none=True)
            logits = model(tensor)

            if logits.dim() == 1:
                logits = logits.unsqueeze(0)
            num_outputs = int(logits.shape[1])

            if target_class_idx is not None:
                cls_idx = int(max(0, min(num_outputs - 1, target_class_idx)))
            else:
                if task == "multilabel":
                    probs = torch.sigmoid(logits)
                    cls_idx = int(probs.argmax(dim=1).item())
                else:
                    cls_idx = int(logits.argmax(dim=1).item())

            score = logits[0, cls_idx]
            score.backward()

            activations = activations_box["val"]
            gradients = gradients_box["val"]

            if activations is None or gradients is None:
                return GradCAMResultV3(
                    available=False,
                    target_layer=layer_name,
                    target_class_idx=cls_idx,
                    unavailable_reason="Forward/backward hooks did not capture spatial activations or gradients.",
                    explanation="Grad-CAM explainability is unavailable because gradients could not be captured.",
                )

            if activations.dim() != 4 or gradients.dim() != 4:
                return GradCAMResultV3(
                    available=False,
                    target_layer=layer_name,
                    target_class_idx=cls_idx,
                    unavailable_reason=f"Expected 4D activation maps, got {tuple(activations.shape)}.",
                    explanation="Grad-CAM is only supported for 2D spatial convolutional feature maps.",
                )

            # Channel weights via global average pooling of gradients
            weights = gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            raw_cam = (weights * activations).sum(dim=1, keepdim=True)  # (1, 1, H', W')
            cam = F.relu(raw_cam)

            # Fallback for suppressing/negative-only class correlations when raw_cam has spatial variance
            polarity_note = ""
            if float(cam.max() - cam.min()) < 1e-8:
                raw_span = float(raw_cam.max() - raw_cam.min())
                if np.isfinite(raw_span) and raw_span >= 1e-8:
                    cam = raw_cam - raw_cam.min()
                    polarity_note = " (relative spatial attribution; no strictly positive ReLU activation for this class)"
                else:
                    return GradCAMResultV3(
                        available=False,
                        target_layer=layer_name,
                        target_class_idx=cls_idx,
                        unavailable_reason="Degenerate/flat Grad-CAM activation map (zero gradient variance).",
                        explanation="Grad-CAM produced no discriminative spatial activation for this input.",
                    )

            # Upsample to tensor spatial size
            in_h, in_w = int(tensor.shape[2]), int(tensor.shape[3])
            cam_up = F.interpolate(cam, size=(in_h, in_w), mode="bilinear", align_corners=False)
            cam_np = cam_up.squeeze().cpu().numpy().astype(np.float32)

            cam_min = float(np.min(cam_np))
            cam_max = float(np.max(cam_np))
            if not np.isfinite(cam_min) or not np.isfinite(cam_max) or (cam_max - cam_min) < 1e-8:
                return GradCAMResultV3(
                    available=False,
                    target_layer=layer_name,
                    target_class_idx=cls_idx,
                    unavailable_reason="Degenerate/flat Grad-CAM activation map (zero gradient variance).",
                    explanation="Grad-CAM produced no discriminative spatial activation for this input.",
                )

            heatmap_norm = np.clip((cam_np - cam_min) / (cam_max - cam_min), 0.0, 1.0)

            # Render heatmap, overlay, and comparison PNGs at exact original image size
            heatmap_pil, overlay_pil = blend_heatmap_overlay(
                original_image=orig_rgb,
                heatmap_norm=heatmap_norm,
                alpha=alpha,
                colormap=colormap,
            )

            cls_name = (
                class_names[cls_idx]
                if (class_names and 0 <= cls_idx < len(class_names))
                else f"class_{cls_idx}"
            )

            # Validate outputs before saving
            if not (
                validate_generated_image(heatmap_pil, (orig_w, orig_h))
                and validate_generated_image(overlay_pil, (orig_w, orig_h))
            ):
                return GradCAMResultV3(
                    available=False,
                    target_layer=layer_name,
                    target_class_idx=cls_idx,
                    target_class_name=cls_name,
                    unavailable_reason="Generated Grad-CAM image failed dimension or non-blank validation.",
                    explanation="Grad-CAM output validation failed.",
                )

            req_dir = self.output_root / str(request_id)
            req_dir.mkdir(parents=True, exist_ok=True)

            orig_path = req_dir / "original.png"
            hm_path = req_dir / "heatmap.png"
            ov_path = req_dir / "overlay.png"
            cmp_path = req_dir / "comparison.png"

            orig_rgb.save(orig_path, format="PNG")
            heatmap_pil.save(hm_path, format="PNG")
            overlay_pil.save(ov_path, format="PNG")

            comp_pil = build_comparison_image(
                orig_rgb,
                heatmap_pil,
                overlay_pil,
                title_text=f"Grad-CAM ({cls_name} | {layer_name} | alpha={alpha:.2f})",
            )
            comp_pil.save(cmp_path, format="PNG")

            # Compute spatial concentration heuristic (center 40% box vs full map mean)
            h_hm, w_hm = heatmap_norm.shape
            y0, y1 = int(h_hm * 0.3), int(h_hm * 0.7)
            x0, x1 = int(w_hm * 0.3), int(w_hm * 0.7)
            center_mean = float(heatmap_norm[y0:y1, x0:x1].mean()) if (y1 > y0 and x1 > x0) else 0.0
            overall_mean = float(heatmap_norm.mean())
            center_ratio = round(center_mean / (overall_mean + 1e-6), 3)

            focus_desc = (
                "predominantly central"
                if center_ratio > 1.15
                else ("diffuse across multiple regions" if overall_mean > 0.35 else "localized/peripheral")
            )
            explanation = (
                f"Grad-CAM saliency for target class '{cls_name}' (layer '{layer_name}') shows "
                f"{focus_desc} activation (mean intensity={overall_mean:.3f}, center ratio={center_ratio:.2f}){polarity_note}. "
                f"{GRADCAM_LIMITATIONS_NOTE}"
            )

            return GradCAMResultV3(
                available=True,
                target_layer=layer_name,
                target_class_idx=cls_idx,
                target_class_name=cls_name,
                alpha=round(float(alpha), 2),
                colormap=colormap,
                original_path=str(orig_path),
                heatmap_path=str(hm_path),
                overlay_path=str(ov_path),
                comparison_path=str(cmp_path),
                original_size=(orig_w, orig_h),
                heatmap_min=round(float(heatmap_norm.min()), 4),
                heatmap_max=round(float(heatmap_norm.max()), 4),
                heatmap_mean=round(overall_mean, 4),
                center_focus_ratio=center_ratio,
                explanation=explanation,
                validation_passed=True,
            )

        except Exception as exc:
            logger.warning(f"Grad-CAM V3 generation failed: {exc}")
            return GradCAMResultV3(
                available=False,
                target_layer=layer_name,
                unavailable_reason=f"Grad-CAM execution error: {exc}",
                explanation="Grad-CAM explainability failed during gradient computation.",
            )
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            model.zero_grad(set_to_none=True)
