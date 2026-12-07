"""
tests/test_v3_gradcam.py
========================
Phase 2 Test Suite: V3.0 Grad-CAM Explainability Engine, API & Bridge Integration.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app
from api.settings import settings
from explainability.gradcam_v3 import GradCAMV3Engine, resolve_target_conv_layer, validate_generated_image
from pipeline_v2.config import MODALITY_SETTINGS, SUPPORTED_MODALITIES
from training.v2_baseline.model_factory import create_baseline_model
from training.v2_baseline.transforms import get_transforms
from ui.backend_bridge import reblend_gradcam_overlay, run_v2_hardened_prediction


def _make_textured_image(width: int = 256, height: int = 192, mode: str = "RGB") -> Image.Image:
    rng = np.random.default_rng(123)
    arr = rng.integers(20, 220, size=(height, width, 3), dtype=np.uint8)
    # Add a central bright lesion-like region so gradients are strongly non-flat
    arr[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 240
    img = Image.fromarray(arr, mode="RGB")
    if mode != "RGB":
        return img.convert(mode)
    return img


class _UnsupportedMLP(nn.Module):
    """Non-convolutional model lacking spatial 2D conv layers."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 224 * 224, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@pytest.mark.parametrize("modality", SUPPORTED_MODALITIES)
def test_gradcam_v3_all_seven_modalities(tmp_path: Path, modality: str):
    """Verify Grad-CAM V3 generates valid, non-blank PNGs for all 7 real trained modality models."""
    from ood_detection.modality_adapter import ModalityAdapter

    cfg = MODALITY_SETTINGS[modality]
    adapter = ModalityAdapter(modality=modality, device="cpu", use_calibrated=True)
    engine = GradCAMV3Engine(output_root=tmp_path)
    orig = _make_textured_image(260, 200, mode="RGB")
    tensor = adapter.transform(orig).unsqueeze(0)

    res = engine.generate_for_image(
        model=adapter.model,
        original_image=orig,
        input_tensor=tensor,
        request_id=f"req-{modality}",
        class_names=cfg["classes"],
        target_class_idx=None,
        alpha=0.45,
        task=cfg["task"],
    )

    assert res.available is True, f"[{modality}] failed: {res.unavailable_reason}"
    assert res.validation_passed is True
    assert res.target_layer == "resnet18.backbone[-1]"
    assert res.original_size == (260, 200)
    assert res.heatmap_max > res.heatmap_min

    for p_str in (res.original_path, res.heatmap_path, res.overlay_path, res.comparison_path):
        assert p_str is not None and Path(p_str).exists()

    with Image.open(res.overlay_path) as ov:
        assert ov.size == (260, 200)
        assert validate_generated_image(ov, (260, 200))

    assert "does not independently prove" in res.explanation


def test_gradcam_v3_efficientnet_b0_compatibility(tmp_path: Path):
    """Verify Grad-CAM V3 works with EfficientNet-B0 architecture when weights are non-vanishing."""
    torch.manual_seed(42)
    model = create_baseline_model(
        model_name="efficientnet_b0",
        num_classes=4,
        pretrained=False,
        task="multiclass",
    )
    # Populate BatchNorm running stats as happens during training
    model.train()
    with torch.no_grad():
        _ = model(torch.randn(4, 3, 224, 224))
    model.eval()

    layer, name = resolve_target_conv_layer(model)
    assert layer is not None and "efficientnet_b0" in name

    engine = GradCAMV3Engine(output_root=tmp_path)
    orig = _make_textured_image(224, 224)
    tensor = get_transforms(is_train=False)(orig).unsqueeze(0)
    res = engine.generate_for_image(
        model=model,
        original_image=orig,
        input_tensor=tensor,
        request_id="req-effnet",
        class_names=["a", "b", "c", "d"],
    )
    assert res.available is True, f"EfficientNet Grad-CAM failed: {res.unavailable_reason}"
    assert res.validation_passed is True


def test_gradcam_v3_handles_single_channel_and_rgba_inputs(tmp_path: Path):
    """Verify Grad-CAM V3 handles grayscale (1-ch) and RGBA (4-ch) tensors cleanly."""
    model = create_baseline_model("resnet18", num_classes=2, pretrained=False, task="binary")
    engine = GradCAMV3Engine(output_root=tmp_path)

    gray_img = _make_textured_image(224, 224, mode="L")
    gray_tensor = torch.randn(1, 1, 224, 224)
    res_gray = engine.generate_for_image(
        model=model,
        original_image=gray_img,
        input_tensor=gray_tensor,
        request_id="req-gray",
        class_names=["normal", "hemorrhage"],
    )
    assert res_gray.available is True

    rgba_img = _make_textured_image(224, 224, mode="RGBA")
    rgba_tensor = torch.randn(1, 4, 224, 224)
    res_rgba = engine.generate_for_image(
        model=model,
        original_image=rgba_img,
        input_tensor=rgba_tensor,
        request_id="req-rgba",
        class_names=["normal", "hemorrhage"],
    )
    assert res_rgba.available is True


def test_gradcam_v3_unsupported_architecture_returns_unavailable(tmp_path: Path):
    """Verify unsupported non-CNN models return available=False without fake heatmaps."""
    mlp = _UnsupportedMLP(num_classes=4)
    engine = GradCAMV3Engine(output_root=tmp_path)
    orig = _make_textured_image(224, 224)
    tensor = torch.randn(1, 3, 224, 224)

    res = engine.generate_for_image(
        model=mlp,
        original_image=orig,
        input_tensor=tensor,
        request_id="req-mlp",
    )
    assert res.available is False
    assert res.heatmap_path is None
    assert res.overlay_path is None
    assert res.unavailable_reason is not None


def test_gradcam_v3_reblend_and_api_end_to_end(tmp_path: Path):
    """Verify V2 API /api/v2/gradcam, artifact download, /predict, and UI reblend."""
    orig_auth = settings.AUTH_REQUIRED
    settings.AUTH_REQUIRED = False
    try:
        app = create_app()
        client = TestClient(app)

        img = _make_textured_image(224, 224)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        # 1. /api/v2/predict returns GradCAMOutput
        r_pred = client.post(
            "/api/v2/predict",
            files={"file": ("scan.png", img_bytes, "image/png")},
            data={"modality": "brain_mri", "include_gradcam": "true", "gradcam_alpha": "0.5"},
        )
        assert r_pred.status_code == 200
        data = r_pred.json()
        assert data["gradcam"] is not None
        assert data["gradcam"]["available"] is True
        req_id = data["request_id"]

        # 2. Download heatmap, overlay, original, comparison PNGs
        for kind in ("original", "heatmap", "overlay", "comparison"):
            r_dl = client.get(f"/api/v2/gradcam/{req_id}/{kind}")
            assert r_dl.status_code == 200
            assert r_dl.headers["content-type"] == "image/png"
            assert len(r_dl.content) > 500

        # 3. Dedicated /api/v2/gradcam endpoint
        r_cam = client.post(
            "/api/v2/gradcam",
            files={"file": ("scan.png", img_bytes, "image/png")},
            data={"modality": "chest_xray", "alpha": "0.4"},
        )
        assert r_cam.status_code == 200
        cam_json = r_cam.json()
        assert cam_json["available"] is True

        # 4. UI bridge reblend
        reblended = reblend_gradcam_overlay(
            cam_json["original_path"],
            cam_json["heatmap_path"],
            alpha=0.7,
        )
        assert reblended is not None and Path(reblended).exists()

        # 5. UI bridge prediction returns gradcam paths
        img_path = tmp_path / "ui_scan.png"
        img.save(img_path)
        ok, ui_res, err = run_v2_hardened_prediction(str(img_path), "brain_mri")
        assert ok is True and err == ""
        assert ui_res["gradcam_available"] is True
        assert Path(ui_res["gradcam_heatmap"]).exists()
        assert Path(ui_res["gradcam_overlay"]).exists()
    finally:
        settings.AUTH_REQUIRED = orig_auth
