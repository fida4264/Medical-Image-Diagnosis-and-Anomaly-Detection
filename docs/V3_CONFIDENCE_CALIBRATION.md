# V3.0 Confidence & Calibration (`calibration/reliability_summary.py`)

## 1. Calibration & Preprocessing Verification

All 7 V2 ResNet-18 checkpoints (`models/v2_baseline/`) use identical deterministic evaluation transforms (`224x224` RGB, bilinear resize, ImageNet mean/std). Class mappings in `pipeline_v2/config.py` match `training/v2_baseline/config.py` 1:1.

## 2. Safeguard Against Artificial Confidence Sharpening

In Phase 7 (`outputs/v2_phase7/calibration_parameters.json`), `brain_ct` (N=200 total, Fold 0 val N=40) yielded fitted temperature `T = 0.445331 < 1.0`, which sharpens softmax probabilities relative to raw outputs. To comply with the strict rule against artificially increasing confidence, `V2InferencePipeline` clamps `applied_temperature = max(1.0, fitted_temperature)` at runtime while reporting both `fitted_temperature` and `sharpening_prevented=True`.

## 3. Uncertainty Flagging & Reliability Metrics

- `QualityGateEvaluator` flags multiclass/binary predictions with calibrated top probability `< 0.50` (`GATE_CONFIDENCE_UNCERTAINTY` -> `FLAGGED_FOR_REVIEW`).
- `calibration/reliability_summary.py` and `GET /api/v2/reliability` expose per-modality NLL, ECE, MCE, Brier score, per-class metrics (Retina & Skin), reliability diagram PNGs, and confusion matrix PNGs.
