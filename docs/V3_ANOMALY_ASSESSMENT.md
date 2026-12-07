# V3.0 Anomaly, OOD & Technical Assessment (`anomaly_detection/assessment_v3.py`)

## 1. Root Cause of V2.0/V1 Zero Anomaly Scores

In V1, `PipelineStageFactory.create_default_pipeline()` omitted the anomaly detection stage, leaving `ctx.anomaly_result = None`. Both `api/routes/prediction.py` and `ui/backend_bridge.py` silently coerced `None` to `0.0`. V3.0 eliminates silent `0.0` defaults across all schemas, API responses, and UI cards, explicitly reporting `None` / `"UNAVAILABLE"` when a score cannot be computed.

## 2. Separated 6-Dimension Assessment

V3.0 strictly separates six independent technical signals (never combining them into one arbitrary score):

1. **Classification Confidence**: Raw top score, calibrated top score, predictive entropy, and explicit notice that numerical confidence is not clinical certainty.
2. **Image Quality (`assess_image_quality`)**: Resolution, Laplacian variance sharpness, contrast std, mean brightness, and clipping fraction (`ADEQUATE`, `SUBOPTIMAL_QUALITY`, `POOR_QUALITY`).
3. **OOD Score**: `knn` (default), `mahalanobis`, `msp`, `entropy`, or `energy` against validation TPR95 thresholds (`outputs/v2_phase8/thresholds/ood_thresholds.json`).
4. **Within-Distribution Reference Anomaly Score**: Normal-reference Mahalanobis distance against 90%-specificity validation thresholds loaded from `configs/v3_anomaly_thresholds.json`.
5. **Calibration Status**: `CALIBRATED_TEMPERATURE_SCALING`, `CALIBRATED_PER_LABEL_THRESHOLDS`, `CALIBRATED_SHARPENED_CAUTION`, or `UNCALIBRATED_OR_MISSING`.
6. **Overall Technical Assessment Category**: One of `Reliable technical assessment`, `Uncertain assessment`, `Image quality concern`, `Out-of-distribution input`, `Potential anomaly detected`, or `Analysis unavailable`.

## 3. Retina Anomaly Detector Caveat

Per Phase 8 evaluation, Retina normal-reference anomaly detection achieved AUROC `0.5903` and `26.1%` sensitivity at 90% specificity. `configs/v3_anomaly_thresholds.json` marks `retina.reliable_detector = false` and surfaces this limitation in both the technical assessment and medical reports.
