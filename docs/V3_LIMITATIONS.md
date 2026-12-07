# V3.0 Known Scientific & Technical Limitations

1. **Investigational Prototype Only:** Not clinically validated; not cleared by FDA, CE-MDR, or any regulatory authority. Cannot confirm diagnoses, prescribe medication, or recommend surgery.
2. **Small Sample & Cross-Validation Modalities:**
   - **Brain CT:** $N=200$ total slices (5-fold CV; Fold 0 deployed). Fitted temperature $T=0.4453 < 1.0$ is clamped to $1.0$ at runtime to avoid confidence sharpening.
   - **Ultrasound:** $N=780$ BUSI images (5-fold CV; Fold 0 deployed). Still-image classification cannot substitute for dynamic real-time ultrasound/cine video.
3. **Retina Multi-Label & Weak Anomaly Separation:**
   - Low-support categories (`hypertension` $N=24$, `pathological_myopia` $N=23$) have higher threshold variance.
   - Within-distribution normal-reference anomaly detection has weak sensitivity (`26.1%` at 90% specificity, AUROC `0.5903`) and is explicitly flagged `reliable_detector=false`.
4. **Histopathology Tile Correlation:** LC25000 lacks slide/patient IDs; tiles from the same WSI may appear across splits, contributing to high benchmark F1 (`0.9964`).
5. **Skin Lesion Class Imbalance:** 58.3:1 imbalance (`melanocytic_nevus` vs `dermatofibroma`); minority-class recall requires specialist oversight.
6. **Brain MRI Acquisition Shift:** Held-out test F1 (`0.9376`) is lower than validation F1 (`0.9839`) due to scanner/cohort differences.
7. **Grad-CAM Interpretability:** Highlights spatial regions influencing model logits; does not prove pathological causality or lesion boundaries.
8. **External AI Assistance:** When `GEMINI_API_KEY` is configured, de-identified technical assessment JSON is sent to Google Gemini; when unavailable, deterministic fallback explanations are used.
