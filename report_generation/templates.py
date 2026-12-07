"""
report_generation/templates.py
==============================
Modality-specific Layer 1 report templates for all 7 supported modalities.
Strictly avoids fabricating imaging parameters, measurements, hospital names,
or clinician signatures.
"""

from __future__ import annotations

from typing import Any, Dict

MODALITY_REPORT_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "brain_mri": {
        "display_name": "Brain MRI",
        "body_region": "Brain / Intracranial",
        "report_title": "AI-Assisted Brain MRI Imaging Draft Report",
        "technique_note": "Automated AI classification on supplied static MRI slice image (224x224 RGB normalized input; sequence/TR/TE metadata not supplied).",
        "specialist_role": "Neuroradiologist / Neurologist",
        "modality_limitations": [
            "Single-slice 2D image analysis cannot evaluate full 3D volumetric extent, multi-sequence enhancement, or mass effect.",
            "Benchmark model exhibited a validation-to-test generalization gap across acquisition scanners.",
        ],
    },
    "brain_ct": {
        "display_name": "Brain CT",
        "body_region": "Head / Brain",
        "report_title": "AI-Assisted Head CT Imaging Draft Report",
        "technique_note": "Automated AI binary classification (normal vs hemorrhage) on supplied static CT slice (kVp/slice-thickness metadata not supplied).",
        "specialist_role": "Neuroradiologist / Emergency Physician",
        "modality_limitations": [
            "Trained on a small cohort (N=200 images, 5-fold CV Fold 0 deployed); wide confidence intervals apply.",
            "Single-slice analysis cannot replace full multi-slice non-contrast head CT review.",
            "Seek immediate emergency medical care for acute neurological symptoms regardless of AI output.",
        ],
    },
    "chest_xray": {
        "display_name": "Chest X-ray",
        "body_region": "Thorax / Chest",
        "report_title": "AI-Assisted Chest Radiograph Draft Report",
        "technique_note": "Automated AI classification on supplied static chest radiograph (projection PA/AP not verified unless supplied).",
        "specialist_role": "Thoracic Radiologist / Pulmonologist",
        "modality_limitations": [
            "Model classifies 4 benchmark categories (covid, lung_opacity, normal, viral_pneumonia) and does not detect all thoracic pathologies.",
            "Does not provide calibrated cardiothoracic ratios or pleural effusion volume measurements.",
        ],
    },
    "histopathology": {
        "display_name": "Histopathology",
        "body_region": "Lung / Colon Tissue (Microscopy Tile)",
        "report_title": "AI-Assisted Histopathology Tile Draft Report",
        "technique_note": "Automated AI classification on supplied microscopy image tile (stain/magnification/WSI context not supplied).",
        "specialist_role": "Board-Certified Pathologist",
        "modality_limitations": [
            "Evaluates an isolated image tile rather than a complete whole-slide image (WSI) or specimen margin.",
            "Trained on LC25000 5-class lung/colon tiles without slide-level identifiers; clinical grading requires pathologist review.",
        ],
    },
    "retina": {
        "display_name": "Retinal Fundus",
        "body_region": "Eye / Retinal Fundus",
        "report_title": "AI-Assisted Retinal Fundus Draft Report",
        "technique_note": "Automated multi-label AI screening across 8 independent retinal categories on supplied fundus photograph.",
        "specialist_role": "Ophthalmologist / Retina Specialist",
        "modality_limitations": [
            "Multi-label thresholds for low-support categories (hypertension, AMD, cataract, myopia) exhibit higher variance.",
            "Within-distribution normal-reference anomaly detection has weak sensitivity (26.1% at 90% specificity) for Retina.",
            "224x224 downsampling may obscure subtle microvascular lesions (e.g., arteriolar narrowing).",
        ],
    },
    "skin": {
        "display_name": "Skin Lesion (Dermoscopy)",
        "body_region": "Cutaneous / Skin Surface",
        "report_title": "AI-Assisted Dermoscopy Draft Report",
        "technique_note": "Automated 7-class dermatologic AI classification on supplied static lesion image.",
        "specialist_role": "Dermatologist",
        "modality_limitations": [
            "Training dataset has 58.3:1 class imbalance; minority-class sensitivity is limited.",
            "Static image analysis cannot assess lesion evolution, palpation, or full-body skin examination.",
        ],
    },
    "ultrasound": {
        "display_name": "Breast Ultrasound",
        "body_region": "Breast / Soft Tissue",
        "report_title": "AI-Assisted Breast Ultrasound Draft Report",
        "technique_note": "Automated 3-class AI classification (benign, malignant, normal) on supplied static ultrasound frame.",
        "specialist_role": "Breast Radiologist / Sonologist",
        "modality_limitations": [
            "Still-image analysis does NOT provide information that requires a dynamic real-time ultrasound examination or cine video.",
            "Trained on BUSI dataset (N=780 images, 5-fold CV Fold 0 deployed); BI-RADS grading and biopsy decisions require specialist evaluation.",
        ],
    },
}


def get_modality_template(modality: str) -> Dict[str, Any]:
    key = (modality or "").lower().strip()
    return MODALITY_REPORT_TEMPLATES.get(
        key,
        {
            "display_name": modality or "Unknown Modality",
            "body_region": "Not specified",
            "report_title": "AI-Assisted Medical Imaging Draft Report",
            "technique_note": "Automated AI classification on supplied image.",
            "specialist_role": "Qualified Healthcare Professional",
            "modality_limitations": ["Unsupported or unspecified modality; specialist review required."],
        },
    )
