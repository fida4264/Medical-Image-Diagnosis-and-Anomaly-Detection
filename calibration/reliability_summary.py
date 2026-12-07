"""
calibration/reliability_summary.py
==================================
V3.0 Model Confidence, Calibration & Class-Wise Reliability Reporting.
Aggregates verified Phase 6 & Phase 7 artifacts (ECE, Brier, NLL, MCE,
per-class metrics, confusion matrices, reliability diagrams, and dataset caveats).
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
PHASE6_DIR = ROOT / "outputs" / "v2_phase6"
PHASE7_DIR = ROOT / "outputs" / "v2_phase7"


def _safe_float(val: Any) -> Optional[float]:
    if val in (None, "", "NA", "nan", "NaN"):
        return None
    try:
        return round(float(val), 4)
    except Exception:
        return None


def get_calibration_metrics(modality: Optional[str] = None) -> Dict[str, Any]:
    """Load before/after temperature scaling metrics (NLL, ECE, MCE, Brier)."""
    csv_path = PHASE7_DIR / "calibration_results.csv"
    if not csv_path.exists():
        return {}

    results: Dict[str, Any] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mod = row["modality"]
            t_fitted = _safe_float(row.get("temperature"))
            results[mod] = {
                "fitted_temperature": t_fitted,
                "sharpening_prevented": bool(t_fitted is not None and t_fitted < 1.0),
                "effective_runtime_temperature": max(1.0, t_fitted) if t_fitted is not None else 1.0,
                "val": {
                    "nll_before": _safe_float(row.get("val_nll_before")),
                    "nll_after": _safe_float(row.get("val_nll_after")),
                    "ece_before": _safe_float(row.get("val_ece_before")),
                    "ece_after": _safe_float(row.get("val_ece_after")),
                    "mce_before": _safe_float(row.get("val_mce_before")),
                    "mce_after": _safe_float(row.get("val_mce_after")),
                    "brier_before": _safe_float(row.get("val_brier_before")),
                    "brier_after": _safe_float(row.get("val_brier_after")),
                },
                "test": {
                    "nll_before": _safe_float(row.get("test_nll_before")),
                    "nll_after": _safe_float(row.get("test_nll_after")),
                    "ece_before": _safe_float(row.get("test_ece_before")),
                    "ece_after": _safe_float(row.get("test_ece_after")),
                    "mce_before": _safe_float(row.get("test_mce_before")),
                    "mce_after": _safe_float(row.get("test_mce_after")),
                    "brier_before": _safe_float(row.get("test_brier_before")),
                    "brier_after": _safe_float(row.get("test_brier_after")),
                },
                "reliability_diagram_path": str(PHASE7_DIR / "calibration" / f"{mod}_calibration.png")
                if (PHASE7_DIR / "calibration" / f"{mod}_calibration.png").exists()
                else None,
            }

    if modality:
        return results.get(modality, {})
    return results


def get_modality_evaluation_summary(modality: Optional[str] = None) -> Dict[str, Any]:
    """Load Phase 6 per-modality metrics, confusion matrix paths, and class breakdowns."""
    metrics_path = PHASE6_DIR / "per_modality_metrics.csv"
    summary: Dict[str, Any] = {}

    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                mod = row["modality"]
                part = row["partition"]
                if part in ("test", "CV_MEAN", "validation"):
                    entry = summary.setdefault(mod, {"partitions": {}})
                    entry["split_type"] = row.get("split_type")
                    entry["partitions"][part] = {
                        "num_samples": int(row["num_samples"]),
                        "accuracy": _safe_float(row.get("accuracy")),
                        "macro_f1": _safe_float(row.get("macro_f1")),
                        "weighted_f1": _safe_float(row.get("weighted_f1")),
                        "macro_auc": _safe_float(row.get("macro_auc")),
                    }

    # Attach confusion matrix PNG paths if available
    cm_dir = PHASE6_DIR / "confusion_matrices"
    if cm_dir.exists():
        for mod, data in summary.items():
            matches = sorted(str(p) for p in cm_dir.glob(f"*{mod}*.png"))
            data["confusion_matrix_paths"] = matches

    # Attach class-level breakdown for Retina and Skin
    retina_csv = PHASE6_DIR / "retina_multilabel_analysis.csv"
    if "retina" in summary and retina_csv.exists():
        with open(retina_csv, "r", encoding="utf-8") as f:
            summary["retina"]["per_class_metrics"] = list(csv.DictReader(f))

    skin_csv = PHASE6_DIR / "skin_class_analysis.csv"
    if "skin" in summary and skin_csv.exists():
        with open(skin_csv, "r", encoding="utf-8") as f:
            summary["skin"]["per_class_metrics"] = list(csv.DictReader(f))

    if modality:
        return summary.get(modality, {})
    return summary


def get_full_reliability_report(modality: Optional[str] = None) -> Dict[str, Any]:
    """Combined V3.0 reliability, calibration, and class-wise performance report."""
    cal = get_calibration_metrics(modality=modality)
    eval_sum = get_modality_evaluation_summary(modality=modality)
    return {
        "calibration": cal,
        "evaluation": eval_sum,
        "notes": {
            "brain_ct": "5-fold CV (N=200 total; Fold 0 deployed). Fitted temperature T=0.4453 < 1.0 is clamped to 1.0 at runtime to prevent confidence sharpening.",
            "ultrasound": "5-fold CV (N=780 total; Fold 0 deployed).",
            "histopathology": "LC25000 tiles lack slide/patient IDs; high benchmark F1 (0.9964) reflects tile-level homogeneity.",
            "retina": "Multi-label (8 independent sigmoid heads). Low-support classes (hypertension, amd, cataract, myopia) have higher threshold variance.",
            "skin": "58.3:1 class imbalance (nv vs df); minority-class recall requires careful dermatologist review.",
        },
    }
