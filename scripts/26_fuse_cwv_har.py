"""Evaluate fixed weighted voting on the CWV-HAR subject-disjoint validation set."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.run_logger import RunLogger
from src.data.cwv_har import VALIDATION_SUBJECTS
from src.fusion.voting import weighted_probability


def load_predictions(run_dir: Path, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    run_dir = run_dir.expanduser().resolve()
    probabilities_path = run_dir / "val_probs.npy"
    labels_path = run_dir / "val_labels.npy"
    if not probabilities_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(
            f"Missing validation predictions or labels under {run_dir}"
        )
    probabilities = np.load(probabilities_path, allow_pickle=False)
    labels = np.load(labels_path, allow_pickle=False).astype(np.int64)
    if probabilities.shape != (len(labels), num_classes):
        raise ValueError(
            f"{run_dir}: probabilities have shape {probabilities.shape}; "
            f"expected ({len(labels)}, {num_classes})"
        )
    if not np.isfinite(probabilities).all() or not np.isfinite(labels).all():
        raise ValueError(f"{run_dir}: predictions or labels contain non-finite values")
    if len(labels) != 80:
        raise ValueError(f"{run_dir}: expected 80 validation clips, found {len(labels)}")
    return probabilities.astype(np.float32), labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skeleton-run-dir", required=True, type=Path)
    parser.add_argument("--imu-run-dir", required=True, type=Path)
    parser.add_argument("--rgb-run-dir", required=True, type=Path)
    parser.add_argument(
        "--fusion-config",
        type=Path,
        default=ROOT / "configs" / "cwv_har" / "fusion.yaml",
    )
    parser.add_argument(
        "--classes-cfg",
        type=Path,
        default=ROOT / "configs" / "cwv_har" / "classes.yaml",
    )
    parser.add_argument("--tag", default="cwv_har_subject_holdout_8_2_weighted")
    args = parser.parse_args()

    fusion_config = yaml.safe_load(args.fusion_config.read_text(encoding="utf-8"))
    class_config = yaml.safe_load(args.classes_cfg.read_text(encoding="utf-8"))
    num_classes = int(class_config["num_classes"])
    class_names = [
        str(class_config["classes"][index]) for index in range(num_classes)
    ]
    weights = {
        modality: float(weight)
        for modality, weight in fusion_config["weights"].items()
    }
    if set(weights) != {"skeleton", "imu", "rgb"}:
        raise ValueError(f"Expected weights for all modalities, got {weights}")
    if any(weight < 0 for weight in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError(f"Fusion weights must be non-negative with positive sum: {weights}")

    run_dirs = {
        "skeleton": args.skeleton_run_dir,
        "imu": args.imu_run_dir,
        "rgb": args.rgb_run_dir,
    }
    predictions = {}
    labels = None
    for modality, run_dir in run_dirs.items():
        probs, modality_labels = load_predictions(run_dir, num_classes)
        if labels is None:
            labels = modality_labels
        elif not np.array_equal(labels, modality_labels):
            raise ValueError(
                f"Validation label order differs for {modality}; "
                "refusing to fuse misaligned predictions"
            )
        predictions[modality] = probs

    manifest_path = ROOT / "data/CWV-HAR/manifests/x_view/rgb/val.csv"
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        val_rows = list(csv.DictReader(stream))
    expected_labels = np.asarray(
        [int(row["class_id"]) for row in val_rows], dtype=np.int64
    )
    expected_subjects = {row["subject"] for row in val_rows}
    if not np.array_equal(labels, expected_labels):
        raise ValueError("Trainer predictions do not match validation manifest order")
    if expected_subjects != VALIDATION_SUBJECTS:
        raise ValueError(
            f"Unexpected validation subjects: {sorted(expected_subjects)}"
        )

    fused_probs = weighted_probability(predictions, weights)
    fused_predictions = fused_probs.argmax(axis=1)
    modality_metrics = {}
    for modality, probs in predictions.items():
        preds = probs.argmax(axis=1)
        modality_metrics[modality] = {
            "accuracy": float(accuracy_score(labels, preds)),
            "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        }
    fused_metrics = {
        "accuracy": float(accuracy_score(labels, fused_predictions)),
        "f1_macro": float(
            f1_score(labels, fused_predictions, average="macro", zero_division=0)
        ),
    }

    config = {
        "dataset": "CWV-HAR",
        "split": "subject-disjoint 8/2",
        "validation_subjects": sorted(VALIDATION_SUBJECTS),
        "n_validation_clips": len(labels),
        "method": fusion_config["method"],
        "weights": weights,
        "checkpoint_run_dirs": {
            modality: str(path.expanduser().resolve())
            for modality, path in run_dirs.items()
        },
    }
    run = RunLogger("fusion", config=config, tag=args.tag)
    run.path.mkdir(parents=True, exist_ok=True)
    np.save(run.path / "val_probs.npy", fused_probs)
    np.save(run.path / "val_labels.npy", labels)
    with (run.path / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_id", *class_names])
        for class_id, row in enumerate(
            confusion_matrix(labels, fused_predictions, labels=range(num_classes))
        ):
            writer.writerow([class_id, *row.tolist()])
    (run.path / "classification_report.txt").write_text(
        classification_report(
            labels,
            fused_predictions,
            labels=range(num_classes),
            target_names=class_names,
            zero_division=0,
            digits=4,
        ),
        encoding="utf-8",
    )
    summary = {
        **config,
        "single_modality": modality_metrics,
        "weighted_fusion": fused_metrics,
    }
    (run.path / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    run.info(f"Single modality validation: {modality_metrics}")
    run.info(f"Fixed weighted fusion {weights}: {fused_metrics}")
    run.info(f"Fusion outputs: {run.path}")


if __name__ == "__main__":
    main()
