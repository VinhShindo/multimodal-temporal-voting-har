"""Fuse the selected UTD-MHAD modality checkpoints on x_subject validation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.common.manifest_paths import resolve_train_val_manifests
from src.common.manifest_paths import UTD_MHAD_PROTOCOLS
from src.common.run_logger import RunLogger


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODALITIES = ("skeleton", "imu", "rgb")
DATA_CONFIGS = {
    "skeleton": "configs/utd_mhad/data_skeleton.yaml",
    "imu": "configs/utd_mhad/data_imu.yaml",
    "rgb": "configs/utd_mhad/data_rgb.yaml",
}


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid YAML configuration: {path}")
    return value


def _find_latest_run(modality: str, expected_arch: str, protocol: str,
                     runs_root: Path) -> Path:
    modality_root = runs_root / modality
    if not modality_root.is_dir():
        raise FileNotFoundError(f"Missing run directory: {modality_root}")

    matches = []
    for run_dir in modality_root.iterdir():
        if not run_dir.is_dir() or not (run_dir / "config.yaml").is_file():
            continue
        config = _read_yaml(run_dir / "config.yaml")
        model = config.get("model", {})
        arch = model.get("arch", model.get("name"))
        if (
            str(config.get("dataset", "")).casefold() == "utd-mhad"
            and config.get("protocol") == protocol
            and arch == expected_arch
            and (run_dir / "best.pt").is_file()
            and (run_dir / "val_probs.npy").is_file()
            and (run_dir / "val_labels.npy").is_file()
        ):
            matches.append(run_dir)
    if not matches:
        raise FileNotFoundError(
            f"No completed UTD-MHAD {protocol} {modality}/{expected_arch} "
            f"run with best.pt and validation predictions under {modality_root}"
        )
    return max(matches, key=lambda path: path.name)


def _manifest_for_run(run_dir: Path, modality: str) -> Path:
    config = _read_yaml(run_dir / "config.yaml")
    protocol = str(config.get("protocol", ""))
    if protocol not in UTD_MHAD_PROTOCOLS:
        raise ValueError(f"Unsupported UTD-MHAD protocol in {run_dir}: {protocol}")
    config_path = config.get("data_cfg", DATA_CONFIGS[modality])
    data_config_path = Path(config_path)
    if not data_config_path.is_absolute():
        data_config_path = PROJECT_ROOT / data_config_path
    if not data_config_path.is_file():
        raise FileNotFoundError(f"Data config not found: {data_config_path}")
    _, val_manifest = resolve_train_val_manifests(
        data_config_path, protocol=protocol)
    return val_manifest


def weighted_probability_fusion(
    probabilities: dict[str, np.ndarray], weights: dict
) -> np.ndarray:
    if set(probabilities) != set(MODALITIES) or set(weights) != set(MODALITIES):
        raise ValueError(f"Fusion requires exactly these modalities: {MODALITIES}")
    arrays = {name: np.asarray(probabilities[name], dtype=np.float32)
              for name in MODALITIES}
    shapes = {array.shape for array in arrays.values()}
    if len(shapes) != 1 or any(array.ndim != 2 for array in arrays.values()):
        raise ValueError("Modality probabilities must share one (N, C) shape")
    if next(iter(shapes))[0] == 0:
        raise ValueError("Cannot fuse empty validation predictions")
    if any(not np.isfinite(array).all() or (array < 0).any()
           for array in arrays.values()):
        raise ValueError("Modality probabilities must be finite and non-negative")
    if any(not np.allclose(array.sum(axis=1), 1.0, rtol=1e-4, atol=1e-4)
           for array in arrays.values()):
        raise ValueError("Each modality row must be a normalized probability vector")

    weight_values = {name: float(weights[name]) for name in MODALITIES}
    if any(weight < 0 for weight in weight_values.values()):
        raise ValueError("Fusion weights cannot be negative")
    total_weight = sum(weight_values.values())
    if total_weight <= 0:
        raise ValueError("Fusion weights must have a positive sum")

    fused = sum(
        arrays[name] * weight_values[name] / total_weight
        for name in MODALITIES
    )
    row_sums = fused.sum(axis=1, keepdims=True)
    if (row_sums <= 0).any():
        raise ValueError("Fused probabilities contain an empty class distribution")
    return (fused / row_sums).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/utd_mhad/fusion.yaml"))
    parser.add_argument("--classes-cfg", type=Path,
                        default=Path("configs/utd_mhad/classes.yaml"))
    parser.add_argument("--runs-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--protocol", choices=UTD_MHAD_PROTOCOLS)
    parser.add_argument("--skeleton-run", type=Path)
    parser.add_argument("--imu-run", type=Path)
    parser.add_argument("--rgb-run", type=Path)
    args = parser.parse_args()

    fusion_cfg = _read_yaml(args.config)
    protocol = args.protocol or fusion_cfg.get("protocol", "x_subject")
    if protocol not in UTD_MHAD_PROTOCOLS:
        raise ValueError(f"Unsupported UTD-MHAD protocol: {protocol}")
    fusion_cfg["protocol"] = protocol
    classes_cfg = _read_yaml(args.classes_cfg)
    class_map = classes_cfg["classes"]
    class_names = [str(class_map.get(i, class_map.get(str(i))))
                   for i in range(int(fusion_cfg["num_classes"]))]
    if any(name == "None" for name in class_names):
        raise ValueError("Class names must define all configured class IDs")

    runs_root = args.runs_root
    if not runs_root.is_absolute():
        runs_root = PROJECT_ROOT / runs_root
    run_overrides = {
        "skeleton": args.skeleton_run,
        "imu": args.imu_run,
        "rgb": args.rgb_run,
    }

    run_dirs = {}
    expected_ids = None
    expected_labels = None
    probabilities = {}
    for modality in MODALITIES:
        run_dir = run_overrides[modality]
        if run_dir is None:
            run_dir = _find_latest_run(
                modality, fusion_cfg["architectures"][modality], protocol,
                runs_root)
        elif not run_dir.is_absolute():
            run_dir = PROJECT_ROOT / run_dir
        run_dir = run_dir.resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")

        config = _read_yaml(run_dir / "config.yaml")
        if (
            str(config.get("dataset", "")).casefold() != "utd-mhad"
            or config.get("protocol") != protocol
            or config.get("model", {}).get(
                "arch", config.get("model", {}).get("name")
            ) != fusion_cfg["architectures"][modality]
        ):
            raise ValueError(
                f"{run_dir} is not the configured UTD-MHAD "
                f"{protocol} {modality} run"
            )

        manifest = pd.read_csv(_manifest_for_run(run_dir, modality))
        clip_ids = manifest["clip_id"].astype(str).to_numpy()
        manifest_labels = manifest["class_id"].to_numpy(dtype=np.int64)
        labels = np.load(run_dir / "val_labels.npy", allow_pickle=False)
        probs = np.load(run_dir / "val_probs.npy", allow_pickle=False)
        if probs.shape != (len(clip_ids), len(class_names)):
            raise ValueError(
                f"{modality} probabilities have shape {probs.shape}; "
                f"expected {(len(clip_ids), len(class_names))}"
            )
        if labels.shape != manifest_labels.shape or not np.array_equal(
            labels, manifest_labels
        ):
            raise ValueError(
                f"{modality} validation labels/order do not match its manifest"
            )
        if not np.isfinite(probs).all():
            raise ValueError(f"{modality} validation probabilities are non-finite")
        if expected_ids is not None and not np.array_equal(clip_ids, expected_ids):
            raise ValueError(f"{modality} validation clip order is misaligned")
        if expected_labels is not None and not np.array_equal(labels, expected_labels):
            raise ValueError(f"{modality} validation labels are misaligned")
        expected_ids = clip_ids
        expected_labels = labels
        probabilities[modality] = probs.astype(np.float32)
        run_dirs[modality] = str(run_dir)

    weights = fusion_cfg["weights"]
    fused = weighted_probability_fusion(probabilities, weights)
    total_weight = sum(float(weights[modality]) for modality in MODALITIES)
    predictions = fused.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(expected_labels, predictions)),
        "f1_macro": float(f1_score(
            expected_labels, predictions,
            labels=list(range(len(class_names))),
            average="macro", zero_division=0,
        )),
        "num_samples": int(len(expected_labels)),
    }

    run_config = {
        **fusion_cfg,
        "runs": run_dirs,
        "weights_normalized": {
            modality: float(weights[modality]) / total_weight
            for modality in MODALITIES
        },
    }
    run = RunLogger(
        "fusion", config=run_config,
        tag=f"utd_mhad_{protocol}_fixed")
    np.save(run.path / "val_probs.npy", fused.astype(np.float32))
    np.save(run.path / "val_labels.npy", expected_labels.astype(np.int64))
    np.save(run.path / "val_clip_ids.npy", expected_ids.astype(str))
    (run.path / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    (run.path / "classification_report.txt").write_text(
        classification_report(
            expected_labels, predictions, labels=list(range(len(class_names))),
            target_names=class_names, zero_division=0, digits=4,
        ),
        encoding="utf-8",
    )
    run.info(f"Fixed-weight UTD-MHAD validation fusion: {metrics}")
    run.info(f"Runs: {run_dirs}")
    run.info(f"Artifacts: {run.path}")


if __name__ == "__main__":
    main()
