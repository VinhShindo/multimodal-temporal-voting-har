"""Evaluate a trained fusion checkpoint under modality feature corruption.

Corruption is injected after the frozen modality encoders. This isolates the
fusion module's robustness; it is not a raw sensor/video degradation study.
"""
import argparse
import csv
import importlib.util
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FEATURE_FUSION_TRAINER = ROOT / "scripts" / "09_train_feature_fusion.py"


def load_trainer_module():
    spec = importlib.util.spec_from_file_location(
        "fusion_train_helpers", FEATURE_FUSION_TRAINER
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion-run", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--noise-scale", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    helper = load_trainer_module()
    run_dir = Path(args.fusion_run)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    if checkpoint.get("fusion_version") != 2:
        raise ValueError("Expected a fusion_version=2 checkpoint")
    device = torch.device(args.device)
    protocol = cfg.get("protocol", "x_view")
    manifest_base = (
        ROOT / "data" / "processed" / "MMAct" / "manifests" / "protocols"
        / protocol / "alignment"
    )
    train_manifest, val_manifest = manifest_base / "train.csv", manifest_base / "val.csv"
    feature_set = cfg.get("imu_feature_set", "gravity_jerk")
    stats = helper.compute_stats(str(train_manifest), feature_set=feature_set)
    stream = cfg.get("skeleton_stream", "rich")
    dataset = helper.AlignedFeatureDataset(
        val_manifest, "configs/data/rgb_mmact.yaml",
        "configs/data/skeleton_mmact.yaml", "configs/data/imu_mmact.yaml",
        stream, feature_set, stats)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    backbone_args = Namespace(
        rgb_run=cfg["backbone_runs"]["rgb"],
        skeleton_run=cfg["backbone_runs"]["skeleton"],
        imu_run=cfg["backbone_runs"]["imu"],
        skeleton_stream=stream,
        fine_tune_backbones=False,
    )
    backbones, dims, _ = helper._load_backbones(backbone_args, device, stats)
    for name, state in checkpoint.get("backbone_states", {}).items():
        backbones[name][0].load_state_dict(state)

    from src.fusion.hierarchical import ReliabilityAwareHierarchicalFusion
    model_cfg = cfg.get("variant_config", {})
    model = ReliabilityAwareHierarchicalFusion(
        dims, num_classes=int(checkpoint["num_classes"]),
        d_model=int(cfg.get("d_model", 256)), tokens=int(cfg.get("tokens", 8)),
        heads=int(cfg.get("heads", 4)), depth=int(cfg.get("depth", 2)),
        quality_dim=int(cfg.get("quality_dim", 2)),
        dropout=float(cfg.get("dropout", 0.1)),
        boundary_head=bool(cfg.get("boundary_head", False)),
        **model_cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    for backbone, _ in backbones.values():
        backbone.eval()

    conditions = ["normal", "rgb_degradation", "skeleton_noise", "imu_noise",
                  "rgb_missing", "skeleton_missing", "imu_missing"]
    records = []
    for condition in conditions:
        targets, predictions = [], []
        with torch.no_grad():
            for batch in loader:
                features, labels, quality, _, _ = helper.extract_feature_batch(
                    batch, backbones, device)
                if condition.endswith("_missing"):
                    modality = condition.removesuffix("_missing")
                    features[modality] = torch.zeros_like(features[modality])
                    quality[modality] = torch.zeros_like(quality[modality])
                elif condition.endswith("_degradation") or condition.endswith("_noise"):
                    modality = condition.removesuffix("_degradation").removesuffix("_noise")
                    value = features[modality]
                    scale = value.std(unbiased=False).clamp_min(1e-8) * args.noise_scale
                    features[modality] = value + torch.randn_like(value) * scale
                logits = model(features, quality)["action_logits"].mean(dim=1)
                targets.extend(labels.cpu().tolist())
                predictions.extend(logits.argmax(dim=-1).cpu().tolist())
        records.append({
            "condition": condition,
            "accuracy": float(accuracy_score(targets, predictions)),
            "macro_f1": float(f1_score(targets, predictions, average="macro",
                                       zero_division=0)),
            "weighted_f1": float(f1_score(targets, predictions, average="weighted",
                                          zero_division=0)),
            "noise_scale": args.noise_scale if condition.endswith(("_noise", "_degradation")) else 0.0,
        })
    output = Path(args.output) if args.output else run_dir / "robustness_results.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved feature-level robustness results: {output}")


if __name__ == "__main__":
    main()

