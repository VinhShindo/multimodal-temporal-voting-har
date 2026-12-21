"""Run the configured feature-fusion benchmark across MMAct protocols."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.common.manifest_paths import MM_ACT_PROTOCOLS


MODALITIES = ("rgb", "skeleton", "imu")


def selected_run(runs_root: Path, modality: str, protocol: str) -> Path:
    modality_root = runs_root / modality
    candidates = []
    if modality_root.is_dir():
        for run_dir in modality_root.iterdir():
            config_path = run_dir / "config.yaml"
            if not run_dir.is_dir() or not (run_dir / "best.pt").is_file():
                continue
            if not config_path.is_file():
                continue
            config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            if config.get("protocol", config.get("split")) == protocol:
                candidates.append(run_dir)
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one {modality} checkpoint for {protocol} "
            f"under {modality_root}; found {len(candidates)}"
        )
    return candidates[0]


def audit_status(manifest_root: Path) -> str | None:
    audit_path = manifest_root / "protocol_manifest_audit.json"
    if not audit_path.is_file():
        return None
    return str(json.loads(audit_path.read_text(encoding="utf-8")).get("status"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fusion/feature_benchmark.yaml")
    parser.add_argument("--protocol", choices=("all", *MM_ACT_PROTOCOLS), default="all")
    parser.add_argument("--runs-root", default="outputs/runs")
    parser.add_argument("--manifest-root", default="data/processed/MMAct/manifests/protocols")
    parser.add_argument("--output-root")
    parser.add_argument("--feature-cache-root", default="outputs/cache/fusion_features")
    parser.add_argument("--variants")
    parser.add_argument("--seeds")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--aux-weight", type=float)
    parser.add_argument("--contrastive-weight", type=float)
    parser.add_argument("--modality-dropout", type=float)
    parser.add_argument("--feature-noise-std", type=float)
    parser.add_argument("--train-boundary-targets")
    parser.add_argument("--val-boundary-targets")
    parser.add_argument("--train-token-targets")
    parser.add_argument("--val-token-targets")
    parser.add_argument("--selected-temporal-operator",
                        choices=("self", "causal", "local", "conv"))
    parser.add_argument("--selected-modality-operator",
                        choices=("self", "cross", "gate"))
    parser.add_argument("--residual-base-operator",
                        choices=("concat", "sum", "fixed", "global", "learned",
                                 "quality_gate"))
    parser.add_argument("--allow-incomplete-audit", action="store_true",
                        help="Proceed only after acknowledging a non-PASS manifest audit")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--robustness-eval", action="store_true")
    parser.add_argument("--cache-only", action="store_true",
                        help="Build/reuse feature caches for selected protocols without training")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.cache_only and args.robustness_eval:
        parser.error("--robustness-eval cannot be used with --cache-only")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    configured_output = (config.get("output", {}) or {}).get(
        "root", "outputs/runs/fusion_benchmark"
    )
    output_root = Path(args.output_root or configured_output)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = ROOT / runs_root
    manifest_root = Path(args.manifest_root)
    if not manifest_root.is_absolute():
        manifest_root = ROOT / manifest_root

    protocols = MM_ACT_PROTOCOLS if args.protocol == "all" else (args.protocol,)
    plans = []
    for protocol in protocols:
        status = audit_status(manifest_root)
        if status and status != "PASS" and not args.allow_incomplete_audit:
            raise RuntimeError(
                f"Manifest audit status is {status}. Verify upload completeness "
                "or pass --allow-incomplete-audit to proceed knowingly."
            )
        if status and status != "PASS":
            print(
                f"WARNING: {protocol} will run with manifest audit status "
                f"{status} by explicit request.",
                flush=True,
            )
        protocol_manifest = manifest_root / protocol / "alignment"
        for split in ("train", "val"):
            manifest = protocol_manifest / f"{split}.csv"
            if not manifest.is_file():
                raise FileNotFoundError(f"Missing aligned manifest: {manifest}")
        runs = {
            modality: selected_run(runs_root, modality, protocol)
            for modality in MODALITIES
        }
        plans.append((protocol, runs))

    child_script = ROOT / "scripts" / "10_benchmark_feature_fusion.py"
    cache_script = ROOT / "scripts" / "09_train_feature_fusion.py"
    forwarded = (
        "variants", "seeds", "epochs", "batch_size", "lr", "weight_decay",
        "patience", "aux_weight", "contrastive_weight", "modality_dropout",
        "feature_noise_std", "train_boundary_targets", "val_boundary_targets",
        "train_token_targets", "val_token_targets", "selected_temporal_operator",
        "selected_modality_operator", "residual_base_operator",
    )
    for protocol, runs in plans:
        if args.cache_only:
            batch_size = args.batch_size or (
                config.get("training") or {}
            ).get("batch_size", 8)
            command = [
                sys.executable, str(cache_script),
                "--protocol", protocol,
                "--manifest-root", str(manifest_root),
                "--feature-cache-root", args.feature_cache_root,
                "--batch-size", str(batch_size),
                "--device", args.device,
                "--cache-only",
            ]
            for modality, run_dir in runs.items():
                command += [f"--{modality}-run", str(run_dir)]
            for name in (
                "train_boundary_targets", "val_boundary_targets",
                "train_token_targets", "val_token_targets",
            ):
                value = getattr(args, name)
                if value is not None:
                    command += ["--" + name.replace("_", "-"), str(value)]
        else:
            command = [
                sys.executable, str(child_script),
                "--config", str(config_path),
                "--protocol", protocol,
                "--manifest-root", str(manifest_root),
                "--output-root", str(output_root / protocol),
                "--feature-cache-root", args.feature_cache_root,
                "--device", args.device,
            ]
            for modality, run_dir in runs.items():
                command += [f"--{modality}-run", str(run_dir)]
            for name in forwarded:
                value = getattr(args, name)
                if value is not None:
                    command += ["--" + name.replace("_", "-"), str(value)]
            if args.robustness_eval:
                command.append("--robustness-eval")
        print(f"\n===== {protocol} =====", flush=True)
        for modality, run_dir in runs.items():
            print(f"{modality}: {run_dir}", flush=True)
        if args.dry_run:
            print("$ " + " ".join(command), flush=True)
        else:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
