"""Run feature-fusion comparisons/ablations with frozen selected encoders."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FEATURE_FUSION_TRAINER = ROOT / "scripts" / "09_train_feature_fusion.py"
from src.fusion.hierarchical import FUSION_VARIANTS


DEFAULT_VARIANTS = [
    "A0", "A1", "A2", "A3",
    "T0", "T1", "T2", "T3",
    "M0", "M1", "M2",
    "F0", "F1", "F2", "F3", "F4", "F5",
    "R0", "R1", "R2",
]


def save_rows(path: Path, rows: list[dict]):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fusion/feature_benchmark.yaml")
    parser.add_argument("--rgb-run", required=True)
    parser.add_argument("--skeleton-run", required=True)
    parser.add_argument("--imu-run", required=True)
    parser.add_argument("--protocol")
    parser.add_argument("--manifest-root", default="data/processed/MMAct/manifests/protocols")
    parser.add_argument("--rgb-data-cfg", default="configs/data/rgb_mmact.yaml")
    parser.add_argument("--skeleton-data-cfg", default="configs/data/skeleton_mmact.yaml")
    parser.add_argument("--imu-data-cfg", default="configs/data/imu_mmact.yaml")
    parser.add_argument("--classes-cfg", default="configs/classes_mmact.yaml")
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
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--modality-dropout", type=float, default=0.2)
    parser.add_argument("--feature-noise-std", type=float, default=0.05)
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--robustness-eval", action="store_true",
                        help="Also train and evaluate the configured robustness variants")
    args = parser.parse_args()

    benchmark_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    training_cfg = benchmark_cfg.get("training", {})
    matrix_cfg = benchmark_cfg.get("benchmark", {})
    if args.variants is None:
        configured_variants = (matrix_cfg.get("core_variants", []) +
                               matrix_cfg.get("ablations", []))
        args.variants = ",".join(configured_variants or DEFAULT_VARIANTS)
    if args.seeds is None:
        args.seeds = ",".join(str(seed) for seed in benchmark_cfg.get("seeds", [42, 43, 44]))
    args.protocol = args.protocol or benchmark_cfg.get("protocol", "x_view")
    args.output_root = args.output_root or benchmark_cfg.get(
        "output", {}).get("root", "outputs/runs/fusion_benchmark")
    args.epochs = args.epochs or training_cfg.get("epochs", 40)
    args.batch_size = args.batch_size or training_cfg.get("batch_size", 8)
    args.lr = args.lr or training_cfg.get("learning_rate", 1e-3)
    args.weight_decay = args.weight_decay or training_cfg.get("weight_decay", 1e-4)
    args.patience = args.patience or training_cfg.get("patience", 8)
    args.aux_weight = args.aux_weight or training_cfg.get("auxiliary_loss_weight", 0.2)
    args.selected_temporal_operator = args.selected_temporal_operator or matrix_cfg.get(
        "selected_temporal_operator", "self"
    )
    args.selected_modality_operator = args.selected_modality_operator or matrix_cfg.get(
        "selected_modality_operator", "self"
    )
    args.residual_base_operator = args.residual_base_operator or matrix_cfg.get(
        "residual_base_operator", "quality_gate"
    )
    variants = [value.strip().upper() for value in args.variants.split(",") if value.strip()]
    if args.robustness_eval:
        variants.extend(matrix_cfg.get("robustness_variants", ["C7", "D3", "D4", "D7"]))
    variants = list(dict.fromkeys(variants))
    unknown = sorted(set(variants) - set(FUSION_VARIANTS))
    if unknown:
        parser.error(f"Unknown fusion variants: {unknown}")
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        parser.error("At least one seed is required")
    for train_arg, val_arg, label in (
        (args.train_boundary_targets, args.val_boundary_targets, "boundary"),
        (args.train_token_targets, args.val_token_targets, "token-label"),
    ):
        if bool(train_arg) != bool(val_arg):
            parser.error(f"Provide both train and validation {label} CSVs")

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    trainer = FEATURE_FUSION_TRAINER
    rows = []
    benchmark_runs = {}
    for variant in variants:
        if variant == "X4" and not args.train_boundary_targets:
            raise ValueError("X4 requires boundary target CSVs")
        if variant == "X5" and not args.train_token_targets:
            raise ValueError("X5 requires token-label CSVs")
        for seed in seeds:
            tag = f"bench_{variant.lower()}_s{seed}"
            command = [sys.executable, str(trainer),
                       "--protocol", args.protocol,
                       "--manifest-root", args.manifest_root,
                       "--rgb-run", args.rgb_run,
                       "--skeleton-run", args.skeleton_run,
                       "--imu-run", args.imu_run,
                       "--rgb-data-cfg", args.rgb_data_cfg,
                       "--skeleton-data-cfg", args.skeleton_data_cfg,
                       "--imu-data-cfg", args.imu_data_cfg,
                       "--classes-cfg", args.classes_cfg,
                       "--variant", variant, "--seed", str(seed),
                       "--epochs", str(args.epochs),
                       "--batch-size", str(args.batch_size),
                       "--lr", str(args.lr),
                       "--weight-decay", str(args.weight_decay),
                       "--patience", str(args.patience),
                       "--aux-weight", str(args.aux_weight),
                       "--device", args.device,
                       "--tag", tag,
                       "--output-root", str(output_root),
                       "--feature-cache-root", args.feature_cache_root]
            if variant.startswith(("F", "R")):
                command += [
                    "--selected-temporal-operator", args.selected_temporal_operator,
                    "--selected-modality-operator", args.selected_modality_operator,
                ]
            if variant.startswith("R"):
                command += ["--residual-base-operator", args.residual_base_operator]
            if variant == "X1":
                command += ["--contrastive-weight", str(args.contrastive_weight)]
            elif variant == "X2":
                command += ["--modality-dropout", str(args.modality_dropout)]
            elif variant == "X3":
                command += ["--feature-noise-std", str(args.feature_noise_std)]
            if variant == "X4":
                command += ["--train-boundary-targets", args.train_boundary_targets,
                            "--val-boundary-targets", args.val_boundary_targets]
            if variant == "X5":
                command += ["--train-token-targets", args.train_token_targets,
                            "--val-token-targets", args.val_token_targets]

            print(f"\n=== {variant} seed={seed} ===", flush=True)
            run_root = output_root / "hierarchical_fusion"
            before = set(run_root.iterdir()) if run_root.exists() else set()
            subprocess.run(command, cwd=ROOT, check=True)
            after = set(run_root.iterdir())
            created = sorted(after - before, key=lambda p: p.stat().st_mtime)
            if not created:
                raise RuntimeError(f"Could not find output run for {variant}, seed={seed}")
            run_dir = created[-1]
            summary = yaml.safe_load((run_dir / "summary.json").read_text(encoding="utf-8"))
            rows.append({
                "variant": variant, "seed": seed,
                "macro_f1": summary["best_val_macro_f1"],
                "accuracy": summary["best_val_accuracy"],
                "weighted_f1": summary["best_val_weighted_f1"],
                "fusion_parameters": summary["fusion_parameters"],
                "fusion_latency_ms_per_sample": summary["fusion_latency_ms_per_sample"],
                "fusion_method": summary["variant_config"]["fusion_method"],
                "residual_mode": summary["variant_config"]["residual_mode"],
                "temporal_operator": summary["variant_config"]["temporal_operator"],
                "modality_operator": summary["variant_config"]["modality_operator"],
                "run_dir": str(run_dir),
            })
            benchmark_runs.setdefault(variant, []).append((seed, run_dir))
            save_rows(output_root / "feature_fusion_results.csv", rows)
    summary_rows = []
    for variant in variants:
        values = [row for row in rows if row["variant"] == variant]
        if not values:
            continue
        summary_rows.append({
            "variant": variant,
            "seeds": len(values),
            "fusion_method": values[0]["fusion_method"],
            "residual_mode": values[0]["residual_mode"],
            "temporal_operator": values[0]["temporal_operator"],
            "modality_operator": values[0]["modality_operator"],
            **{f"{metric}_mean": sum(float(row[metric]) for row in values) / len(values)
               for metric in ("macro_f1", "accuracy", "weighted_f1")},
            **{f"{metric}_std": (
                sum((float(row[metric]) - sum(float(item[metric]) for item in values) /
                     len(values)) ** 2 for row in values) / max(1, len(values) - 1)
            ) ** 0.5 for metric in ("macro_f1", "accuracy", "weighted_f1")},
        })
    save_rows(output_root / "feature_fusion_summary.csv", summary_rows)
    if args.robustness_eval:
        robust_script = ROOT / "scripts" / "11_eval_feature_fusion_robustness.py"
        robust_rows = []
        robustness_variants = matrix_cfg.get(
            "robustness_variants", ["C7", "D3", "D4", "D7"]
        )
        for variant in robustness_variants:
            if variant not in benchmark_runs:
                raise RuntimeError(
                    f"Robustness variant {variant} was not included in this run"
                )
            for seed, run_dir in benchmark_runs[variant]:
                robust_path = run_dir / "robustness_results.csv"
                subprocess.run([
                    sys.executable, str(robust_script),
                    "--fusion-run", str(run_dir), "--device", args.device,
                    "--seed", str(seed), "--output", str(robust_path),
                ], cwd=ROOT, check=True)
                with robust_path.open(encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        robust_rows.append({"variant": variant, "seed": seed, **row})
        save_rows(output_root / "feature_fusion_robustness.csv", robust_rows)
    print(f"Saved results to {output_root / 'feature_fusion_results.csv'}")


if __name__ == "__main__":
    main()

