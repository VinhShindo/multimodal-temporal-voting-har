#!/usr/bin/env python3
"""Benchmark A/T/M/F/R/D FTMT variants on untrimmed x-session windows."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fusion.hierarchical import FUSION_VARIANTS


DEFAULT_VARIANTS = [
    "A0", "A1", "A2", "A3",
    "T0", "T1", "T2", "T3",
    "M0", "M1", "M2",
    "F0", "F1", "F2", "F3", "F4", "F5",
    "R0", "R1", "R2",
    "D1", "D2", "D3", "D4", "D5", "D6", "D7",
]


def _save_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-dir", type=Path,
        default=ROOT / "data/processed/MMAct/untrimmed_windows/x_session_untrimmed",
    )
    parser.add_argument(
        "--run-index", type=Path,
        default=ROOT / "outputs/untrimmed_x_session/modality_runs.json",
    )
    parser.add_argument(
        "--classes-cfg", type=Path,
        default=ROOT / "configs/classes_mmact_continuous.yaml",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=ROOT / "outputs/runs/untrimmed_x_session_fusion",
    )
    parser.add_argument(
        "--feature-cache-root", type=Path,
        default=ROOT / "outputs/cache/untrimmed_x_session_features",
    )
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    unknown = sorted(set(args.variants) - set(FUSION_VARIANTS))
    if unknown:
        parser.error(f"Unknown fusion variants: {unknown}")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain unique values")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if not args.run_index.is_file():
        raise FileNotFoundError(f"Missing modality run index: {args.run_index}")
    run_index = json.loads(args.run_index.read_text(encoding="utf-8"))
    for seed in args.seeds:
        models = run_index.get(str(seed), {})
        missing = {"rgb", "skeleton", "imu"} - set(models)
        if missing:
            raise ValueError(f"Run index seed {seed} is missing {sorted(missing)}")
        for modality, run_dir in models.items():
            if not (Path(run_dir) / "best.pt").is_file():
                raise FileNotFoundError(
                    f"Missing {modality} checkpoint for seed {seed}: {run_dir}"
                )
    for split in ("train", "val"):
        if not (args.manifest_dir / f"{split}.csv").is_file():
            raise FileNotFoundError(
                f"Missing untrimmed window manifest: {args.manifest_dir / f'{split}.csv'}"
            )

    args.output_root.mkdir(parents=True, exist_ok=True)
    results_path = args.output_root / "untrimmed_fusion_results.csv"
    rows = []
    if results_path.is_file():
        with results_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    completed = {(row["variant"], int(row["seed"])) for row in rows}

    trainer = ROOT / "scripts" / "09_train_feature_fusion.py"
    fusion_root = args.output_root / "hierarchical_fusion"
    fusion_root.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        models = run_index[str(seed)]
        for variant in args.variants:
            if (variant, seed) in completed:
                print(f"[Skip] {variant} seed={seed}: already recorded", flush=True)
                continue
            before = set(fusion_root.iterdir())
            command = [
                sys.executable, str(trainer),
                "--protocol", "x_session_untrimmed",
                "--manifest-dir", str(args.manifest_dir.resolve()),
                "--classes-cfg", str(args.classes_cfg.resolve()),
                "--rgb-run", str(Path(models["rgb"]).resolve()),
                "--skeleton-run", str(Path(models["skeleton"]).resolve()),
                "--imu-run", str(Path(models["imu"]).resolve()),
                "--variant", variant,
                "--seed", str(seed),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--device", args.device,
                "--output-root", str(args.output_root.resolve()),
                "--feature-cache-root", str(args.feature_cache_root.resolve()),
                "--tag", f"untrimmed_{variant.lower()}_s{seed}",
            ]
            print(f"\n=== untrimmed {variant} seed={seed} ===", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            created = sorted(
                set(fusion_root.iterdir()) - before,
                key=lambda path: path.stat().st_mtime,
            )
            if not created:
                raise RuntimeError(
                    f"No output directory created for {variant}, seed={seed}"
                )
            run_dir = created[-1]
            summary_path = run_dir / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            rows.append({
                "variant": variant,
                "seed": seed,
                "macro_f1": summary["best_val_macro_f1"],
                "accuracy": summary["best_val_accuracy"],
                "weighted_f1": summary["best_val_weighted_f1"],
                "run_dir": str(run_dir.resolve()),
                "protocol": "x_session_untrimmed",
                "window_sec": 5.0,
                "step_sec": 0.5,
                "token_count": 8,
                "background_class_id": 35,
            })
            _save_rows(results_path, rows)
            completed.add((variant, seed))
    print(f"[Done] Results: {results_path}", flush=True)


if __name__ == "__main__":
    main()
