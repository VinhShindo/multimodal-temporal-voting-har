#!/usr/bin/env python3
"""Run staged untrimmed fusion selection, or the independent C7 robustness branch."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STAGES = {
    "A": ["A0", "A1", "A2", "A3"],
    "T": ["T0", "T1", "T2", "T3"],
    "M": ["M0", "M1", "M2"],
    "F": ["F0", "F1", "F2", "F3", "F4", "F5"],
    "R": ["R0", "R1", "R2"],
}
ROBUSTNESS_CONDITIONS = {
    "C7": [
        "normal", "rgb_degradation", "skeleton_noise", "imu_noise",
        "rgb_missing", "skeleton_missing", "imu_missing",
    ],
}


def _save_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _find_row(rows: list[dict], variant: str, seed: int) -> dict | None:
    return next(
        (row for row in reversed(rows)
         if row["variant"] == variant and int(row["seed"]) == seed),
        None,
    )


def _run_variant(
    *,
    args,
    models: dict,
    seed: int,
    variant: str,
    rows: list[dict],
    results_path: Path,
    fusion_root: Path,
    selected_temporal_operator: str | None = None,
    selected_modality_operator: str | None = None,
    residual_base_operator: str | None = None,
) -> tuple[Path, dict]:
    previous = _find_row(rows, variant, seed)
    requested = {
        "selected_temporal_operator": selected_temporal_operator or "",
        "selected_modality_operator": selected_modality_operator or "",
        "residual_base_operator": residual_base_operator or "",
    }
    if previous:
        run_dir = Path(previous.get("run_dir", ""))
        summary_path = run_dir / "summary.json"
        settings_match = all(
            previous.get(key, "") == value for key, value in requested.items()
        )
        if settings_match and summary_path.is_file():
            print(f"[Skip] {variant} seed={seed}: matching run already exists", flush=True)
            return run_dir, json.loads(summary_path.read_text(encoding="utf-8"))

    command = [
        sys.executable, str(ROOT / "scripts" / "09_train_feature_fusion.py"),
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
        "--num-workers", str(args.num_workers),
        "--device", args.device,
        "--output-root", str(args.output_root.resolve()),
        "--feature-cache-root", str(args.feature_cache_root.resolve()),
        "--tag", f"untrimmed_{variant.lower()}_s{seed}",
    ]
    if selected_temporal_operator is not None:
        command.extend([
            "--selected-temporal-operator", selected_temporal_operator,
        ])
    if selected_modality_operator is not None:
        command.extend([
            "--selected-modality-operator", selected_modality_operator,
        ])
    if residual_base_operator is not None:
        command.extend(["--residual-base-operator", residual_base_operator])

    print(f"\n=== untrimmed {variant} seed={seed} ===", flush=True)
    before = set(fusion_root.iterdir())
    subprocess.run(command, cwd=ROOT, check=True)
    created = sorted(
        set(fusion_root.iterdir()) - before,
        key=lambda path: path.stat().st_mtime,
    )
    if not created:
        raise RuntimeError(f"No output directory created for {variant}, seed={seed}")
    run_dir = created[-1]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    variant_config = summary["variant_config"]
    result = {
        "variant": variant,
        "seed": seed,
        "macro_f1": summary["best_val_macro_f1"],
        "accuracy": summary["best_val_accuracy"],
        "weighted_f1": summary["best_val_weighted_f1"],
        "fusion_method": variant_config["fusion_method"],
        "residual_mode": variant_config["residual_mode"],
        "temporal_operator": variant_config["temporal_operator"],
        "modality_operator": variant_config["modality_operator"],
        **requested,
        "run_dir": str(run_dir.resolve()),
        "protocol": "x_session_untrimmed",
        "window_sec": 5.0,
        "step_sec": 0.5,
        "token_count": 8,
        "background_class_id": 35,
    }
    rows[:] = [
        row for row in rows
        if not (row["variant"] == variant and int(row["seed"]) == seed)
    ]
    rows.append(result)
    _save_rows(results_path, rows)
    return run_dir, summary


def _best_variant(results: list[tuple[str, Path, dict]]) -> tuple[str, Path, dict]:
    if not results:
        raise RuntimeError("Cannot select a best variant from an empty stage")
    return max(results, key=lambda item: float(item[2]["best_val_macro_f1"]))


def _load_inputs(args) -> dict:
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
                f"Missing untrimmed window manifest: "
                f"{args.manifest_dir / f'{split}.csv'}"
            )
    return run_index


def _run_c7_robustness(args, run_index: dict, rows: list[dict],
                       results_path: Path, fusion_root: Path) -> None:
    robust_rows = []
    for seed in args.seeds:
        run_dir, _ = _run_variant(
            args=args, models=run_index[str(seed)], seed=seed, variant="C7",
            rows=rows, results_path=results_path, fusion_root=fusion_root,
        )
        robustness_path = run_dir / "robustness_results.csv"
        subprocess.run([
            sys.executable, str(
                ROOT / "scripts" / "11_eval_feature_fusion_robustness.py"
            ),
            "--fusion-run", str(run_dir.resolve()),
            "--manifest-dir", str(args.manifest_dir.resolve()),
            "--device", args.device,
            "--seed", str(seed),
            "--batch-size", str(args.batch_size),
            "--num-workers", str(args.num_workers),
            "--noise-scale", str(args.robustness_noise_scale),
            "--output", str(robustness_path),
        ], cwd=ROOT, check=True)
        with robustness_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                robust_rows.append({"variant": "C7", "seed": seed, **row})
    robustness_results_path = (
        args.output_root / "untrimmed_c7_robustness.csv"
    )
    _save_rows(robustness_results_path, robust_rows)
    print(f"[Done] C7 robustness results: {robustness_results_path}", flush=True)


def _run_staged(args, run_index: dict, rows: list[dict],
                results_path: Path, fusion_root: Path) -> None:
    selection_path = args.output_root / "untrimmed_fusion_stage_selections.csv"
    selections = []
    if selection_path.is_file():
        with selection_path.open(newline="", encoding="utf-8") as stream:
            selections = list(csv.DictReader(stream))

    for seed in args.seeds:
        models = run_index[str(seed)]
        print(f"\n##### Seed {seed}: Stage A (independent comparison) #####", flush=True)
        a_results = [
            (variant, *_run_variant(
                args=args, models=models, seed=seed, variant=variant, rows=rows,
                results_path=results_path, fusion_root=fusion_root,
            ))
            for variant in STAGES["A"]
        ]
        a_best = _best_variant(a_results)

        print(f"\n##### Seed {seed}: Stages T and M (independent) #####", flush=True)
        t_results = [
            (variant, *_run_variant(
                args=args, models=models, seed=seed, variant=variant, rows=rows,
                results_path=results_path, fusion_root=fusion_root,
            ))
            for variant in STAGES["T"]
        ]
        m_results = [
            (variant, *_run_variant(
                args=args, models=models, seed=seed, variant=variant, rows=rows,
                results_path=results_path, fusion_root=fusion_root,
            ))
            for variant in STAGES["M"]
        ]
        t_best = _best_variant(t_results)
        m_best = _best_variant(m_results)
        temporal_operator = t_best[2]["variant_config"]["temporal_operator"]
        modality_operator = m_best[2]["variant_config"]["modality_operator"]
        print(
            f"[Selected] T*={t_best[0]} ({temporal_operator}), "
            f"M*={m_best[0]} ({modality_operator}); A*={a_best[0]} "
            "is reported independently.",
            flush=True,
        )

        print(f"\n##### Seed {seed}: Stage F using selected T*/M* #####", flush=True)
        f_results = [
            (variant, *_run_variant(
                args=args, models=models, seed=seed, variant=variant, rows=rows,
                results_path=results_path, fusion_root=fusion_root,
                selected_temporal_operator=temporal_operator,
                selected_modality_operator=modality_operator,
            ))
            for variant in STAGES["F"]
        ]
        f_best = _best_variant(f_results)
        fusion_method = f_best[2]["variant_config"]["fusion_method"]
        print(
            f"[Selected] F*={f_best[0]} ({fusion_method}) with "
            f"T*={t_best[0]}, M*={m_best[0]}",
            flush=True,
        )

        print(f"\n##### Seed {seed}: Stage R using T*/M*/F* #####", flush=True)
        r_results = [
            (variant, *_run_variant(
                args=args, models=models, seed=seed, variant=variant, rows=rows,
                results_path=results_path, fusion_root=fusion_root,
                selected_temporal_operator=temporal_operator,
                selected_modality_operator=modality_operator,
                residual_base_operator=fusion_method,
            ))
            for variant in STAGES["R"]
        ]
        r_best = _best_variant(r_results)
        print(
            f"[Selected] R*={r_best[0]} ({r_best[1] / 'best.pt'}), "
            f"Macro-F1={r_best[2]['best_val_macro_f1']:.4f}",
            flush=True,
        )

        selections = [
            row for row in selections if int(row["seed"]) != seed
        ]
        selections.append({
            "seed": seed,
            "A_best": a_best[0],
            "A_macro_f1": a_best[2]["best_val_macro_f1"],
            "T_best": t_best[0],
            "T_operator": temporal_operator,
            "T_macro_f1": t_best[2]["best_val_macro_f1"],
            "M_best": m_best[0],
            "M_operator": modality_operator,
            "M_macro_f1": m_best[2]["best_val_macro_f1"],
            "F_best": f_best[0],
            "F_method": fusion_method,
            "F_macro_f1": f_best[2]["best_val_macro_f1"],
            "R_best": r_best[0],
            "R_macro_f1": r_best[2]["best_val_macro_f1"],
            "R_run_dir": str(r_best[1].resolve()),
            "R_checkpoint": str((r_best[1] / "best.pt").resolve()),
        })
        _save_rows(selection_path, selections)
        print(f"[Saved] Stage selections: {selection_path}", flush=True)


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
    parser.add_argument(
        "--mode", choices=("staged", "robustness-c7"), default="staged",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--robustness-noise-scale", type=float, default=0.2)
    args = parser.parse_args()

    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain unique values")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.robustness_noise_scale < 0:
        parser.error("--robustness-noise-scale must be nonnegative")

    run_index = _load_inputs(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    results_path = args.output_root / "untrimmed_fusion_results.csv"
    rows = []
    if results_path.is_file():
        with results_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    fusion_root = args.output_root / "hierarchical_fusion"
    fusion_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "robustness-c7":
        _run_c7_robustness(args, run_index, rows, results_path, fusion_root)
    else:
        _run_staged(args, run_index, rows, results_path, fusion_root)


if __name__ == "__main__":
    main()
