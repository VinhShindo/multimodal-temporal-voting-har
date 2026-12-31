"""Run the staged CWV-HAR fusion ablations sequentially."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "09_train_feature_fusion.py"
VARIANTS = {
    "A": ("A0", "A1", "A2", "A3"),
    "T": ("T0", "T1", "T2", "T3"),
    "M": ("M0", "M1", "M2"),
    "F": ("F0", "F1", "F2", "F3", "F4", "F5"),
    "R": ("R0", "R1", "R2"),
    "D": ("D1", "D2", "D3", "D4", "D5", "D6", "D7"),
}
FEATURE_CACHE_SIGNATURE = (
    "f613b597ee14d0dba80f00b4414a63155130e3e3665be701e4ce296919962b5f"
)
BATCH_SIZE = 64
NUM_WORKERS = 8


def _write_reports(run_id: str, results: list[dict], selections: dict) -> None:
    output_dir = ROOT / "outputs" / "runs" / "hierarchical_fusion"
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "run_id": run_id,
        "protocol": "x_session_untrimmed",
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "epochs": 40,
        "patience": 8,
        "completed_variants": [row["variant"] for row in results],
        "selections": selections,
        "results": results,
    }
    report_path = output_dir / f"cwv_fusion_ablation_{run_id}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_path = output_dir / f"cwv_fusion_ablation_{run_id}.csv"
    columns = (
        "stage", "variant", "best_val_macro_f1", "best_val_accuracy",
        "best_val_weighted_f1", "fusion_method", "temporal_operator",
        "modality_operator", "residual_mode", "run_dir",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in results:
            config = row["variant_config"]
            writer.writerow({
                "stage": row["stage"],
                "variant": row["variant"],
                "best_val_macro_f1": row["best_val_macro_f1"],
                "best_val_accuracy": row["best_val_accuracy"],
                "best_val_weighted_f1": row["best_val_weighted_f1"],
                "fusion_method": config.get("fusion_method"),
                "temporal_operator": config.get("temporal_operator"),
                "modality_operator": config.get("modality_operator"),
                "residual_mode": config.get("residual_mode"),
                "run_dir": row["run_dir"],
            })


def _run_variant(
    variant: str,
    stage: str,
    run_id: str,
    results: list[dict],
    selections: dict,
    temporal_operator: str | None = None,
    modality_operator: str | None = None,
    residual_base_operator: str | None = None,
) -> dict:
    tag = f"cwv_continuous_{variant.lower()}_seed42_bs{BATCH_SIZE}_{run_id}"
    log_path = ROOT / "logs" / f"cwv_continuous_fusion_{variant}_{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", str(TRAIN_SCRIPT),
        "--protocol", "x_session_untrimmed",
        "--manifest-dir", "data/CWV-HAR/continuous_manifests/x_session_untrimmed",
        "--rgb-run",
        "outputs/runs/rgb/20261226_152858_cwv_continuous_seed42_cached_resume_from_e3",
        "--skeleton-run", "outputs/runs/skeleton/20261225_221512_cwv_continuous_seed42",
        "--imu-run", "outputs/runs/imu/20261225_215109_cwv_continuous_seed42",
        "--rgb-data-cfg", "configs/cwv_har/data_rgb.yaml",
        "--skeleton-data-cfg", "configs/cwv_har/data_skeleton.yaml",
        "--imu-data-cfg", "configs/cwv_har/data_imu.yaml",
        "--classes-cfg", "configs/cwv_har/classes_continuous.yaml",
        "--feature-set", "gravity_jerk",
        "--variant", variant,
        "--seed", "42",
        "--epochs", "40",
        "--batch-size", str(BATCH_SIZE),
        "--num-workers", str(NUM_WORKERS),
        "--patience", "8",
        "--ftmt-warmup-epochs", "5",
        "--boundary-weight", "1.0",
        "--feature-cache-root", "outputs/cache/cwv_har/fusion_seed42",
        "--feature-cache-signature", FEATURE_CACHE_SIGNATURE,
        "--output-root", "outputs/runs",
        "--tag", tag,
        "--device", "cuda",
    ]
    if temporal_operator is not None:
        command.extend(["--selected-temporal-operator", temporal_operator])
    if modality_operator is not None:
        command.extend(["--selected-modality-operator", modality_operator])
    if residual_base_operator is not None:
        command.extend(["--residual-base-operator", residual_base_operator])

    print(f"\n=== Stage {stage}: {variant} ===", flush=True)
    print(f"Log: {log_path.relative_to(ROOT)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_stream:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError(f"Could not capture output for {variant}")
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_stream.write(line)
            log_stream.flush()
        return_code = process.wait()
    if return_code:
        raise RuntimeError(
            f"{variant} exited with code {return_code}; see {log_path}"
        )

    run_root = ROOT / "outputs" / "runs" / "hierarchical_fusion"
    run_dirs = sorted(path for path in run_root.glob(f"*_{tag}") if path.is_dir())
    if len(run_dirs) != 1:
        raise RuntimeError(
            f"Expected one run directory for {variant}, found {len(run_dirs)}"
        )
    summary_path = run_dirs[0] / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("variant") != variant:
        raise ValueError(f"Unexpected variant in {summary_path}")

    row = {
        "stage": stage,
        "variant": variant,
        "best_val_macro_f1": float(summary["best_val_macro_f1"]),
        "best_val_accuracy": float(summary["best_val_accuracy"]),
        "best_val_weighted_f1": float(summary["best_val_weighted_f1"]),
        "variant_config": summary["variant_config"],
        "run_dir": str(run_dirs[0].relative_to(ROOT)),
    }
    results.append(row)
    _write_reports(run_id, results, selections)
    print(
        f"[Completed] {variant}: val_macro_f1={row['best_val_macro_f1']:.4f}",
        flush=True,
    )
    return row


def _best(rows: list[dict], stage: str) -> dict:
    candidates = [row for row in rows if row["stage"] == stage]
    if not candidates:
        raise RuntimeError(f"No successful results for stage {stage}")
    return max(candidates, key=lambda row: row["best_val_macro_f1"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the stage order without launching training jobs",
    )
    args = parser.parse_args()
    if args.dry_run:
        for stage, variants in VARIANTS.items():
            print(f"{stage}: {' '.join(variants)}")
        print("T/M winners -> F/R; F winner -> R")
        return

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    results: list[dict] = []
    selections: dict = {}

    for variant in VARIANTS["A"]:
        _run_variant(variant, "A", run_id, results, selections)
    for variant in VARIANTS["T"]:
        _run_variant(variant, "T", run_id, results, selections)
    for variant in VARIANTS["M"]:
        _run_variant(variant, "M", run_id, results, selections)

    best_temporal = _best(results, "T")
    best_modality = _best(results, "M")
    temporal_operator = best_temporal["variant_config"]["temporal_operator"]
    modality_operator = best_modality["variant_config"]["modality_operator"]
    selections["temporal_operator"] = {
        "variant": best_temporal["variant"],
        "operator": temporal_operator,
        "best_val_macro_f1": best_temporal["best_val_macro_f1"],
    }
    selections["modality_operator"] = {
        "variant": best_modality["variant"],
        "operator": modality_operator,
        "best_val_macro_f1": best_modality["best_val_macro_f1"],
    }
    _write_reports(run_id, results, selections)
    print(
        f"[Selected] temporal={temporal_operator} ({best_temporal['variant']}), "
        f"modality={modality_operator} ({best_modality['variant']})",
        flush=True,
    )

    for variant in VARIANTS["F"]:
        _run_variant(
            variant, "F", run_id, results, selections,
            temporal_operator=temporal_operator,
            modality_operator=modality_operator,
        )
    best_fusion = _best(results, "F")
    fusion_method = best_fusion["variant_config"]["fusion_method"]
    selections["fusion_method"] = {
        "variant": best_fusion["variant"],
        "method": fusion_method,
        "best_val_macro_f1": best_fusion["best_val_macro_f1"],
    }
    _write_reports(run_id, results, selections)
    print(
        f"[Selected] residual base fusion={fusion_method} "
        f"({best_fusion['variant']})",
        flush=True,
    )

    for variant in VARIANTS["R"]:
        _run_variant(
            variant, "R", run_id, results, selections,
            temporal_operator=temporal_operator,
            modality_operator=modality_operator,
            residual_base_operator=fusion_method,
        )
    for variant in VARIANTS["D"]:
        _run_variant(variant, "D", run_id, results, selections)

    _write_reports(run_id, results, selections)
    print(
        f"\nBenchmark complete: {len(results)} variants. "
        f"Report: outputs/runs/hierarchical_fusion/"
        f"cwv_fusion_ablation_{run_id}.csv",
        flush=True,
    )


if __name__ == "__main__":
    main()
