#!/usr/bin/env python3
"""Train all modality encoders on fixed windows from full x-session recordings."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODALITY_SCRIPTS = {
    "rgb": "06_train_rgb.py",
    "skeleton": "05_train_skeleton.py",
    "imu": "07_train_imu.py",
}
DEFAULT_UNTRIMMED_RGB_EPOCHS = 20


def _write_index(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def _find_checkpoint(modality: str, tag: str) -> Path:
    run_root = ROOT / "outputs" / "runs" / modality
    matches = [
        path for path in run_root.iterdir()
        if path.is_dir() and path.name.endswith(f"_{tag}")
        and (path / "best.pt").is_file()
    ] if run_root.is_dir() else []
    if not matches:
        raise FileNotFoundError(
            f"No {modality} checkpoint tagged {tag!r} under {run_root}"
        )
    return max(matches, key=lambda path: path.stat().st_mtime)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-dir", type=Path,
        default=ROOT / "data/processed/MMAct/untrimmed_windows/x_session_untrimmed",
    )
    parser.add_argument(
        "--classes-cfg", type=Path,
        default=ROOT / "configs/classes_mmact_continuous.yaml",
    )
    parser.add_argument("--run-index", type=Path,
                        default=ROOT / "outputs/untrimmed_x_session/modality_runs.json")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--modalities", nargs="+",
                        choices=tuple(MODALITY_SCRIPTS),
                        default=list(MODALITY_SCRIPTS))
    parser.add_argument(
        "--share-rgb-loader",
        action="store_true",
        help="Train selected RGB seeds in one process with shared data loaders",
    )
    args = parser.parse_args()

    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must contain unique values")
    if (args.batch_size < 1 or args.num_workers < 0
            or (args.epochs is not None and args.epochs < 1)):
        raise ValueError("batch size must be positive and workers nonnegative")
    for split in ("train", "val"):
        manifest = args.manifest_dir / f"{split}.csv"
        if not manifest.is_file():
            raise FileNotFoundError(f"Missing untrimmed window manifest: {manifest}")

    index = json.loads(args.run_index.read_text(encoding="utf-8")) \
        if args.run_index.is_file() else {}
    if args.share_rgb_loader:
        if args.modalities != ["rgb"]:
            parser.error("--share-rgb-loader requires --modalities rgb only")
        pending_seeds = []
        for seed in args.seeds:
            seed_key = str(seed)
            index.setdefault(seed_key, {})
            current = index[seed_key].get("rgb")
            if current and (Path(current) / "best.pt").is_file():
                print(f"[Skip] seed={seed} modality=rgb: {current}", flush=True)
                continue
            tag = f"x_session_untrimmed_seed{seed}"
            try:
                checkpoint = _find_checkpoint("rgb", tag)
            except FileNotFoundError:
                pending_seeds.append(seed)
            else:
                index[seed_key]["rgb"] = str(checkpoint.resolve())
                _write_index(args.run_index, index)
                print(
                    f"[Recover] seed={seed} modality=rgb: {checkpoint}",
                    flush=True,
                )

        if pending_seeds:
            rgb_epochs = (
                args.epochs if args.epochs is not None
                else DEFAULT_UNTRIMMED_RGB_EPOCHS
            )
            command = [
                sys.executable,
                str(ROOT / "scripts" / MODALITY_SCRIPTS["rgb"]),
                "--protocol", "x_session_untrimmed",
                "--manifest-dir", str(args.manifest_dir.resolve()),
                "--classes-cfg", str(args.classes_cfg.resolve()),
                "--device", args.device,
                "--batch-size", str(args.batch_size),
                "--num-workers", str(args.num_workers),
                "--benchmark-seeds", *map(str, pending_seeds),
                "--benchmark-tag-prefix", "x_session_untrimmed",
                "--epochs", str(rgb_epochs),
                "--locality-sampler",
                "--nvdec",
            ]
            print(
                f"[Train] RGB seeds with shared loaders: {pending_seeds}",
                flush=True,
            )
            subprocess.run(command, cwd=ROOT, check=True)
            for seed in pending_seeds:
                tag = f"x_session_untrimmed_seed{seed}"
                index[str(seed)]["rgb"] = str(
                    _find_checkpoint("rgb", tag).resolve()
                )
                _write_index(args.run_index, index)
        print(f"[Done] Modality run index: {args.run_index}", flush=True)
        return

    for seed in args.seeds:
        seed_key = str(seed)
        index.setdefault(seed_key, {})
        for modality in args.modalities:
            current = index[seed_key].get(modality)
            if current and (Path(current) / "best.pt").is_file():
                print(f"[Skip] seed={seed} modality={modality}: {current}", flush=True)
                continue
            tag = f"x_session_untrimmed_seed{seed}"
            command = [
                sys.executable,
                str(ROOT / "scripts" / MODALITY_SCRIPTS[modality]),
                "--protocol", "x_session_untrimmed",
                "--manifest-dir", str(args.manifest_dir.resolve()),
                "--classes-cfg", str(args.classes_cfg.resolve()),
                "--device", args.device,
                "--seed", str(seed),
                "--batch-size", str(args.batch_size),
                "--num-workers", str(args.num_workers),
                "--tag", tag,
            ]
            if args.epochs is not None:
                command.extend(["--epochs", str(args.epochs)])
            elif modality == "rgb":
                command.extend([
                    "--epochs", str(DEFAULT_UNTRIMMED_RGB_EPOCHS)
                ])
            if modality == "rgb":
                command.append("--locality-sampler")
                command.append("--nvdec")
            print(f"[Train] seed={seed} modality={modality}", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            index[seed_key][modality] = str(
                _find_checkpoint(modality, tag).resolve()
            )
            _write_index(args.run_index, index)
    print(f"[Done] Modality run index: {args.run_index}", flush=True)


if __name__ == "__main__":
    main()
