#!/usr/bin/env python3
"""Index fixed overlapping windows over full x-session recordings."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from src.common.run_logger import load_class_names
from src.data.continuous_windows import prepare_untrimmed_windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sessions-root", type=Path,
        default=ROOT / "data/processed/MMAct/continuous",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=ROOT / "data/processed/MMAct/untrimmed_windows/x_session_untrimmed",
    )
    parser.add_argument("--classes-cfg", type=Path,
                        default=ROOT / "configs/classes_mmact.yaml")
    parser.add_argument("--window-sec", type=float, default=5.0)
    parser.add_argument("--step-sec", type=float, default=0.5)
    parser.add_argument("--tokens", type=int, default=8)
    args = parser.parse_args()

    classes = yaml.safe_load(args.classes_cfg.read_text(encoding="utf-8"))
    num_classes = int(classes["num_classes"])
    if len(load_class_names(str(args.classes_cfg))) != num_classes:
        raise ValueError(f"Invalid class configuration: {args.classes_cfg}")

    summary = prepare_untrimmed_windows(
        args.sessions_root,
        args.output_root,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        num_classes=num_classes,
        token_count=args.tokens,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
