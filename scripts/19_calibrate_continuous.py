#!/usr/bin/env python3
"""Tune continuous postprocessing on annotated untrimmed validation runs."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.postprocess.pipeline import run_frame_probability_postprocess


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--sessions-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--classes-cfg", type=Path, default=ROOT / "configs/classes_mmact.yaml")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9))
    parser.add_argument("--smooth-kernels", nargs="+", type=int, default=(1, 3, 5))
    parser.add_argument("--min-durations", nargs="+", type=float, default=(0.3, 0.5, 1.0))
    parser.add_argument("--merge-gaps", nargs="+", type=float, default=(0.0, 0.2, 0.5))
    parser.add_argument("--boundary-tolerances", nargs="+", type=float,
                        default=(0.0, 0.1, 0.2, 0.3))
    parser.add_argument("--min-background-seconds", type=float, default=5.0)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_class_names(path: Path) -> list[str]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    classes = config["classes"]
    return [str(classes[index]) for index in range(int(config["num_classes"]))]


def load_session_data(
    run_session: Path,
    ground_truth_dir: Path,
    num_classes: int,
) -> dict:
    frame_probabilities = np.load(
        run_session / "frame_probs.npy", allow_pickle=False
    )
    covered_frames = np.load(
        run_session / "frame_coverage.npy", allow_pickle=False
    )
    metadata = json.loads(
        (ground_truth_dir / "metadata.json").read_text(encoding="utf-8")
    )
    duration = float(metadata["duration_sec"])
    fps = float(metadata["fps"])
    expected_frames = int(round(duration * fps))
    expected_shape = (expected_frames, num_classes + 1)
    if frame_probabilities.shape != expected_shape:
        raise ValueError(
            f"{run_session}: frame probabilities have shape "
            f"{frame_probabilities.shape}; expected {expected_shape}"
        )
    if covered_frames.shape != (expected_frames,):
        raise ValueError(
            f"{run_session}: frame coverage has shape {covered_frames.shape}; "
            f"expected {(expected_frames,)}"
        )
    if not np.isfinite(frame_probabilities).all():
        raise ValueError(f"{run_session}: non-finite frame probabilities")
    n_frames = int(round(duration * fps))
    labels = np.full(n_frames, num_classes, dtype=np.int32)
    for row in read_csv(ground_truth_dir / "annotation.csv"):
        start = max(0, int(np.floor(float(row["start_sec"]) * fps)))
        end = min(n_frames, int(np.ceil(float(row["end_sec"]) * fps)))
        class_id = int(row["class_id"])
        if not 0 <= class_id < num_classes:
            raise ValueError(f"{ground_truth_dir}: invalid class_id {class_id}")
        labels[start:end] = class_id

    valid = np.ones(n_frames, dtype=bool)
    ignored_path = ground_truth_dir / "ignored_annotation.csv"
    if ignored_path.is_file():
        for row in read_csv(ignored_path):
            start = max(0, int(np.floor(float(row["start_sec"]) * fps)))
            end = min(n_frames, int(np.ceil(float(row["end_sec"]) * fps)))
            valid[start:end] = False

    background_frames = int(np.count_nonzero(valid & (labels == num_classes)))
    action_frames = int(np.count_nonzero(valid & (labels < num_classes)))
    skeleton_path = ground_truth_dir / "skeleton_raw.npy"
    if not skeleton_path.is_file():
        skeleton_path = ground_truth_dir / "skeleton.npy"
    skeleton = np.load(skeleton_path, mmap_mode="r", allow_pickle=False)
    if skeleton.ndim != 3 or skeleton.shape[1:] != (17, 3):
        raise ValueError(f"{ground_truth_dir}: invalid skeleton shape {skeleton.shape}")
    gap_mask = (
        ~np.any(skeleton[:, :, 2] >= 0.1, axis=1)
        if len(skeleton) == n_frames else None
    )

    boundaries_path = run_session / "boundaries.json"
    boundary_data = (
        json.loads(boundaries_path.read_text(encoding="utf-8"))
        if boundaries_path.is_file() else {"predicted": []}
    )
    boundary_intervals = boundary_data.get("predicted", [])
    return {
        "session_id": run_session.name,
        "frame_probabilities": frame_probabilities,
        "covered_frames": covered_frames,
        "duration": duration,
        "fps": fps,
        "labels": labels,
        "valid": valid,
        "gap_mask": gap_mask,
        "boundary_intervals": boundary_intervals,
        "background_frames": background_frames,
        "action_frames": action_frames,
        "background_seconds": background_frames / fps,
        "action_seconds": action_frames / fps,
    }


def predict_segments(session: dict, settings: dict, class_names: list[str]):
    decoder_class_names = [*class_names, "background"]
    return run_frame_probability_postprocess(
        session["frame_probabilities"],
        session["covered_frames"],
        decoder_class_names,
        duration=session["duration"],
        fps=session["fps"],
        background_class_id=len(class_names),
        gap_mask=session["gap_mask"],
        smooth_kernel=int(settings["smooth_kernel"]),
        t_avg=float(settings["t_avg"]),
        min_duration=float(settings["min_duration"]),
        conf_threshold=float(settings["conf_threshold"]),
        boundary_intervals=session["boundary_intervals"],
        boundary_tolerance_sec=float(settings["boundary_refine_tolerance"]),
    )


def score_settings(
    sessions: list[dict],
    settings: dict,
    class_names: list[str],
) -> dict[str, float]:
    background_id = len(class_names)
    truth_all = []
    predicted_all = []
    for session in sessions:
        predicted = np.full(len(session["labels"]), background_id, dtype=np.int32)
        for segment in predict_segments(session, settings, class_names):
            start = max(0, int(np.floor(segment.start * session["fps"])))
            end = min(len(predicted), int(np.ceil(segment.end * session["fps"])))
            predicted[start:end] = segment.class_id
        valid = session["valid"]
        truth_all.append(session["labels"][valid])
        predicted_all.append(predicted[valid])

    truth = np.concatenate(truth_all)
    predicted = np.concatenate(predicted_all)
    observed_labels = np.unique(np.concatenate((truth, predicted)))
    background_precision = precision_score(
        truth == background_id,
        predicted == background_id,
        zero_division=0,
    )
    background_recall = recall_score(
        truth == background_id,
        predicted == background_id,
        zero_division=0,
    )
    background_f1 = f1_score(
        truth == background_id,
        predicted == background_id,
        zero_division=0,
    )
    return {
        "macro_f1": float(f1_score(
            truth, predicted, labels=observed_labels,
            average="macro", zero_division=0,
        )),
        "background_precision": float(background_precision),
        "background_recall": float(background_recall),
        "background_f1": float(background_f1),
    }


def calibrate_run(
    run_dir: Path,
    sessions: list[dict],
    class_names: list[str],
    candidates: dict[str, tuple],
) -> dict:
    config_path = run_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing inference config: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    settings = {
        "conf_threshold": float(config.get("conf_threshold", 0.0)),
        "smooth_kernel": int(config.get("smooth_kernel", 5)),
        "min_duration": float(config.get("min_duration", 0.3)),
        "t_avg": min(float(config.get("t_avg", 0.5)), 0.5),
        "boundary_threshold": float(config.get("boundary_threshold", 0.5)),
        "boundary_refine_tolerance": float(
            config.get("boundary_refine_tolerance", 0.3)
        ),
    }
    best_score = score_settings(sessions, settings, class_names)["macro_f1"]

    for _ in range(2):
        for name, values in candidates.items():
            local_best = best_score
            selected = settings[name]
            for value in values:
                candidate = {**settings, name: value}
                score = score_settings(sessions, candidate, class_names)["macro_f1"]
                if score > local_best + 1e-12:
                    local_best = score
                    selected = value
            settings[name] = selected
            best_score = local_best

    return {
        "run_dir": str(run_dir.resolve()),
        "settings": settings,
        "metrics": score_settings(sessions, settings, class_names),
        "window_sec": float(config.get("window_sec", 5.0)),
        "step_sec": float(config.get("step_sec", 0.5)),
    }


def main() -> int:
    args = parse_args()
    class_names = load_class_names(args.classes_cfg)
    candidates = {
        "conf_threshold": tuple(args.thresholds),
        "smooth_kernel": tuple(args.smooth_kernels),
        "min_duration": tuple(args.min_durations),
        "t_avg": tuple(args.merge_gaps),
        "boundary_refine_tolerance": tuple(args.boundary_tolerances),
    }
    if any(not values for values in candidates.values()):
        raise ValueError("Calibration candidate lists cannot be empty")
    if any(not 0.0 <= value <= 1.0 for value in args.thresholds):
        raise ValueError("All confidence thresholds must be between 0 and 1")
    if any(value <= 0 for value in args.smooth_kernels):
        raise ValueError("Smoothing kernels must be positive")
    if any(value < 0 for value in (*args.min_durations, *args.merge_gaps,
                                   *args.boundary_tolerances)):
        raise ValueError("Durations and boundary tolerances cannot be negative")

    run_results = []
    expected_sessions = None
    total_background_frames = total_action_frames = 0
    total_background_seconds = total_action_seconds = 0.0
    for run_dir in args.run_dirs:
        run_dir = run_dir.expanduser().resolve()
        run_sessions = sorted(
            path for path in run_dir.iterdir()
            if path.is_dir() and (path / "windows.csv").is_file()
        )
        if not run_sessions:
            raise FileNotFoundError(f"No continuous session outputs under {run_dir}")
        session_ids = {path.name for path in run_sessions}
        if expected_sessions is not None and session_ids != expected_sessions:
            raise ValueError("Candidate runs must contain the same validation sessions")
        expected_sessions = session_ids
        sessions = [
            load_session_data(path, args.sessions_root / path.name, len(class_names))
            for path in run_sessions
        ]
        total_background_frames = sum(item["background_frames"] for item in sessions)
        total_action_frames = sum(item["action_frames"] for item in sessions)
        total_background_seconds = sum(item["background_seconds"] for item in sessions)
        total_action_seconds = sum(item["action_seconds"] for item in sessions)
        if total_background_seconds < args.min_background_seconds:
            raise ValueError(
                f"{run_dir}: only {total_background_seconds:.2f}s of "
                "unlabeled intervals (treated as background) are available; "
                "calibrate on prepared raw untrimmed validation data, not "
                "pseudo-untrimmed action-only sequences"
            )
        if total_action_seconds == 0:
            raise ValueError(f"{run_dir}: no labeled action frames to calibrate")
        run_results.append(
            calibrate_run(run_dir, sessions, class_names, candidates)
        )

    best = max(run_results, key=lambda result: result["metrics"]["macro_f1"])
    output = {
        "calibration_version": 1,
        "has_background": True,
        "background_definition": (
            "unlabeled intervals outside mapped and ignored annotations"
        ),
        "background_frames": total_background_frames,
        "action_frames": total_action_frames,
        "background_seconds": total_background_seconds,
        "action_seconds": total_action_seconds,
        "validation_sessions": sorted(expected_sessions or ()),
        "method": "coordinate_search_by_framewise_macro_f1",
        "score_includes_background": True,
        "selected_run_dir": best["run_dir"],
        "metrics": best["metrics"],
        "window_sec": best["window_sec"],
        "step_sec": best["step_sec"],
        **best["settings"],
        "candidate_runs": run_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=args.output.parent,
        prefix=f".{args.output.name}.", delete=False,
    ) as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
        temp_path = Path(stream.name)
    os.replace(temp_path, args.output)
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
