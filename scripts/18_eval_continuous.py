"""Evaluate continuous session predictions."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.common.run_logger import RunLogger
from src.evaluation.continuous_metrics import (
    frame_wise_accuracy, frame_wise_action_macro_f1, background_metrics,
    match_segments, boundary_metrics, load_gt_segments,
)
from src.inference.continuous_runner import select_sessions_by_source_split
from src.postprocess.linking import Segment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--sessions-root",
                    default="data/processed/MMAct/continuous")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--iou-threshold", type=float, default=0.5)
    ap.add_argument("--boundary-tol", type=float, default=0.3)
    ap.add_argument(
        "--source-split",
        choices=("train", "val", "all"),
        default="val",
        help="Evaluate validation sessions by default; use all for external sets",
    )
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--bootstrap-samples", type=int, default=1000,
                    help="Bootstrap resamples for 95% session-level confidence intervals")
    args = ap.parse_args()
    if args.bootstrap_samples < 1:
        raise ValueError("--bootstrap-samples must be positive")

    run = RunLogger(
        "continuous_eval",
        config={
            "run_dir": str(Path(args.run_dir).resolve()),
            "sessions_root": str(Path(args.sessions_root).resolve()),
            "source_split": args.source_split,
            "fps": args.fps,
            "iou_threshold": args.iou_threshold,
            "boundary_tolerance_sec": args.boundary_tol,
        },
        tag=args.tag,
    )
    run.info("=" * 70)
    run.info(f"  EVAL — {run.run_name}")
    run.info("=" * 70)
    run.info(f"  Source split: {args.source_split}")

    run_dir = Path(args.run_dir)
    sessions_root = Path(args.sessions_root)

    rows = []
    session_dirs = sorted([d for d in run_dir.iterdir()
                            if d.is_dir() and (d / "segments.csv").exists()])
    selected_gt_dirs = select_sessions_by_source_split(
        [sessions_root / session_dir.name for session_dir in session_dirs],
        args.source_split,
    )
    selected_session_ids = {path.name for path in selected_gt_dirs}
    session_dirs = [
        session_dir for session_dir in session_dirs
        if session_dir.name in selected_session_ids
    ]
    run.info(f"Sessions to eval: {len(session_dirs)}\n")

    for sdir in session_dirs:
        sid = sdir.name
        gt_dir = sessions_root / sid
        if not (gt_dir / "annotation.csv").exists():
            raise FileNotFoundError(f"Missing ground-truth annotations: {gt_dir}")

        preds = []
        with open(sdir / "segments.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                preds.append(Segment(
                    start=float(r["start"]), end=float(r["end"]),
                    class_id=int(r["class_id"]),
                    class_name=r["class_name"],
                    confidence=float(r.get("confidence", 1.0))))

        gt = load_gt_segments(gt_dir / "annotation.csv")
        meta = json.loads((gt_dir / "metadata.json").read_text(encoding="utf-8"))
        duration = meta["duration_sec"]
        fps = float(meta.get("fps", args.fps))
        ignored_intervals = []
        ignored_path = gt_dir / "ignored_annotation.csv"
        if ignored_path.is_file():
            with ignored_path.open(encoding="utf-8") as f:
                ignored_intervals = [
                    (float(row["start_sec"]), float(row["end_sec"]))
                    for row in csv.DictReader(f)
                ]

        fw = frame_wise_accuracy(
            preds, gt, duration, fps=fps, ignored_intervals=ignored_intervals
        )
        frame_macro_f1 = frame_wise_action_macro_f1(
            preds, gt, duration, fps=fps, ignored_intervals=ignored_intervals
        )
        bg = background_metrics(
            preds, gt, duration, fps=fps, ignored_intervals=ignored_intervals
        )
        has_background = bg["background_frames"] > 0
        sm = match_segments(
            preds,
            gt,
            iou_threshold=args.iou_threshold,
            ignored_intervals=ignored_intervals,
        )
        gt_b = [(s.start, s.end) for s in gt]
        pr_b = [(s.start, s.end) for s in preds]
        bm = boundary_metrics(
            pr_b,
            gt_b,
            tolerance_sec=args.boundary_tol,
            ignored_intervals=ignored_intervals,
        )
        ignored_seconds = sum(end - start for start, end in ignored_intervals)

        row = {"session_id": sid, "duration": duration,
                "n_gt": len(gt), "n_pred": len(preds),
                "n_ignored_gt": len(ignored_intervals),
                "ignored_seconds": ignored_seconds,
                "frame_acc": fw, "frame_macro_f1": frame_macro_f1,
                "seg_f1": sm["f1"],
                "background_f1": bg["f1"] if has_background else None,
                "background_prec": bg["precision"] if has_background else None,
                "background_rec": bg["recall"] if has_background else None,
                "background_frames": bg["background_frames"],
                "seg_prec": sm["precision"], "seg_rec": sm["recall"],
                "mean_iou": sm["mean_iou"],
                "bound_f1": bm["f1"], "bound_prec": bm["precision"],
                "bound_rec": bm["recall"]}
        rows.append(row)
        background_f1 = (
            f"{row['background_f1']:.4f}"
            if row["background_f1"] is not None else "N/A (no GT background)"
        )
        run.info(f"  [{sid}] dur={duration:.1f}s gt={len(gt)} pred={len(preds)}  "
                 f"ignored={len(ignored_intervals)} segments/{ignored_seconds:.1f}s  "
                 f"frame_acc={fw:.4f}  frame_macro_f1={frame_macro_f1:.4f}  "
                 f"seg_f1={sm['f1']:.4f}  "
                 f"bg_f1={background_f1}  "
                 f"iou={sm['mean_iou']:.4f}  bound_f1={bm['f1']:.4f}")

    if not rows:
        raise ValueError(f"No continuous sessions to evaluate under {run_dir}")

    def mean(k): return float(np.mean([r[k] for r in rows]))
    total_duration = float(sum(r["duration"] for r in rows))

    def duration_weighted_mean(key):
        return float(sum(r["duration"] * r[key] for r in rows) / total_duration)

    def bootstrap_ci(key):
        rng = np.random.default_rng(42)
        values = np.asarray([r[key] for r in rows], dtype=np.float64)
        means = np.asarray([
            rng.choice(values, size=len(values), replace=True).mean()
            for _ in range(args.bootstrap_samples)
        ])
        return (
            float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)),
        )
    background_rows = [row for row in rows if row["background_frames"] > 0]

    def mean_background(key):
        if not background_rows:
            return None
        return float(np.mean([row[key] for row in background_rows]))

    summary = {
        "n_sessions": len(rows),
        "n_ignored_gt": sum(r["n_ignored_gt"] for r in rows),
        "ignored_seconds": sum(r["ignored_seconds"] for r in rows),
        "mean_frame_acc":  mean("frame_acc"),
        "mean_frame_macro_f1": mean("frame_macro_f1"),
        "duration_weighted_frame_acc": duration_weighted_mean("frame_acc"),
        "duration_weighted_seg_f1": duration_weighted_mean("seg_f1"),
        "duration_weighted_bound_f1": duration_weighted_mean("bound_f1"),
        "n_background_sessions": len(background_rows),
        "mean_background_f1": mean_background("background_f1"),
        "mean_background_precision": mean_background("background_prec"),
        "mean_background_recall": mean_background("background_rec"),
        "mean_seg_f1":     mean("seg_f1"),
        "mean_seg_prec":   mean("seg_prec"),
        "mean_seg_rec":    mean("seg_rec"),
        "mean_iou":        mean("mean_iou"),
        "mean_bound_f1":   mean("bound_f1"),
        "mean_bound_prec": mean("bound_prec"),
        "mean_bound_rec":  mean("bound_rec"),
    }
    summary["frame_acc_ci95"] = bootstrap_ci("frame_acc")
    summary["seg_f1_ci95"] = bootstrap_ci("seg_f1")
    summary["bound_f1_ci95"] = bootstrap_ci("bound_f1")

    with open(run.path / "per_session.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    (run.path / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    run.info("")
    run.info("=" * 70)
    run.info("  SUMMARY")
    run.info("=" * 70)
    run.info(f"  Sessions:           {summary['n_sessions']}")
    run.info(f"  Frame-wise acc:     {summary['mean_frame_acc']:.4f}")
    run.info(f"  Frame Macro-F1:     {summary['mean_frame_macro_f1']:.4f}")
    run.info(
        "  Duration-weighted frame acc: "
        f"{summary['duration_weighted_frame_acc']:.4f}"
    )
    run.info(
        "  Duration-weighted segment F1: "
        f"{summary['duration_weighted_seg_f1']:.4f}"
    )
    run.info(
        "  Duration-weighted boundary F1: "
        f"{summary['duration_weighted_bound_f1']:.4f}"
    )
    run.info(
        "  Background F1:      "
        + (
            f"{summary['mean_background_f1']:.4f}"
            if summary["mean_background_f1"] is not None
            else "N/A (no GT background)"
        )
    )
    run.info(
        "  Background Prec.:   "
        + (
            f"{summary['mean_background_precision']:.4f}"
            if summary["mean_background_precision"] is not None
            else "N/A (no GT background)"
        )
    )
    run.info(
        "  Background Recall:  "
        + (
            f"{summary['mean_background_recall']:.4f}"
            if summary["mean_background_recall"] is not None
            else "N/A (no GT background)"
        )
    )
    run.info(f"  Segment F1:         {summary['mean_seg_f1']:.4f}")
    run.info(f"  Segment Precision:  {summary['mean_seg_prec']:.4f}")
    run.info(f"  Segment Recall:     {summary['mean_seg_rec']:.4f}")
    run.info(f"  Mean temporal IoU:  {summary['mean_iou']:.4f}")
    run.info(f"  Boundary F1:        {summary['mean_bound_f1']:.4f}")
    run.info(f"  Boundary Precision: {summary['mean_bound_prec']:.4f}")
    run.info(f"  Boundary Recall:    {summary['mean_bound_rec']:.4f}")
    run.info(
        "  Frame acc 95% CI:   "
        f"[{summary['frame_acc_ci95'][0]:.4f}, "
        f"{summary['frame_acc_ci95'][1]:.4f}]"
    )
    run.info(
        "  Segment F1 95% CI:  "
        f"[{summary['seg_f1_ci95'][0]:.4f}, "
        f"{summary['seg_f1_ci95'][1]:.4f}]"
    )
    run.info(
        "  Boundary F1 95% CI: "
        f"[{summary['bound_f1_ci95'][0]:.4f}, "
        f"{summary['bound_f1_ci95'][1]:.4f}]"
    )
    run.info("")
    run.info(f"  Run dir: {run.path}")


if __name__ == "__main__":
    main()