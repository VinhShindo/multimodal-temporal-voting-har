"""Metrics cho continuous recognition."""
import numpy as np


def resolve_session_fps(metadata, override=None):
    fps = float(override if override is not None else metadata.get("fps", 30.0))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid session FPS: {fps}")
    return fps


def frame_wise_accuracy(
    pred_segs, gt_segs, duration, fps=30.0, ignored_intervals=None
):
    n = int(round(duration * fps))
    if n <= 0: return 0.0
    pl = np.full(n, -1, dtype=np.int32)
    gl = np.full(n, -1, dtype=np.int32)
    for s in pred_segs:
        i0 = max(0, int(s.start * fps))
        i1 = min(n, int(s.end * fps))
        pl[i0:i1] = s.class_id
    for s in gt_segs:
        i0 = max(0, int(s.start * fps))
        i1 = min(n, int(s.end * fps))
        gl[i0:i1] = s.class_id
    valid = np.ones(n, dtype=bool)
    for start, end in ignored_intervals or ():
        i0 = max(0, int(np.floor(start * fps)))
        i1 = min(n, int(np.ceil(end * fps)))
        valid[i0:i1] = False
    return float((pl[valid] == gl[valid]).mean()) if valid.any() else 0.0


def frame_wise_action_macro_f1(
    pred_segs, gt_segs, duration, fps=30.0, ignored_intervals=None
) -> float:
    """Macro-F1 over action classes, excluding the background label."""
    n = int(round(duration * fps))
    if n <= 0:
        return 0.0
    pred = np.full(n, -1, dtype=np.int32)
    gt = np.full(n, -1, dtype=np.int32)
    for segment in pred_segs:
        start = max(0, int(segment.start * fps))
        end = min(n, int(segment.end * fps))
        pred[start:end] = segment.class_id
    for segment in gt_segs:
        start = max(0, int(segment.start * fps))
        end = min(n, int(segment.end * fps))
        gt[start:end] = segment.class_id

    valid = np.ones(n, dtype=bool)
    for start, end in ignored_intervals or ():
        valid[max(0, int(np.floor(start * fps))):
              min(n, int(np.ceil(end * fps)))] = False
    if not valid.any():
        return 0.0
    pred, gt = pred[valid], gt[valid]
    classes = np.unique(np.concatenate((
        gt[gt >= 0],
        pred[pred >= 0],
    )))
    if classes.size == 0:
        return 0.0

    scores = []
    for class_id in classes:
        true_positive = np.count_nonzero((gt == class_id) & (pred == class_id))
        false_positive = np.count_nonzero((gt != class_id) & (pred == class_id))
        false_negative = np.count_nonzero((gt == class_id) & (pred != class_id))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(
            2 * true_positive / denominator if denominator else 0.0
        )
    return float(np.mean(scores))


def background_metrics(
    pred_segs, gt_segs, duration, fps=30.0, ignored_intervals=None
):
    n = int(round(duration * fps))
    if n <= 0:
        return {
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "background_frames": 0,
        }
    pred_action = np.zeros(n, dtype=bool)
    gt_action = np.zeros(n, dtype=bool)
    for segment in pred_segs:
        start = max(0, int(np.floor(segment.start * fps)))
        end = min(n, int(np.ceil(segment.end * fps)))
        pred_action[start:end] = True
    for segment in gt_segs:
        start = max(0, int(np.floor(segment.start * fps)))
        end = min(n, int(np.ceil(segment.end * fps)))
        gt_action[start:end] = True

    valid = np.ones(n, dtype=bool)
    for start, end in ignored_intervals or ():
        i0 = max(0, int(np.floor(start * fps)))
        i1 = min(n, int(np.ceil(end * fps)))
        valid[i0:i1] = False

    pred_background = ~pred_action
    gt_background = ~gt_action
    true_positive = int(np.count_nonzero(valid & pred_background & gt_background))
    false_positive = int(np.count_nonzero(valid & pred_background & ~gt_background))
    false_negative = int(np.count_nonzero(valid & ~pred_background & gt_background))
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "background_frames": int(np.count_nonzero(valid & gt_background)),
    }


def _normalized_ignored_intervals(ignored_intervals):
    merged = []
    for start, end in sorted(ignored_intervals or ()):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _clip_segments_around_ignored(segments, ignored_intervals):
    ignored_intervals = _normalized_ignored_intervals(ignored_intervals)
    if not ignored_intervals:
        return list(segments)

    from src.postprocess.linking import Segment

    clipped = []
    for segment in segments:
        pieces = [(segment.start, segment.end)]
        for ignored_start, ignored_end in ignored_intervals:
            next_pieces = []
            for start, end in pieces:
                if ignored_end <= start or ignored_start >= end:
                    next_pieces.append((start, end))
                    continue
                if start < ignored_start:
                    next_pieces.append((start, ignored_start))
                if ignored_end < end:
                    next_pieces.append((ignored_end, end))
            pieces = next_pieces
        clipped.extend(
            Segment(
                start=start,
                end=end,
                class_id=segment.class_id,
                class_name=segment.class_name,
                confidence=segment.confidence,
            )
            for start, end in pieces if end > start
        )
    return clipped


def temporal_iou(pred, gt):
    inter = max(0.0, min(pred[1], gt[1]) - max(pred[0], gt[0]))
    union = max(pred[1], gt[1]) - min(pred[0], gt[0])
    return inter / union if union > 0 else 0.0


def match_segments(
    pred_segs, gt_segs, iou_threshold=0.5, ignored_intervals=None
):
    pred_segs = _clip_segments_around_ignored(pred_segs, ignored_intervals)
    matched_gt, matched_pred, ious = set(), set(), []
    for pi, p in enumerate(pred_segs):
        best_iou, best_gi = 0.0, -1
        for gi, g in enumerate(gt_segs):
            if gi in matched_gt: continue
            if p.class_id != g.class_id: continue
            iou = temporal_iou((p.start, p.end), (g.start, g.end))
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_iou >= iou_threshold and best_gi >= 0:
            matched_gt.add(best_gi); matched_pred.add(pi); ious.append(best_iou)

    tp = len(matched_pred); fp = len(pred_segs) - tp; fn = len(gt_segs) - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1,
            "mean_iou": float(np.mean(ious)) if ious else 0.0,
            "n_gt": len(gt_segs), "n_pred": len(pred_segs)}


def boundary_metrics(
    pred_bounds, gt_bounds, tolerance_sec=0.3, ignored_intervals=None
):
    gt_b = [x for g in gt_bounds for x in (g[0], g[1])]
    pr_b = [x for g in pred_bounds for x in (g[0], g[1])]
    if ignored_intervals:
        ignored_intervals = _normalized_ignored_intervals(ignored_intervals)
        def is_ignored(value):
            return any(start <= value <= end for start, end in ignored_intervals)
        gt_b = [value for value in gt_b if not is_ignored(value)]
        pr_b = [value for value in pr_b if not is_ignored(value)]
    if not gt_b or not pr_b:
        return {"matched": 0, "n_gt": len(gt_b), "n_pred": len(pr_b),
                "precision": 0.0, "recall": 0.0, "f1": 0.0}

    matched_gt, matched_pred = set(), set()
    for pi, pb in enumerate(pr_b):
        best_dt, best_gi = tolerance_sec + 1, -1
        for gi, gb in enumerate(gt_b):
            if gi in matched_gt: continue
            dt = abs(pb - gb)
            if dt < best_dt:
                best_dt, best_gi = dt, gi
        if best_dt <= tolerance_sec and best_gi >= 0:
            matched_gt.add(best_gi); matched_pred.add(pi)
    tp = len(matched_pred); fp = len(pr_b) - tp; fn = len(gt_b) - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1,
            "n_gt": len(gt_b), "n_pred": len(pr_b)}


def load_gt_segments(annotation_csv):
    import pandas as pd
    from src.postprocess.linking import Segment
    df = pd.read_csv(annotation_csv)
    class_name_column = "class_name" if "class_name" in df.columns else "label"
    required = {"start_sec", "end_sec", "class_id", class_name_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing annotation columns in {annotation_csv}: {sorted(missing)}"
        )
    return [Segment(start=float(r["start_sec"]), end=float(r["end_sec"]),
                    class_id=int(r["class_id"]),
                    class_name=r[class_name_column])
            for _, r in df.iterrows()]