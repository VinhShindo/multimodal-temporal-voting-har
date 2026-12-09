"""Create model-ready arrays and x_subject manifests for UTD-MHAD."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.io import loadmat

from src.data.skeleton.utd_mhad import normalize_utd_skeleton


SAMPLE_ID = re.compile(r"^(a(?P<action>\d+)_s(?P<subject>\d+)_t(?P<trial>\d+))")
EXPECTED_SPLIT_SUBJECTS = {
    "train": {1, 3, 5, 7},
    "val": {2, 4, 6, 8},
}
MANIFEST_COLUMNS = [
    "clip_id", "class_id", "subject", "scene", "session", "action",
    "skeleton_path", "imu_path", "rgb_path", "rgb_cache_path",
]


def parse_sample_id(path: Path) -> tuple[str, int, int, int]:
    match = SAMPLE_ID.match(path.stem)
    if match is None:
        raise ValueError(f"Unrecognized UTD-MHAD sample filename: {path.name}")
    return (
        match.group(1),
        int(match.group("action")),
        int(match.group("subject")),
        int(match.group("trial")),
    )


def _index_unique(paths: list[Path], modality: str) -> dict[str, Path]:
    indexed = {}
    for path in paths:
        sample_id, *_ = parse_sample_id(path)
        if sample_id in indexed:
            raise ValueError(
                f"Duplicate {modality} sample {sample_id}: "
                f"{indexed[sample_id]} and {path}"
            )
        indexed[sample_id] = path
    return indexed


def _load_skeleton(path: Path) -> np.ndarray:
    values = loadmat(path)
    if "d_skel" not in values:
        raise ValueError(f"Missing d_skel in {path}")
    source = np.asarray(values["d_skel"])
    if source.ndim != 3 or source.shape[:2] != (20, 3):
        raise ValueError(f"Expected d_skel shape (20, 3, T), got {source.shape} in {path}")
    return normalize_utd_skeleton(source.transpose(2, 0, 1))


def _load_imu(path: Path) -> np.ndarray:
    values = loadmat(path)
    if "d_iner" not in values:
        raise ValueError(f"Missing d_iner in {path}")
    signal = np.asarray(values["d_iner"], dtype=np.float32)
    if signal.ndim != 2 or signal.shape[1] != 6:
        raise ValueError(f"Expected d_iner shape (T, 6), got {signal.shape} in {path}")
    if not len(signal) or not np.isfinite(signal).all():
        raise ValueError(f"Invalid non-finite or empty IMU sample: {path}")
    return np.ascontiguousarray(signal)


def _cache_rgb_video(path: Path, output: Path, num_frames: int, size: int) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "RGB cache generation requires OpenCV; use --skip-rgb-cache "
            "to train directly from AVI files"
        ) from exc

    from src.data.rgb.dataset import resize_center_crop

    capture = cv2.VideoCapture(str(path))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0 or not capture.isOpened():
            raise RuntimeError(f"Cannot read video metadata: {path}")
        indices = np.linspace(0, total - 1, num_frames).round().astype(int)
        frames = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(
                    f"Failed decoding frame {index} from {path}"
                )
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(resize_center_crop(frame, size=size))
    finally:
        capture.release()

    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, np.stack(frames).astype(np.uint8), allow_pickle=False)


def prepare(root: Path, num_frames: int = 16, size: int = 224,
            cache_rgb: bool = True) -> dict[str, int]:
    if num_frames < 1 or size < 1:
        raise ValueError("num_frames and size must be positive")
    root = root.resolve()
    raw = root / "raw"
    skeleton_files = sorted((raw / "Skeleton").glob("*_skeleton.mat"))
    imu_files = sorted((raw / "Inertial").glob("*_inertial.mat"))
    rgb_files = sorted((raw / "RGB_pytorch").glob("*/*/*.avi"))
    if not skeleton_files or not imu_files or not rgb_files:
        raise FileNotFoundError(
            f"Expected extracted Skeleton, Inertial, and RGB files under {raw}"
        )

    skeleton_by_id = _index_unique(skeleton_files, "skeleton")
    imu_by_id = _index_unique(imu_files, "IMU")
    rgb_by_id = _index_unique(rgb_files, "RGB")
    sample_ids = set(skeleton_by_id)
    if sample_ids != set(imu_by_id) or sample_ids != set(rgb_by_id):
        raise ValueError(
            "Modality sample IDs do not match: "
            f"skeleton={len(sample_ids)}, imu={len(imu_by_id)}, rgb={len(rgb_by_id)}"
        )
    if len(sample_ids) != 861:
        raise ValueError(
            f"Expected all 861 UTD-MHAD samples, found {len(sample_ids)}"
        )
    split_counts = {"train": 0, "val": 0}
    for video_path in rgb_by_id.values():
        split = video_path.parents[1].name
        if split not in split_counts:
            raise ValueError(f"Unsupported RGB split directory: {video_path}")
        split_counts[split] += 1
    if split_counts != {"train": 431, "val": 430}:
        raise ValueError(
            "Expected the provided UTD-MHAD subject split to contain "
            f"431 train and 430 validation clips, got {split_counts}"
        )

    official_rows: dict[str, list[dict]] = {"train": [], "val": []}
    for sample_id in sorted(
        sample_ids,
        key=lambda sid: tuple(int(part) for part in re.findall(r"\d+", sid)),
    ):
        _, action_id, subject_id, trial_id = parse_sample_id(
            skeleton_by_id[sample_id])
        video_path = rgb_by_id[sample_id]
        split = video_path.parents[1].name
        if split not in official_rows:
            raise ValueError(f"Unsupported RGB split directory: {video_path}")
        if subject_id not in EXPECTED_SPLIT_SUBJECTS[split]:
            raise ValueError(
                f"{sample_id} is in {split}, but subject {subject_id} is "
                "outside the provided subject-disjoint split"
            )
        if int(video_path.parent.name) != action_id or not 1 <= action_id <= 27:
            raise ValueError(f"RGB action folder does not match {sample_id}: {video_path}")

        skeleton_output = root / "derived" / "skeleton" / f"{sample_id}.npy"
        imu_output = root / "derived" / "imu" / f"{sample_id}.npy"
        skeleton_output.parent.mkdir(parents=True, exist_ok=True)
        imu_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(skeleton_output, _load_skeleton(skeleton_by_id[sample_id]),
                allow_pickle=False)
        np.save(imu_output, _load_imu(imu_by_id[sample_id]), allow_pickle=False)

        cache_output = root / "derived" / "rgb" / f"{sample_id}.npy"
        if cache_rgb:
            _cache_rgb_video(video_path, cache_output, num_frames, size)
            cache_path = str(cache_output.resolve())
        else:
            cache_path = ""

        row = {
            "clip_id": sample_id,
            "class_id": action_id - 1,
            "subject": f"subject_{subject_id:03d}",
            "scene": "utd_mhad",
            "session": f"trial_{trial_id:02d}",
            "action": f"action_{action_id:02d}",
            "skeleton_path": str(skeleton_output.resolve()),
            "imu_path": str(imu_output.resolve()),
            "rgb_path": str(video_path.resolve()),
            "rgb_cache_path": cache_path,
        }
        official_rows[split].append(row)

    train_subjects = {
        row["subject"] for row in official_rows["train"]
    }
    val_subjects = {row["subject"] for row in official_rows["val"]}
    if train_subjects & val_subjects:
        raise ValueError("Subject leakage detected in the provided x_subject split")

    counts = {}
    output_root = root / "derived" / "manifests" / "x_subject"
    for split, rows in official_rows.items():
        if not rows:
            raise ValueError(f"UTD-MHAD x_subject {split} split is empty")
        frame = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
        if set(frame["class_id"].unique()) != set(range(27)):
            raise ValueError(
                f"UTD-MHAD x_subject {split} split does not contain all 27 classes"
            )
        for modality in ("skeleton", "imu", "rgb"):
            manifest_dir = output_root / modality
            manifest_dir.mkdir(parents=True, exist_ok=True)
            frame.to_csv(manifest_dir / f"{split}.csv", index=False)
        counts[split] = len(rows)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/UTD-MHAD"))
    parser.add_argument("--rgb-frames", type=int, default=16)
    parser.add_argument("--rgb-size", type=int, default=224)
    parser.add_argument("--skip-rgb-cache", action="store_true")
    args = parser.parse_args()
    if args.rgb_frames < 1 or args.rgb_size < 1:
        parser.error("--rgb-frames and --rgb-size must be positive")

    counts = prepare(
        args.root, args.rgb_frames, args.rgb_size,
        cache_rgb=not args.skip_rgb_cache,
    )
    print(
        f"Prepared UTD-MHAD x_subject: "
        f"train={counts['train']}, val={counts['val']}"
    )
    print(f"RGB cache={'disabled' if args.skip_rgb_cache else 'enabled'}")


if __name__ == "__main__":
    main()
