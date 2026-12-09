"""UTD-MHAD skeleton layout and coordinate normalization."""
import numpy as np


UTD_NUM_JOINTS = 20
UTD_PARENTS = (
    1, 2, 3, -1, 1, 4, 5, 6, 1, 8,
    9, 10, 3, 12, 13, 14, 3, 16, 17, 18,
)


def normalize_utd_skeleton(skeleton: np.ndarray) -> np.ndarray:
    """Hip-center XYZ coordinates and scale by median shoulder width.

    Args:
        skeleton: UTD-MHAD coordinates in (T, 20, 3) order.
    """
    skeleton = np.asarray(skeleton, dtype=np.float32)
    if skeleton.ndim != 3 or skeleton.shape[1:] != (UTD_NUM_JOINTS, 3):
        raise ValueError(
            "Expected UTD-MHAD skeleton shape (T, 20, 3), "
            f"got {skeleton.shape}"
        )
    if not len(skeleton) or not np.isfinite(skeleton).all():
        raise ValueError("UTD-MHAD skeleton must contain finite coordinates")

    centered = skeleton - skeleton[:, 3:4, :]
    shoulder_widths = np.linalg.norm(
        centered[:, 4, :] - centered[:, 8, :], axis=1)
    scale = float(np.median(shoulder_widths))
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError(f"Invalid UTD-MHAD shoulder scale: {scale}")
    return np.ascontiguousarray(centered / scale, dtype=np.float32)
