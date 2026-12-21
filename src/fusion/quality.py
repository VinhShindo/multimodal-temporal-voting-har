"""Shared observed-quality indicators for training and continuous inference."""
from __future__ import annotations

import torch


def modality_quality_from_inputs(rgb: torch.Tensor, skeleton: torch.Tensor,
                                 imu: torch.Tensor) -> dict[str, torch.Tensor]:
    """Build two per-time quality features from the actual backbone inputs.

    Shapes: RGB (B,T,C,H,W), skeleton (B,C,T,V), IMU (B,C,T).
    The same operation is used by the fusion trainer and online predictor.
    """
    rgb_quality = torch.stack((
        rgb.std(dim=(2, 3, 4), unbiased=False),
        (rgb.abs() > 2.0).float().mean(dim=(2, 3, 4)),
    ), dim=-1)

    if skeleton.shape[1] == 11:
        confidence = skeleton[:, 10].clamp(0.0, 1.0)  # B,T,V
        skeleton_quality = torch.stack((
            confidence.mean(dim=-1),
            (confidence < 0.1).float().mean(dim=-1),
        ), dim=-1)
    else:
        occupancy = (skeleton.abs().sum(dim=1) > 0).float()  # B,T,V
        skeleton_quality = torch.stack((
            occupancy.mean(dim=-1),
            (skeleton.abs() > 3.0).float().mean(dim=(1, 3)),
        ), dim=-1)

    imu_quality = torch.stack((
        (imu.abs() < 5.0).float().mean(dim=1),
        imu.std(dim=1, unbiased=False).clamp(max=10.0) / 10.0,
    ), dim=-1)
    return {"rgb": rgb_quality, "skeleton": skeleton_quality,
            "imu": imu_quality}
