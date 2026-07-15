"""OpenCV-convention cameras used by the controlled E3 experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


def _normalize(vector: torch.Tensor) -> torch.Tensor:
    return vector / torch.linalg.vector_norm(vector).clamp_min(1e-12)


def look_at_viewmat(
    eye: torch.Tensor,
    target: torch.Tensor,
    world_up: torch.Tensor,
) -> torch.Tensor:
    """Return a world-to-camera matrix with +x right, +y down, +z forward."""
    forward = _normalize(target - eye)
    right = _normalize(torch.linalg.cross(forward, world_up))
    down = _normalize(torch.linalg.cross(forward, right))
    camera_to_world_rotation = torch.stack((right, down, forward), dim=-1)
    world_to_camera_rotation = camera_to_world_rotation.transpose(0, 1)

    viewmat = torch.eye(4, dtype=eye.dtype, device=eye.device)
    viewmat[:3, :3] = world_to_camera_rotation
    viewmat[:3, 3] = -(world_to_camera_rotation @ eye)
    return viewmat


def pinhole_intrinsics(
    width: int,
    height: int,
    fov_deg: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    focal = 0.5 * width / torch.tan(
        torch.tensor(0.5 * fov_deg * torch.pi / 180.0, dtype=dtype, device=device)
    )
    matrix = torch.zeros((3, 3), dtype=dtype, device=device)
    matrix[0, 0] = focal
    matrix[1, 1] = focal
    matrix[0, 2] = (width - 1) / 2.0
    matrix[1, 2] = (height - 1) / 2.0
    matrix[2, 2] = 1.0
    return matrix


def orbit_eye(
    azimuth_deg: float,
    elevation_deg: float,
    radius: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    azimuth = torch.tensor(azimuth_deg * torch.pi / 180.0, dtype=dtype, device=device)
    elevation = torch.tensor(elevation_deg * torch.pi / 180.0, dtype=dtype, device=device)
    return radius * torch.stack(
        (
            torch.cos(elevation) * torch.sin(azimuth),
            torch.sin(elevation),
            torch.cos(elevation) * torch.cos(azimuth),
        )
    )


@dataclass(frozen=True)
class CameraBatch:
    viewmats: torch.Tensor
    intrinsics: torch.Tensor
    eyes: torch.Tensor
    labels: tuple[str, ...]
    width: int
    height: int

    def __len__(self) -> int:
        return int(self.viewmats.shape[0])

    def concatenate(self, other: "CameraBatch") -> "CameraBatch":
        if (self.width, self.height) != (other.width, other.height):
            raise ValueError("Camera batches must share image dimensions")
        return CameraBatch(
            viewmats=torch.cat((self.viewmats, other.viewmats), dim=0),
            intrinsics=torch.cat((self.intrinsics, other.intrinsics), dim=0),
            eyes=torch.cat((self.eyes, other.eyes), dim=0),
            labels=self.labels + other.labels,
            width=self.width,
            height=self.height,
        )


def make_camera_batch(
    views: Iterable[dict[str, float | str]],
    *,
    width: int,
    height: int,
    fov_deg: float,
    radius: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> CameraBatch:
    target = torch.zeros(3, dtype=dtype, device=device)
    world_up = torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device)
    intrinsic = pinhole_intrinsics(width, height, fov_deg, dtype=dtype, device=device)

    viewmats = []
    eyes = []
    labels = []
    for index, view in enumerate(views):
        azimuth = float(view["azimuth_deg"])
        elevation = float(view.get("elevation_deg", 0.0))
        eye = orbit_eye(azimuth, elevation, radius, dtype=dtype, device=device)
        eyes.append(eye)
        viewmats.append(look_at_viewmat(eye, target, world_up))
        labels.append(str(view.get("label", f"view_{index:02d}")))

    if not viewmats:
        raise ValueError("At least one camera is required")
    return CameraBatch(
        viewmats=torch.stack(viewmats),
        intrinsics=intrinsic.expand(len(viewmats), -1, -1).clone(),
        eyes=torch.stack(eyes),
        labels=tuple(labels),
        width=width,
        height=height,
    )
