"""Controlled Gaussian panel used to test cross-primitive modes."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True)
class GaussianScene:
    means: torch.Tensor
    quaternions: torch.Tensor
    scales: torch.Tensor
    opacities: torch.Tensor
    colors: torch.Tensor

    def with_means(self, means: torch.Tensor) -> "GaussianScene":
        return replace(self, means=means)

    def validate(self) -> None:
        count = self.means.shape[0]
        expected = {
            "means": (count, 3),
            "quaternions": (count, 4),
            "scales": (count, 3),
            "opacities": (count,),
            "colors": (count, 3),
        }
        for name, shape in expected.items():
            if tuple(getattr(self, name).shape) != shape:
                raise ValueError(f"{name} has shape {tuple(getattr(self, name).shape)}, expected {shape}")
        if not bool(torch.isfinite(self.means).all()):
            raise ValueError("Scene means contain non-finite values")
        if not bool((self.scales > 0).all()):
            raise ValueError("All Gaussian scales must be positive")
        if not bool(((self.opacities > 0) & (self.opacities < 1)).all()):
            raise ValueError("Opacities must lie strictly between zero and one")


def make_panel_scene(
    *,
    rows: int,
    columns: int,
    extent: float,
    scale_fraction: float,
    opacity: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> GaussianScene:
    if rows < 3 or columns < 3:
        raise ValueError("Panel needs at least a 3x3 Gaussian grid")
    x = torch.linspace(-extent / 2.0, extent / 2.0, columns, dtype=dtype, device=device)
    y = torch.linspace(-extent / 2.0, extent / 2.0, rows, dtype=dtype, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    zz = 0.025 * torch.sin(2.0 * torch.pi * xx / extent) * torch.sin(
        2.0 * torch.pi * yy / extent
    )
    means = torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3)

    spacing_x = extent / (columns - 1)
    spacing_y = extent / (rows - 1)
    scales = torch.empty_like(means)
    scales[:, 0] = spacing_x * scale_fraction
    scales[:, 1] = spacing_y * scale_fraction
    scales[:, 2] = min(spacing_x, spacing_y) * 0.32

    quaternions = torch.zeros((means.shape[0], 4), dtype=dtype, device=device)
    quaternions[:, 0] = 1.0
    opacities = torch.full((means.shape[0],), opacity, dtype=dtype, device=device)

    # Smooth, non-axis-aligned albedo prevents a single texture direction from
    # deciding the experiment while keeping individual splats identifiable.
    red = 0.48 + 0.22 * torch.sin(2.0 * torch.pi * (0.71 * xx + 0.19 * yy) / extent)
    green = 0.50 + 0.20 * torch.cos(2.0 * torch.pi * (0.17 * xx - 0.83 * yy) / extent)
    blue = 0.52 + 0.18 * torch.sin(2.0 * torch.pi * (0.43 * xx + 0.61 * yy) / extent + 0.7)
    colors = torch.stack((red, green, blue), dim=-1).reshape(-1, 3).clamp(0.05, 0.95)

    scene = GaussianScene(means, quaternions, scales, opacities, colors)
    scene.validate()
    return scene
