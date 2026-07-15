"""Renderer adapters for the real gsplat backend and a reference fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch

from .camera import CameraBatch
from .scene import GaussianScene


@dataclass(frozen=True)
class RenderBatch:
    rgb: torch.Tensor
    alpha: torch.Tensor
    observation: torch.Tensor
    meta: dict[str, Any] | None = None


class Renderer(Protocol):
    name: str

    def render(self, scene: GaussianScene, cameras: CameraBatch) -> RenderBatch: ...


class GsplatRenderer:
    name = "gsplat"

    def __init__(self, *, alpha_weight: float = 0.25) -> None:
        try:
            from gsplat.rendering import rasterization
        except ImportError as exc:
            raise RuntimeError(
                "gsplat is not installed. Follow docs/remote_gpu_runbook.md before running E3."
            ) from exc
        self._rasterization = rasterization
        self.alpha_weight = alpha_weight

    def render(self, scene: GaussianScene, cameras: CameraBatch) -> RenderBatch:
        backgrounds = torch.zeros(
            (len(cameras), 3), dtype=scene.means.dtype, device=scene.means.device
        )
        rgb, alpha, meta = self._rasterization(
            means=scene.means,
            quats=scene.quaternions,
            scales=scene.scales,
            opacities=scene.opacities,
            colors=scene.colors,
            viewmats=cameras.viewmats,
            Ks=cameras.intrinsics,
            width=cameras.width,
            height=cameras.height,
            near_plane=0.01,
            far_plane=100.0,
            backgrounds=backgrounds,
            render_mode="RGB",
            camera_model="pinhole",
            packed=False,
        )
        observation = torch.cat((rgb, self.alpha_weight * alpha), dim=-1)
        return RenderBatch(rgb=rgb, alpha=alpha, observation=observation, meta=meta)


class ReferenceRenderer:
    """Small differentiable projection renderer for smoke tests, not a baseline result."""

    name = "reference"

    def __init__(self, *, alpha_weight: float = 0.25, chunk_size: int = 128) -> None:
        self.alpha_weight = alpha_weight
        self.chunk_size = chunk_size

    def render(self, scene: GaussianScene, cameras: CameraBatch) -> RenderBatch:
        dtype = scene.means.dtype
        device = scene.means.device
        grid_y, grid_x = torch.meshgrid(
            torch.arange(cameras.height, dtype=dtype, device=device),
            torch.arange(cameras.width, dtype=dtype, device=device),
            indexing="ij",
        )
        rgb_views = []
        alpha_views = []
        homogeneous = torch.cat(
            (scene.means, torch.ones((scene.means.shape[0], 1), dtype=dtype, device=device)),
            dim=-1,
        )
        for viewmat, intrinsic in zip(cameras.viewmats, cameras.intrinsics):
            camera_points = homogeneous @ viewmat.transpose(0, 1)
            depth = camera_points[:, 2].clamp_min(1e-4)
            u = intrinsic[0, 0] * camera_points[:, 0] / depth + intrinsic[0, 2]
            v = intrinsic[1, 1] * camera_points[:, 1] / depth + intrinsic[1, 2]
            sigma = (
                intrinsic[0, 0]
                * torch.mean(scene.scales[:, :2], dim=-1)
                / depth
            ).clamp_min(0.35)

            total_weight = torch.zeros_like(grid_x)
            weighted_color = torch.zeros((*grid_x.shape, 3), dtype=dtype, device=device)
            for start in range(0, scene.means.shape[0], self.chunk_size):
                stop = min(start + self.chunk_size, scene.means.shape[0])
                squared_distance = (
                    (grid_x[None] - u[start:stop, None, None]).square()
                    + (grid_y[None] - v[start:stop, None, None]).square()
                )
                weights = scene.opacities[start:stop, None, None] * torch.exp(
                    -0.5 * squared_distance / sigma[start:stop, None, None].square()
                )
                valid = (camera_points[start:stop, 2] > 0.01).to(dtype)[:, None, None]
                weights = weights * valid
                total_weight = total_weight + weights.sum(dim=0)
                weighted_color = weighted_color + torch.einsum(
                    "nhw,nc->hwc", weights, scene.colors[start:stop]
                )

            alpha = 1.0 - torch.exp(-total_weight)
            rgb = weighted_color / total_weight.clamp_min(1e-8)[..., None]
            rgb_views.append(rgb * alpha[..., None])
            alpha_views.append(alpha[..., None])

        rgb_batch = torch.stack(rgb_views)
        alpha_batch = torch.stack(alpha_views)
        observation = torch.cat((rgb_batch, self.alpha_weight * alpha_batch), dim=-1)
        return RenderBatch(rgb=rgb_batch, alpha=alpha_batch, observation=observation)


def make_renderer(name: str, *, alpha_weight: float) -> Renderer:
    if name == "gsplat":
        return GsplatRenderer(alpha_weight=alpha_weight)
    if name == "reference":
        return ReferenceRenderer(alpha_weight=alpha_weight)
    raise ValueError(f"Unknown renderer backend: {name}")
