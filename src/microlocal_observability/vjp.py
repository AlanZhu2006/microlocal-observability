"""Shared VJP sketches for coherent-mode and diagonal normal-operator scores."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .camera import CameraBatch
from .renderer import RenderBatch, Renderer
from .scene import GaussianScene


@dataclass(frozen=True)
class VJPSketchBank:
    """All estimators produced from one immutable bank of gradient sketches."""

    seed: int
    samples: int
    output_dimension: int
    gradient_sketches: torch.Tensor
    mode_projections: torch.Tensor
    diagonal_mode_samples: torch.Tensor
    trace_samples: torch.Tensor
    residual_projections: torch.Tensor | None
    residual_energies: torch.Tensor | None

    @property
    def full_mode_samples(self) -> torch.Tensor:
        return self.mode_projections.square()

    def full_mode_energy(self, prefix: int | None = None) -> torch.Tensor:
        count = self.samples if prefix is None else _validated_prefix(prefix, self.samples)
        return self.full_mode_samples[:count].mean(dim=0)

    def diagonal_mode_energy(self, prefix: int | None = None) -> torch.Tensor:
        count = self.samples if prefix is None else _validated_prefix(prefix, self.samples)
        return self.diagonal_mode_samples[:count].mean(dim=0)

    def total_trace(self, prefix: int | None = None) -> float:
        count = self.samples if prefix is None else _validated_prefix(prefix, self.samples)
        return float(self.trace_samples[:count].mean().item())

    def mode_residual_inner_product(self, prefix: int | None = None) -> torch.Tensor:
        if self.residual_projections is None:
            raise ValueError("This VJP bank was created without finite-amplitude residuals")
        count = self.samples if prefix is None else _validated_prefix(prefix, self.samples)
        products = self.mode_projections[:count] * self.residual_projections[:count]
        return products.mean(dim=0)

    def full_relative_standard_error(self) -> torch.Tensor:
        return relative_standard_error(self.full_mode_samples)

    def diagonal_relative_standard_error(self) -> torch.Tensor:
        return relative_standard_error(self.diagonal_mode_samples)


@dataclass(frozen=True)
class OrderMarginBank:
    """Mode-wise sorting-boundary distances restricted to projected-overlap pairs."""

    total_overlap_pairs: int
    finite_margins_by_mode: tuple[torch.Tensor, ...]


def _validated_prefix(prefix: int, samples: int) -> int:
    if prefix < 1 or prefix > samples:
        raise ValueError(f"Prefix must lie in [1, {samples}], got {prefix}")
    return prefix


def relative_standard_error(samples: torch.Tensor) -> torch.Tensor:
    """Return standard-error / absolute-mean along the sketch dimension."""
    if samples.ndim < 1 or samples.shape[0] < 2:
        raise ValueError("At least two sketch samples are required")
    mean = samples.mean(dim=0).abs().clamp_min(1e-30)
    standard_error = samples.std(dim=0, unbiased=True) / math.sqrt(samples.shape[0])
    return standard_error / mean


def relative_difference(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    denominator = (0.5 * (left.abs() + right.abs())).clamp_min(1e-30)
    return (left - right).abs() / denominator


def vjp_sketch_bank(
    renderer: Renderer,
    scene: GaussianScene,
    cameras: CameraBatch,
    mode_vectors: torch.Tensor,
    *,
    samples: int,
    seed: int,
    residuals: torch.Tensor | None = None,
) -> VJPSketchBank:
    """Compute full and diagonal mode statistics from exactly the same ``J^T z`` rows.

    ``mode_vectors`` has shape ``[M, N, 3]``. Optional ``residuals`` has shape
    ``[M, *observation.shape]`` and is projected by the same image-space probes,
    allowing a finite-amplitude inner product to be estimated without a JVP or
    finite-difference derivative.
    """
    if samples < 2:
        raise ValueError("At least two VJP sketches are required")
    if mode_vectors.ndim != 3 or tuple(mode_vectors.shape[1:]) != tuple(scene.means.shape):
        raise ValueError(
            "mode_vectors must have shape [mode_count, gaussian_count, 3], "
            f"got {tuple(mode_vectors.shape)}"
        )

    means = scene.means.detach().clone().requires_grad_(True)
    observation = renderer.render(scene.with_means(means), cameras).observation.reshape(-1)
    modes = mode_vectors.to(device=observation.device, dtype=torch.float64)
    modes_squared = modes.square()

    residual_matrix: torch.Tensor | None = None
    residual_energies: torch.Tensor | None = None
    if residuals is not None:
        expected = (mode_vectors.shape[0], observation.numel())
        residual_matrix = residuals.reshape(mode_vectors.shape[0], -1).to(
            device=observation.device, dtype=torch.float64
        )
        if tuple(residual_matrix.shape) != expected:
            raise ValueError(
                f"residuals flatten to {tuple(residual_matrix.shape)}, expected {expected}"
            )
        residual_energies = residual_matrix.square().sum(dim=1).detach().cpu()

    generator = torch.Generator(device=observation.device)
    generator.manual_seed(seed)
    gradient_rows: list[torch.Tensor] = []
    projection_rows: list[torch.Tensor] = []
    diagonal_rows: list[torch.Tensor] = []
    trace_rows: list[torch.Tensor] = []
    residual_rows: list[torch.Tensor] = []

    for index in range(samples):
        signs = torch.randint(
            0,
            2,
            observation.shape,
            generator=generator,
            device=observation.device,
            dtype=torch.int64,
        ).to(observation.dtype)
        signs = 2.0 * signs - 1.0
        gradient = torch.autograd.grad(
            torch.dot(observation, signs),
            means,
            retain_graph=index + 1 < samples,
            create_graph=False,
        )[0]
        gradient64 = gradient.detach().to(torch.float64)
        gradient_rows.append(gradient.detach())
        projection_rows.append(torch.einsum("nd,mnd->m", gradient64, modes))
        diagonal_rows.append(
            torch.einsum("nd,mnd->m", gradient64.square(), modes_squared)
        )
        trace_rows.append(gradient64.square().sum())
        if residual_matrix is not None:
            residual_rows.append(torch.mv(residual_matrix, signs.to(torch.float64)))

    residual_projection_tensor = (
        torch.stack(residual_rows).detach().cpu() if residual_rows else None
    )
    return VJPSketchBank(
        seed=seed,
        samples=samples,
        output_dimension=int(observation.numel()),
        gradient_sketches=torch.stack(gradient_rows).detach().cpu(),
        mode_projections=torch.stack(projection_rows).detach().cpu(),
        diagonal_mode_samples=torch.stack(diagonal_rows).detach().cpu(),
        trace_samples=torch.stack(trace_rows).detach().cpu(),
        residual_projections=residual_projection_tensor,
        residual_energies=residual_energies,
    )


def projected_overlap_order_margins(
    render: RenderBatch,
    cameras: CameraBatch,
    mode_vectors: torch.Tensor,
    *,
    support_factor: float,
    depth_response_tolerance: float = 1e-12,
) -> OrderMarginBank:
    """Measure amplitudes to a depth-order crossing among projected-overlap pairs.

    A pair is retained only when both gsplat support radii are visible and their
    projected support disks overlap. The returned margin is
    ``|depth_i-depth_j| / |d depth_i/da-d depth_j/da|`` for each mode.
    """
    if render.meta is None:
        raise ValueError("The renderer did not expose gsplat projection metadata")
    if support_factor <= 0:
        raise ValueError("support_factor must be positive")

    radii = render.meta["radii"].detach()
    means2d = render.meta["means2d"].detach()
    depths = render.meta["depths"].detach()
    if radii.ndim == 3:
        radii = radii.to(torch.float64).amax(dim=-1)
    elif radii.ndim == 2:
        radii = radii.to(torch.float64)
    else:
        raise ValueError(f"Unsupported gsplat radii shape: {tuple(radii.shape)}")
    if depths.ndim == 3 and depths.shape[-1] == 1:
        depths = depths[..., 0]
    if depths.ndim != 2 or means2d.ndim != 3:
        raise ValueError(
            f"Unexpected gsplat meta shapes: depths={tuple(depths.shape)}, "
            f"means2d={tuple(means2d.shape)}"
        )

    modes = mode_vectors.to(device=depths.device, dtype=torch.float64)
    margins: list[list[torch.Tensor]] = [[] for _ in range(mode_vectors.shape[0])]
    total_overlap_pairs = 0
    for camera_index in range(len(cameras)):
        radius = radii[camera_index]
        centers = means2d[camera_index].to(torch.float64)
        visible = (radius > 0) & torch.isfinite(radius) & torch.isfinite(centers).all(dim=1)
        squared_distance = (centers[:, None, :] - centers[None, :, :]).square().sum(dim=-1)
        support_sum = support_factor * (radius[:, None] + radius[None, :])
        overlap = squared_distance <= support_sum.square()
        overlap = overlap & visible[:, None] & visible[None, :]
        overlap = torch.triu(overlap, diagonal=1)
        pair_indices = torch.nonzero(overlap, as_tuple=False)
        total_overlap_pairs += int(pair_indices.shape[0])
        if pair_indices.numel() == 0:
            continue

        left = pair_indices[:, 0]
        right = pair_indices[:, 1]
        camera_depths = depths[camera_index].to(torch.float64)
        depth_gaps = (camera_depths[left] - camera_depths[right]).abs()
        depth_axis = cameras.viewmats[camera_index, 2, :3].to(torch.float64)
        mode_depth_response = torch.einsum("mnd,d->mn", modes, depth_axis)
        response_gaps = (mode_depth_response[:, left] - mode_depth_response[:, right]).abs()
        for mode_index in range(mode_vectors.shape[0]):
            responsive = response_gaps[mode_index] > depth_response_tolerance
            if bool(responsive.any()):
                margins[mode_index].append(
                    (depth_gaps[responsive] / response_gaps[mode_index, responsive]).cpu()
                )

    return OrderMarginBank(
        total_overlap_pairs=total_overlap_pairs,
        finite_margins_by_mode=tuple(
            torch.cat(rows) if rows else torch.empty(0, dtype=torch.float64)
            for rows in margins
        ),
    )
