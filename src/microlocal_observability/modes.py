"""Finite-scale coherent deformation probes over Gaussian primitives."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Mode:
    vectors: torch.Tensor
    orientation_deg: float
    carrier_cycles: float
    window_sigma: float
    label: str


def coherent_normal_mode(
    means: torch.Tensor,
    *,
    orientation_deg: float,
    carrier_cycles: float,
    window_sigma: float,
    extent: float,
) -> Mode:
    """Create a Gaussian-windowed corrugation along the panel normal."""
    xy = means[:, :2] / extent
    theta = torch.tensor(
        orientation_deg * torch.pi / 180.0,
        dtype=means.dtype,
        device=means.device,
    )
    direction = torch.stack((torch.cos(theta), torch.sin(theta)))
    phase_coordinate = xy @ direction
    radius_squared = torch.sum(xy.square(), dim=-1)
    envelope = torch.exp(-0.5 * radius_squared / (window_sigma**2))
    scalar = envelope * torch.cos(2.0 * torch.pi * carrier_cycles * phase_coordinate)
    scalar = scalar - scalar.mean()

    vectors = torch.zeros_like(means)
    vectors[:, 2] = scalar
    rms = torch.sqrt(torch.mean(torch.sum(vectors.square(), dim=-1))).clamp_min(1e-12)
    vectors = vectors / rms
    label = f"normal_o{orientation_deg:g}_c{carrier_cycles:g}_s{window_sigma:g}"
    return Mode(vectors, orientation_deg, carrier_cycles, window_sigma, label)


def build_mode_bank(means: torch.Tensor, config: dict[str, object], extent: float) -> list[Mode]:
    modes = []
    for window_sigma in config["window_sigmas"]:
        for carrier_cycles in config["carrier_cycles"]:
            for orientation_deg in config["orientations_deg"]:
                modes.append(
                    coherent_normal_mode(
                        means,
                        orientation_deg=float(orientation_deg),
                        carrier_cycles=float(carrier_cycles),
                        window_sigma=float(window_sigma),
                        extent=extent,
                    )
                )
    return modes
