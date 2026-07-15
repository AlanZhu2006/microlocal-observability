"""Jacobian-free mode scores, diagonal Fisher estimates, and recovery tests."""

from __future__ import annotations

import math

import torch

from .camera import CameraBatch
from .renderer import Renderer
from .scene import GaussianScene


def directional_derivative(
    renderer: Renderer,
    scene: GaussianScene,
    cameras: CameraBatch,
    mode: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    plus = renderer.render(scene.with_means(scene.means + epsilon * mode), cameras).observation
    minus = renderer.render(scene.with_means(scene.means - epsilon * mode), cameras).observation
    return (plus - minus) / (2.0 * epsilon)


def directional_energy(
    renderer: Renderer,
    scene: GaussianScene,
    cameras: CameraBatch,
    mode: torch.Tensor,
    epsilon: float,
) -> float:
    derivative = directional_derivative(renderer, scene, cameras, mode, epsilon)
    return float(torch.sum(derivative.double().square()).item())


def hutchinson_diagonal(
    renderer: Renderer,
    scene: GaussianScene,
    cameras: CameraBatch,
    *,
    samples: int,
    seed: int,
) -> torch.Tensor:
    """Estimate diag(J^T J) with image-space Rademacher VJP probes."""
    if samples < 1:
        raise ValueError("Hutchinson sample count must be positive")
    means = scene.means.detach().clone().requires_grad_(True)
    observation = renderer.render(scene.with_means(means), cameras).observation.reshape(-1)
    generator = torch.Generator(device=observation.device)
    generator.manual_seed(seed)
    diagonal = torch.zeros_like(means)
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
        diagonal = diagonal + gradient.detach().square()
    return diagonal / samples


def diagonal_mode_energy(diagonal: torch.Tensor, mode: torch.Tensor) -> float:
    return float(torch.sum(diagonal.double() * mode.double().square()).item())


def render_coverage(renderer: Renderer, scene: GaussianScene, cameras: CameraBatch) -> float:
    alpha = renderer.render(scene, cameras).alpha
    return float(torch.sum(alpha.double()).item())


def amplitude_recovery(
    renderer: Renderer,
    scene: GaussianScene,
    cameras: CameraBatch,
    mode: torch.Tensor,
    *,
    derivative_epsilon: float,
    true_amplitude: float,
    noise_std: float,
    trials: int,
    seed: int,
) -> dict[str, float]:
    """Estimate a finite mode amplitude with a local linear decoder."""
    base = renderer.render(scene, cameras).observation.reshape(-1)
    truth = renderer.render(
        scene.with_means(scene.means + true_amplitude * mode), cameras
    ).observation.reshape(-1)
    derivative = directional_derivative(
        renderer, scene, cameras, mode, derivative_epsilon
    ).reshape(-1)
    denominator = torch.dot(derivative.double(), derivative.double()).clamp_min(1e-18)

    generator = torch.Generator(device=base.device)
    generator.manual_seed(seed)
    estimates = []
    residual = (truth - base).double()
    for _ in range(trials):
        noise = torch.randn(
            base.shape,
            generator=generator,
            device=base.device,
            dtype=base.dtype,
        ).double() * noise_std
        estimate = torch.dot(derivative.double(), residual + noise) / denominator
        estimates.append(float(estimate.item()))

    estimates_tensor = torch.tensor(estimates, dtype=torch.float64)
    errors = estimates_tensor - true_amplitude
    rmse = float(torch.sqrt(torch.mean(errors.square())).item())
    bias = float(torch.mean(errors).item())
    standard_deviation = float(torch.std(estimates_tensor, unbiased=False).item())
    crlb_standard_deviation = float(noise_std / math.sqrt(float(denominator.item())))
    return {
        "rmse": rmse,
        "bias": bias,
        "standard_deviation": standard_deviation,
        "crlb_standard_deviation": crlb_standard_deviation,
        "mean_estimate": float(estimates_tensor.mean().item()),
    }
