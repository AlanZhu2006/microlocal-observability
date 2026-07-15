#!/usr/bin/env python3
"""Isolate color/depth-order jumps and map E3's finite-amplitude linearity range."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from microlocal_observability.camera import CameraBatch, make_camera_batch
from microlocal_observability.modes import build_mode_bank
from microlocal_observability.renderer import make_renderer
from microlocal_observability.scene import GaussianScene, make_panel_scene


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_revision(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def camera_batch(
    views: list[dict[str, Any]], config: dict[str, Any], device: torch.device
) -> CameraBatch:
    image = config["image"]
    return make_camera_batch(
        views,
        width=int(image["width"]),
        height=int(image["height"]),
        fov_deg=float(image["fov_deg"]),
        radius=float(config["cameras"]["radius"]),
        device=device,
    )


def make_scene(config: dict[str, Any], device: torch.device) -> GaussianScene:
    scene_config = config["scene"]
    return make_panel_scene(
        rows=int(scene_config["rows"]),
        columns=int(scene_config["columns"]),
        extent=float(scene_config["extent"]),
        scale_fraction=float(scene_config["scale_fraction"]),
        opacity=float(scene_config["opacity"]),
        device=device,
    )


def render_derivative(
    renderer: Any,
    scene: GaussianScene,
    cameras: CameraBatch,
    mode: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    plus = renderer.render(scene.with_means(scene.means + epsilon * mode), cameras)
    minus = renderer.render(scene.with_means(scene.means - epsilon * mode), cameras)
    denominator = 2.0 * epsilon
    rgb = (plus.rgb - minus.rgb) / denominator
    alpha = renderer.alpha_weight * (plus.alpha - minus.alpha) / denominator
    return rgb, alpha, torch.cat((rgb, alpha), dim=-1)


def squared_energy(tensor: torch.Tensor) -> float:
    return float(torch.sum(tensor.double().square()).item())


def summarize_components(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    keys = sorted({(row["scene_variant"], row["epsilon"]) for row in rows})
    for scene_variant, epsilon in keys:
        selected = [
            row
            for row in rows
            if row["scene_variant"] == scene_variant and row["epsilon"] == epsilon
        ]
        energies = [row["observation_energy"] for row in selected]
        summaries.append(
            {
                "scene_variant": scene_variant,
                "epsilon": epsilon,
                "rgb_energy_sum": sum(row["rgb_energy"] for row in selected),
                "weighted_alpha_energy_sum": sum(
                    row["weighted_alpha_energy"] for row in selected
                ),
                "observation_energy_sum": sum(energies),
                "directional_energy_ratio": max(energies) / max(min(energies), 1e-18),
            }
        )
    return summaries


def summarize_linearity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    keys = sorted(
        {
            (
                row["scene_variant"],
                row["camera_set"],
                row["derivative_epsilon"],
                row["true_amplitude"],
            )
            for row in rows
        }
    )
    for scene_variant, camera_set, derivative_epsilon, true_amplitude in keys:
        selected = [
            row
            for row in rows
            if row["scene_variant"] == scene_variant
            and row["camera_set"] == camera_set
            and row["derivative_epsilon"] == derivative_epsilon
            and row["true_amplitude"] == true_amplitude
        ]
        ratios = torch.tensor(
            [row["estimated_to_true_ratio"] for row in selected], dtype=torch.float64
        )
        cosines = torch.tensor(
            [row["derivative_secant_cosine"] for row in selected], dtype=torch.float64
        )
        residuals = torch.tensor(
            [row["relative_orthogonal_residual"] for row in selected], dtype=torch.float64
        )
        summaries.append(
            {
                "scene_variant": scene_variant,
                "camera_set": camera_set,
                "derivative_epsilon": derivative_epsilon,
                "true_amplitude": true_amplitude,
                "median_estimated_to_true_ratio": float(ratios.median().item()),
                "mean_absolute_relative_bias": float(torch.mean(torch.abs(ratios - 1.0)).item()),
                "median_derivative_secant_cosine": float(cosines.median().item()),
                "median_relative_orthogonal_residual": float(residuals.median().item()),
            }
        )
    return summaries


def run(
    config: dict[str, Any], diagnostic: dict[str, Any], device: torch.device, root: Path
) -> dict[str, Any]:
    torch.manual_seed(int(config["seed"]))
    scene = make_scene(config, device)
    uniform_colors = scene.colors.mean(dim=0, keepdim=True).expand_as(scene.colors).clone()
    variants = {
        "original_color": scene,
        "uniform_color": replace(scene, colors=uniform_colors),
    }
    requested_variants = tuple(str(value) for value in diagnostic["scene_variants"])
    if not set(requested_variants) <= variants.keys():
        raise ValueError(f"Unknown scene variant in {requested_variants}")

    renderer = make_renderer("gsplat", alpha_weight=float(config["image"]["alpha_weight"]))
    modes = build_mode_bank(scene.means, config["modes"], float(config["scene"]["extent"]))
    base = camera_batch(config["cameras"]["base_views"], config, device)
    candidates = {
        str(view["label"]): camera_batch([view], config, device)
        for view in config["cameras"]["candidate_views"]
    }
    camera_sets = {
        "base": base,
        "base_plus_az_p30": base.concatenate(candidates["az_p30"]),
        "base_plus_az_p50": base.concatenate(candidates["az_p50"]),
    }
    requested_camera_sets = tuple(str(value) for value in diagnostic["linearity_camera_sets"])
    if not set(requested_camera_sets) <= camera_sets.keys():
        raise ValueError(f"Unknown camera set in {requested_camera_sets}")

    epsilons = tuple(float(value) for value in diagnostic["epsilons"])
    amplitudes = tuple(float(value) for value in diagnostic["true_amplitudes"])
    component_rows: list[dict[str, Any]] = []
    linearity_rows: list[dict[str, Any]] = []

    start = time.perf_counter()
    with torch.no_grad():
        for variant_name in requested_variants:
            variant = variants[variant_name]
            for mode_index, mode in enumerate(modes):
                print(
                    f"[component {variant_name} {mode_index + 1}/{len(modes)}] {mode.label}",
                    flush=True,
                )
                for epsilon in epsilons:
                    rgb, alpha, observation = render_derivative(
                        renderer, variant, base, mode.vectors, epsilon
                    )
                    component_rows.append(
                        {
                            "scene_variant": variant_name,
                            "mode": mode.label,
                            "epsilon": epsilon,
                            "rgb_energy": squared_energy(rgb),
                            "weighted_alpha_energy": squared_energy(alpha),
                            "observation_energy": squared_energy(observation),
                        }
                    )

                for camera_set_name in requested_camera_sets:
                    cameras = camera_sets[camera_set_name]
                    base_observation = renderer.render(variant, cameras).observation.reshape(-1).double()
                    derivatives = {
                        epsilon: render_derivative(
                            renderer, variant, cameras, mode.vectors, epsilon
                        )[2]
                        .reshape(-1)
                        .double()
                        for epsilon in epsilons
                    }
                    residuals = {
                        amplitude: (
                            renderer.render(
                                variant.with_means(variant.means + amplitude * mode.vectors),
                                cameras,
                            ).observation.reshape(-1).double()
                            - base_observation
                        )
                        for amplitude in amplitudes
                    }
                    for epsilon, derivative in derivatives.items():
                        derivative_norm_squared = torch.dot(derivative, derivative).clamp_min(1e-30)
                        derivative_norm = torch.sqrt(derivative_norm_squared)
                        for amplitude, residual in residuals.items():
                            estimate = torch.dot(derivative, residual) / derivative_norm_squared
                            residual_norm = torch.linalg.vector_norm(residual).clamp_min(1e-30)
                            cosine = torch.dot(derivative, residual) / (derivative_norm * residual_norm)
                            orthogonal = residual - estimate * derivative
                            linearity_rows.append(
                                {
                                    "scene_variant": variant_name,
                                    "camera_set": camera_set_name,
                                    "mode": mode.label,
                                    "derivative_epsilon": epsilon,
                                    "true_amplitude": amplitude,
                                    "estimated_amplitude": float(estimate.item()),
                                    "estimated_to_true_ratio": float(estimate.item() / amplitude),
                                    "derivative_secant_cosine": float(cosine.item()),
                                    "relative_orthogonal_residual": float(
                                        (torch.linalg.vector_norm(orthogonal) / residual_norm).item()
                                    ),
                                }
                            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime_seconds = time.perf_counter() - start

    source_path = root / str(diagnostic["source_config"])
    observed_hash = file_sha256(source_path)
    expected_hash = str(diagnostic["source_config_sha256"])
    if observed_hash != expected_hash:
        raise RuntimeError(
            f"Source config hash mismatch: observed {observed_hash}, expected {expected_hash}"
        )
    return {
        "experiment": "e3_color_order_and_finite_amplitude_linearity_diagnostic",
        "status": "exploratory_only",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(device),
            "gsplat": importlib.metadata.version("gsplat"),
            "git_revision": git_revision(root),
        },
        "source_config": str(source_path.relative_to(root)),
        "source_config_sha256": observed_hash,
        "diagnostic_configuration": diagnostic,
        "runtime_seconds": runtime_seconds,
        "uniform_color": uniform_colors[0].detach().cpu().tolist(),
        "component_summary": summarize_components(component_rows),
        "component_rows": component_rows,
        "linearity_summary": summarize_linearity(linearity_rows),
        "linearity_rows": linearity_rows,
        "interpretation_rule": (
            "This diagnostic can explain E3 v1 failure but cannot replace, repair, or pass the "
            "preregistered E3 v1 experiment."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostic-config",
        type=Path,
        default=Path("configs/e3_color_order_linearity_diagnostic.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/e3_color_order_linearity/result.json"),
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output file {args.output} already exists")
    if not torch.cuda.is_available():
        raise SystemExit("This gsplat diagnostic requires CUDA")
    root = Path(__file__).resolve().parents[1]
    diagnostic = load_json(args.diagnostic_config)
    config = load_json(root / str(diagnostic["source_config"]))
    result = run(config, diagnostic, torch.device(args.device), root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"component_rows={len(result['component_rows'])}")
    print(f"linearity_rows={len(result['linearity_rows'])}")
    print(f"runtime_seconds={result['runtime_seconds']:.3f}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
