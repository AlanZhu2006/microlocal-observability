#!/usr/bin/env python3
"""Decompose E3 finite differences into RGB, alpha, and depth-order effects."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

import torch

from microlocal_observability.camera import make_camera_batch
from microlocal_observability.modes import build_mode_bank
from microlocal_observability.renderer import make_renderer
from microlocal_observability.scene import make_panel_scene


DEFAULT_EPSILONS = (0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008)


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def make_single_camera(
    view: dict[str, Any], config: dict[str, Any], device: torch.device
):
    image = config["image"]
    return make_camera_batch(
        [view],
        width=int(image["width"]),
        height=int(image["height"]),
        fov_deg=float(image["fov_deg"]),
        radius=float(config["cameras"]["radius"]),
        device=device,
    )


def squared_energy(tensor: torch.Tensor) -> float:
    return float(torch.sum(tensor.double().square()).item())


def depth_pair_flips(
    means_plus: torch.Tensor,
    means_minus: torch.Tensor,
    viewmat: torch.Tensor,
) -> int:
    rotation = viewmat[:3, :3]
    translation = viewmat[:3, 3]
    depth_plus = (means_plus @ rotation.transpose(0, 1) + translation)[:, 2]
    depth_minus = (means_minus @ rotation.transpose(0, 1) + translation)[:, 2]
    plus_differences = depth_plus[:, None] - depth_plus[None, :]
    minus_differences = depth_minus[:, None] - depth_minus[None, :]
    upper = torch.triu(torch.ones_like(plus_differences, dtype=torch.bool), diagonal=1)
    flips = upper & (plus_differences * minus_differences < 0)
    return int(flips.sum().item())


def run(config: dict[str, Any], device: torch.device, epsilons: tuple[float, ...]) -> dict:
    torch.manual_seed(int(config["seed"]))
    scene_config = config["scene"]
    scene = make_panel_scene(
        rows=int(scene_config["rows"]),
        columns=int(scene_config["columns"]),
        extent=float(scene_config["extent"]),
        scale_fraction=float(scene_config["scale_fraction"]),
        opacity=float(scene_config["opacity"]),
        device=device,
    )
    renderer = make_renderer("gsplat", alpha_weight=float(config["image"]["alpha_weight"]))
    modes = build_mode_bank(scene.means, config["modes"], float(scene_config["extent"]))
    cameras = {
        str(view["label"]): make_single_camera(view, config, device)
        for view in config["cameras"]["base_views"]
    }

    determinism = {}
    for label, camera in cameras.items():
        first = renderer.render(scene, camera)
        second = renderer.render(scene, camera)
        determinism[label] = {
            "rgb_equal": bool(torch.equal(first.rgb, second.rgb)),
            "alpha_equal": bool(torch.equal(first.alpha, second.alpha)),
            "rgb_max_abs_difference": float((first.rgb - second.rgb).abs().max().item()),
            "alpha_max_abs_difference": float((first.alpha - second.alpha).abs().max().item()),
        }

    alpha_weight = float(config["image"]["alpha_weight"])
    rows = []
    with torch.no_grad():
        for camera_label, camera in cameras.items():
            for mode in modes:
                for epsilon in epsilons:
                    means_plus = scene.means + epsilon * mode.vectors
                    means_minus = scene.means - epsilon * mode.vectors
                    plus = renderer.render(scene.with_means(means_plus), camera)
                    minus = renderer.render(scene.with_means(means_minus), camera)
                    denominator = 2.0 * epsilon
                    rgb_derivative = (plus.rgb - minus.rgb) / denominator
                    alpha_derivative = alpha_weight * (plus.alpha - minus.alpha) / denominator
                    rgb_energy = squared_energy(rgb_derivative)
                    alpha_energy = squared_energy(alpha_derivative)
                    rows.append(
                        {
                            "camera": camera_label,
                            "mode": mode.label,
                            "epsilon": epsilon,
                            "rgb_energy": rgb_energy,
                            "weighted_alpha_energy": alpha_energy,
                            "observation_energy": rgb_energy + alpha_energy,
                            "depth_pair_flips": depth_pair_flips(
                                means_plus, means_minus, camera.viewmats[0]
                            ),
                        }
                    )

    return {
        "experiment": "e3_renderer_component_depth_order_diagnostic",
        "status": "exploratory_only",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(device),
            "gsplat": importlib.metadata.version("gsplat"),
        },
        "epsilons": list(epsilons),
        "determinism": determinism,
        "rows": rows,
        "interpretation_rule": (
            "This diagnostic explains E3 v1 failure modes and cannot replace or pass the "
            "preregistered E3 v1 experiment."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/e3_panel.json"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/e3_component_diagnostic/result.json"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epsilons", type=float, nargs="+", default=DEFAULT_EPSILONS)
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"Output file {args.output} already exists")
    if not torch.cuda.is_available():
        raise SystemExit("This gsplat diagnostic requires CUDA")
    result = run(load_config(args.config), torch.device(args.device), tuple(args.epsilons))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"rows={len(result['rows'])}")
    print(f"determinism={result['determinism']}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()

