"""Controlled 3DGS test of phase-space mode observability."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import subprocess
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .camera import CameraBatch, make_camera_batch
from .metrics import (
    amplitude_recovery,
    diagonal_mode_energy,
    directional_energy,
    hutchinson_diagonal,
    render_coverage,
)
from .modes import Mode, build_mode_bank
from .renderer import Renderer, make_renderer
from .scene import GaussianScene, make_panel_scene


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _git_revision(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _camera_batch(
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


def _single_camera_batches(
    views: list[dict[str, Any]], config: dict[str, Any], device: torch.device
) -> dict[str, CameraBatch]:
    return {
        str(view["label"]): _camera_batch([view], config, device)
        for view in views
    }


def _view_parallax_score(view: dict[str, Any]) -> float:
    azimuth = math.radians(float(view["azimuth_deg"]))
    elevation = math.radians(float(view.get("elevation_deg", 0.0)))
    return 1.0 - abs(math.cos(azimuth) * math.cos(elevation))


def _save_preview(render: torch.Tensor, output: Path) -> None:
    image = render.detach().clamp(0.0, 1.0).mul(255.0).byte().cpu().numpy()
    Image.fromarray(image).save(output)


def _relative_difference(left: float, right: float) -> float:
    return abs(left - right) / max(0.5 * (abs(left) + abs(right)), 1e-18)


def _ratio(left: float, right: float) -> float:
    return max(left, right) / max(min(left, right), 1e-18)


def _find_matched_pairs(
    mode_rows: list[dict[str, Any]],
    *,
    diagonal_relative_max: float,
    full_ratio_min: float,
) -> list[dict[str, Any]]:
    pairs = []
    for left_index, left in enumerate(mode_rows):
        for right in mode_rows[left_index + 1 :]:
            diagonal_difference = _relative_difference(
                left["base_diagonal_energy"], right["base_diagonal_energy"]
            )
            full_ratio = _ratio(left["base_mode_energy"], right["base_mode_energy"])
            if diagonal_difference <= diagonal_relative_max and full_ratio >= full_ratio_min:
                pairs.append(
                    {
                        "left_mode": left["label"],
                        "right_mode": right["label"],
                        "diagonal_relative_difference": diagonal_difference,
                        "full_energy_ratio": full_ratio,
                    }
                )
    return sorted(pairs, key=lambda row: row["full_energy_ratio"], reverse=True)


def _select_views(
    mode: Mode,
    candidate_rows: list[dict[str, Any]],
) -> dict[str, str]:
    return {
        "mode_aware": max(
            candidate_rows, key=lambda row: row["mode_energy_by_label"][mode.label]
        )["label"],
        "diagonal_fisher": max(
            candidate_rows, key=lambda row: row["diagonal_mode_energy_by_label"][mode.label]
        )["label"],
        "total_fisher": max(candidate_rows, key=lambda row: row["total_fisher_trace"])[
            "label"
        ],
        "coverage": max(candidate_rows, key=lambda row: row["coverage"])["label"],
        "parallax": max(candidate_rows, key=lambda row: row["parallax_score"])["label"],
    }


def _aggregate_recovery(mode_rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    methods = tuple(mode_rows[0]["selected_views"].keys())
    aggregates = {}
    for method in methods:
        values = [row["recovery_by_method"][method]["rmse"] for row in mode_rows]
        aggregates[method] = {
            "mean_rmse": float(sum(values) / len(values)),
            "median_rmse": float(torch.tensor(values, dtype=torch.float64).median().item()),
            "max_rmse": float(max(values)),
        }
    return aggregates


def run(config: dict[str, Any], output_dir: Path, backend: str, device: torch.device) -> dict[str, Any]:
    seed = int(config["seed"])
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    scene_config = config["scene"]
    scene = make_panel_scene(
        rows=int(scene_config["rows"]),
        columns=int(scene_config["columns"]),
        extent=float(scene_config["extent"]),
        scale_fraction=float(scene_config["scale_fraction"]),
        opacity=float(scene_config["opacity"]),
        device=device,
    )
    renderer = make_renderer(backend, alpha_weight=float(config["image"]["alpha_weight"]))
    base_cameras = _camera_batch(config["cameras"]["base_views"], config, device)
    candidate_views = config["cameras"]["candidate_views"]
    candidates = _single_camera_batches(candidate_views, config, device)
    modes = build_mode_bank(scene.means, config["modes"], float(scene_config["extent"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    base_render = renderer.render(scene, base_cameras)
    _save_preview(base_render.rgb[0], output_dir / "base_preview.png")
    print(
        f"[scene] backend={renderer.name} gaussians={scene.means.shape[0]} "
        f"base_views={len(base_cameras)} modes={len(modes)}",
        flush=True,
    )

    hutchinson_samples = int(config["fisher"]["hutchinson_samples"])
    derivative_epsilon = float(config["fisher"]["derivative_epsilon"])
    base_diagonal = hutchinson_diagonal(
        renderer,
        scene,
        base_cameras,
        samples=hutchinson_samples,
        seed=seed + 1000,
    )

    candidate_rows: list[dict[str, Any]] = []
    candidate_diagonals: dict[str, torch.Tensor] = {}
    for index, view in enumerate(candidate_views):
        label = str(view["label"])
        cameras = candidates[label]
        print(f"[candidate {index + 1}/{len(candidate_views)}] {label}", flush=True)
        diagonal = hutchinson_diagonal(
            renderer,
            scene,
            cameras,
            samples=hutchinson_samples,
            seed=seed + 2000 + index,
        )
        candidate_diagonals[label] = diagonal
        render = renderer.render(scene, cameras)
        _save_preview(render.rgb[0], output_dir / f"candidate_{label}.png")
        candidate_rows.append(
            {
                "label": label,
                "azimuth_deg": float(view["azimuth_deg"]),
                "elevation_deg": float(view.get("elevation_deg", 0.0)),
                "coverage": render_coverage(renderer, scene, cameras),
                "parallax_score": _view_parallax_score(view),
                "total_fisher_trace": float(torch.sum(diagonal.double()).item()),
                "mode_energy_by_label": {},
                "diagonal_mode_energy_by_label": {},
            }
        )

    mode_rows: list[dict[str, Any]] = []
    for mode_index, mode in enumerate(modes):
        print(f"[mode {mode_index + 1}/{len(modes)}] {mode.label}", flush=True)
        base_mode_energy = directional_energy(
            renderer, scene, base_cameras, mode.vectors, derivative_epsilon
        )
        base_diagonal_energy = diagonal_mode_energy(base_diagonal, mode.vectors)
        for candidate_row in candidate_rows:
            label = candidate_row["label"]
            candidate_row["mode_energy_by_label"][mode.label] = directional_energy(
                renderer, scene, candidates[label], mode.vectors, derivative_epsilon
            )
            candidate_row["diagonal_mode_energy_by_label"][mode.label] = diagonal_mode_energy(
                candidate_diagonals[label], mode.vectors
            )

        selected_views = _select_views(mode, candidate_rows)
        recovery_by_view = {}
        for selection_index, label in enumerate(sorted(set(selected_views.values()))):
            augmented = base_cameras.concatenate(candidates[label])
            recovery_by_view[label] = amplitude_recovery(
                renderer,
                scene,
                augmented,
                mode.vectors,
                derivative_epsilon=derivative_epsilon,
                true_amplitude=float(config["recovery"]["true_amplitude"]),
                noise_std=float(config["recovery"]["noise_std"]),
                trials=int(config["recovery"]["trials"]),
                seed=seed + 3000 + 100 * mode_index + selection_index,
            )
        recovery_by_method = {
            method: recovery_by_view[label] for method, label in selected_views.items()
        }
        mode_rows.append(
            {
                "label": mode.label,
                "orientation_deg": mode.orientation_deg,
                "carrier_cycles": mode.carrier_cycles,
                "window_sigma": mode.window_sigma,
                "base_mode_energy": base_mode_energy,
                "base_diagonal_energy": base_diagonal_energy,
                "selected_views": selected_views,
                "recovery_by_method": recovery_by_method,
            }
        )

    gates_config = config["gates"]
    matched_pairs = _find_matched_pairs(
        mode_rows,
        diagonal_relative_max=float(gates_config["matched_diagonal_relative_max"]),
        full_ratio_min=float(gates_config["matched_full_ratio_min"]),
    )
    aggregate = _aggregate_recovery(mode_rows)
    scalar_methods = ("total_fisher", "coverage", "parallax")
    best_scalar_method = min(scalar_methods, key=lambda method: aggregate[method]["mean_rmse"])
    best_scalar_rmse = aggregate[best_scalar_method]["mean_rmse"]
    mode_aware_rmse = aggregate["mode_aware"]["mean_rmse"]
    rmse_improvement = (best_scalar_rmse - mode_aware_rmse) / max(best_scalar_rmse, 1e-18)

    energies = [row["base_mode_energy"] for row in mode_rows]
    directional_ratio = max(energies) / max(min(energies), 1e-18)
    coverage_values = torch.tensor(
        [row["coverage"] for row in candidate_rows], dtype=torch.float64
    )
    coverage_cv = float(
        (coverage_values.std(unbiased=False) / coverage_values.mean().abs().clamp_min(1e-18)).item()
    )
    half_epsilon_energy = directional_energy(
        renderer, scene, base_cameras, modes[0].vectors, derivative_epsilon / 2.0
    )
    finite_difference_stability = _relative_difference(energies[0], half_epsilon_energy)
    alpha_mean = float(base_render.alpha.mean().item())

    gates = {
        "renderer_is_nonblank": 0.001 < alpha_mean < 0.9999,
        "finite_difference_energy_is_stable": finite_difference_stability
        <= float(gates_config["fd_energy_relative_error_max"]),
        "base_directional_energy_ratio_is_large": directional_ratio
        >= float(gates_config["directional_ratio_min"]),
        "matched_diagonal_pair_exists": len(matched_pairs)
        >= int(gates_config["matched_pair_count_min"]),
        "candidate_coverage_is_comparable": coverage_cv
        <= float(gates_config["candidate_coverage_cv_max"]),
        "mode_aware_nbv_beats_best_scalar": rmse_improvement
        >= float(gates_config["mode_aware_rmse_improvement_min"]),
    }

    root = Path(__file__).resolve().parents[2]
    result = {
        "experiment": "e3_controlled_3dgs_mode_observability",
        "status": "pass" if all(gates.values()) else "fail",
        "claim_under_test": (
            "A finite-scale coherent cross-Gaussian mode score preserves renderer information "
            "that scalar coverage and diagonal Fisher discard, and improves targeted next-view selection."
        ),
        "environment": {
            "backend": backend,
            "device": str(device),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gsplat": _package_version("gsplat"),
            "git_revision": _git_revision(root),
        },
        "configuration": config,
        "diagnostics": {
            "gaussian_count": int(scene.means.shape[0]),
            "base_alpha_mean": alpha_mean,
            "base_directional_energy_ratio": directional_ratio,
            "candidate_coverage_cv": coverage_cv,
            "finite_difference_energy_relative_difference": finite_difference_stability,
            "matched_pair_count": len(matched_pairs),
            "matched_pairs": matched_pairs,
        },
        "candidate_views": candidate_rows,
        "modes": mode_rows,
        "aggregate_recovery": aggregate,
        "comparison": {
            "best_scalar_method": best_scalar_method,
            "best_scalar_mean_rmse": best_scalar_rmse,
            "mode_aware_mean_rmse": mode_aware_rmse,
            "mode_aware_relative_improvement": rmse_improvement,
        },
        "gates": gates,
        "e3_pass": all(gates.values()),
        "interpretation_rule": (
            "Only a gsplat-backend pass counts as E3 evidence. The reference backend is a code-path "
            "smoke test and must not be reported as a research result."
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/e3_panel.json"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/e3_gsplat"))
    parser.add_argument("--backend", choices=("gsplat", "reference"), default="gsplat")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory {args.output} is not empty; pass --overwrite explicitly")
    if args.backend == "gsplat" and not torch.cuda.is_available():
        raise SystemExit("The gsplat E3 requires a CUDA-capable PyTorch environment")
    device = torch.device(args.device)
    result = run(_load_config(args.config), args.output, args.backend, device)
    result_path = args.output / "result.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "gates": result["gates"]}, indent=2))
    print(f"Full result: {result_path}")


if __name__ == "__main__":
    main()
