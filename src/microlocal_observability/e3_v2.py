"""Terminal same-Jacobian VJP-only E3 v2 experiment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .camera import CameraBatch, make_camera_batch
from .modes import Mode, build_mode_bank
from .renderer import RenderBatch, Renderer, make_renderer
from .scene import GaussianScene, make_panel_scene
from .vjp import (
    OrderMarginBank,
    VJPSketchBank,
    projected_overlap_order_margins,
    relative_difference,
    vjp_sketch_bank,
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_revision(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _git_is_clean(root: Path) -> bool:
    try:
        output = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
        )
        return not output.strip()
    except (OSError, subprocess.CalledProcessError):
        return False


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


def _make_scene(config: dict[str, Any], device: torch.device) -> GaussianScene:
    scene = config["scene"]
    return make_panel_scene(
        rows=int(scene["rows"]),
        columns=int(scene["columns"]),
        extent=float(scene["extent"]),
        scale_fraction=float(scene["scale_fraction"]),
        opacity=float(scene["opacity"]),
        device=device,
    )


def _save_preview(render: torch.Tensor, output: Path) -> None:
    image = render.detach().clamp(0.0, 1.0).mul(255.0).byte().cpu().numpy()
    Image.fromarray(image).save(output)


def _parallax_score(view: dict[str, Any]) -> float:
    azimuth = math.radians(float(view["azimuth_deg"]))
    elevation = math.radians(float(view.get("elevation_deg", 0.0)))
    return 1.0 - abs(math.cos(azimuth) * math.cos(elevation))


def _scalar_relative_difference(left: float, right: float) -> float:
    return abs(left - right) / max(0.5 * (abs(left) + abs(right)), 1e-30)


def _ratio(left: float, right: float) -> float:
    return max(left, right) / max(min(left, right), 1e-30)


def _quantile(values: torch.Tensor, probability: float) -> float:
    if values.numel() == 0:
        raise ValueError("Cannot take a quantile of an empty tensor")
    return float(torch.quantile(values.to(torch.float64), probability).item())


def _verify_v1_contract(config: dict[str, Any], root: Path) -> None:
    source_path = root / str(config["source_v1_config"])
    observed_hash = _sha256(source_path)
    expected_hash = str(config["source_v1_config_sha256"])
    if observed_hash != expected_hash:
        raise RuntimeError(
            f"Frozen E3 v1 config hash mismatch: observed {observed_hash}, expected {expected_hash}"
        )
    source = _load_json(source_path)
    for key in ("image", "scene", "cameras", "modes"):
        if config[key] != source[key]:
            raise RuntimeError(f"E3 v2 changed the frozen v1 {key} contract")


def _render_residuals(
    renderer: Renderer,
    scene: GaussianScene,
    cameras: CameraBatch,
    modes: list[Mode],
    amplitudes: list[float],
) -> tuple[torch.Tensor, RenderBatch]:
    rows = []
    with torch.no_grad():
        base = renderer.render(scene, cameras)
        observation = base.observation.detach()
        for mode, amplitude in zip(modes, amplitudes):
            truth = renderer.render(
                scene.with_means(scene.means + amplitude * mode.vectors), cameras
            ).observation
            rows.append((truth - observation).detach())
    return torch.stack(rows), base


def _summarize_order_margins(
    bank: OrderMarginBank,
    modes: list[Mode],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[float]]:
    margin = config["order_margin"]
    quantile_probability = float(margin["quantile"])
    safety_factor = float(margin["safety_factor"])
    minimum = float(margin["calibration_amplitude_min"])
    maximum = float(margin["calibration_amplitude_max"])
    positive_minimum = float(margin["positive_margin_fraction_min"])
    crossing_maximum = float(margin["crossing_pair_fraction_max"])
    summaries = []
    amplitudes = []

    for mode, values in zip(modes, bank.finite_margins_by_mode):
        finite_count = int(values.numel())
        zero_count = int((values <= 0.0).sum().item())
        if finite_count:
            margin_quantile = _quantile(values, quantile_probability)
            unclamped_safe_amplitude = safety_factor * margin_quantile
        else:
            margin_quantile = None
            unclamped_safe_amplitude = maximum
        amplitude = min(maximum, max(minimum, unclamped_safe_amplitude))
        crossing_count = int((values <= amplitude).sum().item()) if finite_count else 0
        total = bank.total_overlap_pairs
        positive_fraction = 1.0 - zero_count / max(total, 1)
        crossing_fraction = crossing_count / max(total, 1)
        valid = (
            total > 0
            and positive_fraction >= positive_minimum
            and crossing_fraction <= crossing_maximum
            and unclamped_safe_amplitude >= minimum
        )
        positive_values = values[values > 0.0]
        summaries.append(
            {
                "label": mode.label,
                "total_overlap_pairs": total,
                "finite_response_pair_count": finite_count,
                "zero_margin_pair_count": zero_count,
                "positive_margin_fraction": positive_fraction,
                "minimum_positive_margin": (
                    float(positive_values.min().item()) if positive_values.numel() else None
                ),
                "margin_quantile_probability": quantile_probability,
                "margin_quantile": margin_quantile,
                "unclamped_safe_amplitude": unclamped_safe_amplitude,
                "calibration_amplitude": amplitude,
                "crossing_pair_count_at_calibration_amplitude": crossing_count,
                "crossing_pair_fraction_at_calibration_amplitude": crossing_fraction,
                "valid": valid,
            }
        )
        amplitudes.append(amplitude)
    return summaries, amplitudes


def _bank_result(bank: VJPSketchBank, prefixes: list[int]) -> dict[str, Any]:
    return {
        "seed": bank.seed,
        "samples": bank.samples,
        "output_dimension": bank.output_dimension,
        "shared_gradient_sketch_shape": list(bank.gradient_sketches.shape),
        "full_mode_energy_by_prefix": {
            str(prefix): bank.full_mode_energy(prefix).tolist() for prefix in prefixes
        },
        "diagonal_mode_energy_by_prefix": {
            str(prefix): bank.diagonal_mode_energy(prefix).tolist() for prefix in prefixes
        },
        "total_trace_by_prefix": {
            str(prefix): bank.total_trace(prefix) for prefix in prefixes
        },
        "full_relative_standard_error": bank.full_relative_standard_error().tolist(),
        "diagonal_relative_standard_error": (
            bank.diagonal_relative_standard_error().tolist()
        ),
    }


def _find_matched_pairs(
    mode_rows: list[dict[str, Any]],
    *,
    diagonal_relative_max: float,
    full_ratio_min: float,
) -> list[dict[str, Any]]:
    pairs = []
    for left_index, left in enumerate(mode_rows):
        for right in mode_rows[left_index + 1 :]:
            diagonal_difference = _scalar_relative_difference(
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


def _recovery_row(
    base: VJPSketchBank,
    candidate: VJPSketchBank,
    mode_index: int,
    amplitude: float,
    noise_std: float,
) -> dict[str, float]:
    energy = float(
        base.full_mode_energy()[mode_index].item()
        + candidate.full_mode_energy()[mode_index].item()
    )
    inner_product = float(
        base.mode_residual_inner_product()[mode_index].item()
        + candidate.mode_residual_inner_product()[mode_index].item()
    )
    if base.residual_energies is None or candidate.residual_energies is None:
        raise ValueError("Evaluation banks must contain finite-amplitude residuals")
    residual_energy = float(
        base.residual_energies[mode_index].item()
        + candidate.residual_energies[mode_index].item()
    )
    estimate = inner_product / max(energy, 1e-30)
    bias = estimate - amplitude
    standard_deviation = noise_std / math.sqrt(max(energy, 1e-30))
    rmse = math.sqrt(bias * bias + standard_deviation * standard_deviation)
    cosine = inner_product / math.sqrt(max(energy * residual_energy, 1e-30))
    return {
        "mode_energy": energy,
        "mode_residual_inner_product": inner_product,
        "residual_energy": residual_energy,
        "true_amplitude": amplitude,
        "noise_free_estimate": estimate,
        "estimated_to_true_ratio": estimate / amplitude,
        "absolute_relative_bias": abs(bias) / amplitude,
        "estimated_derivative_secant_cosine": cosine,
        "noise_standard_deviation": standard_deviation,
        "rmse": rmse,
        "normalized_rmse": rmse / amplitude,
    }


def _aggregate_recovery(mode_rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    methods = tuple(mode_rows[0]["selected_views"].keys())
    aggregate = {}
    for method in methods:
        rows = [row["recovery_by_method"][method] for row in mode_rows]
        normalized = torch.tensor(
            [row["normalized_rmse"] for row in rows], dtype=torch.float64
        )
        absolute = torch.tensor([row["rmse"] for row in rows], dtype=torch.float64)
        aggregate[method] = {
            "mean_normalized_rmse": float(normalized.mean().item()),
            "median_normalized_rmse": float(normalized.median().item()),
            "max_normalized_rmse": float(normalized.max().item()),
            "mean_rmse": float(absolute.mean().item()),
        }
    return aggregate


def run(
    config: dict[str, Any],
    config_path: Path,
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    _verify_v1_contract(config, root)
    git_clean_at_start = _git_is_clean(root)
    seed = int(config["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    started = time.perf_counter()

    scene = _make_scene(config, device)
    renderer = make_renderer("gsplat", alpha_weight=float(config["image"]["alpha_weight"]))
    modes = build_mode_bank(scene.means, config["modes"], float(config["scene"]["extent"]))
    mode_vectors = torch.stack([mode.vectors for mode in modes])
    base_cameras = _camera_batch(config["cameras"]["base_views"], config, device)
    candidate_views = config["cameras"]["candidate_views"]
    candidates = {
        str(view["label"]): _camera_batch([view], config, device) for view in candidate_views
    }
    candidate_labels = [str(view["label"]) for view in candidate_views]
    all_cameras = _camera_batch(
        config["cameras"]["base_views"] + candidate_views, config, device
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        order_render = renderer.render(scene, all_cameras)
    order_bank = projected_overlap_order_margins(
        order_render,
        all_cameras,
        mode_vectors,
        support_factor=float(config["order_margin"]["projected_support_factor"]),
    )
    order_rows, amplitudes = _summarize_order_margins(order_bank, modes, config)

    vjp_config = config["vjp"]
    samples = int(vjp_config["samples_per_bank"])
    prefixes = [int(value) for value in vjp_config["prefix_samples"]]
    selection_seed = seed + int(vjp_config["selection_seed_offset"])
    evaluation_seed = seed + int(vjp_config["evaluation_seed_offset"])
    camera_sets: dict[str, CameraBatch] = {"base": base_cameras, **candidates}
    selection_banks: dict[str, VJPSketchBank] = {}
    evaluation_banks: dict[str, VJPSketchBank] = {}
    base_renders: dict[str, RenderBatch] = {}

    for set_index, (label, cameras) in enumerate(camera_sets.items()):
        print(f"[camera set {set_index + 1}/{len(camera_sets)}] {label}", flush=True)
        residuals, base_render = _render_residuals(
            renderer, scene, cameras, modes, amplitudes
        )
        base_renders[label] = base_render
        if label == "base":
            _save_preview(base_render.rgb[0], output_dir / "base_preview.png")
        else:
            _save_preview(base_render.rgb[0], output_dir / f"candidate_{label}.png")
        print(f"[selection VJP] {label} K={samples}", flush=True)
        selection_banks[label] = vjp_sketch_bank(
            renderer,
            scene,
            cameras,
            mode_vectors,
            samples=samples,
            seed=selection_seed,
        )
        print(f"[evaluation VJP] {label} K={samples}", flush=True)
        evaluation_banks[label] = vjp_sketch_bank(
            renderer,
            scene,
            cameras,
            mode_vectors,
            samples=samples,
            seed=evaluation_seed,
            residuals=residuals,
        )

    prefix_changes = []
    relative_standard_errors = []
    independent_bank_differences = []
    previous_prefix, final_prefix = prefixes[-2], prefixes[-1]
    for label in camera_sets:
        selection = selection_banks[label]
        evaluation = evaluation_banks[label]
        for energy_name in ("full", "diagonal"):
            accessor = (
                VJPSketchBank.full_mode_energy
                if energy_name == "full"
                else VJPSketchBank.diagonal_mode_energy
            )
            rse_accessor = (
                VJPSketchBank.full_relative_standard_error
                if energy_name == "full"
                else VJPSketchBank.diagonal_relative_standard_error
            )
            for bank in (selection, evaluation):
                prefix_changes.extend(
                    relative_difference(
                        accessor(bank, previous_prefix), accessor(bank, final_prefix)
                    ).tolist()
                )
                relative_standard_errors.extend(rse_accessor(bank).tolist())
            independent_bank_differences.extend(
                relative_difference(accessor(selection), accessor(evaluation)).tolist()
            )

    prefix_tensor = torch.tensor(prefix_changes, dtype=torch.float64)
    rse_tensor = torch.tensor(relative_standard_errors, dtype=torch.float64)
    independent_tensor = torch.tensor(independent_bank_differences, dtype=torch.float64)
    selection_agreement_count = 0
    for mode_index in range(len(modes)):
        selection_label = max(
            candidate_labels,
            key=lambda label: float(
                selection_banks[label].full_mode_energy()[mode_index].item()
            ),
        )
        evaluation_label = max(
            candidate_labels,
            key=lambda label: float(
                evaluation_banks[label].full_mode_energy()[mode_index].item()
            ),
        )
        selection_agreement_count += int(selection_label == evaluation_label)
    selection_agreement = selection_agreement_count / len(modes)
    convergence = {
        "prefix_comparison": [previous_prefix, final_prefix],
        "prefix_p95_relative_difference": _quantile(prefix_tensor, 0.95),
        "relative_standard_error_p95": _quantile(rse_tensor, 0.95),
        "independent_bank_median_relative_difference": _quantile(
            independent_tensor, 0.50
        ),
        "independent_mode_aware_selection_agreement": selection_agreement,
        "independent_mode_aware_selection_agreement_count": selection_agreement_count,
        "mode_count": len(modes),
    }

    candidate_rows = []
    for view in candidate_views:
        label = str(view["label"])
        candidate_rows.append(
            {
                "label": label,
                "azimuth_deg": float(view["azimuth_deg"]),
                "elevation_deg": float(view.get("elevation_deg", 0.0)),
                "coverage": float(base_renders[label].alpha.double().sum().item()),
                "parallax_score": _parallax_score(view),
                "selection_total_fisher_trace": selection_banks[label].total_trace(),
                "evaluation_total_fisher_trace": evaluation_banks[label].total_trace(),
                "selection_full_mode_energy": (
                    selection_banks[label].full_mode_energy().tolist()
                ),
                "evaluation_full_mode_energy": (
                    evaluation_banks[label].full_mode_energy().tolist()
                ),
                "selection_diagonal_mode_energy": (
                    selection_banks[label].diagonal_mode_energy().tolist()
                ),
                "evaluation_diagonal_mode_energy": (
                    evaluation_banks[label].diagonal_mode_energy().tolist()
                ),
            }
        )
    candidate_by_label = {row["label"]: row for row in candidate_rows}

    total_fisher_label = max(
        candidate_labels,
        key=lambda label: selection_banks[label].total_trace(),
    )
    coverage_label = max(candidate_labels, key=lambda label: candidate_by_label[label]["coverage"])
    parallax_label = max(
        candidate_labels, key=lambda label: candidate_by_label[label]["parallax_score"]
    )
    noise_std = float(config["recovery"]["noise_std"])
    calibration_rows = []
    mode_rows = []
    mode_aware_labels = []
    base_selection_full = selection_banks["base"].full_mode_energy()
    base_evaluation_full = evaluation_banks["base"].full_mode_energy()
    base_selection_diagonal = selection_banks["base"].diagonal_mode_energy()
    base_evaluation_diagonal = evaluation_banks["base"].diagonal_mode_energy()

    for mode_index, mode in enumerate(modes):
        mode_aware_label = max(
            candidate_labels,
            key=lambda label: float(
                selection_banks[label].full_mode_energy()[mode_index].item()
            ),
        )
        diagonal_label = max(
            candidate_labels,
            key=lambda label: float(
                selection_banks[label].diagonal_mode_energy()[mode_index].item()
            ),
        )
        mode_aware_labels.append(mode_aware_label)
        selected_views = {
            "mode_aware": mode_aware_label,
            "diagonal_fisher": diagonal_label,
            "total_fisher": total_fisher_label,
            "coverage": coverage_label,
            "parallax": parallax_label,
        }
        recovery_by_view = {}
        for label in candidate_labels:
            recovery = _recovery_row(
                evaluation_banks["base"],
                evaluation_banks[label],
                mode_index,
                amplitudes[mode_index],
                noise_std,
            )
            recovery_by_view[label] = recovery
            calibration_rows.append(
                {"mode": mode.label, "candidate_view": label, **recovery}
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
                "calibration_amplitude": amplitudes[mode_index],
                "base_mode_energy": float(
                    0.5
                    * (
                        base_selection_full[mode_index].item()
                        + base_evaluation_full[mode_index].item()
                    )
                ),
                "base_diagonal_energy": float(
                    0.5
                    * (
                        base_selection_diagonal[mode_index].item()
                        + base_evaluation_diagonal[mode_index].item()
                    )
                ),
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
    base_energies = [row["base_mode_energy"] for row in mode_rows]
    directional_ratio = max(base_energies) / max(min(base_energies), 1e-30)
    coverage_values = torch.tensor(
        [row["coverage"] for row in candidate_rows], dtype=torch.float64
    )
    coverage_cv = float(
        (
            coverage_values.std(unbiased=False)
            / coverage_values.mean().abs().clamp_min(1e-30)
        ).item()
    )
    unique_mode_aware_views = len(set(mode_aware_labels))

    absolute_relative_biases = torch.tensor(
        [row["absolute_relative_bias"] for row in calibration_rows], dtype=torch.float64
    )
    calibration_cosines = torch.tensor(
        [row["estimated_derivative_secant_cosine"] for row in calibration_rows],
        dtype=torch.float64,
    )
    calibration = {
        "row_count": len(calibration_rows),
        "median_absolute_relative_bias": _quantile(absolute_relative_biases, 0.50),
        "p90_absolute_relative_bias": _quantile(absolute_relative_biases, 0.90),
        "median_estimated_derivative_secant_cosine": _quantile(
            calibration_cosines, 0.50
        ),
    }
    order_valid_fraction = sum(bool(row["valid"]) for row in order_rows) / len(order_rows)
    aggregate = _aggregate_recovery(mode_rows)
    scalar_methods = ("total_fisher", "coverage", "parallax")
    best_scalar_method = min(
        scalar_methods, key=lambda method: aggregate[method]["mean_normalized_rmse"]
    )
    best_scalar_rmse = aggregate[best_scalar_method]["mean_normalized_rmse"]
    mode_aware_rmse = aggregate["mode_aware"]["mean_normalized_rmse"]
    rmse_improvement = (best_scalar_rmse - mode_aware_rmse) / max(best_scalar_rmse, 1e-30)
    base_alpha_mean = float(base_renders["base"].alpha.mean().item())

    estimator_converged = (
        convergence["prefix_p95_relative_difference"]
        <= float(gates_config["estimator_prefix_p95_relative_max"])
        and convergence["relative_standard_error_p95"]
        <= float(gates_config["estimator_rse_p95_max"])
        and convergence["independent_bank_median_relative_difference"]
        <= float(gates_config["independent_bank_median_relative_max"])
        and selection_agreement >= float(gates_config["selection_agreement_min"])
    )
    calibration_valid = (
        calibration["median_absolute_relative_bias"]
        <= float(gates_config["calibration_median_absolute_relative_bias_max"])
        and calibration["p90_absolute_relative_bias"]
        <= float(gates_config["calibration_p90_absolute_relative_bias_max"])
        and calibration["median_estimated_derivative_secant_cosine"]
        >= float(gates_config["calibration_median_cosine_min"])
    )
    gates = {
        "renderer_is_nonblank": 0.001 < base_alpha_mean < 0.9999,
        "vjp_estimator_is_converged": estimator_converged,
        "overlap_order_margin_is_valid": order_valid_fraction
        >= float(gates_config["order_valid_mode_fraction_min"]),
        "noise_free_calibration_is_valid": calibration_valid,
        "base_directional_energy_ratio_is_large": directional_ratio
        >= float(gates_config["directional_ratio_min"]),
        "matched_diagonal_pair_exists": len(matched_pairs)
        >= int(gates_config["matched_pair_count_min"]),
        "candidate_coverage_is_comparable": coverage_cv
        <= float(gates_config["candidate_coverage_cv_max"]),
        "mode_aware_selector_is_mode_specific": unique_mode_aware_views
        >= int(gates_config["selector_unique_views_min"]),
        "mode_aware_nbv_beats_best_scalar": rmse_improvement
        >= float(gates_config["mode_aware_rmse_improvement_min"]),
    }
    measurement_gate_names = (
        "renderer_is_nonblank",
        "vjp_estimator_is_converged",
        "overlap_order_margin_is_valid",
        "noise_free_calibration_is_valid",
        "candidate_coverage_is_comparable",
    )
    if all(gates.values()):
        status = "pass"
    elif not all(gates[name] for name in measurement_gate_names):
        status = "fail_measurement_contract"
    else:
        status = "fail_scientific_hypothesis"

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime_seconds = time.perf_counter() - started
    return {
        "experiment": "e3_v2_same_jacobian_vjp_only",
        "status": status,
        "claim_under_test": (
            "Shared VJP sketches preserve coherent cross-Gaussian mode information "
            "discarded by diagonal and scalar summaries and improve targeted view selection."
        ),
        "environment": {
            "device": str(device),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(device),
            "gsplat": _package_version("gsplat"),
            "git_revision": _git_revision(root),
            "git_clean_at_run_start": git_clean_at_start,
        },
        "config_path": str(config_path.relative_to(root)),
        "config_sha256": _sha256(config_path),
        "configuration": config,
        "runtime_seconds": runtime_seconds,
        "estimator_contract": {
            "derivative_method": "reverse_mode_vjp_only",
            "finite_difference_used": False,
            "full_and_diagonal_share_each_gradient_sketch": True,
            "all_modes_scored_per_vjp": True,
            "selection_and_evaluation_banks_are_independent": True,
        },
        "convergence": convergence,
        "order_margin": {
            "total_overlap_pairs_across_cameras": order_bank.total_overlap_pairs,
            "valid_mode_fraction": order_valid_fraction,
            "modes": order_rows,
        },
        "calibration": {**calibration, "rows": calibration_rows},
        "sketch_banks": {
            label: {
                "selection": _bank_result(selection_banks[label], prefixes),
                "evaluation": _bank_result(evaluation_banks[label], prefixes),
            }
            for label in camera_sets
        },
        "diagnostics": {
            "gaussian_count": int(scene.means.shape[0]),
            "mode_count": len(modes),
            "base_alpha_mean": base_alpha_mean,
            "base_directional_energy_ratio": directional_ratio,
            "matched_pair_count": len(matched_pairs),
            "matched_pairs": matched_pairs,
            "candidate_coverage_cv": coverage_cv,
            "unique_mode_aware_view_count": unique_mode_aware_views,
            "mode_aware_view_labels": mode_aware_labels,
        },
        "candidate_views": candidate_rows,
        "modes": mode_rows,
        "aggregate_recovery": aggregate,
        "comparison": {
            "best_scalar_method": best_scalar_method,
            "best_scalar_mean_normalized_rmse": best_scalar_rmse,
            "mode_aware_mean_normalized_rmse": mode_aware_rmse,
            "mode_aware_relative_improvement": rmse_improvement,
        },
        "gates": gates,
        "e3_v2_pass": all(gates.values()),
        "terminal_rule": (
            "E3 v1 remains Fail. E3 v2 is the only terminal rerun; no E4, training, "
            "threshold movement, or post-result scene/camera search is authorized."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/e3_v2_vjp.json"))
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/e3_v2_vjp")
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Output directory {args.output} is not empty; E3 v2 is single-run only")
    if not torch.cuda.is_available():
        raise SystemExit("E3 v2 requires the official gsplat CUDA backend")
    device = torch.device(args.device)
    result = run(_load_json(args.config), args.config.resolve(), args.output, device)
    result_path = args.output / "result.json"
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": result["status"], "gates": result["gates"]}, indent=2))
    print(f"Full result: {result_path}")


if __name__ == "__main__":
    main()
