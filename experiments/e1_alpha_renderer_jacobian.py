#!/usr/bin/env python3
"""E1: phase-space observability in a nonlinear alpha-compositing renderer.

This is a two-dimensional analogue of NeRF volume rendering. It constructs the
analytic Jacobian of rendered pixels with respect to a density grid, verifies it
against finite differences, and compares full directional quadratic forms with
diagonal Fisher approximations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

N = 40
N_RAYS = 60
N_SAMPLES = 120
BASE_VIEW_NORMALS_DEG = [0.0, 8.0]
PROBE_ANGLES_DEG = np.arange(0.0, 180.0, 10.0)
CANDIDATE_VIEWS_DEG = np.arange(20.0, 170.0, 10.0)
TARGET_ANGLE_DEG = 90.0
FD_EPSILON = 1e-4


def scene_fields() -> tuple[np.ndarray, np.ndarray]:
    coord = np.linspace(-0.5, 0.5, N)
    x, y = np.meshgrid(coord, coord, indexing="xy")
    sigma = (
        0.22
        + 1.8 * np.exp(-((x + 0.16) / 0.15) ** 2 - ((y - 0.02) / 0.27) ** 2)
        + 1.3 * np.exp(-((x - 0.19) / 0.22) ** 2 - ((y + 0.13) / 0.14) ** 2)
    )
    color = np.clip(
        0.48 + 0.16 * x - 0.13 * y + 0.12 * np.sin(2.0 * math.pi * (x + 0.25 * y)),
        0.05,
        0.95,
    )
    return sigma, color


BASE_SIGMA, BASE_COLOR = scene_fields()


def gabor_probe(angle_deg: float) -> np.ndarray:
    coord = np.linspace(-0.5, 0.5, N)
    x, y = np.meshgrid(coord, coord, indexing="xy")
    theta = math.radians(angle_deg)
    envelope = np.exp(-((x / 0.18) ** 2 + (y / 0.18) ** 2) / 2.0)
    carrier = np.cos(2.0 * math.pi * 8.0 * (x * math.cos(theta) + y * math.sin(theta)))
    probe = envelope * carrier
    probe -= probe.mean()
    return probe / np.linalg.norm(probe)


def bilinear_stencil(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = (x + 0.5) * (N - 1)
    gy = (y + 0.5) * (N - 1)
    valid = (gx >= 0.0) & (gx <= N - 1) & (gy >= 0.0) & (gy <= N - 1)
    gx_clip = np.clip(gx, 0.0, N - 1 - 1e-12)
    gy_clip = np.clip(gy, 0.0, N - 1 - 1e-12)
    x0 = np.floor(gx_clip).astype(int)
    y0 = np.floor(gy_clip).astype(int)
    x1 = np.minimum(x0 + 1, N - 1)
    y1 = np.minimum(y0 + 1, N - 1)
    wx = gx_clip - x0
    wy = gy_clip - y0
    ids = np.stack(
        [y0 * N + x0, y0 * N + x1, y1 * N + x0, y1 * N + x1], axis=1
    )
    weights = np.stack(
        [(1.0 - wx) * (1.0 - wy), wx * (1.0 - wy), (1.0 - wx) * wy, wx * wy],
        axis=1,
    )
    weights[~valid] = 0.0
    return ids, weights, valid


def sample_grid(field: np.ndarray, ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.sum(field.reshape(-1)[ids] * weights, axis=1)


def ray_geometry(view_normal_deg: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
    theta = math.radians(view_normal_deg)
    normal = np.asarray([math.cos(theta), math.sin(theta)])
    direction = np.asarray([-math.sin(theta), math.cos(theta)])
    detector_offsets = np.linspace(-0.69, 0.69, N_RAYS)
    t_values = np.linspace(-0.72, 0.72, N_SAMPLES)
    dt = float(t_values[1] - t_values[0])
    rays = []
    for offset in detector_offsets:
        points = offset * normal[None, :] + t_values[:, None] * direction[None, :]
        ids, weights, _ = bilinear_stencil(points[:, 0], points[:, 1])
        rays.append((ids, weights, dt))
    return rays


GEOMETRY_CACHE: dict[float, list[tuple[np.ndarray, np.ndarray, float]]] = {}


def geometry(view_normal_deg: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
    key = float(view_normal_deg)
    if key not in GEOMETRY_CACHE:
        GEOMETRY_CACHE[key] = ray_geometry(key)
    return GEOMETRY_CACHE[key]


def render_view(sigma: np.ndarray, view_normal_deg: float) -> np.ndarray:
    pixels = []
    for ids, weights, dt in geometry(view_normal_deg):
        sigma_samples = sample_grid(sigma, ids, weights)
        color_samples = sample_grid(BASE_COLOR, ids, weights)
        optical_steps = sigma_samples * dt
        trans_before = np.exp(-np.concatenate(([0.0], np.cumsum(optical_steps[:-1]))))
        alpha = 1.0 - np.exp(-optical_steps)
        pixels.append(float(np.sum(trans_before * alpha * color_samples)))
    return np.asarray(pixels)


def render_views(sigma: np.ndarray, view_normals_deg: list[float] | np.ndarray) -> np.ndarray:
    return np.concatenate([render_view(sigma, float(angle)) for angle in view_normals_deg])


def jacobian_view(view_normal_deg: float) -> np.ndarray:
    rows = []
    for ids, weights, dt in geometry(view_normal_deg):
        sigma_samples = sample_grid(BASE_SIGMA, ids, weights)
        color_samples = sample_grid(BASE_COLOR, ids, weights)
        optical_steps = sigma_samples * dt
        trans_before = np.exp(-np.concatenate(([0.0], np.cumsum(optical_steps[:-1]))))
        alpha = 1.0 - np.exp(-optical_steps)
        contribution = trans_before * alpha * color_samples
        suffix_after = np.cumsum(contribution[::-1])[::-1] - contribution
        trans_after_step = trans_before * np.exp(-optical_steps)
        derivative_per_sample = dt * (trans_after_step * color_samples - suffix_after)
        row = np.zeros(N * N, dtype=float)
        np.add.at(row, ids.reshape(-1), (derivative_per_sample[:, None] * weights).reshape(-1))
        rows.append(row)
    return np.stack(rows)


JACOBIAN_CACHE: dict[float, np.ndarray] = {}


def jacobian(view_normals_deg: list[float] | np.ndarray) -> np.ndarray:
    blocks = []
    for angle in view_normals_deg:
        key = float(angle)
        if key not in JACOBIAN_CACHE:
            JACOBIAN_CACHE[key] = jacobian_view(key)
        blocks.append(JACOBIAN_CACHE[key])
    return np.concatenate(blocks, axis=0)


def row_space_basis(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    threshold = max(matrix.shape) * np.finfo(float).eps * singular_values[0]
    rank = int(np.sum(singular_values > threshold))
    return vt[:rank], singular_values[:rank]


def recoverable_fraction(probe: np.ndarray, basis: np.ndarray) -> float:
    coefficients = basis @ probe.reshape(-1)
    return float(np.sum(coefficients**2))


def coefficient_of_variation(values: np.ndarray) -> float:
    return float(values.std() / max(abs(values.mean()), 1e-12))


def normalize_panel(array: np.ndarray, bound: float, size: int = 220) -> Image.Image:
    normalized = np.clip(0.5 + 0.5 * array / max(bound, 1e-12), 0.0, 1.0)
    rgb = np.empty((*normalized.shape, 3), dtype=np.uint8)
    rgb[..., 0] = np.where(normalized >= 0.5, 255, normalized * 2.0 * 255).astype(np.uint8)
    rgb[..., 1] = np.where(normalized >= 0.5, (2.0 - 2.0 * normalized) * 255, normalized * 2.0 * 255).astype(np.uint8)
    rgb[..., 2] = np.where(normalized >= 0.5, (2.0 - 2.0 * normalized) * 255, 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((size, size), Image.Resampling.NEAREST)


def render_plot(
    probes: list[np.ndarray],
    phase_scores: np.ndarray,
    diagonal_scores: np.ndarray,
    recovery: np.ndarray,
    best_index: int,
    worst_index: int,
    result: dict,
) -> None:
    canvas = Image.new("RGB", (1080, 690), "#f7f8fa")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    bound = max(float(np.max(np.abs(probes[best_index]))), float(np.max(np.abs(probes[worst_index]))))
    canvas.paste(normalize_panel(probes[best_index], bound), (70, 35))
    canvas.paste(normalize_panel(probes[worst_index], bound), (330, 35))
    draw.text((70, 265), f"Most recoverable: {PROBE_ANGLES_DEG[best_index]:.0f} deg", fill="#111827", font=font)
    draw.text((330, 265), f"Least recoverable: {PROBE_ANGLES_DEG[worst_index]:.0f} deg", fill="#111827", font=font)
    draw.text((620, 90), "Nonlinear alpha renderer", fill="#111827", font=font)
    draw.text((620, 120), f"Jacobian finite-difference error: {result['derivative_check']['relative_error']:.2e}", fill="#111827", font=font)
    draw.text((620, 150), f"Row-space recovery gap: {result['directional_test']['recovery_gap']:.3f}", fill="#111827", font=font)
    draw.text((620, 180), f"Diagonal Fisher CV: {result['directional_test']['diagonal_score_cv']:.3f}", fill="#111827", font=font)

    left, top, right, bottom = 70, 340, 1010, 630
    draw.rectangle((left, top, right, bottom), outline="#9ca3af", width=1)
    for fraction in np.linspace(0.0, 1.0, 6):
        y = bottom - fraction * (bottom - top)
        draw.line((left, y, right, y), fill="#e5e7eb", width=1)
        draw.text((35, y - 5), f"{fraction:.1f}", fill="#4b5563", font=font)

    def points(values: np.ndarray) -> list[tuple[float, float]]:
        return [
            (
                left + float(angle) / 170.0 * (right - left),
                bottom - float(value) * (bottom - top),
            )
            for angle, value in zip(PROBE_ANGLES_DEG, values)
        ]

    draw.line(points(phase_scores), fill="#136f63", width=3)
    draw.line(points(diagonal_scores), fill="#6b7280", width=3)
    draw.line(points(recovery), fill="#c2410c", width=3)
    draw.text((70, 305), "Full directional Fisher", fill="#136f63", font=font)
    draw.text((255, 305), "Diagonal Fisher", fill="#6b7280", font=font)
    draw.text((390, 305), "Recoverable row-space energy", fill="#c2410c", font=font)
    canvas.save(RESULTS / "e1_alpha_renderer_jacobian.png")


def main() -> None:
    base_jacobian = jacobian(BASE_VIEW_NORMALS_DEG)
    probes = [gabor_probe(float(angle)) for angle in PROBE_ANGLES_DEG]
    target_index = int(np.argmin(np.abs(PROBE_ANGLES_DEG - TARGET_ANGLE_DEG)))

    target_probe = probes[target_index]
    plus = render_views(BASE_SIGMA + FD_EPSILON * target_probe, BASE_VIEW_NORMALS_DEG)
    minus = render_views(BASE_SIGMA - FD_EPSILON * target_probe, BASE_VIEW_NORMALS_DEG)
    finite_difference = (plus - minus) / (2.0 * FD_EPSILON)
    analytic = base_jacobian @ target_probe.reshape(-1)
    derivative_relative_error = float(
        np.linalg.norm(finite_difference - analytic) / max(np.linalg.norm(finite_difference), 1e-12)
    )

    basis, singular_values = row_space_basis(base_jacobian)
    diagonal_hessian = np.sum(base_jacobian**2, axis=0)
    diagonal_projector = np.sum(basis**2, axis=0)

    full_scores = np.asarray(
        [float(np.linalg.norm(base_jacobian @ probe.reshape(-1)) ** 2) for probe in probes]
    )
    diagonal_scores_raw = np.asarray(
        [float(np.sum(diagonal_hessian * probe.reshape(-1) ** 2)) for probe in probes]
    )
    diagonal_projector_scores = np.asarray(
        [float(np.sum(diagonal_projector * probe.reshape(-1) ** 2)) for probe in probes]
    )
    recovery = np.asarray([recoverable_fraction(probe, basis) for probe in probes])

    full_scores_normalized = full_scores / max(float(full_scores.max()), 1e-12)
    diagonal_scores_normalized = diagonal_scores_raw / max(float(diagonal_scores_raw.max()), 1e-12)
    best_index = int(np.argmax(recovery))
    worst_index = int(np.argmin(recovery))
    recovery_gap = float(recovery[best_index] - recovery[worst_index])

    base_target_recovery = float(recovery[target_index])
    candidate_rows = []
    for candidate in CANDIDATE_VIEWS_DEG:
        candidate_jacobian = jacobian([float(candidate)])
        augmented = np.concatenate([base_jacobian, candidate_jacobian], axis=0)
        augmented_basis, _ = row_space_basis(augmented)
        target_recovery = recoverable_fraction(target_probe, augmented_basis)
        candidate_rows.append(
            {
                "view_normal_deg": float(candidate),
                "target_recoverable_fraction": target_recovery,
                "target_recovery_gain": target_recovery - base_target_recovery,
                "scalar_fisher_gain": float(np.sum(candidate_jacobian**2)),
            }
        )

    targeted_row = min(candidate_rows, key=lambda row: abs(row["view_normal_deg"] - TARGET_ANGLE_DEG))
    median_gain = float(np.median([row["target_recovery_gain"] for row in candidate_rows]))
    targeted_to_median = float(targeted_row["target_recovery_gain"] / max(median_gain, 1e-12))
    scalar_selected_row = max(candidate_rows, key=lambda row: row["scalar_fisher_gain"])

    gates = {
        "analytic_jacobian_matches_finite_difference": derivative_relative_error < 1e-5,
        "directional_recovery_gap_gt_0_35": recovery_gap > 0.35,
        "diagonal_fisher_nearly_orientation_blind": coefficient_of_variation(diagonal_scores_raw) < 0.08,
        "targeted_view_beats_median_by_3x": targeted_to_median > 3.0,
    }

    result = {
        "experiment": "microlocal_observability_e1_alpha_renderer",
        "forward_model": "nonlinear alpha compositing; analytic Jacobian with respect to density",
        "configuration": {
            "grid_size": N,
            "rays_per_view": N_RAYS,
            "samples_per_ray": N_SAMPLES,
            "base_view_normals_deg": BASE_VIEW_NORMALS_DEG,
            "probe_angles_deg": PROBE_ANGLES_DEG.tolist(),
            "target_angle_deg": TARGET_ANGLE_DEG,
        },
        "derivative_check": {
            "epsilon": FD_EPSILON,
            "relative_error": derivative_relative_error,
        },
        "jacobian": {
            "shape": list(base_jacobian.shape),
            "numerical_rank": int(len(singular_values)),
            "condition_number_nonzero": float(singular_values[0] / singular_values[-1]),
        },
        "directional_test": {
            "most_recoverable_angle_deg": float(PROBE_ANGLES_DEG[best_index]),
            "least_recoverable_angle_deg": float(PROBE_ANGLES_DEG[worst_index]),
            "best_recoverable_fraction": float(recovery[best_index]),
            "worst_recoverable_fraction": float(recovery[worst_index]),
            "recovery_gap": recovery_gap,
            "diagonal_score_cv": coefficient_of_variation(diagonal_scores_raw),
            "diagonal_projector_score_cv": coefficient_of_variation(diagonal_projector_scores),
            "full_fisher_normalized_by_angle": full_scores_normalized.tolist(),
            "diagonal_fisher_normalized_by_angle": diagonal_scores_normalized.tolist(),
            "recoverable_fraction_by_angle": recovery.tolist(),
        },
        "next_view_test": {
            "base_target_recoverable_fraction": base_target_recovery,
            "targeted_view": targeted_row,
            "median_candidate_recovery_gain": median_gain,
            "targeted_to_median_gain_ratio": targeted_to_median,
            "scalar_fisher_selected_view": scalar_selected_row,
            "candidates": candidate_rows,
        },
        "gates": gates,
        "e1_pass": all(gates.values()),
        "scope": (
            "This validates the distinction for a NeRF-style alpha compositor linearized around a smooth 2D field. "
            "It does not yet establish the principal symbol for perspective 3D rendering, occlusion boundaries, or 3DGS."
        ),
    }

    (RESULTS / "e1_alpha_renderer_jacobian.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    render_plot(
        probes,
        full_scores_normalized,
        diagonal_scores_normalized,
        recovery,
        best_index,
        worst_index,
        result,
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
