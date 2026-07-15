#!/usr/bin/env python3
"""E2: coherent deformation modes versus Bayes' Rays-style diagonals.

The renderer and scene come from E1. Here the parameters are a two-component
spatial deformation field D(x), matching the coordinate perturbation used by
Bayes' Rays. The experiment tests whether diagonal marginal uncertainty can
represent coherent cross-grid null modes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import e1_alpha_renderer_jacobian as e1


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FD_EPSILON = 1e-5
PROBE_ANGLES_DEG = e1.PROBE_ANGLES_DEG
TARGET_ANGLE_DEG = 90.0

def ray_points(view_normal_deg: float) -> list[np.ndarray]:
    theta = math.radians(view_normal_deg)
    normal = np.asarray([math.cos(theta), math.sin(theta)])
    direction = np.asarray([-math.sin(theta), math.cos(theta)])
    detector_offsets = np.linspace(-0.69, 0.69, e1.N_RAYS)
    t_values = np.linspace(-0.72, 0.72, e1.N_SAMPLES)
    return [
        offset * normal[None, :] + t_values[:, None] * direction[None, :]
        for offset in detector_offsets
    ]


def render_deformed_view(dx: np.ndarray, dy: np.ndarray, view_normal_deg: float) -> np.ndarray:
    dt = 1.44 / (e1.N_SAMPLES - 1)
    pixels = []
    for points in ray_points(view_normal_deg):
        ids, weights, _ = e1.bilinear_stencil(points[:, 0], points[:, 1])
        sampled_dx = e1.sample_grid(dx, ids, weights)
        sampled_dy = e1.sample_grid(dy, ids, weights)
        shifted_ids, shifted_weights, _ = e1.bilinear_stencil(
            points[:, 0] + sampled_dx, points[:, 1] + sampled_dy
        )
        sigma_samples = e1.sample_grid(e1.BASE_SIGMA, shifted_ids, shifted_weights)
        color_samples = e1.sample_grid(e1.BASE_COLOR, shifted_ids, shifted_weights)
        optical_steps = sigma_samples * dt
        trans_before = np.exp(-np.concatenate(([0.0], np.cumsum(optical_steps[:-1]))))
        alpha = 1.0 - np.exp(-optical_steps)
        pixels.append(float(np.sum(trans_before * alpha * color_samples)))
    return np.asarray(pixels)


def render_deformed_views(dx: np.ndarray, dy: np.ndarray, angles: list[float] | np.ndarray) -> np.ndarray:
    return np.concatenate([render_deformed_view(dx, dy, float(angle)) for angle in angles])


def bilinear_gradient(field: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = (points[:, 0] + 0.5) * (e1.N - 1)
    gy = (points[:, 1] + 0.5) * (e1.N - 1)
    valid = (gx >= 0.0) & (gx <= e1.N - 1) & (gy >= 0.0) & (gy <= e1.N - 1)
    gx_clip = np.clip(gx, 0.0, e1.N - 1 - 1e-12)
    gy_clip = np.clip(gy, 0.0, e1.N - 1 - 1e-12)
    x0 = np.floor(gx_clip).astype(int)
    y0 = np.floor(gy_clip).astype(int)
    x1 = np.minimum(x0 + 1, e1.N - 1)
    y1 = np.minimum(y0 + 1, e1.N - 1)
    wx = gx_clip - x0
    wy = gy_clip - y0
    f00, f10 = field[y0, x0], field[y0, x1]
    f01, f11 = field[y1, x0], field[y1, x1]
    grad_x = (e1.N - 1) * ((1.0 - wy) * (f10 - f00) + wy * (f11 - f01))
    grad_y = (e1.N - 1) * ((1.0 - wx) * (f01 - f00) + wx * (f11 - f10))
    grad_x[~valid] = 0.0
    grad_y[~valid] = 0.0
    return grad_x, grad_y


def deformation_jacobian_view(view_normal_deg: float) -> np.ndarray:
    rows = []
    for points, (ids, weights, dt) in zip(ray_points(view_normal_deg), e1.geometry(view_normal_deg)):
        sigma_samples = e1.sample_grid(e1.BASE_SIGMA, ids, weights)
        color_samples = e1.sample_grid(e1.BASE_COLOR, ids, weights)
        sigma_grad_x, sigma_grad_y = bilinear_gradient(e1.BASE_SIGMA, points)
        color_grad_x, color_grad_y = bilinear_gradient(e1.BASE_COLOR, points)

        optical_steps = sigma_samples * dt
        trans_before = np.exp(-np.concatenate(([0.0], np.cumsum(optical_steps[:-1]))))
        alpha = 1.0 - np.exp(-optical_steps)
        contribution = trans_before * alpha * color_samples
        suffix_after = np.cumsum(contribution[::-1])[::-1] - contribution
        trans_after_step = trans_before * np.exp(-optical_steps)

        density_sensitivity = dt * (trans_after_step * color_samples - suffix_after)
        color_sensitivity = trans_before * alpha
        sample_dx_sensitivity = density_sensitivity * sigma_grad_x + color_sensitivity * color_grad_x
        sample_dy_sensitivity = density_sensitivity * sigma_grad_y + color_sensitivity * color_grad_y

        row_x = np.zeros(e1.N * e1.N, dtype=float)
        row_y = np.zeros(e1.N * e1.N, dtype=float)
        np.add.at(row_x, ids.reshape(-1), (sample_dx_sensitivity[:, None] * weights).reshape(-1))
        np.add.at(row_y, ids.reshape(-1), (sample_dy_sensitivity[:, None] * weights).reshape(-1))
        rows.append(np.concatenate([row_x, row_y]))
    return np.stack(rows)


J_CACHE: dict[float, np.ndarray] = {}


def deformation_jacobian(angles: list[float] | np.ndarray) -> np.ndarray:
    blocks = []
    for angle in angles:
        key = float(angle)
        if key not in J_CACHE:
            J_CACHE[key] = deformation_jacobian_view(key)
        blocks.append(J_CACHE[key])
    return np.concatenate(blocks, axis=0)


def vector_probe(angle_deg: float) -> np.ndarray:
    scalar = e1.gabor_probe(angle_deg)
    # Fix the displacement axis so only the spatial coherence direction changes.
    return np.concatenate([scalar.reshape(-1), np.zeros(e1.N * e1.N)])


def row_basis(matrix: np.ndarray) -> np.ndarray:
    _, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    threshold = max(matrix.shape) * np.finfo(float).eps * singular_values[0]
    return vt[singular_values > threshold]


def recoverable_fraction(probe: np.ndarray, basis: np.ndarray) -> float:
    return float(np.sum((basis @ probe) ** 2) / np.sum(probe**2))


def cv(values: np.ndarray) -> float:
    return float(values.std() / max(abs(values.mean()), 1e-12))


def main() -> None:
    base_j = deformation_jacobian(e1.BASE_VIEW_NORMALS_DEG)
    probes = [vector_probe(float(angle)) for angle in PROBE_ANGLES_DEG]
    target_index = int(np.argmin(np.abs(PROBE_ANGLES_DEG - TARGET_ANGLE_DEG)))
    target = probes[target_index]
    target_dx = target[: e1.N * e1.N].reshape(e1.N, e1.N)
    target_dy = target[e1.N * e1.N :].reshape(e1.N, e1.N)

    plus = render_deformed_views(
        FD_EPSILON * target_dx, FD_EPSILON * target_dy, e1.BASE_VIEW_NORMALS_DEG
    )
    minus = render_deformed_views(
        -FD_EPSILON * target_dx, -FD_EPSILON * target_dy, e1.BASE_VIEW_NORMALS_DEG
    )
    finite_difference = (plus - minus) / (2.0 * FD_EPSILON)
    analytic = base_j @ target
    derivative_error = float(
        np.linalg.norm(finite_difference - analytic) / max(np.linalg.norm(finite_difference), 1e-12)
    )

    basis = row_basis(base_j)
    full_scores = np.asarray([float(np.linalg.norm(base_j @ probe) ** 2) for probe in probes])
    diagonal_h = np.sum(base_j**2, axis=0)
    diagonal_scores = np.asarray([float(np.sum(diagonal_h * probe**2)) for probe in probes])
    recovery = np.asarray([recoverable_fraction(probe, basis) for probe in probes])
    best_index = int(np.argmax(recovery))
    worst_index = int(np.argmin(recovery))
    recovery_gap = float(recovery[best_index] - recovery[worst_index])

    base_target_recovery = float(recovery[target_index])
    candidates = []
    for candidate in e1.CANDIDATE_VIEWS_DEG:
        candidate_j = deformation_jacobian([float(candidate)])
        augmented_basis = row_basis(np.concatenate([base_j, candidate_j], axis=0))
        target_recovery = recoverable_fraction(target, augmented_basis)
        candidates.append(
            {
                "view_normal_deg": float(candidate),
                "target_recoverable_fraction": target_recovery,
                "target_recovery_gain": target_recovery - base_target_recovery,
                "scalar_fisher_gain": float(np.sum(candidate_j**2)),
            }
        )

    angle_aligned = min(candidates, key=lambda row: abs(row["view_normal_deg"] - TARGET_ANGLE_DEG))
    mode_aware_selected = max(candidates, key=lambda row: row["target_recovery_gain"])
    median_gain = float(np.median([row["target_recovery_gain"] for row in candidates]))
    mode_aware_ratio = float(mode_aware_selected["target_recovery_gain"] / max(median_gain, 1e-12))
    scalar_selected = max(candidates, key=lambda row: row["scalar_fisher_gain"])

    gates = {
        "analytic_deformation_jacobian_matches_fd": derivative_error < 5e-3,
        "coherent_deformation_recovery_gap_gt_0_2": recovery_gap > 0.2,
        "diagonal_deformation_fisher_nearly_orientation_blind": cv(diagonal_scores) < 0.08,
        "mode_aware_view_beats_median_by_3x": mode_aware_ratio > 3.0,
    }

    result = {
        "experiment": "microlocal_observability_e2_deformation_modes",
        "relation_to_prior": (
            "Uses the coordinate-deformation parameterization of Bayes' Rays, but tests coherent "
            "cross-grid modes that its diagonal marginal covariance discards."
        ),
        "derivative_check": {"epsilon": FD_EPSILON, "relative_error": derivative_error},
        "directional_test": {
            "best_angle_deg": float(PROBE_ANGLES_DEG[best_index]),
            "worst_angle_deg": float(PROBE_ANGLES_DEG[worst_index]),
            "best_recoverable_fraction": float(recovery[best_index]),
            "worst_recoverable_fraction": float(recovery[worst_index]),
            "recovery_gap": recovery_gap,
            "diagonal_score_cv": cv(diagonal_scores),
            "full_fisher_normalized_by_angle": (full_scores / full_scores.max()).tolist(),
            "diagonal_fisher_normalized_by_angle": (diagonal_scores / diagonal_scores.max()).tolist(),
            "recoverable_fraction_by_angle": recovery.tolist(),
        },
        "next_view_test": {
            "base_target_recoverable_fraction": base_target_recovery,
            "angle_aligned_view": angle_aligned,
            "mode_aware_selected_view": mode_aware_selected,
            "median_candidate_recovery_gain": median_gain,
            "mode_aware_to_median_gain_ratio": mode_aware_ratio,
            "scalar_fisher_selected_view": scalar_selected,
            "candidates": candidates,
        },
        "gates": gates,
        "e2_pass": all(gates.values()),
        "scope": (
            "Two-dimensional smooth-field renderer. This is a controlled falsification test, "
            "not yet evidence on a trained NeRF or 3DGS scene."
        ),
    }
    (RESULTS / "e2_deformation_modes.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
