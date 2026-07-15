#!/usr/bin/env python3
"""E0: diagonal Fisher versus phase-space observability.

The forward model is a limited-angle Fourier-slice surrogate for a linearized
weighted ray transform. Every probe has the same spatial support and norm; only
its local oscillation direction changes. The experiment asks whether a scalar
per-location Fisher approximation can distinguish modes that the camera set can
and cannot stably observe.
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

N = 192
CARRIER_CYCLES = 20.0
WINDOW_SIGMA = 0.16
VIEW_HALF_WIDTH_DEG = 7.5
BASE_VIEW_NORMALS_DEG = [0.0]
PROBE_ANGLES_DEG = np.arange(0.0, 180.0, 5.0)
CANDIDATE_VIEWS_DEG = np.arange(20.0, 165.0, 5.0)
TARGET_ANGLE_DEG = 90.0


def angular_distance_180(a: np.ndarray, b: float) -> np.ndarray:
    """Smallest unoriented angular distance in degrees."""
    return np.abs((a - b + 90.0) % 180.0 - 90.0)


def frequency_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    freq = np.fft.fftshift(np.fft.fftfreq(N))
    fx, fy = np.meshgrid(freq, freq, indexing="xy")
    radius = np.hypot(fx, fy)
    angle = np.degrees(np.arctan2(fy, fx)) % 180.0
    return fx, fy, radius, angle


FX, FY, RADIUS, FREQ_ANGLE = frequency_grid()


def acquisition_mask(view_normals_deg: list[float] | np.ndarray) -> np.ndarray:
    mask = np.zeros((N, N), dtype=bool)
    for angle in view_normals_deg:
        mask |= angular_distance_180(FREQ_ANGLE, float(angle)) <= VIEW_HALF_WIDTH_DEG
    mask[RADIUS == 0.0] = True
    return mask


def gabor_probe(angle_deg: float) -> np.ndarray:
    coord = (np.arange(N) - (N - 1) / 2.0) / N
    x, y = np.meshgrid(coord, coord, indexing="xy")
    theta = math.radians(angle_deg)
    envelope = np.exp(-(x * x + y * y) / (2.0 * WINDOW_SIGMA**2))
    carrier = np.cos(2.0 * math.pi * CARRIER_CYCLES * (x * math.cos(theta) + y * math.sin(theta)))
    probe = envelope * carrier
    probe -= probe.mean()
    return probe / np.linalg.norm(probe)


def reconstruct(probe: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    spectrum = np.fft.fftshift(np.fft.fft2(probe, norm="ortho"))
    observed_spectrum = mask * spectrum
    reconstruction = np.fft.ifft2(np.fft.ifftshift(observed_spectrum), norm="ortho").real
    observed_energy = float(np.sum(np.abs(observed_spectrum) ** 2))
    total_energy = float(np.sum(np.abs(spectrum) ** 2))
    score = observed_energy / total_energy
    relative_mse = float(np.sum((probe - reconstruction) ** 2) / np.sum(probe**2))
    return reconstruction, score, relative_mse


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    del unique
    for group, count in enumerate(counts):
        if count > 1:
            idx = np.flatnonzero(inverse == group)
            ranks[idx] = ranks[idx].mean()
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def normalize_panel(array: np.ndarray, bound: float, size: int = 230) -> Image.Image:
    bound = max(bound, 1e-12)
    normalized = np.clip(0.5 + 0.5 * array / bound, 0.0, 1.0)
    rgb = np.empty((*normalized.shape, 3), dtype=np.uint8)
    rgb[..., 0] = np.where(normalized >= 0.5, 255, (normalized * 2.0 * 255)).astype(np.uint8)
    rgb[..., 1] = np.where(normalized >= 0.5, (2.0 - 2.0 * normalized) * 255, normalized * 2.0 * 255).astype(np.uint8)
    rgb[..., 2] = np.where(normalized >= 0.5, (2.0 - 2.0 * normalized) * 255, 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((size, size), Image.Resampling.LANCZOS)


def render_plot(
    angles: np.ndarray,
    observability: np.ndarray,
    errors: np.ndarray,
    observed_probe: np.ndarray,
    observed_reconstruction: np.ndarray,
    invisible_probe: np.ndarray,
    invisible_reconstruction: np.ndarray,
    result: dict,
) -> None:
    width, height = 1120, 760
    canvas = Image.new("RGB", (width, height), "#f7f8fa")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    panels = [
        (observed_probe, "Observed mode: ground truth"),
        (observed_reconstruction, "Observed mode: reconstruction"),
        (invisible_probe, "Invisible mode: ground truth"),
        (invisible_reconstruction, "Invisible mode: reconstruction"),
    ]
    shared_bound = max(float(np.max(np.abs(array))) for array, _ in panels)
    for index, (array, label) in enumerate(panels):
        x = 30 + index * 270
        canvas.paste(normalize_panel(array, shared_bound), (x, 45))
        draw.text((x, 285), label, fill="#111827", font=font)

    left, top, right, bottom = 80, 370, 1040, 680
    draw.rectangle((left, top, right, bottom), outline="#9ca3af", width=1)
    for fraction in np.linspace(0.0, 1.0, 6):
        y = bottom - fraction * (bottom - top)
        draw.line((left, y, right, y), fill="#e5e7eb", width=1)
        draw.text((40, y - 5), f"{fraction:.1f}", fill="#4b5563", font=font)

    def points(values: np.ndarray) -> list[tuple[float, float]]:
        return [
            (
                left + float(angle) / 175.0 * (right - left),
                bottom - float(value) * (bottom - top),
            )
            for angle, value in zip(angles, values)
        ]

    draw.line(points(observability), fill="#136f63", width=3)
    draw.line(points(errors), fill="#c2410c", width=3)
    draw.text((80, 335), "Phase-space observability", fill="#136f63", font=font)
    draw.text((280, 335), "Relative reconstruction error", fill="#c2410c", font=font)
    for angle in range(0, 180, 30):
        x = left + angle / 175.0 * (right - left)
        draw.text((x - 8, bottom + 10), f"{angle} deg", fill="#4b5563", font=font)

    footer = (
        f"Diagonal Fisher spread: {result['diagonal_fisher']['relative_spread']:.2e}    "
        f"best-worst observability gap: {result['directional_test']['gap']:.3f}    "
        f"Spearman(score, 1-error): {result['directional_test']['spearman_score_vs_recovery']:.6f}"
    )
    draw.text((80, 720), footer, fill="#111827", font=font)
    canvas.save(RESULTS / "e0_phase_observability.png")


def main() -> None:
    base_mask = acquisition_mask(BASE_VIEW_NORMALS_DEG)

    # For a partial unitary Fourier operator A = M F, diag(A* A) is exactly
    # the sampled-frequency fraction at every spatial location.
    diagonal_fisher = np.full(N * N, float(base_mask.mean()))
    diagonal_relative_spread = float(np.ptp(diagonal_fisher) / diagonal_fisher.mean())

    probes = [gabor_probe(float(angle)) for angle in PROBE_ANGLES_DEG]
    reconstructions: list[np.ndarray] = []
    scores: list[float] = []
    errors: list[float] = []
    for probe in probes:
        reconstruction, score, error = reconstruct(probe, base_mask)
        reconstructions.append(reconstruction)
        scores.append(score)
        errors.append(error)

    scores_array = np.asarray(scores)
    errors_array = np.asarray(errors)
    best_index = int(np.argmax(scores_array))
    worst_index = int(np.argmin(scores_array))
    gap = float(scores_array[best_index] - scores_array[worst_index])
    score_error_identity = float(np.max(np.abs(scores_array + errors_array - 1.0)))
    correlation = spearman(scores_array, 1.0 - errors_array)

    target_index = int(np.argmin(np.abs(PROBE_ANGLES_DEG - TARGET_ANGLE_DEG)))
    target_probe = probes[target_index]
    base_target_error = float(errors_array[target_index])
    candidate_rows = []
    for candidate in CANDIDATE_VIEWS_DEG:
        augmented_mask = acquisition_mask(BASE_VIEW_NORMALS_DEG + [float(candidate)])
        _, candidate_score, candidate_error = reconstruct(target_probe, augmented_mask)
        candidate_rows.append(
            {
                "view_normal_deg": float(candidate),
                "target_observability": candidate_score,
                "target_relative_mse": candidate_error,
                "target_error_reduction": base_target_error - candidate_error,
                "diagonal_fisher_gain": float(augmented_mask.mean() - base_mask.mean()),
            }
        )

    targeted_row = min(candidate_rows, key=lambda row: abs(row["view_normal_deg"] - TARGET_ANGLE_DEG))
    reductions = np.asarray([row["target_error_reduction"] for row in candidate_rows])
    median_reduction = float(np.median(reductions))
    targeted_advantage = float(targeted_row["target_error_reduction"] / max(median_reduction, 1e-12))
    fisher_gains = np.asarray([row["diagonal_fisher_gain"] for row in candidate_rows])
    fisher_gain_cv = float(fisher_gains.std() / fisher_gains.mean())
    fisher_selected_row = candidate_rows[int(np.argmax(fisher_gains))]
    fisher_selected_to_targeted_reduction_ratio = float(
        fisher_selected_row["target_error_reduction"]
        / max(targeted_row["target_error_reduction"], 1e-12)
    )

    gates = {
        "diagonal_fisher_is_spatially_constant": diagonal_relative_spread < 1e-12,
        "directional_observability_gap_gt_0_8": gap > 0.8,
        "observability_predicts_recovery": correlation > 0.99 and score_error_identity < 1e-10,
        "targeted_view_beats_median_by_5x": targeted_advantage > 5.0,
        "scalar_fisher_selection_misses_target_mode": fisher_selected_to_targeted_reduction_ratio < 1e-4,
    }

    result = {
        "experiment": "microlocal_observability_e0",
        "forward_model": "limited-angle Fourier-slice surrogate A = M F",
        "interpretation": {
            "diagonal_fisher": "diag(A* A), one scalar per spatial parameter",
            "phase_observability": "Rayleigh quotient <phi_(x,xi), A* A phi_(x,xi)>",
            "scope": "linearized weighted-ray model; not yet a nonlinear NeRF/3DGS validation",
        },
        "configuration": {
            "grid_size": N,
            "carrier_cycles": CARRIER_CYCLES,
            "window_sigma": WINDOW_SIGMA,
            "view_half_width_deg": VIEW_HALF_WIDTH_DEG,
            "base_view_normals_deg": BASE_VIEW_NORMALS_DEG,
            "probe_angles_deg": PROBE_ANGLES_DEG.tolist(),
            "target_angle_deg": TARGET_ANGLE_DEG,
        },
        "diagonal_fisher": {
            "value": float(diagonal_fisher[0]),
            "relative_spread": diagonal_relative_spread,
        },
        "directional_test": {
            "best_angle_deg": float(PROBE_ANGLES_DEG[best_index]),
            "best_observability": float(scores_array[best_index]),
            "worst_angle_deg": float(PROBE_ANGLES_DEG[worst_index]),
            "worst_observability": float(scores_array[worst_index]),
            "gap": gap,
            "spearman_score_vs_recovery": correlation,
            "max_parseval_identity_error": score_error_identity,
            "observability_by_angle": scores_array.tolist(),
            "relative_mse_by_angle": errors_array.tolist(),
        },
        "next_view_test": {
            "base_target_relative_mse": base_target_error,
            "targeted_view": targeted_row,
            "median_candidate_error_reduction": median_reduction,
            "targeted_to_median_reduction_ratio": targeted_advantage,
            "diagonal_fisher_gain_coefficient_of_variation": fisher_gain_cv,
            "diagonal_fisher_selected_view": fisher_selected_row,
            "fisher_selected_to_targeted_reduction_ratio": fisher_selected_to_targeted_reduction_ratio,
            "candidates": candidate_rows,
        },
        "gates": gates,
        "e0_pass": all(gates.values()),
        "research_decision": (
            "Proceed only to a renderer-Jacobian E1; E0 validates the mathematical distinction, "
            "not the full radiance-field application."
        ),
    }

    (RESULTS / "e0_phase_observability.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    render_plot(
        PROBE_ANGLES_DEG,
        scores_array,
        errors_array,
        probes[best_index],
        reconstructions[best_index],
        probes[worst_index],
        reconstructions[worst_index],
        result,
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
