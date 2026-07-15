# E3 v1 Failure Diagnostic Results

Date: 2026-07-15

These runs are exploratory diagnostics under the locked protocol in
`docs/e3_v1_failure_diagnostic_protocol.md`. They do not change the formal E3
v1 decision, which remains Fail.

## Summary

| Run | FD epsilon | FD relative difference | Directional ratio | Matched pairs | Mode-aware improvement | Passed gates |
|---|---:|---:|---:|---:|---:|---:|
| v1 | `1e-3` | `1.081725` | `1.277064x` | 0 | `-0.5943%` | 2/6 |
| exact repeat | `1e-3` | `1.081725` | `1.277064x` | 0 | `-0.5943%` | 2/6 |
| smaller step | `5e-4` | `1.163085` | `1.222027x` | 0 | `-0.2107%` | 2/6 |
| larger step | `2e-3` | `0.884596` | `1.380289x` | 0 | `-1.3403%` | 2/6 |

## D0 — repeatability

The unchanged repeat reproduces every full finite-difference diagnostic,
aggregate recovery value, selector, and gate exactly. All preview PNG hashes
are identical. Hutchinson diagonal values drift by roughly `1e-8` relative,
consistent with CUDA reduction ordering, but no selected view or conclusion
changes. The v1 failure is therefore not a partial run or random replay event.

## D1/D2 — epsilon behavior

For the first preregistered mode, the same deterministic energy chain is:

| Epsilon | Directional energy |
|---:|---:|
| `2.5e-4` | `4,904,334.78` |
| `5e-4` | `1,297,628.73` |
| `1e-3` | `386,660.07` |
| `2e-3` | `149,512.15` |

Energy grows rapidly as epsilon shrinks instead of converging to a finite
derivative norm. A larger step improves the pairwise stability statistic but is
still almost nine times above the `0.10` threshold. This is a deterministic
small-step discontinuity/quantization signature in the rasterized forward path,
not stochastic renderer noise.

Changing epsilon does not rescue the scientific gates. Across all three step
sizes the directional ratio stays below `1.4x`, matched-pair count stays zero,
and mode-aware NBV stays worse than the best scalar method. The smaller and v1
steps select `az_p30` for every mode. At `2e-3`, mode-aware selection gains some
view diversity, but recovery still worsens relative to total Fisher.

## Interpretation

There are two separate failures:

1. **Measurement validity:** the centered finite difference used by v1 is not in
   a converged local derivative regime for official gsplat on this panel.
2. **Scientific effect:** within every measured step size, the constructed mode
   bank fails to produce the preregistered directional gap, matched-pair, or NBV
   benefit.

The next diagnostic may locate where the non-convergent energy lives in image
space and identify the finite-amplitude linearity range. It must not be used to
rename any diagnostic epsilon as an E3 v1 pass.

## D3 — renderer component and depth-order decomposition

Identical-input forward renders are bitwise equal for RGB and alpha in all three
base cameras. The instability is therefore deterministic. Aggregating all 12
modes and three cameras gives:

| Epsilon | RGB FD energy | Weighted-alpha FD energy | Alpha fraction | Median pair-order flips | Corr(flips, log RGB energy) |
|---:|---:|---:|---:|---:|---:|
| `2.5e-4` | `4.786e7` | `648.1` | `0.00135%` | 526 | `0.911` |
| `5e-4` | `1.407e7` | `585.2` | `0.00416%` | 686 | `0.968` |
| `1e-3` | `4.747e6` | `544.1` | `0.0115%` | 1,028 | `0.972` |
| `2e-3` | `2.005e6` | `535.3` | `0.0267%` | 1,680 | `0.929` |
| `4e-3` | `9.262e5` | `524.5` | `0.0566%` | 2,958 | `0.898` |
| `8e-3` | `4.157e5` | `515.5` | `0.124%` | 5,440 | `0.795` |

Alpha compositing is nearly stable while RGB energy diverges by more than two
orders of magnitude. At each fixed epsilon, modes/views with more depth-order
flips have much larger RGB energy. The center camera is especially affected:
at `1e-3` it contributes `2.346e6` RGB energy and 71,440 aggregate pair flips,
versus about `1.2e6` RGB energy and 11,988 flips for each side camera.

The evidence supports this mechanism: the panel is nearly coplanar, adjacent
splats overlap and have different colors, and normal corrugation changes their
hard depth order. Alpha is order-commutative, but RGB over-compositing is not;
small order swaps create finite color jumps that are divided by epsilon. The
pair-flip counter includes non-overlapping pairs, so its correlation is
diagnostic rather than an exact causal attribution. A uniform-albedo control is
needed to isolate color-order jumps more directly.

## D4 — uniform-color order control

The control changes only per-Gaussian colors to their common mean; geometry,
opacity, cameras, modes, and gsplat settings stay fixed. At epsilon `1e-3`,
aggregate observation energy falls from `4,747,774` to `7,658`, a `620x`
reduction. Original-color adjacent-step relative difference is `0.991` for
`1e-3` versus `5e-4`; uniform color reduces it to `0.0728`, below the v1
stability threshold. From epsilon `1e-3` through `8e-3`, uniform-color adjacent
differences remain `1.6-2.0%`.

This directly removes the instability while retaining the same projected
geometry and depth-order changes. It confirms that differently colored splats
crossing the hard compositing order, rather than stochastic execution or alpha
geometry alone, dominate the v1 finite difference.

## D5 — finite-amplitude linearity

At the v1 derivative epsilon `1e-3` and true amplitude `0.006`:

| Scene / camera set | Median `ahat/a` | Mean absolute relative bias | Median cosine | Median orthogonal residual |
|---|---:|---:|---:|---:|
| original / base | `0.247` | `0.745` | `0.505` | `0.856` |
| original / base+`az_p30` | `0.235` | `0.753` | `0.511` | `0.856` |
| original / base+`az_p50` | `0.239` | `0.748` | `0.515` | `0.855` |
| uniform / base | `0.930` | `0.062` | `0.944` | `0.327` |
| uniform / base+`az_p30` | `0.947` | `0.040` | `0.961` | `0.235` |
| uniform / base+`az_p50` | `0.965` | `0.029` | `0.964` | `0.260` |

The original-color decoder is not merely noisy: its derivative points poorly
toward the finite-amplitude secant and underestimates by roughly 75 percent.
Uniform color largely restores both calibration and alignment. With uniform
color and base cameras, derivative epsilon `4e-3` gives median `ahat/a=0.989`
and mean absolute relative bias `1.13%` at amplitude `0.006`.

These controls explain v1's recovery failure but remain exploratory. They do not
evaluate a preregistered uniform-color E3 and cannot establish H1/H2.
