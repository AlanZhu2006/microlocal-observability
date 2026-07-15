# E3 v1 Failure Diagnostic Protocol

Date locked: 2026-07-15

## Status of the confirmatory experiment

The first official-gsplat E3 v1 run is permanently a preregistered failure. Its
raw outputs live in `experiments/results/e3_gsplat/` and must not be overwritten.
The diagnostics below are exploratory and cannot retroactively turn E3 v1 into
a pass.

## Observed failure signature

- finite-difference energy relative difference: `1.081725` (gate `<=0.10`);
- base directional max/min ratio: `1.277064` (gate `>=2.0`);
- matched equal-diagonal/full-gap pairs: `0` (gate `>=1`);
- mode-aware RMSE improvement over best scalar: `-0.005943` (gate `>=0.10`);
- recovery is bias dominated: estimates cluster near `0.0015` for true
  amplitude `0.006`, while Monte Carlo standard deviation is about `2.8e-6`.

## Diagnostic runs

### D0 — exact repeat

Run the unchanged `configs/e3_panel.json` into
`experiments/results/e3_gsplat_repeat/`. This checks deterministic replay and
guards against a partially completed or nondeterministic first run.

Prediction: discrete gates and selected views should repeat. Large metric drift
would make renderer nondeterminism the primary explanation.

### D1 — smaller finite-difference step

Run `configs/e3_panel_diag_eps_5e4.json`, changing only derivative epsilon from
`1e-3` to `5e-4`. Its internal stability comparison is `5e-4` versus `2.5e-4`.

Prediction: if float cancellation or rasterization discontinuity dominates at
small steps, stability will remain poor or worsen and derivative energy will
inflate as epsilon shrinks.

### D2 — larger finite-difference step

Run `configs/e3_panel_diag_eps_2e3.json`, changing only derivative epsilon from
`1e-3` to `2e-3`. Its internal stability comparison is `2e-3` versus `1e-3`.

Prediction: if the failure is small-step numerical instability, the larger step
should improve stability and finite-amplitude bias. Even then, directional-gap,
matched-pair, and NBV gates remain independent tests and may still fail.

### D3 — renderer-component and depth-order decomposition

Run `scripts/diagnose_e3_components.py` with the frozen scene and mode bank. For
each base camera, mode, and epsilon in
`[2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3]`, record separate RGB and weighted-alpha
finite-difference energies plus the number of camera-depth pair-order flips
between the plus and minus scenes. Re-render the identical base scene twice to
test forward determinism.

Predictions:

- depth-sort discontinuity: identical-input renders repeat exactly, RGB energy
  inflates at smaller epsilon, alpha is materially more stable, and affected
  views/modes have pair-order flips;
- floating-point cancellation: RGB and alpha both inflate without an ordering
  relationship;
- smooth nonlinearity: energies converge as epsilon decreases.

### D4 — uniform-color order control

Run `scripts/diagnose_e3_color_order_linearity.py` under the separately frozen
`configs/e3_color_order_linearity_diagnostic.json`. Keep geometry, opacity,
camera sets, mode vectors, and gsplat settings fixed; replace only per-Gaussian
colors by their common mean.

Prediction: if non-convergent RGB energy is caused by differently colored
contributors swapping hard depth order, uniform color should collapse RGB
energy onto the smooth alpha response and greatly improve epsilon convergence.
If it does not, projection/binning or another non-smooth geometry path remains.

### D5 — finite-amplitude linearity matrix

For original and uniform colors, scan derivative epsilon
`[2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3]` and true amplitude
`[2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 6e-3, 8e-3]` over all twelve modes and the
base, base+`az_p30`, and base+`az_p50` camera sets. Record noise-free estimated
to true amplitude ratio, derivative/secant cosine, and orthogonal residual.

Prediction: v1's original-color `epsilon=1e-3`, amplitude `6e-3` cells should
reproduce severe underestimation. If uniform color restores ratios and alignment
near one, the recovery bias is downstream of depth-order derivative pollution.
This diagnostic does not search for a passing epsilon or redefine E3.

## Interpretation rules

1. Do not edit `configs/e3_panel.json` or overwrite its result directory.
2. Do not call a diagnostic run confirmatory evidence, even if all its gates pass.
3. Separate renderer/JVP validity from the scientific H1/H2 failures.
4. If a stable epsilon still gives directional ratio below `2x`, zero matched
   pairs, and no NBV advantage, close controlled E3 as a scientific No-Go.
5. Any redesigned scene, probe bank, or candidate set is E3 v2 and requires a
   new preregistration; it is not part of these diagnostics.
