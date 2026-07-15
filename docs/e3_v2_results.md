# E3 v2 VJP-only Results

Date: 2026-07-15

## Formal decision

E3 v2 is a preregistered **Fail (`fail_measurement_contract`)**. Five of nine
gates pass. The run is terminal: E3 v1 remains Fail, and no E4, checkpoint,
training, threshold change, scene redesign, or second v2 run is authorized.

The result has three distinct parts:

1. the shared-VJP estimator is stable, and its same-Jacobian H1 test finds only
   a `1.763803x` base energy range and zero preregistered `>=2x` matched pairs;
2. cross-Gaussian terms are nevertheless measurable: the closest-to-passing H1
   pair differs by `66.47%` in full energy, and individual full/diagonal ratios
   span `1.3430x-2.3075x`;
3. the original panel lies on exact sorting boundaries, so its local autograd
   branch does not calibrate to finite rendered residuals even at amplitude
   `1e-6`. The nominal NBV gain is therefore not valid recovery evidence.

## Provenance

- branch: `experiment/e3-v2-vjp-aduaed16623wklx`;
- frozen protocol revision:
  `eaba4d419bbd2b4323ae4fbe9d119a4f74e4f59a`;
- v2 config SHA-256:
  `a9f45e964e5ddf4f9f9dd4b8cf701a14ba18fac98cbab276b63b84eb5971f1f2`;
- frozen v1 source-config SHA-256:
  `f2d57928dae20b8f2cf12167c59c1188994e13554a16a311fc6b8ed429dc6c7e`;
- result JSON SHA-256:
  `0381b4c6a975f8021fc6b64721cd2544358c891ebab04efdeecba8711e938228`;
- clean worktree at run start: `true`;
- backend: `gsplat==1.5.3`, PyTorch `2.7.1+cu126`, CUDA `12.6`;
- GPU: NVIDIA RTX A6000 48 GB;
- measured run time after the CUDA extension was warm: `4.206 s`;
- raw result: `experiments/results/e3_v2_vjp/result.json`.

All nine v2 preview PNGs are byte-identical to their v1 counterparts. The v2
failure is not a framing, scene, camera, blank-render, or preview change.

## Gate table

| Gate | Frozen threshold | Observed | Decision |
|---|---:|---:|---|
| renderer nonblank | alpha mean in `(0.001, 0.9999)` | `0.423318` | Pass |
| VJP estimator convergence | all four checks pass | all pass | Pass |
| overlap order margin | valid modes `=100%` | `0/12` | Fail |
| noise-free calibration | bias/cosine triple | catastrophic | Fail |
| base directional ratio | `>=2x` | `1.763803x` | Fail |
| matched pair | count `>=1` | `0` | Fail |
| candidate coverage | CV `<=0.15` | `0.078753` | Pass |
| selector diversity | unique views `>=2` | `3` | Pass |
| mode-aware NBV | `>=10%` lower normalized RMSE | `22.808%` | Pass, invalidated by calibration |

The formal status is a measurement-contract failure because the order-margin
and calibration prerequisites fail. The directional-ratio and matched-pair
failures are also independently recorded; they are not changed by the nominal
NBV pass.

## Shared-VJP estimator validation

The full mode score, diagonal mode score, and total trace were computed in the
same backward loop from the same `g_k=J^Tz_k`. There is no finite-difference
derivative in v2. A separate explicit-linear-Jacobian unit test checks every
gradient row and both quadratic estimators.

| Convergence statistic | Threshold | Observed |
|---|---:|---:|
| 128-to-256 prefix relative difference, p95 | `<=0.35` | `0.143082` |
| relative standard error, p95 | `<=0.20` | `0.097333` |
| selection/evaluation bank relative difference, median | `<=0.20` | `0.021701` |
| independent target-view agreement | `>=0.75` | `11/12 = 0.916667` |

Thus the same-Jacobian result is not explained by an eight-sample Hutchinson
estimate, unstable candidate ranking, or selection-bank overfitting.

## H1: credible moderate gap, below the preregistered large-effect gate

Across the twelve modes, pooled base full energies range from `604.402` to
`1066.046`, a ratio of `1.763803x`, below the frozen `2x` gate. Therefore no
mode pair can reach the required full-energy ratio, regardless of its diagonal
match.

The closest H1-like pair is:

- `normal_o150_c3_s0.22` vs `normal_o60_c5_s0.22`;
- diagonal relative difference: `0.4388%`, well inside the `5%` match gate;
- full-energy ratio: `1.664725x`, below the required `2x`.

Because the shared estimator converges across independent banks, this `66.47%`
full-energy separation is credible same-Jacobian structure rather than probe
noise. It is a moderate representation gap, but it is not the preregistered
large effect and must remain a formal H1 Fail.

The pair with the largest full ratio reaches `1.763803x`, but its diagonal
difference is `16.13%`. Matched-pair count is therefore exactly zero under the
correct same-Jacobian estimator.

Full/diagonal ratios for individual modes range from `1.3430x` to `2.3075x`.
Cross terms are therefore numerically and reproducibly present. The frozen mode
bank does not organize them into the preregistered equal-diagonal `>=2x`
representation, and this result does not establish robust application value.

## Sorting margin: the base point is on a boundary

The conservative projected-disk audit finds `161,870` overlap-pair instances
across the eleven cameras. Every mode has `1,700-1,754` exact zero-margin pairs,
or `1.0502%-1.0836%` of all overlap pairs. Consequently every mode's first
margin percentile is zero, all calibration amplitudes hit the frozen lower
clamp `1e-6`, and zero of twelve modes pass the order gate.

A post-result localization using the unchanged margin definition found the
following exact-zero counts per camera (range over twelve modes):

| Camera | Overlap pairs | Zero margins |
|---|---:|---:|
| base left | 12,422 | 164-170 |
| base center | 11,068 | 416-424 |
| base right | 12,422 | 164-170 |
| azimuth -50 | 18,176 | 164-170 |
| azimuth -30 | 14,077 | 164-170 |
| azimuth +30 | 14,077 | 164-170 |
| azimuth +50 | 18,176 | 164-170 |
| elevation -40 | 15,689 | 150-155 |
| elevation +40 | 15,689 | 150-155 |
| diagonal - | 15,037 | 0 |
| diagonal + | 15,037 | 0 |

The center base view is the largest single contributor, and every recovery set
contains that base view. The two diagonal candidates remove candidate-side
ties but cannot remove base-side boundaries.

## Noise-free calibration: decisive failure

At the order-rule lower clamp `a=1e-6`, 96 preregistered mode/candidate cells
give:

| Statistic | Threshold | Observed |
|---|---:|---:|
| median absolute relative bias | `<=0.10` | `262.159681` |
| p90 absolute relative bias | `<=0.25` | `594.706601` |
| median derivative/secant cosine | `>=0.90` | `0.025039` |

The median estimated-to-true amplitude ratio is `223.731`; the range is
`-691.897` to `1459.069`. Even the least-biased cell estimates more than ten
times the true amplitude and has near-zero alignment. This independently shows
that exact sorting ties dominate the finite response. Lowering the displacement
did not approach the current autograd branch; it exposed the discontinuity more
strongly.

## H2: nominal view structure, but no valid recovery claim

The selection bank uses three mode-aware candidates: `az_p50`, `el_p40`, and
`diag_p`. The independent evaluation bank agrees for 11 of 12 modes. Diagonal
Fisher and total Fisher choose `az_p50` for all modes.

The recorded normalized-RMSE means are:

| Method | Mean normalized RMSE |
|---|---:|
| mode-aware | `164.4122` |
| diagonal Fisher | `212.9918` |
| total Fisher | `212.9918` |
| parallax | `277.7293` |
| coverage | `477.8364` |

This yields the formal `+22.808%` mode-aware gate relative to total Fisher.
However, all normalized RMSEs are enormous because calibration bias dominates;
the local VJP branch does not describe the finite residual. The gate is reported
exactly as preregistered but cannot support an active-view or recovery claim.

## Independent integrity checks

- JSON parses without `NaN` or `Infinity`;
- all gate booleans, directional ratio, matched-pair count, calibration
  medians, view selections, and RMSE improvement were independently recomputed
  from the raw JSON;
- result recomputation status: `PASS`;
- ten unit tests pass, including shared-gradient and overlap-margin identities;
- source, experiments, scripts, and tests compile;
- preview equality with v1: `9/9` byte-identical.

## Terminal interpretation

E3 v2 fixes the methodological defect identified in v1: full and diagonal now
come from the same converged Jacobian estimator. Under that corrected contract,
the frozen scene/mode/camera construction still produces no `>=2x`
equal-diagonal matched pair. This closes the preregistered controlled H1 route.
It does not erase the observed `1.664725x` equal-diagonal separation or justify
the stronger statement that mode information is absent.

The nominal H2 signal is not admissible because the scene is exactly on sorting
boundaries and noise-free calibration fails by orders of magnitude. It is a
useful local-branch diagnostic, not recovery evidence.

The strongest retained methodological finding is consequently more basic than
the diagonal/full comparison: near hard depth-order boundaries, even a richer
full single-branch Fisher matrix is not reliable evidence for a finite scene
perturbation. The local derivative and the finite secant can belong to different
sorting strata and are almost orthogonal here.

A future project could independently study ordering-marginalized observability
across nearby sorting strata, or the finite-radius distinguishability

\[
D_a(\psi)=\frac{\|R(\theta+a\psi)-R(\theta)\|^2}{a^2}.
\]

That is recorded only as an unstarted research seed. It would require a new
literature audit, problem definition, workspace, and preregistration; it is not
an E3 rescue or an authorized continuation of this run.

The project therefore ends as a **terminal controlled No-Go**. This does not
prove that coherent-mode observability is impossible for every smooth renderer
or order-stable natural scene. It does prove that this frozen gsplat panel does
not provide the preregistered large-effect representation or robust application
evidence, and the protocol forbids further rescue experiments.
