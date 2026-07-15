# Findings

## Current understanding

The project asks whether scene uncertainty should be indexed by coherent local
geometric modes rather than only by points or primitives. For a perturbation
`psi`, the proposed observable is `||J psi||^2 = psi^T J^T J psi`. A diagonal
Fisher approximation retains the per-parameter terms but discards cross-Gaussian
reinforcement and cancellation. The finite-scale probe bank is therefore a
structured query interface to information already present in the full normal
operator, not a new Fisher information definition.

## Why E3 is decisive

E0-E2 establish controlled counterexamples in a Fourier surrogate, nonlinear
alpha compositing, and coordinate deformation. They do not show that the effect
survives a perspective 3D Gaussian rasterizer. E3 fixes one panel, twelve
normal-corrugation modes, eight comparable-coverage candidate views, and an
independent finite-amplitude recovery outcome. All six preregistered gates must
pass on the official gsplat CUDA backend.

## Implementation model

- E3 v1 full mode energy used a centered finite-difference secant, while its
  diagonal Fisher used image-space Rademacher VJPs. This mismatch invalidated
  the intended same-Jacobian comparison.
- Terminal E3 v2 uses each `g_k=J^Tz_k` simultaneously for full, diagonal, and
  trace statistics. Independent 256-probe banks separate selection and held-out
  evaluation.
- Mode-aware, diagonal, total-Fisher, coverage, and parallax selectors choose
  candidate views; finite residuals must first pass overlap-order margin and
  noise-free calibration.
- A matched pair is the preregistered **large-effect** evidence only when
  diagonal mode scores differ by at most 5 percent while full energies differ
  by at least 2x. Smaller same-Jacobian separations may be real, but cannot pass
  that formal gate.

## Claim limits

- A pass would support a controlled synthetic 3DGS mechanism claim, not a real
  scene, checkpoint, opaque-surface theorem, or deployed active-mapping claim.
- A matched-pair pass with no NBV advantage is a mixed theoretical/diagnostic
  outcome, not an application win.
- A failure is a valid negative result; the frozen thresholds must not be moved
  to manufacture a pass.

## Reproduction evidence

The current environment executes the complete code path: unit tests and source
compilation pass, and E0-E2 independently reproduce all gates. Minor numerical
drift from the committed baseline snapshots does not cross a threshold or alter
any discrete choice relevant to their conclusions. The reference E3 smoke also
completes end to end, so the remaining uncertainty is specific to official
gsplat rendering and its measured gates rather than orchestration failure.

## E3 v1 result

The controlled gsplat v1 experiment formally fails its preregistered gates.
Rendering and coverage sanity checks pass, but the twelve measured base mode
energies vary by only `1.277x`, no reported equal-diagonal/full-gap pair exists,
and the reported mode-aware view is `0.594%` worse than the best scalar selector.
Those are faithful v1 observations, but they do not yet test the central
same-Jacobian hypothesis because full and diagonal used different derivative
contracts.

This negative result cannot yet be interpreted purely as absence of cross-mode
information because the finite-difference stability check fails badly
(`1.0817` relative difference between epsilon and epsilon/2). In addition, the
finite-amplitude decoder is dominated by nonlinear bias rather than image noise.
The next bounded question is therefore whether v1 failed because its numerical
measurement regime is invalid, or whether a stable measurement still shows no
directional/matched-pair/NBV effect.

## E3 v1 numerical diagnosis

An exact repeat rules out run corruption and ordinary stochasticity. The full
mode metrics, recovery aggregates, selections, and gates replay exactly. The
finite-difference energy instead increases steeply as the step shrinks, from
`1.50e5` at epsilon `2e-3` to `4.90e6` at `2.5e-4` for the same mode. Official
gsplat therefore exposes a deterministic non-smooth or quantized forward path
at the preregistered perturbation scale.

Epsilon diagnostics at `5e-4`, `1e-3`, and `2e-3` all retain zero reported
matched pairs, less than `1.4x` directional variation, and a negative NBV
advantage. Because every full score remains a jump-contaminated secant while the
diagonal remains a local VJP, this consistency does not convert the comparison
into a valid infinitesimal test. A separately preregistered VJP-only E3 v2 is
required.

Component decomposition localizes the divergence to RGB rather than alpha.
Repeated renders are bitwise deterministic, weighted-alpha derivative energy is
nearly constant across a 32x epsilon range, and RGB energy diverges as epsilon
shrinks. Depth-order flips strongly track the RGB energy across modes and views.
The most likely mechanism is hard sorting of nearly coplanar, overlapping,
differently colored Gaussians: opacity accumulation is almost invariant to order,
whereas RGB over-compositing jumps when two contributors swap. This means v1
violates its own theoretical fixed-visibility/local-smoothness qualification.

## E3 v2 terminal result

The frozen VJP-only run starts clean from protocol revision `eaba4d4`. Its
estimator passes all convergence checks: 128-to-256 p95 change `0.1431`, p95
relative standard error `0.0973`, independent-bank median difference `0.0217`,
and target-view agreement `11/12`. The corrected same-Jacobian base energy range
is only `1.7638x`, and no matched pair reaches the required 2x full ratio.

The strongest full-separation pair inside the equal-diagonal gate differs by
only `0.4388%` in diagonal Fisher but by `66.47%` in full energy (`1.664725x`).
Individual full/diagonal ratios span `1.3430x-2.3075x`. Estimator convergence
makes this credible moderate cross-Gaussian structure; the formal failure means
that it did not reach the preregistered large effect, not that mode information
is absent.

Every mode has slightly more than one percent exact zero margins among
projected-overlap pair instances. The prescribed calibration amplitude therefore
hits `1e-6`, yet the median absolute relative bias is `262.16` and median
derivative/secant cosine is `0.0250`. The nominal 22.81 percent held-out NBV gate
and three-way view diversity are recorded but cannot be treated as recovery
evidence because the finite observation does not follow the local branch.

## Final synthesis

The uniform-color causal control removes roughly `620x` of observation energy at
the v1 epsilon and restores finite-difference stability. It also changes the
v1-scale finite-amplitude estimate from about one quarter of truth to within
roughly 3-6 percent across the relevant camera sets. Thus the numerical failure
is understood: hard depth sorting of overlapping colored splats contaminates the
would-be local renderer derivative.

Understanding the artifact does not support H1/H2, but it also prevents v1 from
falsifying them. The full score included hard-order secant jumps whereas the
diagonal score came from the current branch's Jacobian. The terminal E3 v2 used
the identical VJP gradient sketches for both quantities, separated selection
from held-out evaluation, and enforced convergence, projected-overlap
order-margin, and calibration gates. It failed both the robust measurement
prerequisites and the preregistered large-effect H1 gate while preserving a
moderate same-Jacobian gap. Near hard sorting boundaries, the deeper failure is
that even the richer full single-branch Fisher does not predict finite-scene
evidence. E0-E2 remain controlled examples only; the proposed representation
has not crossed the real-3DGS application-evidence boundary. The controlled
project is a terminal No-Go.
