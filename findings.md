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

- Full mode energy uses a centered finite-difference JVP and checks step-size
  stability.
- Diagonal Fisher uses image-space Rademacher probes and renderer VJPs.
- Mode-aware, diagonal, total-Fisher, coverage, and parallax selectors choose
  candidate views; selected views are evaluated by noisy amplitude recovery.
- A matched pair is evidence of the representation gap only when diagonal mode
  scores differ by at most 5 percent while full energies differ by at least 2x.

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

## Final synthesis

The uniform-color causal control removes roughly `620x` of observation energy at
the v1 epsilon and restores finite-difference stability. It also changes the
v1-scale finite-amplitude estimate from about one quarter of truth to within
roughly 3-6 percent across the relevant camera sets. Thus the numerical failure
is understood: hard depth sorting of overlapping colored splats contaminates the
would-be local renderer derivative.

Understanding the artifact does not support H1/H2, but it also prevents v1 from
falsifying them. The full score included hard-order secant jumps whereas the
diagonal score came from the current branch's Jacobian. The terminal E3 v2 now
uses the identical VJP gradient sketches for both quantities, separates
selection from held-out evaluation, and adds convergence, projected-overlap
order-margin, and calibration gates. E0-E2 remain controlled examples only;
the proposed representation has not crossed the real-3DGS evidence boundary
unless the frozen v2 does so.
