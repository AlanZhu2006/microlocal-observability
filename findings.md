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
