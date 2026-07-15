# E3 v2 VJP-only Terminal Protocol

Date locked: 2026-07-15

## 1. Immutable relationship to E3 v1

E3 v1 remains a formal **Fail (2/6 gates)**. Its config, raw result, diagnostic
outputs, and result commit are immutable. E3 v2 does not repair or overwrite
v1. It tests a new measurement contract on the same panel, cameras, colors, and
twelve deformation modes.

The causal diagnosis changed the interpretation of v1, not its decision. The
v1 full score was a centered finite-difference secant that included hard
depth-order swaps, while its diagonal Fisher baseline was an autograd VJP on
the currently selected sorting branch. Therefore v1 compared two different
linear objects. Its zero matched pairs and negative NBV result cannot by
themselves falsify the original same-Jacobian mode-observability hypothesis.

The [official gsplat rasterization contract](https://docs.gsplat.studio/main/apis/rasterization.html)
motivates this correction: Gaussians intersecting a tile are sorted by
increasing camera depth and pixels are then alpha composited. E3 v2 never
differentiates across that discrete sorting operation.

## 2. Frozen research question

Let the renderer Jacobian on its current autograd branch be (J), and draw an
image-space Rademacher vector (z_k). A single reverse pass gives

\[
g_k = J^T z_k.
\]

For every coherent mode \(\psi_m\), the same gradient rows define both

\[
\widehat{\mathcal O}(\psi_m)
= \frac{1}{K}\sum_k(g_k^T\psi_m)^2
\]

and

\[
\widehat{\operatorname{diag}(J^TJ)}
= \frac{1}{K}\sum_k g_k\odot g_k.
\]

The diagonal mode score is computed as

\[
\frac{1}{K}\sum_k\sum_i g_{k,i}^2\psi_{m,i}^2.
\]

Thus full and diagonal scores share the identical `g_k` samples, seed, camera,
renderer branch, and observation. No finite-difference derivative appears in
E3 v2. One VJP scores all twelve modes simultaneously.

H1: under this same-Jacobian contract, at least one pair of modes has diagonal
scores within 5% but full energies differing by at least 2x.

H2: a candidate selected by the target-mode full energy yields at least 10%
lower held-out normalized amplitude RMSE than the best target-independent
scalar selector (total Fisher, coverage, or parallax).

## 3. Scene and observation contract

The following are copied exactly from frozen E3 v1:

- official `gsplat==1.5.3` CUDA rasterizer;
- original differently colored `20x20` Gaussian panel;
- RGB plus `0.25 * alpha` observation;
- three base cameras and eight candidate cameras;
- twelve Gaussian-windowed normal corrugation modes;
- mode RMS normalization, coverage, and parallax definitions.

The source v1 config SHA-256 is embedded in `configs/e3_v2_vjp.json`. Uniform
color is not used, and neither the scene nor the candidate set may be redesigned
after seeing v2 output.

## 4. Two independent sketch banks

Each camera set gets two independent banks of 256 Rademacher VJPs:

- selection bank: seed `base_seed + 10000`;
- evaluation bank: seed `base_seed + 20000`.

Candidate cameras all have the same observation dimension and reuse the same
probe seed within a bank. This is a common-random-number comparison across
candidates. Prefixes at 64, 128, and 256 samples are recorded.

The selection bank chooses all views. The evaluation bank is never consulted
during selection; it supplies held-out full-mode energy and the recovery
outcome. H1 matched-pair statistics pool the two equal-sized banks after their
convergence checks pass.

Estimator convergence is one gate with four frozen requirements:

1. the 95th percentile relative change from 128 to 256 samples, pooled over
   full and diagonal energies, is at most 35%;
2. the 95th percentile relative standard error at 256 samples is at most 20%;
3. the median selection-vs-evaluation bank difference is at most 20%;
4. independently selected target-mode views agree for at least 75% of modes.

These tolerances are Monte Carlo validity checks, not scientific effect gates.

## 5. Overlap-aware sorting margin

gsplat projection metadata supplies each visible Gaussian's projected mean,
two-axis support radius, and camera depth. We conservatively replace each
ellipse by the disk defined by its larger radius. A primitive pair is included
only if these projected support disks overlap. For mode \(\psi\), its distance
in amplitude to a possible order swap is

\[
m_{ij}(\psi)
= \frac{|d_i-d_j|}
{|(D_\psi d)_i-(D_\psi d)_j|}.
\]

Pairs with zero relative depth response are stable for that mode and do not
create a finite boundary. Margins are pooled over all base and candidate
cameras. For each mode, the noise-free calibration amplitude is fixed before
calibration results are evaluated:

```text
a_cal = clamp(0.25 * q01(finite overlap margins), 1e-6, 2.5e-4)
```

The order-margin gate requires every mode to have at least 99% strictly
positive overlap margins and no more than 1% of overlap pairs at or below its
chosen calibration amplitude. The lower clamp does not turn an invalid margin
into a pass; if the unclamped safe amplitude is below `1e-6`, that mode fails.

## 6. Noise-free calibration without a finite-difference Jacobian

For a rendered finite residual

\[
r(a)=R(\mu+a\psi)-R(\mu),
\]

the evaluation bank also records \(s_k=z_k^T r(a)\). It estimates

\[
\langle J\psi,r(a)\rangle
\approx \frac1K\sum_k(g_k^T\psi)s_k,
\]

and the noise-free local decoder

\[
\hat a_0=
\frac{\widehat{\langle J\psi,r(a)\rangle}}
{\widehat{\|J\psi\|^2}}.
\]

Calibration is evaluated for all twelve modes and every base-plus-candidate
set, not only the selected views. It passes only when median absolute relative
bias is at most 10%, the 90th percentile is at most 25%, and median estimated
derivative/secant cosine is at least 0.90.

With i.i.d. image noise standard deviation \(\sigma=0.002\), the preregistered
recovery outcome is

\[
\operatorname{RMSE}
=\sqrt{(\hat a_0-a)^2+\sigma^2/\widehat{\|J\psi\|^2}}.
\]

RMSE is divided by each mode's order-safe calibration amplitude before modes
are averaged. The same held-out camera result is reused when two selectors pick
the same view, so baselines do not receive different Monte Carlo draws.

## 7. Frozen gates

E3 v2 has nine gates:

1. renderer is nonblank;
2. VJP estimator convergence satisfies all four checks in Section 4;
3. every mode passes the overlap-aware order-margin contract;
4. noise-free calibration satisfies all three checks in Section 6;
5. pooled base full-mode energy max/min is at least 2x;
6. at least one equal-diagonal/full-gap matched pair exists;
7. candidate coverage CV is at most 15%;
8. target-mode selection uses at least two distinct candidate views;
9. mode-aware held-out normalized RMSE is at least 10% below the best scalar
   baseline.

All thresholds live in `configs/e3_v2_vjp.json` and must not move after the
protocol commit.

## 8. Terminal interpretation

- **Pass:** all nine gates pass. This supports only a controlled synthetic,
  local-branch gsplat mechanism. It still does not authorize E4 or training.
- **Measurement-contract Fail:** estimator, order-margin, or calibration gate
  fails. v2 remains a formal failure and the project stops, but the general
  coherent-mode theory is not declared false.
- **Scientific Fail:** validation gates pass but matched pairs are absent or
  mode-aware NBV does not beat the best scalar by 10%. The controlled
  same-Jacobian hypothesis is closed.

There is exactly one frozen formal v2 run. No threshold edits, alternate
colors, camera search, amplitude search, E4, real checkpoint, or model training
are allowed after the result.

## 9. Provenance and output

The formal run must start from a clean protocol commit and writes only to
`experiments/results/e3_v2_vjp/`. The result records the Git revision, config
SHA-256, package/GPU versions, both bank seeds, all convergence diagnostics,
order margins, calibration rows, view selections, gates, and terminal status.

```bash
bash scripts/run_e3_v2.sh
```
