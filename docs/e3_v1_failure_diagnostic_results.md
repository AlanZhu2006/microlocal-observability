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

