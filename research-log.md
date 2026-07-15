# Research Log

## 2026-07-15 — workspace bootstrap and audit

- Cloned the source repository into an independent workspace at
  `/home/chatsign/data/data-002/microlocal_observability_workspace`.
- Preserved the existing E3 v1 preregistration at source revision `23d4734`.
- Audited `README.md`, `AL.md`, `experiment.md`, `result.md`, all theory/runbook
  documents, the E3 configuration, renderer/metric implementation, and tests.
- Confirmed that the unfinished task is the official `gsplat==1.5.3` CUDA E3;
  the reference renderer is explicitly smoke-only.
- Discovered a local RTX A6000 with CUDA-capable PyTorch and the exact pinned
  gsplat version, so a remote handoff is not required.
- No gate or frozen experiment setting has been changed.

Next: validate the environment, reproduce tests and E0-E2, execute reference
smoke, then run the frozen E3 v1 on gsplat and interpret every gate.

## 2026-07-15 — validation and controlled reproduction

- Created an isolated `.venv` using the machine's CUDA packages and upgraded
  the venv packaging tools so the PEP 660 editable install succeeds.
- Environment check passed with PyTorch `2.7.1+cu126`, CUDA available on an
  RTX A6000, and `gsplat==1.5.3`.
- All six unit tests and `compileall` passed.
- Re-executed E0, E1, and E2; all preregistered gates passed. The generated
  JSONs differ from the frozen snapshots only numerically, with no structural
  or gate changes. The largest meaningful drift was E0 Spearman correlation
  `0.997425` versus frozen `0.998712`, still above the `0.99` gate.
- Ran the full E3 orchestration on the reference backend. It completed and
  correctly remained non-evidence; its NBV gate failed, which is acceptable for
  a smoke-only backend.

Next: run the unchanged E3 v1 config on the official gsplat CUDA backend.

## 2026-07-15 — frozen E3 v1 formal run

- Ran `configs/e3_panel.json` unchanged on official `gsplat==1.5.3` CUDA from
  clean revision `9123101`.
- The renderer was nonblank (`alpha mean 0.423318`) and candidate coverage was
  comparable (`CV 0.078753`), so the scene/camera path is visually and
  numerically valid.
- Four gates failed: finite-difference energy difference `1.081725`, directional
  ratio `1.277064x`, zero matched diagonal/full pairs, and mode-aware RMSE
  improvement `-0.5943%` versus the required `+10%`.
- All mode-aware selectors collapsed to `az_p30`; diagonal and total-Fisher
  selectors collapsed to `az_p50`. This is not mode-targeted behavior.
- Recovery RMSE is bias-dominated: estimates are roughly `0.0012-0.0018` for a
  true amplitude of `0.006`, while random-noise standard deviation is only about
  `3e-6`.

Decision: preserve E3 v1 as Fail. Diagnose renderer determinism, epsilon scale,
and finite-amplitude nonlinearity using separately preregistered diagnostic
artifacts; do not edit or overwrite the v1 result/config.

## 2026-07-15 — D0/D1/D2 finite-difference diagnostics

- An unchanged repeat reproduced all full-mode diagnostics, recovery aggregates,
  selected views, and gates exactly; preview images are byte-identical. Only
  Hutchinson diagonal estimates showed negligible CUDA-reduction drift.
- Reducing epsilon to `5e-4` worsened FD relative difference to `1.163085`;
  increasing it to `2e-3` improved the statistic to `0.884596`, still far above
  the `0.10` gate.
- First-mode energy diverges as epsilon shrinks: `149,512` at `2e-3`, `386,660`
  at `1e-3`, `1,297,629` at `5e-4`, and inferred `4,904,335` at `2.5e-4`.
- Every epsilon diagnostic still has directional ratio `<1.4x`, zero matched
  pairs, and negative mode-aware RMSE improvement.

Decision: renderer replay is deterministic, but the v1 finite difference is not
converged. Keep scientific and numerical failures separate and localize the
non-smooth image contribution before concluding the diagnosis.

## 2026-07-15 — D3 component/depth-order localization

- Re-rendering identical scenes is bitwise deterministic in every base camera.
- Across epsilon `2.5e-4` to `8e-3`, aggregate weighted-alpha derivative energy
  stays near `516-648`, while RGB energy grows from `4.16e5` to `4.79e7` as the
  step shrinks.
- At fixed epsilon, depth pair-order flips correlate `0.79-0.97` with log RGB
  energy across camera/mode rows. The center camera has the most flips and the
  largest energy contribution.

Interpretation: near-coplanar, overlapping, differently colored splats undergo
hard depth-order swaps. These create finite RGB compositing jumps divided by a
shrinking epsilon; alpha remains almost smooth because opacity accumulation is
order-commutative. Run a uniform-albedo control before treating this as fully
isolated.

## 2026-07-15 — D4/D5 causal control and conclusion

- Replaced only per-Gaussian colors by their common mean while preserving all
  geometry, opacity, cameras, modes, and gsplat settings.
- At epsilon `1e-3`, aggregate observation energy dropped `620x`; adjacent-step
  relative difference improved from `0.991` to `0.0728`.
- At derivative epsilon `1e-3` and true amplitude `0.006`, original-color
  base+`az_p30` had median estimate ratio `0.235` and cosine `0.511`; uniform
  color restored them to `0.947` and `0.961`.
- This isolates hard colored-splat depth-order swaps as the dominant FD and
  recovery-bias mechanism. It also confirms that v1 violates its fixed-order
  smoothness assumption.

Final decision: E3 v1 remains Fail, and the project closes as a controlled
No-Go. Do not enter E4, train a large model, or make paper-level 3DGS/NBV claims.
Any restart must be a separately preregistered E3 v2.

## 2026-07-15 — independent audit and terminal E3 v2 preregistration

- Verified the remote/local v1 branch at `6668b11` and preserved every v1 raw
  result and diagnostic artifact unchanged.
- Confirmed that the documented upstream preregistration SHA was invalid;
  corrected it to the existing commit
  `23d4734359eb2b02e73e0b235d3ce4291b8fcb02` in a standalone commit.
- Tightened the methodological diagnosis: v1 full energy used a secant with
  sorting-order jumps, while diagonal Fisher used the local autograd branch.
  Zero matched pairs and negative NBV therefore did not compare the same
  Jacobian and cannot independently falsify H1/H2.
- Opened the isolated branch `experiment/e3-v2-vjp-aduaed16623wklx`. E3 v1
  remains a formal Fail; E4 and training remain prohibited.
- Implemented a shared-sketch estimator where one `g_k=J^Tz_k` supplies full,
  diagonal, and trace statistics for all twelve modes. An explicit linear-
  Jacobian unit test verifies every gradient, projection, and diagonal sample.
- Added two independent 256-probe banks, projected-overlap sorting margins,
  order-safe noise-free calibration, held-out NBV recovery, and nine frozen
  gates in `docs/e3_v2_vjp_protocol.md` and `configs/e3_v2_vjp.json`.

Next: commit the complete frozen protocol from a clean, fully tested tree; only
then execute the single official gsplat/CUDA E3 v2 result.

## 2026-07-15 — formal E3 v2 and terminal decision

- Committed the complete VJP-only protocol before results at clean revision
  `eaba4d419bbd2b4323ae4fbe9d119a4f74e4f59a`; config SHA-256 is
  `a9f45e964e5ddf4f9f9dd4b8cf701a14ba18fac98cbab276b63b84eb5971f1f2`.
- Ran the single frozen official-gsplat/CUDA result on the RTX A6000. Five of
  nine gates pass; formal status is `fail_measurement_contract`.
- The shared-VJP estimator is converged: prefix p95 difference `0.1431`, p95
  RSE `0.0973`, bank median difference `0.0217`, and view agreement `11/12`.
- The corrected H1 test has directional ratio `1.7638x` and zero matched pairs.
  Its closest equal-diagonal pair reaches only `1.6647x` full separation.
- Every mode has `1.05%-1.08%` exact zero-margin overlap pairs. At the frozen
  lower calibration amplitude `1e-6`, median absolute relative bias is `262.16`
  and median derivative/secant cosine is `0.0250`.
- Mode-aware selection uses three views and records a nominal `+22.81%`
  normalized-RMSE gate, but calibration failure makes this inadmissible as
  finite recovery or NBV evidence.
- Independently recomputed all gates, selections, matched pairs, calibration
  summaries, and comparison metrics from the raw JSON; recomputation passed.
  All nine previews are byte-identical to v1.

Final decision: E3 v1 remains Fail; E3 v2 is Fail; the controlled project closes
as a terminal No-Go. Do not rerun, tune, enter E4, or train.

## 2026-07-15 — remote synchronization

- Pushed `experiment/e3-v2-vjp-aduaed16623wklx` to the SSH-authenticated GitHub
  remote.
- Verified with `git ls-remote` that the remote result revision is
  `f1896fc7c41999f42cdd2a5c33aa6ad9fa80c6bc`.
- No pull request was opened automatically; the remote branch is the completed,
  auditable handoff.

## 2026-07-15 — terminal interpretation calibration

- Accepted the formal E3 v2 Fail without weakening or moving any frozen gate.
- Narrowed the H1 wording: zero `>=2x` matched pairs means the preregistered
  large-effect claim failed, not that cross-Gaussian mode information is absent.
- Preserved the converged moderate signal: the nearest pair differs by only
  `0.4388%` in diagonal Fisher but by `66.47%` in full energy, while per-mode
  full/diagonal ratios span `1.3430x-2.3075x`.
- Recorded the deeper terminal finding that, near exact hard-sorting boundaries,
  even the richer full single-branch Fisher is not calibrated finite-scene
  evidence.
- Kept ordering-marginalized or finite-radius observability strictly as an
  unstarted independent research seed. No E4, training, literature expansion,
  scene rescue, or additional experiment was opened in this archive.
