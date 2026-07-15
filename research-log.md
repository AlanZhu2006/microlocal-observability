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

