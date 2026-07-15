# Experiment Protocol

版本：E3 preregistration v1，2026-07-15

> 历史状态：本文件完整保留 E3 v1 的冻结协议。v1 正式结果为 Fail，且不得覆盖。
> 独立审计确认其 full finite-difference secant 与 diagonal VJP 不属于同一 Jacobian。
> 唯一获准的终局 E3 v2 已另行预注册在
> `docs/e3_v2_vjp_protocol.md` 与 `configs/e3_v2_vjp.json`。

## 1. 总假设

设 \(H=J^T J\)。传统 scalar/diagonal 表示只保留 \(H_{ii}\)，因此可能无法区分依赖跨 primitive 项 \(H_{ij}\) 的相干模式：

\[
\psi^T H\psi
=
\sum_i H_{ii}\psi_i^2
+
\sum_{i\ne j}H_{ij}\psi_i\psi_j.
\]

研究假设 H1：在有限视角的真实 3DGS renderer 中，存在两组跨 Gaussian mode，使 diagonal/coverage 近似相同，但 \(\|J\psi\|^2\) 与实际有限振幅恢复误差显著不同。

应用假设 H2：针对目标 mode 最大化候选视角的 \(\|J_v\psi\|^2\)，比 total Fisher、coverage 和简单 parallax 更适合 targeted next-best-view。

## 2. 已完成的分层证伪

### E0：有限角 Fourier slice

目的：构造最纯的数学反例，验证相同 spatial diagonal 不代表相同 mode recoverability。

```bash
python experiments/e0_phase_observability.py
```

通过条件：diagonal spatially constant；directional gap `>0.8`；score 与 recovery 相关 `>0.99`；mode-aware view 显著优于 scalar selection。

### E1：非线性 alpha compositing

目的：排除 E0 只是 Fourier mask 人工特例。

```bash
python experiments/e1_alpha_renderer_jacobian.py
```

通过条件：解析 Jacobian 与有限差分误差 `<1e-5`；recovery gap `>0.35`；diagonal orientation CV `<0.08`；targeted view 超过 median `3x`。

### E2：coordinate deformation

目的：排除结论只适用于 density 参数，并与 Bayes' Rays 式 deformation grid 直接连接。

```bash
cd experiments
python e2_deformation_modes.py
```

通过条件：deformation Jacobian 检查 `<5e-3`；recovery gap `>0.2`；diagonal CV `<0.08`；mode-aware view 超过 median `3x`。

## 3. E3：真实 3DGS rasterizer

### 3.1 固定 scene

- Renderer：官方 `gsplat==1.5.3` CUDA rasterizer。
- Scene：`20x20=400` 个 anisotropic Gaussians 组成的轻微起伏 panel。
- 图像：`128x128`，FOV `48 deg`，RGB 加 `0.25 * alpha` 作为 observation。
- Base cameras：azimuth `-8, 0, +8 deg`，模拟窄视角输入。
- Candidate cameras：水平、垂直和对角方向共 8 个补拍视角。
- 所有候选看同一 panel；coverage CV 必须小于 `15%`，否则视角比较被 coverage 混淆。

### 3.2 固定 mode bank

每个 probe 是 panel normal 方向的 Gaussian-windowed corrugation：

\[
\psi_i
=
e^{-\|x_i-x_0\|^2/(2h^2)}
\cos(2\pi k\,\hat\xi^T(x_i-x_0))\,n.
\]

- orientations：`0, 30, 60, 90, 120, 150 deg`；
- carrier cycles：`3, 5`；
- window sigma：`0.22 * panel extent`；
- 共 12 个 mode；
- 每个 mode 按 per-Gaussian vector RMS 归一化为 1；
- 固定法向位移轴，只改变空间相干方向和尺度，避免把参数量差异当结果。

### 3.3 Full mode score

由于 custom CUDA rasterizer 不保证 forward-mode JVP，使用中心有限差分：

\[
J\psi\approx
\frac{R(\mu+\epsilon\psi)-R(\mu-\epsilon\psi)}{2\epsilon},
\quad \epsilon=10^{-3}.
\]

记录 \(\|J\psi\|^2\)，并用 \(\epsilon/2\) 复核首个 mode。能量相对差必须小于 `10%`。

### 3.4 Diagonal Fisher baseline

不形成 Jacobian。对 image-space Rademacher probe \(z\) 做 VJP：

\[
g=J^Tz,
\qquad
\mathbb E[g\odot g]=\operatorname{diag}(J^TJ).
\]

每个 view 使用 8 个 Hutchinson samples。对某个 mode 的 diagonal score 为

\[
\sum_i \widehat H_{ii}\psi_i^2.
\]

因为所有 mode 只沿每个 Gaussian 的同一个 z 轴变化，这个对照也隔离了真正的跨 Gaussian 项；单个 Gaussian 内的 3x3 block 不能恢复跨 Gaussian cancellation。

### 3.5 NBV baselines

| 方法 | 候选视角分数 | 是否依赖目标 mode |
|---|---|---|
| mode-aware | \(\|J_v\psi\|^2\) | 是 |
| diagonal Fisher | \(\sum_i H_{v,ii}\psi_i^2\) | 是，但无 cross terms |
| total Fisher | \(\operatorname{tr}(H_v)\) | 否 |
| coverage | rendered alpha sum | 否 |
| parallax | 相对 panel normal 的离轴程度 | 否 |

### 3.6 独立 outcome：有限振幅恢复

对 scene 注入真实位移 \(a_\star\psi\)，其中 `a*=0.006` world units，渲染 augmented camera set 并加入 `sigma=0.002` 的 image noise。用 base scene 的局部线性 decoder 估计振幅：

\[
\hat a
=
\frac{(J\psi)^T(y-R(\mu))}{\|J\psi\|^2}.
\]

每个 mode、每个被 baseline 选中的视角做 128 次 Monte Carlo，记录 RMSE、bias、标准差和 CRLB 标准差。有限真实振幅和 nonlinear render 使结果不完全等同于 infinitesimal score。

## 4. E3 预注册 Gates

以下阈值已写入 `configs/e3_panel.json`，运行后不可为追求通过而修改：

1. `renderer_is_nonblank`：base alpha mean 在 `(0.001, 0.9999)`。
2. `finite_difference_energy_is_stable`：epsilon 与 epsilon/2 的能量差 `<=10%`。
3. `base_directional_energy_ratio_is_large`：12 个 mode 的 max/min energy `>=2x`。
4. `matched_diagonal_pair_exists`：至少一对 mode 的 diagonal score 差 `<=5%`，full energy 比 `>=2x`。
5. `candidate_coverage_is_comparable`：候选 coverage CV `<=15%`。
6. `mode_aware_nbv_beats_best_scalar`：mode-aware 平均 RMSE 比 `total_fisher/coverage/parallax` 中最佳者低 `>=10%`。

只有六项全部通过且 backend 为 `gsplat` 才是 E3 Pass。

## 5. 运行协议

```bash
python scripts/check_environment.py
bash scripts/run_e3.sh
```

若需要重跑同一路径：

```bash
bash scripts/run_e3.sh --overwrite
```

不得在第一次正式结果后直接编辑原 config 重跑。任何 config 修订必须：

1. 新建 config 文件；
2. 先提交修改和理由；
3. 使用新的 output directory；
4. 保留 v1 结果，无论 Pass 或 Fail。

## 6. 资源预算

- 不训练 NeRF/3DGS，不下载大数据集。
- 预计单卡 16-24 GB 足够；主要开销是 8 个候选视角的 Hutchinson VJP 和 12 个 mode 的多次 render。
- 首次 `gsplat` 调用可能 JIT 编译 CUDA kernel，时间显著长于后续运行。
- 若 OOM，先把 Hutchinson samples 从 8 降到 4做 `debug` 输出；正式结果仍必须恢复冻结 config。

## 7. 结果解释顺序

1. 先检查 environment、renderer preview 和 finite-difference stability。
2. 再检查 equal-coverage 和 matched diagonal pairs 是否成立。
3. 然后看 mode-aware vs diagonal；若二者相同，cross terms 没产生额外能力。
4. 最后看 mode-aware vs parallax；若简单几何启发式持平，论文价值显著下降。
5. 只有 controlled E3 通过后，才进入 E4 的公开 checkpoint/真实场景验证。

## 8. No-Go 条件

满足任一项应停止扩大项目：

- 只有改颜色纹理而非几何 mode 时才有差异；
- directional gap 由 coverage 或 alpha 饱和造成；
- diagonal/per-Gaussian baseline 与 full mode score 选择一致且恢复相同；
- parallax heuristic 达到同样结果；
- 结果只在一个手工 orientation 或一个 epsilon 下成立；
- 真实 checkpoint E4 上没有 matched equal-scalar pairs。

## 9. E3 v2 terminal amendment

E3 v2 不修改上述任何 v1 规则或结果。它保持 scene、颜色、camera、mode bank 和
observation 不变，只把 full 与 diagonal measurement 改为同一批
`g_k=J^Tz_k`。两批独立的 256-probe banks 分别负责 selection 和 held-out
evaluation；另加 estimator convergence、projected-overlap order margin、
noise-free calibration 和 selector diversity gates。

完整公式、阈值、终局解释和唯一输出路径见
`docs/e3_v2_vjp_protocol.md`。v2 后不允许通过换 scene、颜色、相机、阈值或
amplitude 搜索继续迭代，也不自动进入 E4。

历史结果更新：终局 v2 已从冻结 protocol revision `eaba4d4` 一次运行完成，正式
状态为 `fail_measurement_contract`；结果与终止解释见 `docs/e3_v2_results.md`。
