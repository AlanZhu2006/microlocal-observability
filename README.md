# Microlocal Observability

把 neural scene reconstruction 的不确定性从“每个点或 Gaussian 的一个标量”重新定义为“渲染算子对局部相干几何模式的可观测性”。

当前状态：**E0-E2 已通过；官方 gsplat/CUDA E3 v1 与终局 VJP-only E3 v2 均为
Fail；controlled project 已收题。** 不重跑 v2，不进入 E4，不训练大模型。v1
完整结果见 [`to_human/E3_V1_FINAL_REPORT.md`](to_human/E3_V1_FINAL_REPORT.md)，
终局结论见 [`to_human/E3_V2_FINAL_REPORT.md`](to_human/E3_V2_FINAL_REPORT.md)。

## 核心定义

给定相机集合 \(\mathcal C\)、renderer Jacobian \(J_{\mathcal C}\) 和噪声协方差 \(\Sigma_n\)，normal operator 为

\[
H_{\mathcal C}=J_{\mathcal C}^{\top}\Sigma_n^{-1}J_{\mathcal C}.
\]

传统方法通常把它压成 `diag(H)`、per-Gaussian block、coverage 或一个标量 uncertainty。这里改为查询局部有限尺度 probe \(\psi^h_{x,\xi}\)：

\[
\mathcal O_h(x,\xi)
=
\frac{\langle\psi^h_{x,\xi},H_{\mathcal C}\psi^h_{x,\xi}\rangle}
{\langle\psi^h_{x,\xi},\psi^h_{x,\xi}\rangle}
=
\frac{\|\Sigma_n^{-1/2}J_{\mathcal C}\psi^h_{x,\xi}\|_2^2}
{\|\psi^h_{x,\xi}\|_2^2}.
\]

直观上，不只问“这个位置是否被看见”，而问：

> 同一位置、同一尺度内，哪一种成片 Gaussian 协同变化的几何模式会真实改变图像，哪一种会在渲染中抵消？

这与 ChordEdit 的共同点是替换问题的基本对象，而不是增加一个 loss：

- ChordEdit：逐点特征残差 -> 特征质量的最优传输。
- 本项目：逐点不确定性 -> renderer normal operator 的有限尺度 phase-space symbol。

## 当前证据

| 阶段 | 前向模型 | 关键结果 | 决策 |
|---|---|---|---|
| E0 | limited-angle Fourier slice | 对角 Fisher 完全相同，mode observability 相差约九个数量级 | Pass |
| E1 | 非线性 alpha compositing | Jacobian 检查误差 `1.09e-7`；recoverability `0.826` vs `2.1e-6` | Pass |
| E2 | Bayes' Rays 式坐标形变 | 导数误差 `7.18e-8`；mode-aware target gain `0.117` vs scalar `0.00118` | Pass |
| E3 v1 | 官方 `gsplat` CUDA rasterizer | 2/6 gates；方向比 `1.277x`；0 matched pairs；NBV `-0.594%` | Fail |
| E3 v2 | 同一 `gsplat` scene、共享 VJP sketches | estimator 收敛；H1-closest pair `1.665x`；0 个 `>=2x` pairs；calibration Fail | Fail |

E0-E2 结果文件在 `experiments/results/baseline/`。它们只证明受控反例存在，不证明真实 3DGS 场景有效。
E3 v1 原始结果位于 `experiments/results/e3_gsplat/`；诊断表明近共面、不同颜色
Gaussian 的硬深度换序污染了 RGB 有限差分。独立审计进一步发现 v1 的 full score
是含换序 jump 的 secant，而 diagonal baseline 是固定排序分支的 VJP，因此 v1
没有完成原本要求的同一 Jacobian 比较。这个解释不会把 v1 追溯性改成通过。

## E3 复现

完整步骤见 `docs/remote_gpu_runbook.md`。最短流程如下：

```bash
git clone <REMOTE_URL> microlocal-observability
cd microlocal-observability
git switch -c experiment/e3-gsplat-$(hostname)

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# 先按服务器 CUDA 版本安装 PyTorch，再执行：
python -m pip install -r requirements/gpu.txt
python -m pip install -e . --no-deps

python scripts/check_environment.py
bash scripts/run_e3.sh

# E3 v2 已正式完成；结果分支中脚本会拒绝覆盖已有结果
```

主结果写入：

```text
experiments/results/e3_gsplat/result.json
experiments/results/e3_v2_vjp/result.json
```

`result.json` 自动记录 Git revision、PyTorch/CUDA/gsplat 版本、GPU 名称、完整 config、逐 mode/逐候选视角分数和全部预注册 gates。

## E3 回答什么

E3 使用同一个 20x20 Gaussian panel、相近 coverage 的候选视角，以及 12 个跨 Gaussian 法向 corrugation modes。它比较：

1. `mode_aware`：最大化 \(\|J_v\psi\|^2\)。
2. `diagonal_fisher`：只保留 `diag(J_v^T J_v)`。
3. `total_fisher`：最大化 Fisher trace。
4. `coverage`：最大化渲染 alpha coverage。
5. `parallax`：简单的大基线几何启发式。

E3 v1 的有限差分实现已封存。E3 v2 对每个 image-space Rademacher probe 只做
一次 `g_k=J^Tz_k`，并从同一批 `g_k` 同时计算完整 mode energy、diagonal mode
energy 和 Fisher trace。selection bank 选视角，独立 evaluation bank 计算 held-out
有限振幅 calibration 与 noisy amplitude RMSE。

E3 v2 原预注册要求同时满足：

- renderer 非空，VJP estimator 收敛，overlap-aware order margin 和 noise-free
  calibration 均有效；
- base views 下不同 coherent modes 的能量比至少 `2x`；
- 至少存在一对 mode：对角分数差 `<5%`，完整 mode energy 相差 `>2x`；
- 候选视角 coverage CV 不超过 `15%`；
- mode-aware NBV 的平均 RMSE 比最佳 scalar baseline 至少降低 `10%`。

v2 不提供 reference evidence path；只有官方 `gsplat==1.5.3` CUDA backend 的单次
冻结结果计入 E3 v2。正式结果为 5/9 gates：estimator convergence、coverage、
selector diversity 和 nominal NBV 通过，但 order margin、noise-free calibration、
directional ratio 与 matched pair 失败。NBV 数值因 calibration invalid 不可主张。
最接近通过 H1 的 pair 在 diagonal 只差 `0.4388%` 时具有 `1.6647x` full ratio；
各 mode 的 full/diagonal ratio 为 `1.343x-2.308x`。因此 v2 保留了可信的
中等 cross-term structure，但没有达到预注册的 `>=2x` 大效应或建立应用价值。

## 仓库结构

```text
.
├── AL.md                              # 最近邻文献综述与 novelty 边界
├── experiment.md                      # E0-E3 v1 历史协议与 v2 入口
├── result.md                          # 当前事实、结果模板与 Go/No-Go
├── configs/e3_panel.json              # 冻结的 E3 v1 配置和阈值
├── configs/e3_v2_vjp.json             # 冻结的终局 E3 v2 配置
├── docs/
│   ├── problem_definition.md          # 新问题定义
│   ├── theory.md                      # 数学对象与 3DGS 连接
│   ├── novelty_audit.md               # 可主张/不可主张
│   ├── e3_v2_vjp_protocol.md          # 同一 Jacobian 的终局协议
│   ├── remote_gpu_runbook.md          # 远端 GPU 操作手册
│   └── git_workflow.md                # 分支、结果回传和提交规范
├── experiments/                       # E0-E2 可复现实验
├── scripts/                            # 环境检查与 E3 一键运行
├── src/microlocal_observability/       # 相机、scene、mode、renderer、metrics
└── tests/                              # 配置、坐标系和 mode invariant
```

## 当前最准确的论文主张

> We replace pointwise or per-primitive uncertainty with a finite-scale phase-space symbol of the rendering normal operator, preserving coherent cross-primitive null modes without forming the full Hessian.

它不是“新 Fisher information”，也不是“第一次研究 NeRF null space”。这句话
终局 E3 v2 没有达到预注册的 same-Jacobian `>=2x` matched representation gap；
虽然观察到中等 cross-term structure，有限 residual 却不满足 calibration 前提。
这句话仍可作为一般数学动机，但不能作为本项目已经验证的 3DGS/NBV 结论。
