# Microlocal Observability

把 neural scene reconstruction 的不确定性从“每个点或 Gaussian 的一个标量”重新定义为“渲染算子对局部相干几何模式的可观测性”。

当前状态：**E0-E2 已通过；官方 gsplat/CUDA E3 v1 已完成并判定 Fail；不进入 E4，
不训练大模型。** 完整结论与根因见
[`to_human/E3_V1_FINAL_REPORT.md`](to_human/E3_V1_FINAL_REPORT.md)。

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

E0-E2 结果文件在 `experiments/results/baseline/`。它们只证明受控反例存在，不证明真实 3DGS 场景有效。
E3 v1 原始结果位于 `experiments/results/e3_gsplat/`；诊断表明近共面、不同颜色
Gaussian 的硬深度换序污染了 RGB 有限差分，但移除该污染也不能追溯性地把 v1
改成通过。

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
```

主结果写入：

```text
experiments/results/e3_gsplat/result.json
```

`result.json` 自动记录 Git revision、PyTorch/CUDA/gsplat 版本、GPU 名称、完整 config、逐 mode/逐候选视角分数和全部预注册 gates。

## E3 回答什么

E3 使用同一个 20x20 Gaussian panel、相近 coverage 的候选视角，以及 12 个跨 Gaussian 法向 corrugation modes。它比较：

1. `mode_aware`：最大化 \(\|J_v\psi\|^2\)。
2. `diagonal_fisher`：只保留 `diag(J_v^T J_v)`。
3. `total_fisher`：最大化 Fisher trace。
4. `coverage`：最大化渲染 alpha coverage。
5. `parallax`：简单的大基线几何启发式。

最终指标不是“分数看起来不同”，而是在加入一个候选视角后，对有限振幅 mode 的 noisy amplitude estimation RMSE。

只有同时满足以下条件才算 E3 Pass：

- renderer 非空且有限差分对步长稳定；
- base views 下不同 coherent modes 的能量比至少 `2x`；
- 至少存在一对 mode：对角分数差 `<5%`，完整 mode energy 相差 `>2x`；
- 候选视角 coverage CV 不超过 `15%`；
- mode-aware NBV 的平均 RMSE 比最佳 scalar baseline 至少降低 `10%`。

`reference` backend 只用于检查代码路径，**不得作为研究结果**；只有 `gsplat` backend 的结果计入 E3。

## 仓库结构

```text
.
├── AL.md                              # 最近邻文献综述与 novelty 边界
├── experiment.md                      # E0-E3 预注册实验协议
├── result.md                          # 当前事实、结果模板与 Go/No-Go
├── configs/e3_panel.json              # 冻结的 E3 配置和阈值
├── docs/
│   ├── problem_definition.md          # 新问题定义
│   ├── theory.md                      # 数学对象与 3DGS 连接
│   ├── novelty_audit.md               # 可主张/不可主张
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
现在只能作为待验证的研究假设；E3 v1 没有提供真实 3DGS 支持，不能作为已证实的
论文结论。
