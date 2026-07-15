# Microlocal Observability — E3 v1 最终报告

日期：2026-07-15  
workspace：`/home/chatsign/data/data-002/microlocal_observability_workspace`  
分支：`experiment/e3-gsplat-aduaed16623wklx`

## 结论先行

> **独立审计补记（2026-07-15）：** v1 的正式 Fail 与全部 raw metrics 永久保留；
> 但其 full score 是包含 sorting-order jump 的 finite-difference secant，diagonal
> Fisher 是当前排序分支上的 autograd VJP。两者不是同一个 Jacobian，因此
> `0 matched pairs` 与 NBV failure 不能作为原始 same-Jacobian 假设的有效否证。
> 唯一获准的终局检验 VJP-only E3 v2 后续已完成并正式 Fail；最终结论见
> `to_human/E3_V2_FINAL_REPORT.md`。仍不进入 E4 或训练。

以下正文保留 v1 收题时的原始报告语境；与补记冲突的理论解释以补记为准，原始
数值、gates 和 Fail 决策不变。

任务已经执行到预注册决策终点。E0-E2 在当前机器重新复现并全部通过；唯一未完成
的官方 gsplat/CUDA E3 v1 已在 RTX A6000 上正式运行，结果为 **Fail（2/6 gates）**。

这不是环境失败，也不是“差一点通过”：

1. renderer 非空、相机画面正常、candidate coverage 公平；
2. mode energy 对 epsilon 不收敛；
3. 12 个 modes 的能量比只有 `1.277x`，没有任何 matched diagonal/full pair；
4. mode-aware NBV 比最佳 scalar baseline 反而差 `0.594%`；
5. finite-amplitude recovery 被约 75% 的系统偏差主导，而不是噪声。

后续 D0-D5 诊断定位了数值根因：近共面、相互重叠、颜色不同的 Gaussians 在法向
corrugation 下发生 hard depth-order swaps。Alpha accumulation 对顺序近似不敏感，
但 RGB over-compositing 会产生有限跳变；再除以越来越小的 epsilon，就得到发散的
“导数能量”。同色控制将 `epsilon=1e-3` 的能量降低约 `620x`，并把 amplitude
估计从 `ahat/a=0.235` 恢复到 `0.947`，形成直接的机制控制。

诊断解释了 v1 为什么测量失效，但不能把 v1 改成 Pass。按原 No-Go 规则，本项目
现在停止在 E3：**不进入 E4、不训练大模型、不声称真实 3DGS/NBV 有效。**

## 1. 我们实际检验的对象

观测模型在当前 scene 附近线性化为

```text
y = R(theta) + noise
R(theta + delta) ~= R(theta) + J delta
H = J^T Sigma_n^-1 J
```

传统 diagonal Fisher 只保留 `H_ii`。对跨 Gaussian coherent mode `psi`，完整
observability 是

```text
O(psi) = psi^T H psi = ||Sigma_n^-1/2 J psi||^2.
```

其中 cross terms `H_ij psi_i psi_j` 描述邻近 primitives 的协同增强或抵消。项目的
真正主张不是“发明 Fisher”，而是用 `(x, xi, h)` 有限尺度 probes 作为 full Hessian
与 pointwise scalar 之间的结构化表示。

E0-E2 证明这种 diagonal blind spot 可以存在；E3 要回答它是否在真实 3DGS
rasterizer 中既可稳定测量，又能改善 targeted next-best-view。

## 2. 证据阶梯

| 阶段 | 结果 | 它能证明什么 | 它不能证明什么 |
|---|---|---|---|
| E0 Fourier slice | Pass | 相同 spatial diagonal 可对应九数量级 mode gap | 非线性 renderer |
| E1 alpha compositor | Pass | 非线性 alpha Jacobian 仍有 diagonal blind spot | 3D perspective/3DGS |
| E2 coordinate deformation | Pass | 几何 deformation modes 仍有差异 | 官方 gsplat/真实场景 |
| E3 v1 gsplat | Fail | 当前 panel/probe/camera contract 不成立 | 不能据此宣称一般理论必错 |

当前最窄、最准确的结论是：数学区分在受控 surrogate 中成立，但本次真实 3DGS
机制迁移失败。

## 3. 正式 E3 v1

### 3.1 Provenance

- 上游 preregistration revision：`23d4734359eb2b02e73e0b235d3ce4291b8fcb02`；
- 正式运行前 revision：`91231019a3415615fb5b2d1b61503eed07b5bb65`；
- 正式结果 commit：`3da053c5f55008b3fc9368424b9ba9bb8b836e3d`；
- frozen config SHA-256：
  `f2d57928dae20b8f2cf12167c59c1188994e13554a16a311fc6b8ed429dc6c7e`；
- backend：`gsplat==1.5.3`；
- PyTorch：`2.7.1+cu126`，built CUDA `12.6`；
- GPU：NVIDIA RTX A6000 48 GB；
- 原始结果：`experiments/results/e3_gsplat/result.json`。

### 3.2 Gates

| Gate | 阈值 | 实测 | 结果 |
|---|---:|---:|---|
| renderer nonblank | alpha mean `(0.001, 0.9999)` | `0.423318` | Pass |
| FD stability | relative diff `<=0.10` | `1.081725` | Fail |
| directional ratio | `>=2x` | `1.277064x` | Fail |
| matched pair | count `>=1` | `0` | Fail |
| coverage comparable | CV `<=0.15` | `0.078753` | Pass |
| mode-aware NBV | `>=10%` better | `-0.5943%` | Fail |

所有 12 个 mode-aware selectors 都选 `az_p30`；diagonal Fisher 与 total Fisher
都选 `az_p50`。这说明 v1 的 score 没有产生 mode-specific targeted behavior。

### 3.3 Recovery outcome

真实 amplitude 是 `0.006`，各方法估计约 `0.0012-0.0018`。RMSE 约 `0.0045`，
而 Monte Carlo standard deviation 只有约 `3e-6`。因此 RMSE 不是在比较视角带来
的噪声抑制，而是在比较几乎共同的 nonlinear/derivative bias；该 outcome 不满足
有效 NBV 测量的前提。

## 4. 为什么 finite difference 发散

### 4.1 排除随机性

unchanged repeat 完整复现 full-mode energies、recovery aggregates、selected views
和 gates；所有 preview PNG byte-identical。相同 scene 连续 render 的 RGB/alpha
也逐 bit 相同。Hutchinson VJP 只有约 `1e-8` relative 的 CUDA reduction 漂移，
不改变任何选择。

### 4.2 Epsilon chain

同一个 mode 的 base directional energy：

| Epsilon | Energy |
|---:|---:|
| `2.5e-4` | `4,904,335` |
| `5e-4` | `1,297,629` |
| `1e-3` | `386,660` |
| `2e-3` | `149,512` |

真实可微 Jacobian 的能量应在 epsilon 缩小时收敛，而这里快速发散，表现为确定性
discontinuity/quantization。

### 4.3 RGB/alpha decomposition

跨 12 modes 与 3 base cameras 汇总：

| Epsilon | RGB energy | Weighted-alpha energy | Alpha fraction | Corr(order flips, log RGB energy) |
|---:|---:|---:|---:|---:|
| `2.5e-4` | `4.786e7` | `648` | `0.00135%` | `0.911` |
| `1e-3` | `4.747e6` | `544` | `0.0115%` | `0.972` |
| `8e-3` | `4.157e5` | `516` | `0.124%` | `0.795` |

Alpha energy 基本稳定，RGB energy 却随 epsilon 缩小发散。Depth-order flips 与
RGB energy 高度相关，center camera 同时具有最多 flips 和最大能量。

### 4.4 Uniform-color causal control

只把每个 Gaussian 的颜色替换成共同均值，保持 geometry、opacity、modes、camera
和 gsplat 完全不变：

- `epsilon=1e-3` observation energy 降低约 `620x`；
- `1e-3` vs `5e-4` FD relative difference 从 `0.991` 降到 `0.0728`；
- `1e-3` 到 `8e-3` 的相邻 step differences 稳定在 `1.6-2.0%`。

同色时 RGB 是共同颜色乘 opacity accumulation，深度顺序交换不再产生不同颜色的
over-compositing jump。这个控制把 causal mechanism 锁定为 color × hard order，
而不是一般 CUDA 随机性。

## 5. 为什么 amplitude 被估小四倍

在原始 v1 setting（derivative epsilon `1e-3`，truth `0.006`）：

| Scene / cameras | Median `ahat/a` | Cosine(derivative, secant) | Orthogonal residual |
|---|---:|---:|---:|
| original / base+`az_p30` | `0.235` | `0.511` | `0.856` |
| original / base+`az_p50` | `0.239` | `0.515` | `0.855` |
| uniform / base+`az_p30` | `0.947` | `0.961` | `0.235` |
| uniform / base+`az_p50` | `0.965` | `0.964` | `0.260` |

原色的小步 centered derivative 被 order-swap jumps 污染，方向与 `0.006` 的实际
one-sided scene response 只有约 0.51 cosine。Decoder 因而不是“噪声大”，而是
使用了错误的局部方向。去掉 color-order effect 后，calibration 与 alignment 都恢复。

此外 mode RMS 被归一化为 1，但 peak coefficient 是 `2.80-3.70`；`0.006` 真值
对应 peak displacement `0.0168-0.0222`，约为 Gaussian normal scale 的
`0.62-0.82x`。它并非 infinitesimal，也进一步要求独立的 noise-free calibration
gate。

## 6. 对研究主张的影响

### 仍然成立

- `psi^T H psi` 与 diagonal approximation 的数学区别；
- E0-E2 中受控 diagonal blind spots；
- 用 physical deformation modes 避免 network-weight gauge 的动机；
- full Hessian 与 scalar uncertainty 之间需要结构化表示的问题价值。

### 当前没有证据支持

- 官方 3DGS renderer 中可稳定计算的 v1 phase-space symbol；
- equal-diagonal/full-gap matched pairs；
- mode-targeted NBV 优于 total Fisher、coverage 或 parallax；
- natural scene、opaque surface、active mapping 或 hallucination certificate。

### 必须拒绝的叙述

- 不能把 uniform-color diagnostic 当作 E3 Pass；
- 不能删掉 RGB、改 epsilon 或放宽 threshold 后覆盖 v1；
- 不能从 E0-E2 直接外推真实 3DGS；
- 不能进入 E4 后再用更多场景掩盖当前 measurement invalidity。

## 7. 若未来另起 E3 v2

这不属于当前任务，且必须重新 preregister。最低要求是：

1. 新增 overlapping-primitive order-stability gate，而不是统计所有 primitive pairs；
2. 选择固定-order、order-insensitive observation，或显式 smooth-order renderer；
3. 在正式 NBV 前要求 FD convergence，例如两个相邻 step 的能量差 `<=10%`；
4. 新增 noise-free decoder calibration：`ahat/a` 接近 1、secant cosine 足够高；
5. recovery 比较使用 common random numbers，减少不同方法之间的 Monte Carlo 方差；
6. 再验证 matched pairs、mode-specific selector diversity 和 parallax baseline；
7. v2 结果使用新 config、新 output 和新提交，不触碰 v1。

只有 v2 controlled test 通过后，才有理由考虑两个真实 checkpoint、两个 camera arcs
和两个 probe scales 的 E4。

## 8. 可复现入口

```bash
cd /home/chatsign/data/data-002/microlocal_observability_workspace
source .venv/bin/activate

python scripts/check_environment.py
python -m unittest discover -s tests -v
python -m compileall -q src experiments scripts tests

# E0-E2
bash scripts/run_cpu_baselines.sh

# 正式 E3 v1 已封存；不要 overwrite
python -m microlocal_observability.e3 \
  --config configs/e3_panel.json \
  --output experiments/results/e3_gsplat_repeat_local \
  --backend gsplat \
  --device cuda

# D4/D5 diagnostic（已有结果时另选 output）
python scripts/diagnose_e3_color_order_linearity.py \
  --output experiments/results/e3_color_order_linearity_repeat/result.json
```

## 9. 关键文件

- `experiment.md`：E3 v1 preregistration；
- `result.md`：正式 gate 结果与最终决策；
- `experiments/results/e3_gsplat/result.json`：正式 raw result；
- `docs/e3_v1_failure_diagnostic_protocol.md`：D0-D5 锁定协议；
- `docs/e3_v1_failure_diagnostic_results.md`：诊断结果；
- `experiments/results/e3_component_diagnostic/result.json`：RGB/alpha/order rows；
- `experiments/results/e3_color_order_linearity/result.json`：uniform-color 与 amplitude matrix；
- `research-log.md`、`findings.md`、`research-state.yaml`：可恢复研究状态。

## 最终决策

**E3 v1 = Fail；controlled project = No-Go；停止扩大。**

这不是“任务没完成”，而是按照预注册规则完成后得到的负结果。完整完成的含义是
保留失败、解释失败、划清仍可主张与不可主张的边界，并在证据不支持时停止。
