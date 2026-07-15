# Results and Decision Log

更新时间：2026-07-15

## 1. 总状态

| 阶段 | 状态 | 是否使用 GPU | 是否训练 | 结论范围 |
|---|---|---:|---:|---|
| E0 | Pass | 否 | 否 | 线性 limited-angle 反例成立 |
| E1 | Pass | 否 | 否 | 非线性 alpha renderer 中仍成立 |
| E2 | Pass | 否 | 否 | coordinate deformation coherent modes 中仍成立 |
| E3 v1 | Fail | 是 | 否 | 受控 synthetic 3DGS 未通过四项 gate；保留负结果并进入数值诊断 |
| E3 v2 | Fail | 是 | 否 | estimator 收敛，但 order/calibration 与 H1 matched-pair gates 失败 |

当前决策：**E3 v1 Fail；E3 v2 Fail；controlled project 终局 No-Go。** 不重跑、
不进入 E4、不训练，也不能声称真实 3DGS 或自然场景上的有效性。

## 2. E0 结果

来源：`experiments/results/baseline/e0_phase_observability.json`

- diagonal Fisher relative spread：`0.0`；
- 最可见 mode observability：`0.999845`；
- 最不可见 mode observability：约 `1.0e-9`；
- directional gap：`0.999845`；
- score 与 recoverable energy 的 Parseval identity 误差：`2.22e-16`；
- scalar Fisher 选出的候选视角，对 target mode 的改善仅为 mode-aware 的 `1.43e-8` 倍。

解释：`diag(A*A)` 可以逐点完全相同，而相干方向 mode 的可恢复性相差约九个数量级。

## 3. E1 结果

来源：`experiments/results/baseline/e1_alpha_renderer_jacobian.json`

- analytic Jacobian vs finite difference relative error：`1.09e-7`；
- best recoverable fraction：`0.8262`；
- worst recoverable fraction：`2.12e-6`；
- diagonal Fisher orientation CV：`0.000454`；
- target 90-degree mode base recovery：`5.57e-5`；
- mode-aware view 后：`0.5657`；
- scalar Fisher selected view 后：`0.000347`。

解释：E0 不是 Fourier mask 独有现象；真实 alpha compositing 的局部 Jacobian 也保留被 diagonal 丢失的跨网格 mode 信息。

## 4. E2 结果

来源：`experiments/results/baseline/e2_deformation_modes.json`

- exact bilinear derivative vs finite difference error：`7.18e-8`；
- coherent deformation recoverability gap：`0.2965`；
- deformation diagonal Fisher orientation CV：`0.00498`；
- mode-aware selected view：`100 deg`，target gain `0.11715`；
- angle-aligned heuristic：`90 deg`，target gain `0.03996`；
- scalar Fisher selected view：`140 deg`，target gain `0.00118`。

解释：最佳相机角不等于 mode angle；必须经过 renderer 才能知道 mode 如何变成图像证据。这排除了一个纯角度对齐小技巧。

## 5. E3 v1 正式结果

状态：**Fail**。正式文件由冻结 config 和官方 gsplat backend 自动生成：

```text
experiments/results/e3_gsplat/result.json
experiments/results/e3_gsplat/base_preview.png
experiments/results/e3_gsplat/candidate_*.png
```

运行事实：

- Git revision：`91231019a3415615fb5b2d1b61503eed07b5bb65`；
- GPU：NVIDIA RTX A6000；
- PyTorch / built CUDA / gsplat：`2.7.1+cu126` / `12.6` / `1.5.3`；
- base alpha mean：`0.4233177`，renderer 非空 gate 通过；
- finite-difference energy relative difference：`1.081725`，高于 `0.10`，失败；
- base directional energy max/min：`1.277064x`，低于 `2x`，失败；
- candidate coverage CV：`0.078753`，低于 `0.15`，通过；
- matched diagonal/full pair count：`0`，失败；
- mode-aware mean RMSE：`0.00451713`；
- 最佳 scalar：`total_fisher`，mean RMSE `0.00449044`；
- mode-aware relative improvement：`-0.5943%`，要求至少 `+10%`，失败。

六项 gates 中两项通过、四项失败，最终 E3 v1 decision 为 **Fail**。所有 12 个
mode 的 mode-aware selector 都选 `az_p30`，而 diagonal Fisher 和 total Fisher 都
选 `az_p50`；当前候选排序没有表现出 mode-specific target selection。

有限振幅 recovery 还出现强系统偏差：真实振幅为 `0.006`，各方法的平均估计约
`0.0012-0.0018`，RMSE 几乎完全由约 `-0.0042` 到 `-0.0048` 的 bias 主导，而
Monte Carlo 标准差仅约 `3e-6`。因此 v1 不仅没有应用增益，其 outcome 还处于强
非线性或不稳定导数区间；后续只能用独立 diagnostic config 解释原因，不能覆盖
本结果或移动 v1 gates。

### 5.1 失败根因诊断

正式结果提交后，以独立 config/output 做了 D0-D5 exploratory diagnostics：

- unchanged repeat 完整复现 gates、full-mode metrics、recovery 和 selections；
- first-mode energy 随 epsilon 从 `2e-3` 缩小到 `2.5e-4`，由 `1.50e5`
  发散到 `4.90e6`；
- 相同输入渲染逐 bit 一致；不稳定不是随机性；
- 原色 panel 的 aggregate RGB FD energy 在 `2.5e-4` 为 `4.786e7`，加权
  alpha energy 仅 `648`；depth-order flips 与 log RGB energy 的固定-epsilon
  相关为 `0.79-0.97`；
- 将所有 Gaussian 改为同一颜色后，`epsilon=1e-3` 的 observation energy
  降低 `620x`，`epsilon=1e-3` vs `5e-4` 的相对差由 `0.991` 降到
  `0.0728`；
- 在 v1 的 `epsilon=1e-3`、真值 `0.006`、base+`az_p30` 条件下，原色场景
  median `ahat/a=0.235`、cosine `0.511`；同色控制恢复到 `0.947`、
  cosine `0.961`。

因此强 recovery bias 与 FD 发散的主要来源是近共面、重叠、不同颜色 splats 的
hard depth-order swaps。v1 的 full score 跨越 sorting boundary，而 diagonal
Fisher 使用当前 autograd 排序分支。所谓另三个“科学失败”来自两个不同线性对象，
不能作为原始同一 Jacobian 假设的有效否证；它们仍作为 v1 的正式观测结果保留。

## 6. E3 v2 正式结果

终局 v2 使用同一批 `g_k=J^Tz_k` 同时估计 full mode energy 与 diagonal Fisher，
不使用 finite-difference derivative。selection/evaluation 各使用 256 个独立
Rademacher VJPs。它从 clean protocol revision `eaba4d4` 一次正式完成，结果为
**Fail (`fail_measurement_contract`)；5/9 gates 通过。**

- 协议：`docs/e3_v2_vjp_protocol.md`；
- 配置：`configs/e3_v2_vjp.json`；
- raw result：`experiments/results/e3_v2_vjp/result.json`；
- 详细结果：`docs/e3_v2_results.md`；
- config SHA：`a9f45e964e5ddf4f9f9dd4b8cf701a14ba18fac98cbab276b63b84eb5971f1f2`；
- estimator convergence：prefix p95 `0.1431`、RSE p95 `0.0973`、bank median
  difference `0.0217`、view agreement `11/12`，全部通过；
- same-Jacobian base directional ratio：`1.763803x`，低于 `2x`；
- matched pair：`0`；最接近的一对 diagonal difference `0.4388%`，full ratio
  为 `1.664725x`；各 mode 的 full/diagonal ratio 为 `1.3430x-2.3075x`；
- order margin：每个 mode 有 `1.05%-1.08%` overlap pairs 为 exact zero margin，
  valid modes `0/12`；
- calibration：median absolute relative bias `262.1597`，p90 `594.7066`，median
  cosine `0.02504`；
- mode-aware 使用 3 个不同 views，nominal normalized-RMSE improvement
  `+22.808%`，但 calibration invalid，因此不能作为恢复/NBV 证据。

## 7. 决策规则

v2 的 estimator gate 通过，排除了 probe 数量不足或随机 ranking 作为 H1 失败解释。
`0.4388%` equal-diagonal difference 对应 `66.47%` full-energy separation，说明
same-Jacobian cross terms 具有中等、可信的结构；但它没有达到预注册 `>=2x` 大效应，
仍是正式 H1 Fail。order/calibration prerequisites 同时失败，所以 nominal H2 pass
不可解释。更底层的结论是：hard sorting boundary 附近，即使 full local Fisher 比
diagonal 更丰富，single-branch Fisher 也不能作为可靠的 finite-scene evidence。
按冻结 terminal rule：保留全部负结果并收题，不通过改阈值、打破 ties、换
observation 或换 scene 制造第三次机会。
