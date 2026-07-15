# Results and Decision Log

更新时间：2026-07-15

## 1. 总状态

| 阶段 | 状态 | 是否使用 GPU | 是否训练 | 结论范围 |
|---|---|---:|---:|---|
| E0 | Pass | 否 | 否 | 线性 limited-angle 反例成立 |
| E1 | Pass | 否 | 否 | 非线性 alpha renderer 中仍成立 |
| E2 | Pass | 否 | 否 | coordinate deformation coherent modes 中仍成立 |
| E3 | Pending | 是 | 否 | 等待真实 `gsplat` CUDA 结果 |

当前决策：**Go for controlled E3 only**。尚不能声称真实 3DGS 或自然场景上的有效性。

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

## 5. E3 结果槽位

状态：**Pending remote GPU run**。

正式文件应由代码生成：

```text
experiments/results/e3_gsplat/result.json
experiments/results/e3_gsplat/base_preview.png
experiments/results/e3_gsplat/candidate_*.png
```

GPU 端不得手填数值。回传后按以下顺序更新本节：

```text
Git revision:
GPU / CUDA / torch / gsplat:
Runtime:
Base alpha mean:
Finite-difference stability:
Base directional energy max/min:
Candidate coverage CV:
Matched diagonal pair count:
Best matched pair full-energy ratio:
Mode-aware mean RMSE:
Best scalar method and mean RMSE:
Relative RMSE improvement:
Gates:
Final E3 decision:
```

## 6. 决策规则

### E3 Pass

六个预注册 gates 全部通过，并且 preview/数值检查没有 renderer convention、alpha saturation 或 CUDA nondeterminism 异常。下一步才允许做 E4：公开 3DGS checkpoint、两个场景、两个 camera arcs、两个 probe scales。

### E3 Mixed

matched pair 成立但 NBV 不优于 parallax，说明 representation 可能有理论信息却缺少应用增益。此时只考虑理论/诊断型论文，不扩成 active mapping 系统。

### E3 Fail

找不到 equal-diagonal/full-energy-gap pair，或 mode-aware 不优于最佳 scalar baseline。保留负结果并收题，不通过改阈值把它修成 Pass。
