# Microlocal Observability — E3 v2 终局报告

日期：2026-07-15
workspace：`/home/chatsign/data/data-002/microlocal_observability_workspace`
分支：`experiment/e3-v2-vjp-aduaed16623wklx`

## 最终结论

**E3 v2 正式 Fail，状态是 `fail_measurement_contract`，5/9 gates 通过。项目在此
终局收题：不重跑 v2、不改阈值、不换 scene/camera/color、不进入 E4、不训练。**

这个结果同时回答了两个此前混在一起的问题：

1. v1 的方法学错误已经真正修复。v2 的 full、diagonal 和 trace 全部来自同一批
   `g_k=J^Tz_k`，不使用 finite difference；estimator convergence 明确通过。
2. 在这个正确的同一 Jacobian 比较下，12 个 modes 的 full energy 最大/最小只有
   `1.7638x`，`>=2x` matched pairs 仍为 `0`。因此没有达到预注册的大效应
   representation-gap gate；这不等于 mode information 完全不存在。
3. 最接近 matched pair 的两个 modes 的 diagonal Fisher 只差 `0.4388%`，full
   energy 却相差 `66.47%`；各 mode 的 full/diagonal ratio 为 `1.343x-2.308x`。
   这是可信的中等 cross-Gaussian structure，但不足以改写正式 H1 Fail。

v2 还出现了 nominal `+22.81%` mode-aware NBV gain 和 3 个不同选择视角，但这个
数值不能作为恢复增益：原 panel 在大量 projected-overlap pair 上具有精确零深度
margin，noise-free calibration 即使降到 amplitude `1e-6` 仍彻底失效。

所以最准确的终局表述是：

> 同一 Jacobian 的局部 VJP estimator 稳定、能产生一些 mode-specific view
> ranking，也保留了中等 cross-Gaussian gap；但冻结的 gsplat panel 没有达到
> 预注册的 `>=2x` equal-diagonal/full-gap，
> 也没有一个能连接到有限渲染 residual 的稳健排序分支。它不构成可主张的
> 大效应 observability representation 或 NBV 应用证据。

## 1. 为什么 v2 是必要的

E3 v1 永久保持正式 Fail。v1 的根因诊断正确，但独立审计发现了更深的方法学错误：

```text
v1 full：跨越 order swap 的 finite-difference secant energy
v1 diagonal：当前固定 sorting branch 的 autograd VJP Fisher
```

它们不是同一个 `J`，所以 v1 的 `0 matched pairs` 和 negative NBV 不能单独否定
原始理论。v2 用同一个 reverse pass 的梯度 row 同时计算：

\[
\widehat{O}(\psi)=\frac1K\sum_k(g_k^T\psi)^2,
\qquad
\widehat{\operatorname{diag}(J^TJ)}=\frac1K\sum_k g_k\odot g_k.
\]

一次 VJP 同时 score 全部 12 个 modes。selection 与 evaluation 使用两个独立的
256-probe banks，避免同一随机分数自证。

## 2. Provenance

- v1 Fail 分支 HEAD：`6668b11`；
- 错误 preregistration SHA 已在独立 commit `8dbc4dd` 修复；
- 正确上游 v1 preregistration revision：
  `23d4734359eb2b02e73e0b235d3ce4291b8fcb02`；
- v2 protocol revision：
  `eaba4d419bbd2b4323ae4fbe9d119a4f74e4f59a`；
- v2 config SHA-256：
  `a9f45e964e5ddf4f9f9dd4b8cf701a14ba18fac98cbab276b63b84eb5971f1f2`；
- result JSON SHA-256：
  `0381b4c6a975f8021fc6b64721cd2544358c891ebab04efdeecba8711e938228`；
- run start worktree：clean；
- RTX A6000 48 GB，PyTorch `2.7.1+cu126`，CUDA `12.6`，`gsplat==1.5.3`；
- 正式 raw result：`experiments/results/e3_v2_vjp/result.json`。

v2 的 9 张 preview 与 v1 对应文件逐 byte 相同，排除了 framing、相机、scene 或
空画面变化。

## 3. 正式 gates

| Gate | 阈值 | 实测 | 结果 |
|---|---:|---:|---|
| renderer nonblank | alpha mean `(0.001,0.9999)` | `0.423318` | Pass |
| VJP convergence | 4 项全部通过 | 全部通过 | Pass |
| overlap order margin | 12/12 valid | `0/12` | Fail |
| noise-free calibration | bias/cosine 三阈值 | 严重失效 | Fail |
| directional ratio | `>=2x` | `1.763803x` | Fail |
| matched pair | `>=1` | `0` | Fail |
| coverage CV | `<=0.15` | `0.078753` | Pass |
| selector diversity | `>=2` views | `3` | Pass |
| mode-aware NBV | `>=10%` | `+22.808%` | Pass，但不可解释 |

## 4. Estimator 确实收敛

| 检查 | 阈值 | 实测 |
|---|---:|---:|
| K=128 vs 256 relative change p95 | `<=0.35` | `0.143082` |
| relative standard error p95 | `<=0.20` | `0.097333` |
| 两个独立 banks median difference | `<=0.20` | `0.021701` |
| 独立 bank view agreement | `>=0.75` | `11/12=0.916667` |

因此 `1.7638x` 和 `0 matched pairs` 不能归咎于 probe 数太少、Hutchinson 波动或
selection overfit。

最接近 matched pair 的一对是：

- `normal_o150_c3_s0.22` vs `normal_o60_c5_s0.22`；
- diagonal difference `0.4388%`，满足 `<=5%`；
- full ratio `1.664725x`，达不到 `2x`。

全局最大的 full ratio 就是 `1.763803x`，但对应 diagonal difference 为
`16.13%`。因此 matched-pair count 为零不是实现误差。

这里必须区分正式 gate 与观察事实。最接近的一对虽然没有达到 `2x`，仍在几乎
相同的 diagonal score 下给出 `66.47%` full-energy separation。加上所有 mode 的
`full/diagonal=1.343x-2.308x`，可以确认 cross terms 不是零，也不是随机 probe
造成的假象。正确结论是“存在中等、可信的 representation gap，但没有达到预注册
的大效应标准”，而不是“representation gap 不存在”。

## 5. Order margin 为什么仍失败

11 个 cameras 上共有 `161,870` 个 projected-support overlap pair instances。
每个 mode 都有 `1,700-1,754` 个 exact zero-margin pairs，占
`1.0502%-1.0836%`。所以每个 mode 的 q01 margin 都是 0，预注册规则只能把
calibration amplitude clamp 到 `1e-6`，12 个 modes 全部不满足 order gate。

冻结结果后的只读定位显示：base center 每个 mode 有 `416-424` 个 exact ties，
base left/right 各约 `164-170`；两个 diagonal candidates 自身为 0 ties，但所有
recovery camera sets 都包含 base center，无法消除 base-side sorting boundary。

这与 gsplat 的实际实现契约一致：tile 内按相机深度排序，再 alpha compositing。
这里的问题不是随机排序，而是高度对称的 panel 正好位于大量确定性 tie 上。

## 6. Calibration 是数量级失败

96 个 mode × candidate cells 在 `a=1e-6` 下：

- median absolute relative bias：`262.1597`，阈值 `<=0.10`；
- p90 absolute relative bias：`594.7066`，阈值 `<=0.25`；
- median derivative/secant cosine：`0.02504`，阈值 `>=0.90`；
- median `ahat/a`：`223.731`；范围 `-691.897` 到 `1459.069`。

这不是“稍微有非线性”。有限 residual 几乎与当前 autograd branch 的 `Jψ` 正交，
并被 exact-tie 颜色换序 jump 主导。把 amplitude 降低没有逼近线性分支，反而让
固定 jump 除以更小尺度的现象更明显。

## 7. 如何解释 nominal NBV Pass

mode-aware selector 选择了 3 个视角：`az_p50`、`el_p40`、`diag_p`；diagonal
Fisher 与 total Fisher 对全部 modes 都选 `az_p50`。这说明 same-Jacobian full
score 确实含有一些 diagonal 没有表达的 candidate-specific structure。

平均 normalized RMSE：

| 方法 | 数值 |
|---|---:|
| mode-aware | `164.412` |
| diagonal Fisher | `212.992` |
| total Fisher | `212.992` |
| parallax | `277.729` |
| coverage | `477.836` |

相对最佳 scalar 是 `+22.808%`。但所有 normalized RMSE 都远大于 1，且由巨大的
calibration bias 主导。按预注册规则必须如实记录这个 gate 为 Pass；按证据边界
不能把它写成有效恢复或 active mapping 增益。

## 8. 最终研究判断

### 可以保留

- E0-E2 的受控 diagonal blind-spot 反例；
- 同一批 VJP sketches 可以无 full Hessian 地计算 full/diagonal mode scores；
- 几乎 equal-diagonal 的 mode pair 仍有 `66.47%` full-energy separation，说明
  local branch 中存在中等、可信的 cross-Gaussian representation gap；
- 在局部 autograd branch 上，full score 的 view ranking 出现了 3-way diversity；
- v1 的 measurement mismatch 与 colored depth-order mechanism 已被完整解释。
- hard-sorted renderer 的排序边界附近，即使 full local Fisher 比 diagonal 更丰富，
  single-branch Fisher 本身也不是可靠的 finite-scene evidence。

### 不能主张

- 不能主张 frozen gsplat panel 达到预注册的 `>=2x` matched representation gap；
- 不能主张 `+22.81%` 是有效 finite-amplitude NBV/recovery 增益；
- 不能主张 order-unstable local branch 是 robust observability certificate；
- 不能外推自然场景、真实 checkpoint、active mapping 或 hallucination detection。

### 终局决策

**E3 v1 = Fail；E3 v2 = Fail；controlled project = terminal No-Go。**

这不是对所有 smooth renderer 上 coherent-mode observability 的数学反证。它是对
当前预注册路线的完整终止证据：正确 estimator 下存在中等 cross-term structure，
但没有达到 H1 的预注册大效应 gate；有限 residual 又不满足 H2 的 measurement
prerequisites。继续换 scene、打破 ties 或换 observation 会构成第三个新实验，而
不是完成本任务；终局协议明确禁止这样救结果。

### 独立后续种子（未启动）

真正值得另立项目研究的对象不是继续修补当前 panel，而是跨附近排序 strata 的
`ordering-marginalized observability`，或有限半径 distinguishability：

\[
D_a(\psi)=\frac{\|R(\theta+a\psi)-R(\theta)\|^2}{a^2}.
\]

这只作为终局审计发现归档。本仓库不据此进入 E4，也没有启动文献审计或新实验；
任何继续都必须使用独立 workspace、独立问题定义和新的预注册协议。

## 9. 验证

- raw JSON 无 `NaN/Infinity` 且可解析；
- gates、matched pairs、view selections、calibration medians 和 NBV improvement
  已从 raw JSON 独立重算，`PASS`；
- 10/10 unit tests 通过；
- `compileall` 与 shell syntax 通过；
- v1/v2 previews `9/9` byte-identical。
