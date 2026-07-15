# Novelty Audit

> 终局状态（2026-07-15）：E3 v1 与同一 Jacobian 的 VJP-only E3 v2 均为 Fail。
> 下述 novelty 边界作为问题定义审计保留，但论文级 Go 条件没有满足；本项目不进入
> E4 或训练。

## 一句话边界

创新不在 \(J^TJ\) 本身，而在于：

> 用有限尺度 coherent modes 查询 renderer normal operator，将 full Hessian 中跨 primitive 的相关信息压缩成 \((x,\xi,h)\) observability，而不是压成 pointwise scalar。

## 与最近邻逐项对比

### Bayes' Rays

共同点：使用 coordinate deformation 表示 scene uncertainty，并做 Laplace/Fisher 分析。

差异：Bayes' Rays 最终输出 per-location marginal uncertainty；本项目关注 cross-grid coherent perturbation。E2 已构造 diagonal 几乎方向盲、完整 mode recoverability 明显不同的反例。

### FisherRF

共同点：使用 renderer Fisher 信息。

差异：FisherRF 采用 diagonal Hessian approximation；本项目的主要对象恰好是被 diagonal 丢弃的 \(H_{ij}\) 在结构化 mode 上的总作用。

### POp-GS

共同点：用 3DGS Hessian 做 active view selection，承认 parameter correlations 有意义。

差异：POp-GS 的可计算近似局限于每个 Gaussian 的 block；本项目 probe 跨越多个 Gaussians。E3 固定每个 Gaussian 只沿 z 轴变化，使 primitive-local 3x3 block 不能伪装成 cross-Gaussian 能力。

### GAVIS

共同点：表示 3DGS visibility 的方向性。

差异：GAVIS 的方向是查询 camera direction \(d\)；本项目的 \(\xi\) 是 scene perturbation mode 的空间方向。一个 Gaussian 可以从某方向高度 visible，但一组 Gaussians 的特定协同变化仍在图像中抵消。

### Coverage Optimization

共同点：面向 NBV，寻求比 full Fisher 更便宜的表示。

差异：coverage 是 per-primitive evidence 的松弛；mode symbol 保留 cross-primitive cancellation。E3 强制 equal-coverage 后再比较。

## 最强可能反驳

1. “这只是 full Hessian 的 Rayleigh quotient。”
   回答：数学上正确。因此不能声称新信息；主张必须是新的结构化表示、可计算性和任务收益。

2. “surface normal/parallax 已经告诉你该从哪里拍。”
   回答：E3 把 parallax 设为强 baseline。若持平，则 targeted NBV 主张失败。

3. “这只是给每个方向算一次 sensitivity。”
   回答：只有当跨 Gaussian coherent probes 在 equal-diagonal 条件下预测真实恢复时，才不只是 direction sweep。

4. “人工 corrugation 不代表自然 scene。”
   回答：正确。E3 只是 mechanism test；终局 v2 未通过，因此不进入 E4。

## 论文级 Go 条件

1. 相应预注册 E3 gates 全过（历史 v1 为 6 项，终局 v2 为 9 项）。
2. E4 至少两个公开 scene、两个 camera arcs、两个 scales 方向一致。
3. mode score 对 held-out geometric recovery 的相关性比最佳 scalar/block baseline 高至少 0.10。
4. equal-scalar matched pairs 至少 20 对，真实 recoverability 相差至少 2x。
5. mode-aware NBV 的目标几何误差降低至少 10%，且显著优于 parallax。

终局 v2 未满足 E3 matched-pair、order-margin 和 calibration 条件，因此这里的停止
规则已经触发。v2 的近 equal-diagonal pair 仍有 `1.6647x` full separation，支持
“存在中等 cross-term structure”这一窄结论；它不满足上述 `>=2x` 论文级 gate，
也不能在 calibration 崩溃时支持 NBV 应用主张。
