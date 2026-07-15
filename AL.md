# Active Literature Review

审计日期：2026-07-15

## 1. 审计问题

我们不是泛泛检索“3D uncertainty”，而是检查下面这个精确命题是否已有直接先例：

> 将 neural renderer 的 uncertainty/observability 定义成 \(J^T J\) 在有限尺度 coherent states、Gabor probes 或 shearlet modes 上的 phase-space symbol，并用它保留跨 primitive 的相干 null modes、指导 targeted next-best-view。

截至审计日期，没有找到直接实现这一完整对象的工作。这个结论是系统检索后的 novelty evidence，不是对“全世界绝对无人做过”的逻辑证明。

## 2. 最近邻谱系

| 类别 | 代表工作 | 基本对象 | 保留的信息 | 丢失的信息 | 与本项目的边界 |
|---|---|---|---|---|---|
| Pointwise uncertainty | [Bayes' Rays, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Goli_Bayes_Rays_Uncertainty_Quantification_for_Neural_Radiance_Fields_CVPR_2024_paper.html) | deformation grid 的 Laplace covariance | 每个位置三轴边际方差 | 跨网格相关模式；最终压成 \(U(x)\) | 最近概念先驱；E2 直接使用同类坐标形变参数化检验其 diagonal blind spot |
| Diagonal Fisher | [FisherRF, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2130_ECCV_2024_paper.php) | radiance-field 参数 Fisher | 参数级局部敏感度 | \(H_{ij}\) 的跨参数 cancellation | 我们查询 \(\psi^T H\psi\)，不是 \(\sum_i H_{ii}\psi_i^2\) |
| Per-Gaussian blocks | [POp-GS, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Wilson_POp-GS_Next_Best_View_in_3D-Gaussian_Splatting_with_P-Optimality_CVPR_2025_paper.pdf) | 3DGS Hessian 的 primitive-local blocks | 同一 Gaussian 内参数相关性 | 跨 Gaussian coherent modes | 它确认 full Hessian 是理想对象；本项目寻找无需形成 full Hessian 的局部相干压缩 |
| View-direction visibility | [GAVIS, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Xue_Uncertainty-driven_3D_Gaussian_Splatting_Active_Mapping_via_Anisotropic_Visibility_Field_CVPR_2026_paper.html) | 每个 Gaussian 关于查询相机方向 \(d\) 的 anisotropic visibility | 从哪里看一个 primitive | 场景怎样协同变化的 covector/mode \(\xi\) | \(d\) 属于 camera space，\(\xi\) 属于 scene perturbation space，不能混同 |
| Coverage relaxation | [Coverage Optimization, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Coverage_Optimization_for_Camera_View_Selection_CVPR_2026_paper.html) | 几何与 view-dependent radiance coverage | 可见 primitive 数量/面积 | 正负抵消和跨 primitive null modes | E3 把候选 coverage CV 控制在 15% 内再比较 mode recovery |
| Empirical consistency | [WarpRF, WACV 2026](https://openaccess.thecvf.com/content/WACV2026/html/Safadoust_WarpRF_Multi-View_Consistency_for_Training-Free_Uncertainty_Quantification_and_Applications_in_WACV_2026_paper.html) | novel-view warp consistency | 输出视图的经验不一致 | 哪个场景 mode 缺少证据 | 可作为 E4 经验 baseline，不是同一数学对象 |
| Differentiable rendering | [NeRF](https://arxiv.org/abs/2003.08934), [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) | posed images 到场表示的可微渲染 | 可计算 renderer Jacobian | 不主动定义 observability representation | 提供 \(J\)，本项目研究如何压缩 \(J^T J\) |
| CUDA implementation | [gsplat](https://github.com/nerfstudio-project/gsplat), [JMLR paper](https://jmlr.org/papers/v26/24-1476.html) | 可微 Gaussian rasterization | 真实 3DGS 前向与反向 | 不定义 mode uncertainty | E3 的实际 renderer；固定 `gsplat==1.5.3` |

## 3. 数学来源

### 3.1 Visible singularities

Microlocal inverse problems 不只判断空间点是否被射线覆盖，而判断 wavefront element \((x,\xi)\) 是否落在采集几何的 canonical relation 中。[Salo 的综述](https://www.mdpi.com/2227-7390/8/7/1184)解释了 visible/invisible singularities；[Quinto 的有限数据 tomography 工作](https://epubs.siam.org/doi/10.1137/0524069)给出经典稳定可恢复边界。

这提供了一个底层反例：两个结构可以位于同一个位置、得到相同 coverage，却因方向 \(\xi\) 不同而具有完全不同的稳定恢复性。

### 3.2 Finite-scale phase-space representation

理论上的 principal symbol 是 \(h\to0\) 极限。实际 renderer 和离散 Gaussians 更适合 coherent-state/Berezin 型有限尺度查询：

\[
\mathcal O_h(x,\xi)=\langle\psi^h_{x,\xi},H\psi^h_{x,\xi}\rangle.
\]

数字 shearlet 已用于解析图像的空间-方向 wavefront set，参见 [Digital wavefront extraction](https://epubs.siam.org/doi/10.1137/19M1237594) 和 [Deep Microlocal Reconstruction](https://arxiv.org/abs/2108.05732)。这些工作支持 probe family 的数学成熟性，但没有把它定义成 neural renderer uncertainty。

### 3.3 Nonlinear renderer qualification

NeRF 对 color/density 的局部线性化可写成 weighted ray transform，因此在权重平滑、非退化且 visibility 固定的局部区域，\(J^T J\) 可以继承 microlocal normal-operator 结构。真实 3DGS 存在 depth sorting、遮挡切换和 silhouette 非光滑性，所以当前只主张有限差分定义的 mode observability；在 E3 前不宣称已有完整的全局 FIO 定理。

## 4. 逐项 novelty 边界

### 可以主张

1. 从 pointwise/per-primitive uncertainty 转向有限尺度 mode observability 的问题定义。
2. 以 \((x,\xi,h)\) symbol 作为 full Hessian 的结构化局部压缩。
3. 用 JVP/方向有限差分计算跨 primitive coherent mode，而不形成完整 Hessian。
4. 将 NBV 改写为“针对当前不可观测 mode 补充证据”，而不是最大化总 coverage。

### 不可以主张

1. 不能说提出了 Fisher information；\(J^T J\) 本身是标准对象。
2. 不能说首次讨论 NeRF null space；Bayes' Rays 已明确讨论。
3. 不能说首次保留参数相关性；POp-GS 已保留 per-Gaussian block。
4. 不能把 camera-direction anisotropy 当作空白；GAVIS 已研究。
5. 不能在 E3 前声称适用于真实 opaque scenes、遮挡边界或大规模 active mapping。

## 5. 检索协议

本轮使用论文标题、摘要、正文关键词与引用链，组合包括：

```text
"wavefront set" AND NeRF
microlocal AND "neural rendering"
"principal symbol" AND "Gaussian splatting"
Husimi AND "radiance field"
"visible singularities" AND "radiance field"
"coherent mode" AND renderer uncertainty
cross-Gaussian Fisher correlation
phase-space observability AND differentiable rendering
```

重点审计 2024-2026 的 uncertainty、active view selection、3DGS visibility、Hessian/Fisher 与 training-free consistency 工作。后续每进入一个新实验阶段，都应重复标题/摘要检索并追踪最近邻论文的 citing papers。

## 6. 当前结论

创新性不是“新数学公式”，而是把已有的 normal operator 从点坐标系重新表示到有限尺度的相干 mode 坐标系。终局 VJP-only E3 v2 已经完成：same-Jacobian estimator 收敛，观察到中等 cross-term structure，但没有 `>=2x` matched pair，且 exact sorting ties 使 finite-residual calibration 失效。因而这个对象仍是有意义的问题定义，却没有形成可发表的 3DGS/NBV 实证主张；项目按预注册规则收题。
