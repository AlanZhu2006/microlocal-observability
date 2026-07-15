# Microlocal Observability for Neural Scene Reconstruction

更新日期：2026-07-15

## 1. 执行结论

当前判断：**有条件 Go，值得进入受控 3D E3，不值得立刻训练大模型。**

候选的新问题定义是：

> 不再把稀疏视角重建的不确定性表示成每个点或每个 Gaussian 的一个标量，而把它表示成渲染 normal operator 在相空间中的 symbol。换句话说，我们不只问“这个位置看过没有”，而问“这个位置的哪一种局部相干几何模式被图像稳定约束”。

核心对象为

\[
H_{\mathcal C}=J_{\mathcal C}^{\top}\Sigma_n^{-1}J_{\mathcal C},
\]

以及有限分辨率的 mode observability

\[
\mathcal O_h(x,\xi)
=
\frac{\langle \psi^h_{x,\xi},H_{\mathcal C}\psi^h_{x,\xi}\rangle}
{\langle \psi^h_{x,\xi},\psi^h_{x,\xi}\rangle}
=
\frac{\|\Sigma_n^{-1/2}J_{\mathcal C}\psi^h_{x,\xi}\|_2^2}
{\|\psi^h_{x,\xi}\|_2^2}.
\]

其中 \(\psi^h_{x,\xi}\) 是以位置 \(x\) 为中心、以局部频率或法向 \(\xi\) 为方向的 Gabor/coherent-state/shearlet 扰动。

这与 ChordEdit 的相似点不在于都使用某个现成算法，而在于都替换了问题的基本对象：

- ChordEdit：逐点相减的编辑残差 -> 质量在特征空间中的最优传输。
- 本方向：逐点标量 uncertainty -> 渲染算子的局部相干模式可观测性。

## 2. 最直观的解释

假设一个房间中央有同一块区域，空间位置和被相机射线覆盖的次数完全相同。该区域可能包含两种细节：

- 一组竖直条纹；
- 一组水平条纹。

在有限相机角度下，一种条纹可以在所有图像中产生明显变化，另一种条纹可能沿射线正负抵消，几乎不改变任何训练图像。

传统 scalar coverage、对角 Fisher、per-Gaussian visibility 会给两者几乎相同的置信度，因为它们位于同一位置、经过相同射线、属于同一个 Gaussian 邻域。

但是它们不是同样可恢复的。差别存在于邻域内像素或 Gaussian 之间的**相关变化模式**，而不在单点边际方差中。

因此新的最小充分对象不是 \(U(x)\)，而是 \(U(x,\xi,h)\)：

- \(x\)：哪里；
- \(\xi\)：什么局部方向或相干模式；
- \(h\)：什么空间尺度。

## 3. 数学来源

### 3.1 Microlocal visibility

Microlocal analysis 用 wavefront set \(WF(f)\subset T^*\Omega\setminus 0\) 表示函数的奇异结构。一个元素 \((x,\xi)\) 同时包含奇异位置和奇异法向。

对于有限角 X-ray/Radon 数据，经典结论不是简单的“这个点可见或不可见”，而是：

> \((x,\xi)\) 只有在采集射线族与它满足 canonical relation 时才可稳定恢复。不可见的奇异方向即使在唯一性意义下可能被数据确定，也不存在 Sobolev 范数中的 Lipschitz 稳定反演。

这一结论和 Fourier slice theorem 共同说明：空间覆盖相同不代表方向模式具有相同可恢复性。[Salo 的 microlocal inverse problems 综述](https://www.mdpi.com/2227-7390/8/7/1184)给出了 visible/invisible singularity 的清楚表述；[Quinto 的经典工作](https://epubs.siam.org/doi/10.1137/0524069)系统分析了有限数据下可稳定恢复的奇异结构。

### 3.2 为什么能连接 NeRF volume rendering

NeRF 的连续体渲染为

\[
R(\sigma,c)(r)=\int T(t)\sigma(r(t))c(r(t),d)\,dt,
\quad
T(t)=\exp\left(-\int_{t_n}^{t}\sigma(r(s))ds\right).
\]

对颜色场线性化：

\[
D_cR[\delta c](r)
=\int T(t)\sigma(r(t))\delta c(r(t),d)\,dt.
\]

它是一个 weighted ray transform。

对密度场线性化并交换积分顺序：

\[
D_\sigma R[\delta\sigma](r)
=\int w_\sigma(r,s)\delta\sigma(r(s))ds,
\]

其中

\[
w_\sigma(r,s)
=T(s)c(s)-\int_s^{t_f}T(t)\sigma(t)c(t)dt.
\]

在权重平滑、非退化且射线几何满足标准条件的局部区域，渲染 Jacobian 因而具有 weighted ray transform 的 microlocal 结构。\(J^\top J\) 的 principal symbol 描述哪些 \((x,\xi)\) 是 elliptic，也就是稳定可观测的。

原始 NeRF 明确使用可微 volume rendering 从 posed images 优化场函数，[见 NeRF](https://arxiv.org/abs/2003.08934)。非线性、非光滑权重需要比经典线性 FIO 更谨慎的分析；2025 年关于非线性 Compton CT 的 [microlocal analysis](https://arxiv.org/abs/2507.19791)说明这种扩展有数学先例，但不能直接当作 NeRF 定理使用。

### 3.3 有限分辨率计算对象

真实系统没有 \(h\to0\) 的极限，因此最实用的定义不是抽象 principal symbol，而是 coherent-state/Berezin 型有限尺度 symbol：

\[
\psi^h_{x,\xi}(y)
\propto
\exp\left(-\frac{\|y-x\|^2}{2h}\right)
\exp\left(i\frac{\xi^\top(y-x)}{h}\right).
\]

只需要一次 Jacobian-vector product 就能得到

\[
\mathcal O_h(x,\xi)=\|J\psi^h_{x,\xi}\|^2.
\]

它不需要形成完整 Hessian，也不需要计算全局特征向量。Shearlet 能在数字图像中解析位置和方向组成的 wavefront set，已有成熟算法和理论，[见 digital wavefront extraction](https://epubs.siam.org/doi/10.1137/19M1237594)及[Deep Microlocal Reconstruction](https://arxiv.org/abs/2108.05732)。

## 4. 三个已完成的 falsification experiments

所有实验均不训练模型、不使用 GPU，并在看结果前写入通过门槛。

### E0：有限角 Fourier-slice 反例

设置：所有局部 Gabor probe 具有同一中心、同一 envelope、同一 L2 范数，只改变方向 \(\xi\)。前向算子为 \(A=MF\)。

关键结果：

- \(\operatorname{diag}(A^*A)\) 在所有空间位置严格相同，relative spread 为 0。
- 最可见模式 observability 为 0.999845。
- 最不可见模式 observability 为 \(1.00\times10^{-9}\)。
- best-worst gap 为 0.999845。
- observability 与零填充重建可恢复能量满足 Parseval identity，数值误差 \(2.22\times10^{-16}\)。
- 针对 90 度缺失模式，mode-aware 新视角将相对误差从约 1 降到 0.0001546。
- scalar total Fisher 选择 45 度视角，对目标模式的误差改善只有 mode-aware 选择的 \(1.43\times10^{-8}\)。

结论：对角 Fisher 可以在每个点都相同，同时完整 operator 对不同相干方向的响应相差九个数量级。

### E1：非线性 alpha-compositing renderer

设置：构造平滑二维 density/color 场，使用离散 NeRF 式 alpha compositing，解析计算关于 density 的 renderer Jacobian，并用中心有限差分验证。

关键结果：

- 解析 Jacobian 与有限差分的相对误差为 \(1.09\times10^{-7}\)。
- 最可恢复模式的 row-space energy 为 0.8262。
- 最不可恢复模式为 \(2.12\times10^{-6}\)。
- 对角 Fisher 在方向间的 coefficient of variation 仅为 0.000454。
- 目标 90 度模式的 base recoverability 为 \(5.57\times10^{-5}\)。
- mode-aware 90 度新视角将其提升到 0.5657。
- scalar Fisher 选择 70 度，仅提升到 0.000347。

结论：E0 的差别在真实非线性 alpha compositing 的局部 Jacobian 中仍然存在，不是 Fourier mask 的人为特例。

### E2：Bayes' Rays 式 coordinate deformation

设置：参数不再是 density，而是二维坐标形变场 \(D(x)\)。固定形变轴，只改变跨网格的空间相干方向，直接对应 Bayes' Rays 的坐标扰动思想。

关键结果：

- 精确 bilinear sampler 导数与有限差分的相对误差为 \(7.18\times10^{-8}\)。
- 相干形变模式 recoverability gap 为 0.2965。
- deformation diagonal Fisher 的方向 CV 为 0.00498。
- mode-aware 视角选择为 100 度，目标模式增益 0.11715。
- 单纯“模式角等于相机角”的 90 度启发式增益为 0.03996。
- scalar Fisher 选择 140 度，目标模式增益仅为 0.00118。

结论有两层：

1. 信息来自跨网格相关模式，不是把 Bayes' Rays 的三轴方差重新命名。
2. 在非均匀渲染权重下，最佳相机方向不必等于 mode angle，因此必须计算 renderer-aware symbol，不能只用角度对齐规则。

## 5. 最近邻文献审计

| 工作 | 它表示什么 | 它丢掉什么 | 与本方向的边界 |
|---|---|---|---|
| [Bayes' Rays, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Goli_Bayes_Rays_Uncertainty_Quantification_for_Neural_Radiance_Fields_CVPR_2024_paper.html) | 形变网格的 Laplace uncertainty | Hessian 的跨网格相关项，并最终把三轴标准差取 norm 形成 \(U(x)\) | 最近的概念先驱，但没有 \((x,\xi,h)\) coherent modes |
| [FisherRF, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2130_ECCV_2024_paper.php) | Radiance-field 参数 Fisher 和像素 uncertainty | 使用 diagonal Hessian approximation | 我们保留局部跨参数 cancellation/null modes |
| [POp-GS, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Wilson_POp-GS_Next_Best_View_in_3D-Gaussian_Splatting_with_P-Optimality_CVPR_2025_paper.pdf) | 3DGS Hessian 上的 P-optimal design | 实际只保留每个 Gaussian 内部 block，丢掉跨 Gaussian correlation | 它说明 full Hessian/eigenmodes 是理想对象；我们的 symbol 是可计算的结构化压缩 |
| [GAVIS, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Xue_Uncertainty-driven_3D_Gaussian_Splatting_Active_Mapping_via_Anisotropic_Visibility_Field_CVPR_2026_paper.html) | 每个 Gaussian 关于查询相机方向 \(d\) 的可见性 | 不表示场景 perturbation covector \(\xi\) | \(d\) 是“从哪里看”，\(\xi\) 是“场景怎样相干变化”，两者不能混同 |
| [Coverage Optimization, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Coverage_Optimization_for_Camera_View_Selection_CVPR_2026_paper.html) | 几何覆盖及 view-dependent radiance coverage | 把 Fisher gain 松弛为 per-primitive coverage | 正是 E0-E2 中失效的标量压缩 |
| [WarpRF, WACV 2026](https://openaccess.thecvf.com/content/WACV2026/html/Safadoust_WarpRF_Multi-View_Consistency_for_Training-Free_Uncertainty_Quantification_and_Applications_in_WACV_2026_paper.html) | novel-view warp consistency | 输出仍是图像/位置 uncertainty，不能指出不可观测的场景模式 | 可作为强经验 baseline，不是同一数学对象 |

本轮还精确检索了以下组合：

- `"wavefront set" "NeRF"`
- `"microlocal" "neural rendering"`
- `"principal symbol" "Gaussian splatting"`
- `"Husimi" "radiance field"`
- `"visible singularities" "radiance field"`

截至 2026-07-15，没有找到把 neural rendering uncertainty 或 active view selection 定义为 \(J^*J\) 的 microlocal/coherent-state symbol 的直接工作。

这不是逻辑意义上的“证明世界上绝对没人做过”，但已经排除了最明显的同义表述和 2024-2026 年主要近邻。

## 6. 真正可主张的创新点

### 6.1 可以主张

1. **新问题定义**：从 pointwise uncertainty 转向 mode observability。
2. **新最小表示**：用 \((x,\xi,h)\) symbol 近似 full Hessian 的局部相干信息。
3. **理论桥梁**：将 NeRF volume-rendering Jacobian 写成 weighted ray transform，并定义 visible/invisible renderer modes。
4. **计算桥梁**：用 coherent-state/shearlet JVP 计算 symbol，不形成全 Hessian。
5. **新能力**：区分相同空间 coverage、相同 per-point uncertainty 下的不同可恢复模式。

### 6.2 不能主张

1. 不能说提出了新的 Fisher information。完整 \(J^*J\) 一直包含这些信息。
2. 不能说首次研究 NeRF null space。Bayes' Rays 已明确讨论 null space。
3. 不能说首次使用 parameter correlation。POp-GS 已使用 per-Gaussian block correlation。
4. 不能把 GAVIS 的 camera-direction anisotropy 说成不存在。
5. 在 E3 前不能声称对真实 3DGS、遮挡边界或 opaque surface reconstruction 有效。

最准确的 novelty sentence 是：

> We replace pointwise or per-primitive uncertainty with a finite-scale phase-space symbol of the rendering normal operator, preserving coherent cross-primitive null modes without forming the full Hessian.

## 7. 最有意义的应用

### 7.1 Evidence-aware sparse-view reconstruction

把重建分成两部分：

\[
f=f_{\mathrm{visible}}+f_{\mathrm{prior}}.
\]

- \(f_{\mathrm{visible}}\)：位于 symbol 的 elliptic 区域，有真实图像证据。
- \(f_{\mathrm{prior}}\)：位于低-observability 区域，只能由 diffusion 或其他先验补全。

这允许系统在生成完整 3D 场景的同时，标注哪些边缘、薄结构、纹理方向是“测到的”，哪些是“猜到的”。这比一张模糊的 scalar confidence map 更接近可审计的几何证据。

### 7.2 Mode-targeted next-best-view

现有 NBV 通常最大化总 coverage 或总 information gain。新问题是：

> 给定当前最重要但不可观测的模式集合，哪一个相机能最大幅度增加这些模式的 recoverability？

这适合机器人检查、抓取前几何确认、工业薄边/裂缝/接缝扫描，以及只允许少量补拍的数字化任务。

### 7.3 Hallucination certificate for novel views

将 novel-view 图像中的边缘 wavefront 通过 renderer canonical relation 回投到场景 \((x,\xi)\)，查询训练相机对应的 symbol。输出不再只是“这个像素不确定”，而是：

- 该边缘方向受哪些输入视角支持；
- 是否位于当前相机集合的稳定可恢复区；
- 它是 data-supported 还是 prior-supported。

## 8. 最大风险

1. **Opaque-surface gap**：经典 microlocal X-ray 结论最自然地适用于体积分。真实 3DGS 和表面渲染受 depth sorting、遮挡和 silhouette 影响，算子只在固定可见性区域内分段光滑。
2. **Wavefront scope**：microlocal 理论最擅长边缘和高频结构，不能自动解决平滑低频 shape-radiance ambiguity。
3. **计算规模**：三维位置、球面方向和多尺度的 probe 数量很大，需要稀疏采样、batched JVP 或解析近似。
4. **Representation gauge**：必须在物理 density、SDF 或 deformation field 上定义 probe，不能直接对网络权重定义，否则 symbol 依赖参数化。
5. **Baseline collapse**：在自然数据上，GAVIS、POp-GS block 或简单 surface-normal coverage 可能已经与 mode score 高度相关，使新对象没有实际增益。

## 9. 最小 E3，不训练大模型

### 9.1 目标

验证真实三维可微 renderer 中是否存在：

> scalar/per-Gaussian baselines 给出近似相同分数，但 coherent cross-Gaussian modes 的实际 image sensitivity 和 recoverability 显著不同。

### 9.2 设置

- 后端：已有预训练 3DGS，优先使用公开 NeRF Synthetic 或 Mip-NeRF360 checkpoint。
- 相机：人为限制为 20-40 度 arc，制造 limited-view geometry。
- probe：在 16-32 个局部 anchor 上设置 8-12 个方向、2 个尺度的 Gaussian-windowed deformation modes。
- 计算：对每个 mode 使用 batched JVP 得到 \(\|J\psi\|^2\)，不训练 uncertainty network。
- 对照：FisherRF diagonal、Bayes' Rays diagonal deformation、POp-GS block、GAVIS、Coverage Optimization。

### 9.3 受控场景

第一场景不要用复杂房间，而使用一个带定向细节的 panel：

- 同一位置放置竖向、横向、斜向 corrugation 或 shallow grooves；
- 保证它们的可见 Gaussian 数、空间 coverage 和平均 opacity 接近；
- 改变训练相机 arc；
- 用 dense-view reconstruction 或 ground-truth mesh 测量各 mode 的真实恢复误差。

### 9.4 预注册通过门槛

1. Mode score 对 held-out mode reconstruction error 的 Spearman correlation 至少比最佳 scalar/block baseline 高 0.10。
2. 在 equal-coverage 子集上，mode-aware NBV 的目标几何误差至少降低 10%。
3. 至少存在 20 个 matched mode pairs，其 scalar baseline 差异小于 5%，但真实 recoverability 相差大于 2 倍。
4. 结果在两个场景、两个相机 arc 和两个 probe scale 上方向一致。
5. 若只在单一 synthetic arrangement 上成立，或 surface-normal heuristic 达到相同效果，则 No-Go。

### 9.5 算力

- E0-E2：CPU 已完成。
- E3：建议一张 16-24 GB GPU。
- 不需要大规模数据集，不需要从头训练 foundation model。
- 先使用 checkpoint 和 renderer JVP；只有 E3 通过后才考虑完整训练或大规模 active mapping。

## 10. 最终 Go/No-Go

### Go 的依据

- 数学对象足够底层，不是一个额外 loss 或 confidence head。
- 与 full Hessian 有明确关系，同时给出避免 full Hessian 的结构化压缩。
- E0、E1、E2 分别排除了 Fourier 特例、线性化类比和 density-only 特例。
- 最近邻的丢失信息可以精确指出：跨 primitive/coherent mode correlations。
- 有不依赖大训练的 E3 路径。

### 暂不升级为 Strong Go 的原因

- 尚未在三维透视 3DGS 上验证。
- 对 opaque surface 的理论需要分段可见性和遮挡边界处理。
- 尚未证明 mode score 能超过 surface-normal/parallax 等简单几何启发式。

### 当前决策

**Historical pre-run decision: Go for controlled E3 (executed and superseded by Section 11).**

在 E3 通过前，不建立大仓库、不训练大模型、不写泛化到所有 3D uncertainty 的宏大叙事。下一步只验证一个命题：

> 同一空间位置和相近 scalar uncertainty 下，真实 3D renderer 是否存在方向相关的跨 Gaussian 可恢复模式，并且该 symbol 能指导更好的补拍视角。

## 11. 2026-07-15 post-E3 addendum

本报告原先的 **Go for controlled E3** 已执行完毕，结果为 **E3 v1 Fail**，因此该
历史决策被下面结论取代：

- 官方 `gsplat==1.5.3`、RTX A6000 正式运行只通过 2/6 gates；
- directional ratio `1.277x`、matched pair 0、mode-aware NBV 比最佳 scalar
  差 `0.594%`；
- finite difference 还受近共面彩色 Gaussians 的 hard depth-order swaps 污染；
- uniform-color control 能消除大部分数值发散并恢复 amplitude calibration，证明
  v1 measurement design 不满足 fixed-order 局部光滑假设；
- 诊断不能追溯性地改变 v1，且没有提供 NBV/matched-pair 正结果。

独立审计随后确认 v1 的 full secant 与 diagonal VJP 不属于同一 Jacobian，因此
只允许一次预注册 VJP-only v2。该终局实验现已完成：estimator convergence 通过，
但 directional ratio 只有 `1.7638x`、`>=2x` matched pairs 仍为 0。最接近的
equal-diagonal pair 在 diagonal 只差 `0.4388%` 时具有 `1.6647x` full ratio，
所以中等 cross-term structure 可信存在，但没有达到预注册的大效应标准。同时
12/12 modes 因 exact overlap-order ties 失败，noise-free calibration median
absolute relative bias 为 `262.16`、median cosine 为 `0.0250`。nominal
`+22.81%` NBV gate 因 calibration invalid 不构成恢复证据。

最终决策：**E3 v1 Fail；E3 v2 Fail；No-Go for E4, large-model training, or
paper-level 3DGS claims.** 数学问题定义和 E0-E2 受控反例保留，但真实 3DGS 主张
未验证，且终局协议禁止第三次 rescue experiment。更底层的归档结论是：hard
sorting boundary 附近，即使 full single-branch Fisher 比 diagonal 更丰富，也不
能自动成为可靠的 finite-scene evidence。
