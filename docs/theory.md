# Theory Notes

## 1. Normal operator

观测模型写为

\[
y=R(\theta)+\varepsilon,
\qquad
\varepsilon\sim\mathcal N(0,\Sigma_n).
\]

在当前 scene \(\theta_0\) 附近，

\[
R(\theta_0+\delta\theta)
\approx R(\theta_0)+J\delta\theta.
\]

局部 Fisher/normal operator 为 \(H=J^T\Sigma_n^{-1}J\)。它完整描述 infinitesimal parameter modes 的 image-space sensitivity，但显式形成和存储 \(H\) 对 NeRF/3DGS 都不可行。

## 2. 为什么 diagonal 不充分

对于一个 mode \(\psi\)：

\[
\psi^T H\psi
=\sum_iH_{ii}\psi_i^2+\sum_{i\ne j}H_{ij}\psi_i\psi_j.
\]

Diagonal Fisher 丢弃第二项。若一片 Gaussian 协同移动在图像中抵消，cross terms 可以使完整 quadratic form 很小；若它们协同增强，cross terms 可以使其很大。两个 mode 即使具有相同 \(\psi_i^2\)，diagonal score 也完全相同。

## 3. Phase-space symbol

Microlocal analysis 用 \((x,\xi)\) 同时表示位置和局部 covector。理论 principal symbol 描述高频极限下 normal operator 对该 wavefront direction 是否 elliptic。

数字 renderer 不需要直接计算极限。选取 Gaussian-windowed oscillatory probe：

\[
\psi^h_{x,\xi}(y)
\propto e^{-\|y-x\|^2/(2h)}e^{i\xi^T(y-x)/h},
\]

并定义有限尺度 symbol：

\[
\mathcal O_h(x,\xi)=
\frac{\langle\psi^h_{x,\xi},H\psi^h_{x,\xi}\rangle}
{\langle\psi^h_{x,\xi},\psi^h_{x,\xi}\rangle}.
\]

因为 \(H=J^TJ\)，只需计算 \(J\psi\)，不需完整 Hessian。

## 4. 与 volume rendering 的连接

连续 NeRF 渲染为

\[
R(\sigma,c)(r)=\int T(t)\sigma(r(t))c(r(t),d)\,dt.
\]

对 color 的线性化是 weighted ray transform；对 density 的线性化在交换积分后同样可写成带位置相关权重的 ray integral。因此在平滑权重、非退化以及固定可见性区域，renderer Jacobian 具有 classical weighted X-ray transform 的局部结构。

这提供理论动机，但不自动覆盖 opaque surfaces、depth-sort 切换和 silhouette。E3 因此使用操作性定义 \(\|J\psi\|^2\)，不把 classical theorem 直接冒充 3DGS 定理。

## 5. 3DGS 参数空间选择

直接对网络权重或任意 Gaussian 参数做 probe 会引入 representation gauge。E3 使用 physical coordinate perturbation：一组邻近 Gaussian means 沿 panel normal 形成局部 corrugation。

这使 \(\psi\) 有明确几何含义，并与 per-Gaussian confidence 形成直接对照。未来真实 scene 中应把 probe 定义在 surface tangent/normal frame 或 deformation field 上，而不是 checkpoint 的任意参数索引上。

## 6. 计算方法

### Mode score

历史 E3 v1 用中心差分近似 JVP：

\[
J\psi\approx\frac{R(\theta+\epsilon\psi)-R(\theta-\epsilon\psi)}{2\epsilon}.
\]

优点是只依赖 renderer forward，避免 custom CUDA forward-mode 支持问题；但 v1
实际跨越 hard sorting boundaries，产生不收敛的 RGB secant energy。

终局 E3 v2 改为对 image-space Rademacher probe 做 reverse-mode VJP：

\[
g_k=J^Tz_k,
\qquad
\widehat{\|J\psi\|^2}=\frac1K\sum_k(g_k^T\psi)^2.
\]

它不形成 Jacobian、不需要 forward-mode JVP，一次 backward 同时计算全部 modes。

### Diagonal Fisher

Rademacher Hutchinson estimator：

\[
z_i\in\{-1,+1\},\quad g=J^Tz,
\quad \mathbb E[g_i^2]=(J^TJ)_{ii}.
\]

v2 的 diagonal 不再由另一套 measurement 单独生成，而是直接复用 full score 的
同一批 `g_k`：

\[
\widehat{\operatorname{diag}(J^TJ)}=\frac1K\sum_k g_k\odot g_k.
\]

这样 full 与 diagonal 确实查询同一个 camera、sorting branch、seed 和 Jacobian。
两批独立 256-probe banks 的 convergence 全部通过，但 frozen mode bank 的 full
energy range 只有 `1.7638x`、`>=2x` matched pairs 为 0。最接近通过 H1 的 pair
仍有 `1.6647x` full separation，说明中等 cross terms 存在；但 exact sorting ties
使这个 single-branch quadratic form 无法校准到 finite-scene residual。

## 7. 理论风险

1. `visibility regions`：depth ordering 改变时 renderer 分段光滑，symbol 可能不连续。
2. `low-frequency ambiguity`：microlocal visibility主要处理局部方向/高频结构，不能自动解决全局尺度和 shape-radiance ambiguity。
3. `probe dependence`：有限 \(h\) 下结果依赖 probe family；需要跨尺度稳定性。
4. `gauge dependence`：不同 scene parameterization 可能产生不同 mode energy。
5. `noise metric`：RGB、alpha、perceptual feature 或 photometric covariance 会改变 \(\Sigma_n\) 和 observability。

E3 v2 将第一项风险提升为终局方法学结论：在 hard-sorted renderer 的 strata
边界附近，即使 full local Fisher 比 diagonal 更丰富，当前单一排序分支上的
`J^T J` 也不一定是有限扰动的可靠 evidence。跨排序 strata 的 marginalized
observability 或有限半径 distinguishability 只能作为独立后续问题重新定义，不能
作为本次 E3 的事后补救。
