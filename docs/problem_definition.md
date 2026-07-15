# Problem Definition

## 原问题为什么不够

稀疏视角重建通常输出：

- 每个像素一个 uncertainty；
- 每个空间点一个 confidence；
- 每个 Gaussian 一个 visibility/Fisher 标量；
- 或每个 Gaussian 内部一个小 Hessian block。

这些对象默认“问题可以按点分解”。但 renderer 把一片空间结构一起投影到图像；邻域内多个参数的变化可以相互增强，也可以相互抵消。可恢复性的最小单位因此未必是 point，而可能是 coherent mode。

## 新问题

不再问：

> 位置 \(x\) 的不确定性是多少？

而问：

> 在位置 \(x\)、尺度 \(h\) 附近，沿相干方向/频率 \(\xi\) 变化的几何 mode，会在当前图像集合中产生多少可区分证据？

形式上把 scalar field \(U(x)\) 替换为

\[
U(x,\xi,h)=\frac{\|J\psi^h_{x,\xi}\|^2}{\|\psi^h_{x,\xi}\|^2}.
\]

## 一个直观例子

同一块墙面上的两组浅槽，覆盖位置、可见 Gaussian 数和平均 opacity 完全相同。一组槽的起伏在现有视角下产生明显视差；另一组沿投影方向正负抵消，图像几乎不变。

Pointwise confidence 会说两者同样可靠；mode observability 会指出第二组结构没有被当前图像稳定约束。补拍相机也不应追求“多看一些 Gaussian”，而应专门选择能打破该 mode 抵消关系的视角。

## 最小假设

本项目只需要下面一个假设，不需要宣称所有 uncertainty 都是 microlocal 的：

> 至少在固定 visibility 的局部线性区域，有限尺度跨 primitive perturbation 的 image sensitivity 比 per-point/per-primitive marginal 更接近实际可恢复性。

E3 v1 与终局 same-Jacobian VJP-only v2 已完成。v2 的 estimator 收敛，但没有
达到预注册的 `>=2x` matched representation gap；它保留了中等 cross-term
structure，但 exact sorting ties 使有限 residual calibration 失效。因此这个最小
假设没有获得官方 gsplat panel 的稳健应用支持，问题定义不继续扩大到 E4 或训练。
