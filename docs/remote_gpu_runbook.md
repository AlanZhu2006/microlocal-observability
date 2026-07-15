# Remote GPU Runbook

本手册用于第一次正式 E3。目标是得到可审计、可回传、不可事后改阈值的 `gsplat` 结果。

> 归档状态：本手册描述的是已完成的 E3 v1 流程。终局 E3 v2 也已完成并为 Fail；
> 不要用本手册启动新的正式 E3。v2 raw result 位于
> `experiments/results/e3_v2_vjp/`。

## 1. 机器要求

- Linux x86_64；
- NVIDIA GPU，建议 16-24 GB 显存；
- NVIDIA driver 正常，`nvidia-smi` 可用；
- Python 3.10-3.12；
- Git；
- 首次 JIT 编译可能需要 CUDA toolkit/nvcc 和系统编译器。

先记录机器状态：

```bash
nvidia-smi
python3 --version
nvcc --version || true
gcc --version | head -n 1
```

## 2. 克隆与实验分支

```bash
git clone <REMOTE_URL> microlocal-observability
cd microlocal-observability
git status --short --branch
git switch -c experiment/e3-gsplat-$(hostname)
```

正式运行必须从 clean worktree 开始：

```bash
test -z "$(git status --porcelain)"
```

## 3. Python 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

先根据服务器 driver/CUDA 安装匹配的 PyTorch。不要盲目复制另一台机器的 wheel。安装后确认：

```bash
python - <<'PY'
import torch
print("torch", torch.__version__)
print("built_cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY
```

再安装项目依赖：

```bash
python -m pip install -r requirements/gpu.txt
python -m pip install -e . --no-deps
```

`gsplat` 固定为 `1.5.3`。首次 import/render 可能编译 CUDA extension；不要因为终端暂时无输出就中断。

## 4. 环境和单元测试

```bash
python scripts/check_environment.py
python -m unittest discover -s tests -v
python -m compileall -q src experiments scripts tests
```

任何一项失败都不要进入正式 E3。

## 5. 可选 reference smoke

这一步只检查 camera/mode/metrics 编排，不计为研究结果：

```bash
python -m microlocal_observability.e3 \
  --backend reference \
  --device cuda \
  --config configs/e3_panel.json \
  --output experiments/results/e3_reference
```

输出中的 `interpretation_rule` 会明确标记 reference backend 不可报告。

## 6. 正式 E3

建议在 `tmux` 中运行：

```bash
tmux new -s micro-e3
bash scripts/run_e3.sh 2>&1 | tee e3_gsplat.log
```

脚本依次输出 scene、candidate 和 mode 进度。不要在运行过程中修改 config。

若 session 断开：

```bash
tmux attach -t micro-e3
```

## 7. 结果核验

```bash
python - <<'PY'
import json
from pathlib import Path

path = Path("experiments/results/e3_gsplat/result.json")
result = json.loads(path.read_text())
print("status:", result["status"])
print("backend:", result["environment"]["backend"])
print("git:", result["environment"]["git_revision"])
print("comparison:", result["comparison"])
print("gates:")
for name, passed in result["gates"].items():
    print(f"  {name}: {passed}")
PY
```

然后肉眼检查：

- `base_preview.png` 非黑、非全白；
- 所有 `candidate_*.png` 都真正看向 panel；
- 没有镜像/上下颠倒导致 panel 出画；
- 不存在某候选只看到很小区域却凭 parallax 获胜。

## 8. 常见故障

### `CUDA is unavailable`

PyTorch wheel 与 driver/环境不匹配。先修复 PyTorch，不要改项目代码。

### `gsplat` import/JIT 失败

检查 `nvcc`、`CUDA_HOME`、编译器版本和 PyTorch built CUDA。保留完整日志。

### OOM

先运行 debug config 或把 Hutchinson samples 临时降为 4确认代码路径，但不要覆盖正式结果。正式 v1 config 的任何降规模版本都必须另存 config、先提交、使用新 output 目录。

### Finite-difference gate 失败

分别以 `epsilon=5e-4`、`2e-3` 新建 diagnostic config，检查数值噪声或 visibility switch。不能直接放宽 gate。

### Coverage gate 失败

说明候选相机没有形成公平比较。应重新设计 candidate set 并作为 E3 v2 预注册，而不是从 v1 中删除不利视角。

## 9. 提交与推送结果

正式结果无论 Pass 或 Fail 都提交：

```bash
git add experiments/results/e3_gsplat result.md
git commit -m "experiment: record controlled gsplat E3"
git status --short --branch
git push -u origin HEAD
```

`e3_gsplat.log` 若过大不要直接提交，可压缩后作为外部 artifact；`result.json` 和 previews 必须进 Git。不要提交 checkpoint、`.ply`、`.pt` 或数据集。

回传时提供：分支名、commit SHA、`result.json` 和完整失败日志（若有）。
