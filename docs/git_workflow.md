# Git Workflow

## 1. 分支职责

- `main`：只包含已审计的代码、冻结 config、文档和确认后的结果。
- `experiment/e3-gsplat-<host>`：远端 GPU 的正式 E3 运行与结果提交。
- `debug/<topic>`：环境、renderer convention、OOM 等诊断；不得混入正式结果。
- `experiment/e4-<scene>`：只有 E3 Pass 后创建。

## 2. 提交原则

代码、配置和结果分开提交，保持因果顺序：

```text
research: define finite-scale renderer mode observability
experiment: add controlled gsplat E3 protocol
test: validate camera and coherent-mode invariants
experiment: record controlled gsplat E3
docs: interpret E3 decision without changing gates
```

正式运行时，生成 `result.json` 的 Git revision 必须指向“代码和 config 已提交、结果尚未提交”的 commit。这能证明结果对应哪一版实验。

## 3. Config 不可变规则

`configs/e3_panel.json` 是 E3 v1 preregistration。第一次正式运行后：

- 不允许覆盖原文件来追求 Pass；
- 修改必须创建 `e3_panel_v2.json`；
- 修改理由在 commit message 和 `experiment.md` decision log 中写明；
- v1 的失败结果继续保留；
- v2 使用独立 output directory。

## 4. Result 规则

应跟踪：

- 小型 JSON metrics；
- renderer previews；
- 聚合图表；
- 与结果对应的文字解释。

不应跟踪：

- datasets；
- checkpoints；
- `.ply/.pt/.pth/.ckpt`；
- CUDA build cache；
- 大型 raw per-pixel tensors。

## 5. 远端回传检查

```bash
git status --short --branch
git log --oneline --decorate -5
git show --stat --oneline HEAD
git remote -v
```

确认 `result.json` 内的 `environment.git_revision` 等于正式结果提交的父 commit，而不是未知 revision。

## 6. 合并与标签

结果审计通过后再合并到 `main`。建议标签：

```bash
git tag -a e3-v1-gsplat -m "Controlled gsplat E3 v1"
git push origin e3-v1-gsplat
```

Pass/Fail 都可打标签；标签表示可复现快照，不表示正结果。
