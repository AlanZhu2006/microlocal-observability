# Experiments

`e0_phase_observability.py`、`e1_alpha_renderer_jacobian.py` 和 `e2_deformation_modes.py` 是逐层增加 realism 的 CPU falsification tests。

```bash
python -m pip install -r requirements/cpu.txt
bash scripts/run_cpu_baselines.sh
```

脚本会把新运行写到 `experiments/results/`。仓库中已经审计的冻结副本位于 `experiments/results/baseline/`，不要用新结果静默覆盖该目录。

E3 不在这里复制一次性脚本；正式入口为：

```bash
python -m microlocal_observability.e3 --help
python -m microlocal_observability.e3_v2 --help
```

`e3` 是永久封存的 finite-difference v1。`e3_v2` 是唯一获准的终局
same-Jacobian VJP-only run，必须通过 `scripts/run_e3_v2.sh` 从干净 protocol
commit 启动，且不得覆盖 `experiments/results/e3_v2_vjp/`。
