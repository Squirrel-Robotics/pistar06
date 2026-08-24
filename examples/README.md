# Kuavo 语义进度 Value Model 示例

示例按风险从低到高排列。先在临时目录、回环地址或 shadow 模式运行；涉及 GPU、ROS、串口、远端服务或机器人时，需先满足 [生产运行手册](../docs/production-runbook.md) 的预检。

## 只读/离线 smoke

```bash
python train_jax.py --self-test
python -m py_compile prepare_labels.py infer_values.py evaluate_values.py
```

预期命令以 0 退出并产生可解释的本地输出。外部数据使用只读 fixture，不要指向唯一一份原始数据。

## 进入生产前

- 固定 Git commit、依赖锁、配置摘要和输入 revision。
- 保存 stdout/stderr、退出码、耗时与产物 hash。
- 验证输入缺失、过期、shape 错误、服务断开和 Ctrl-C。
- 只有离线或 shadow 证据通过后，才进入带 GPU/网络/设备的阶段。
