# Kuavo 语义进度 Value Model：生产运行手册

## 范围与合同

训练、推理与评估 Kuavo 任务语义进度 value model，提供 JAX/PyTorch 和策略 RL 入口。输入为标签/轨迹与基础模型；输出为 checkpoint、预测值和指标。

本文定义可复现工程边界。算法通过、UI 正常或单次命令成功，都不能替代数据合同、硬件安全和现场验收。

## 发布前预检

- 固定 `config.json`、数据 revision、基础模型 revision 和 GPU 映射。
- 训练前运行 JAX self-test，确认 GPU 调度。
- 输出目录使用新 run id，保存配置、commit、依赖和随机种子。

账号、token、私钥、设备序列号和机器专属绝对路径不得提交。生产配置由部署系统注入，并保存去敏配置摘要、Git commit、依赖锁和操作者。

## 质量门禁

- `python train_jax.py --self-test`
- 小样本运行 `prepare_labels.py` 并检查标签分布。
- 运行 `evaluate_values.py`，报告分任务指标。

发布记录至少包含 commit、环境/设备、输入 revision、命令、时间、退出码、告警和产物 hash。不能把“进程启动”记为端到端通过。

## 运行、观测与回滚

运行时应暴露当前状态、最近成功时间、输入 freshness、耗时、失败原因和输出位置。异常时先停止新输入或运动写入，保存日志和证据，再回退到上一已知版本；不要在原始数据目录内原地修复。

value 分数用于训练/评估，不是安全许可。分数漂移、数据泄漏和任务不平衡必须单独审计。

## 数据与安全

原始数据默认只读；中间产物、日志和 checkpoint 使用独立 run 目录。对外发布前执行 secret、许可证、模型/数据 provenance 与大文件检查。
