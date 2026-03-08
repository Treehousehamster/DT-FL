# DT-FL: 数字孪生驱动的联邦学习卫星健康管理项目

本项目实现了一个融合数字孪生（DT）、联邦学习（FL）与强化学习（RL, MP-DQN + QMIX）的卫星健康管理仿真系统。  
核心目标是：在多星多边缘服务器场景下，联合优化训练时延、能耗与模型收敛表现。

## 1. 项目特点

- 三层体系建模：LEO 卫星层、边缘服务器层、中心云层。
- 任务决策方式：
  - 离散动作：星上本地训练 or 边缘孪生体训练。
  - 连续动作：边缘侧 CPU 资源分配。
- 学习框架：
  - 每个 ES 使用 MP-DQN 决策。
  - 全局通过 QMIX 融合多智能体 Q 值。
- 健康模型接入：支持真实健康数据驱动训练动态。

## 2. 目录结构

```text
DT-FL/
├── main.py                          # 主训练入口
├── scripts/                         # 快速验证与短程训练脚本
├── environments/                    # 环境、实体、分簇、聚合模块
├── policy/                          # MP-DQN / PDQN / QMIX
├── health_model/                    # 健康数据集、模型、训练器
├── config/                          # 系统与环境参数
├── utils/                           # 指标记录、绘图、保存等工具
├── train_results_*/                 # 训练输出目录（建议不提交）
└── docs/                            # 项目文档
```

## 3. 环境要求

- Python 3.10+（建议 3.11）
- Windows / Linux / macOS
- 建议使用 Conda 或 venv 创建独立环境

## 4. 安装依赖

```bash
pip install -r requirements.txt
```

如果你的设备需要 CUDA 版本的 PyTorch，请按 PyTorch 官方说明替换 `torch` 安装命令。

## 5. 快速开始

### 5.1 快速验证（推荐先跑）

```bash
python scripts/validate_3x20.py
```

说明：该脚本会将训练规模临时改为 `3 episodes x 20 steps`，用于快速检查流程是否可跑通。

### 5.2 正式训练

```bash
python main.py
```

默认会在根目录生成 `train_results_YYYYMMDD_HHMMSS/`，包含：

- `training_metrics.json`
- `training_curves.png`
- `models/`

## 6. 关键指标说明

- `training_loss`：RL/QMIX 的训练损失（TD 误差）。
- `final_global_loss`：联邦健康模型的全局损失。
- `total_reward`：综合奖励（时延、能耗、收敛项与约束惩罚）。
- `cumulative_delay`：每回合累计时延。
- `cumulative_energy`：每回合累计能耗。

## 7. 常见问题

### 7.1 报错 `ModuleNotFoundError: No module named 'torch'`

请先安装 PyTorch：

```bash
pip install torch
```

### 7.2 训练结果波动大怎么办

- 检查 `config/environment_config.py` 中 `FIX_INIT_PARAMS` 配置。
- 使用 `scripts/validate_3x20.py` 先验证修改是否稳定。
- 增加回合数并观察平滑曲线，不要只看单回合值。

## 8. 复现建议

- 固定随机种子：`EnvironmentConfig.RANDOM_SEED`
- 保留训练输出目录与配置快照
- 记录代码版本（建议每次实验打标签）

## 9. 许可证

本项目当前采用 `MIT License`，详见 `LICENSE`。

## 10. 贡献

欢迎提交 Issue 和 PR。提交前请先阅读 `CONTRIBUTING.md`。
