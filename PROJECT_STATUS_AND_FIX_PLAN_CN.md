# DT-FL 项目现状与修复方案（中文交接）

## 1. 当前项目现状（基于最近一次完整训练）
- 最新完整结果目录：`train_results_20260307_183445`
- 训练规模：`100 episodes`（默认 main.py 配置）
- 训练时长：约 `1小时44分钟`
- 结果文件存在：
  - `training_metrics.json`
  - `training_curves.png`
  - `models/`

### 1.1 指标表现（结论）
- `training_loss`（平均训练损失）明显下降（约 0.44 -> 0.05，下降约 89%）。
  - 这说明：QMIX/RL 的 TD 误差在下降，价值网络“拟合”在变好。
- `final_global_loss`（全局模型损失）在约 1.0~2.1 间波动，未呈现稳定下降趋势。
  - 这说明：联邦健康模型的全局收敛不稳定。
- `total_reward`、`cumulative_delay`、`cumulative_energy` 波动较大，不够平滑。

## 2. 两个“损失”的准确语义（必须统一口径）

### 2.1 平均训练损失（`training_loss`）
- 记录位置：`main.py` 中 `avg_training_loss`
- 来源：`qmix.train_step()` 返回的 `MSE(current_q_total, target_q_total)`
- 含义：**强化学习价值函数训练损失（TD误差）**，不是健康分类模型的监督损失。

### 2.2 全局模型损失（`final_global_loss`）
- 记录位置：`main.py` 中 `final_global_loss = info.get("global_loss", 0.0)`
- 来源：`rl_env.py -> info["global_loss"] -> central_cloud.global_model_loss`
- 计算位置：`environments/entities.py` 的 `Central_Cloud.global_aggregate(...)`
- 含义：**联邦学习健康模型（分类模型）的全局损失**。

> 结论：
> - `training_loss` 代表 RL（QMIX）学习损失；
> - `final_global_loss` 代表 FL（健康模型）全局损失。

## 3. 波动大的根因（按优先级）

### P0 根因：Episode 重置逻辑混合了“物理环境重建”和“任务状态重置”
当前 `reset()` 会重建卫星/边缘服务器/分簇，导致：
- 同一卫星在不同 episode 的物理条件（CPU/状态）变化；
- 每个 episode 像在不同世界训练，曲线天然大幅波动。

### P0 根因：奖励归一化尺度与真实量级不匹配
`_calculate_reward()` 中归一化常数过小（`T_max=15000, E_max=800000`），
但真实时延/能耗量级远高于该阈值，导致奖励尺度失真，训练不稳。

### P1 根因：探索策略随机性偏强 + 图像缺少平滑显示
- epsilon 探索导致策略输出波动。
- 曲线只画原始值，可读性差。

## 4. 场景建模原则（本项目建议）

## 4.1 正确映射
- 1 个 Episode = 1 次完整联邦学习任务（模型从初始化到收敛/截止）
- 1 个 Step = 1 轮联邦学习（本地训练 -> 聚合 -> 下发）

## 4.2 应保持固定（跨 Episode 不变）
- 卫星物理属性（ID、硬件能力、基础位置/轨道参数）
- 边缘服务器物理属性
- 基础分簇规则（或按确定规律更新）

## 4.3 应重置（每个 Episode 可重置）
- 健康模型参数（新任务）
- 任务过程变量（累计时延/能耗、迭代计数、临时缓存）

## 5. 具体修改清单（给新对话直接执行）

## 5.1 配置层（先做）
文件：`config/environment_config.py`
1. 将 `FIX_INIT_PARAMS` 设为 `True`（保证同一卫星跨 episode 物理属性一致）。
2. 保留 `HEALTH_TRAIN_INTERVAL`（已引入的性能优化项）。

## 5.2 环境重置逻辑（最关键）
文件：`environments/rl_env.py`
目标：`reset()` 不再重建物理实体。
- 不要在 `reset()` 里重新执行：
  - `_init_leo_satellites()`
  - `_init_edge_servers()`
  - `_init_central_cloud()`（可按需要仅重置模型，不重建物理层）
  - `_perform_initial_clustering()`（除非你明确建模轨道动态导致分簇变化）
- 仅重置：
  - `current_iteration`, `current_step`
  - `total_cumulative_delay`, `total_cumulative_energy`
  - 每轮临时状态/缓存
- 如果业务上要“新任务模型初始化”，仅重置健康模型参数，不改物理实体参数。

## 5.3 奖励函数归一化（立即改）
文件：`environments/rl_env.py`，函数 `_calculate_reward()`
- 将归一化上界改为贴近实测量级（建议起点）：
  - `T_max = 1_000_000`
  - `E_max = 60_000_000`
- 然后根据 20~50 episodes 统计再微调。

## 5.4 探索策略（可选）
文件：`main.py`（创建 agent 的参数）
- 建议尝试：
  - `epsilon_initial=0.8`
  - `epsilon_final=0.01`
  - `epsilon_steps=30`
- 目的：减少后期无效随机动作，提升策略收敛可见性。

## 5.5 曲线平滑显示（展示层）
文件：`utils/train_utils.py`，`MetricRecorder.plot()`
- 对 reward/delay/energy/global_loss 增加移动平均曲线（如窗口 `20`），保留浅色原始曲线。
- 这不改变训练，只改善可读性与答辩展示效果。

## 6. 建议验证流程（最小可复现）
1. 先跑 `scripts/validate_3x20.py` 做快速正确性检查。
2. 再跑 `main.py`（100 episodes）。
3. 对比下列变化：
   - reward 是否从剧烈乱跳转为“有趋势的波动”；
   - global_loss 是否更稳定；
   - delay/energy 是否出现阶段性下降。

## 7. 验收标准（用于结题描述）
- 语义正确：RL损失与FL全局损失分离清晰。
- 场景合理：物理环境跨 episode 固定，任务状态可重置。
- 训练可解释：奖励、时延、能耗、全局损失曲线可读，且趋势可分析。
- 性能可接受：在 `HEALTH_TRAIN_INTERVAL` 控制下完成可重复训练。

## 8. 给下一位助手的明确指令（可直接复制）
请按以下顺序改代码并验证：
1. 修复 `rl_env.py` 的 `reset()`：禁止重建物理实体，只重置任务状态；
2. 修复 `_calculate_reward()` 的归一化常数（按实测量级）；
3. 将 `FIX_INIT_PARAMS=True`；
4. 在 `MetricRecorder.plot()` 增加 20-episode 移动平均；
5. 运行 `validate_3x20.py` 和 `main.py`，输出前后对比结论。
