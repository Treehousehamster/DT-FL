import logging
import os
import torch
import numpy as np

from typing import List
from gym.spaces import Dict, Discrete, Box

from environments.rl_env import DTFL_SatelliteEnv, sys_cfg
from policy.mpdqn import MultiPassPDQNAgent
from policy.qmix import QMIX, QMIXConfig
from utils.train_utils import TrainConfig, MetricRecorder, set_random_seed, save_models, env_cfg

# 1. 设置日志级别 - 在导入其他模块之前
# 关闭大部分日志，只保留WARNING和ERROR
logging.getLogger().setLevel(logging.WARNING)

# 特别关闭健康模型和环境的INFO日志
for logger_name in ['health_model', 'environments', 'health_model.dataset',
                    'health_model.trainer', 'health_model.model', 'environments.aggregator']:
    logging.getLogger(logger_name).setLevel(logging.WARNING)

# 可选：完全关闭某些模块的日志
logging.getLogger('health_model.dataset').disabled = True
logging.getLogger('health_model.trainer').disabled = True
logging.getLogger('environments.aggregator').disabled = True

device = sys_cfg.DEVICE


def create_agents(env: DTFL_SatelliteEnv, train_cfg: TrainConfig, device: torch.device) -> List[MultiPassPDQNAgent]:
    """创建所有ES对应的MP-DQN智能体"""
    cluster_template = env.get_cluster_template()
    agents = []
    global_state_dim = env._get_global_state().shape[0]

    # 定义动作空间（外部构建，传给智能体）
    action_space = Dict({
        "discrete": Discrete(2),
        "continuous": Box(
            low=sys_cfg.MIN_CPU_FREQ_PER_DT,
            high=sys_cfg.MAX_CPU_FREQ_PER_DT,
            shape=(1,)
        )
    })

    for es_id in range(env_cfg.NUM_EDGE_SERVERS):
        # 观测空间（外部构建，传给智能体）
        observation_space = Box(low=-np.inf, high=np.inf, shape=(global_state_dim,))
        cluster_sat_ids = list(cluster_template.get(es_id, []))

        # 创建智能体：传参完全匹配__init__，零冲突
        agent = MultiPassPDQNAgent(
            # 必传的obs/act空间（外部构建）
            observation_space=observation_space,
            action_space=action_space,

            # 自定义参数（外部传入）
            es_id=es_id,
            cluster_sat_ids=cluster_sat_ids,
            state_dim=global_state_dim,
            num_actions=2,
            action_param_sizes=1,

            # 原有超参数（保留你测试成功的配置）
            actor_kwargs={
                "hidden_layers": [128, 64],
                "activation": "relu",
                "output_layer_init_std": 0.01
            },
            actor_param_kwargs={
                "hidden_layers": [128, 64],
                "activation": "relu",
                "init_type": "kaiming"
            },
            epsilon_initial=0.8,
            epsilon_final=0.01,
            epsilon_steps=30,
            learning_rate_actor=1e-4,
            device=device,
            # 其他kwargs参数（传给父类）
            batch_size=train_cfg.batch_size,
            gamma=train_cfg.gamma,
            tau_actor=0.01,
            tau_actor_param=0.001,
            replay_memory_size=train_cfg.buffer_capacity,
            learning_rate_actor_param=1e-5,
            initial_memory_threshold=train_cfg.batch_size * 5,
            use_ornstein_noise=True,
            clip_grad=train_cfg.gradient_clip,
            seed=train_cfg.seed,
            actor_kwargs_extra={"target_update_interval": train_cfg.target_update_interval}
        )

        agent.current_dt_count = 0
        if hasattr(agent, "start_episode"):
            agent.start_episode()

        agents.append(agent)
        print(f"创建ES {es_id} 对应的MP-DQN智能体，簇内卫星数：{len(cluster_sat_ids)}")

    return agents


def train():
    """核心训练流程"""
    # 1. 初始化配置
    train_cfg = TrainConfig()
    train_cfg.create_save_dirs()  # 创建结果保存目录

    # 调试日志：打印核心配置参数
    print(f"\n===== 训练配置关键参数 =====")
    print(f"  总回合数：{train_cfg.num_episodes}")
    print(f"  每回合最大步数：{train_cfg.max_steps_per_episode}")
    print(f"  批次大小：{train_cfg.batch_size}")
    print(f"  奖励截断阈值：-{train_cfg.max_steps_per_episode}")
    print(f"  训练设备：{device}")
    print(f"===========================\n")

    # 2. 固定随机种子（增强鲁棒性：仅保留CPU相关逻辑）
    set_random_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)  # 可选：保留也无妨，重复设置不影响
    torch.manual_seed(train_cfg.seed)  # 可选：保留也无妨，重复设置不影响

    # 3. 初始化环境
    env = DTFL_SatelliteEnv(use_health_model=True)
    global_state_dim = env._get_global_state().shape[0]
    print(f"环境初始化完成，全局状态维度：{global_state_dim}")

    # 4. 初始化智能体和QMIX融合框架
    agents = create_agents(env, train_cfg, device)
    qmix_cfg = QMIXConfig()
    qmix_cfg.LR_MIX = train_cfg.learning_rate_qmix
    qmix_cfg.GAMMA = train_cfg.gamma
    qmix_cfg.BETA = train_cfg.beta
    qmix_cfg.BATCH_SIZE = train_cfg.batch_size
    qmix_cfg.TARGET_UPDATE_INTERVAL = train_cfg.target_update_interval
    qmix_cfg.DEVICE = device

    qmix = QMIX(
        global_state_dim=global_state_dim,
        agents=agents,
        config=qmix_cfg
    )
    print(f"QMIX多智能体融合框架初始化完成，智能体数量：{len(agents)}")

    # 5. 初始化指标记录器
    metric_recorder = MetricRecorder(train_cfg.metric_save_path)
    best_reward = -np.inf  # 记录最优奖励

    # 6. 开始训练
    print("\n" + "=" * 50)
    print(f"开始训练：共{train_cfg.num_episodes}回合，每回合最多{train_cfg.max_steps_per_episode}迭代")
    print("=" * 50 + "\n")

    for episode in range(1, train_cfg.num_episodes + 1):
        # 6.1 重置环境和智能体
        global_state = env.reset()
        global_state = global_state.to(device)  # 统一到训练设备
        global_state_np = global_state.cpu().numpy()  # 保留原有定义（避免警告）
        agent_input_state = global_state  # 新增：模型输入用的GPU Tensor

        # 关键：重置所有智能体的episode状态（对齐Agent基类的噪声/生命周期管理）
        for agent in agents:
            if hasattr(agent, "start_episode"):
                agent.start_episode()

        episode_reward = 0.0
        cumulative_delay = 0.0
        cumulative_energy = 0.0
        total_training_loss = 0.0
        step_count = 0
        info = {}  # 初始化info，避免未定义

        # 调试日志：回合开始
        if episode % train_cfg.log_interval == 0 or episode == 1:
            print(f"\n[调试] 第{episode}回合开始，智能体数量：{len(agents)}")
        # 6.2 单回合训练循环
        for step in range(train_cfg.max_steps_per_episode):
            # 6.2.1 生成符合环境要求的联合动作
            joint_action = []
            cached_action_dicts = {}
            for agent in agents:
                sat_actions = []
                # 每个agent每步只推理一次，避免重复act造成训练变慢
                action_dict = agent.act(global_state_np)
                cached_action_dicts[agent.es_id] = action_dict
                # noinspection PyUnresolvedReferences  # 消除cluster_sat_ids警告
                for sat_id in agent.cluster_sat_ids:
                    # 提取并校验动作
                    edge_select = int(action_dict["discrete"])
                    if len(action_dict["continuous"]) == 0:
                        cpu_freq = float(sys_cfg.MIN_CPU_FREQ_PER_DT)
                    else:
                        cpu_freq = float(action_dict["continuous"][0])
                    # 约束CPU频率范围（双重保障）
                    cpu_freq = np.clip(cpu_freq, sys_cfg.MIN_CPU_FREQ_PER_DT, sys_cfg.MAX_CPU_FREQ_PER_DT)
                    sat_actions.append({
                        "sat_id": sat_id,
                        "edge_select": edge_select,
                        "cpu_freq": cpu_freq
                    })
                # 组装ES级别的动作字典
                joint_action.append({
                    "es_id": agent.es_id,
                    "sat_actions": sat_actions
                })

            # 鲁棒性校验
            if not isinstance(joint_action, list) or len(joint_action) == 0:
                print(f"警告：第{episode}回合第{step}步生成的联合动作格式异常，跳过该步")
                continue

            # 6.2.2 环境执行动作
            next_global_state, reward, done, info = env.step(joint_action)
            info = info if info is not None else {}  # 兜底
            next_global_state = next_global_state.to(device)
            next_global_state_np = next_global_state.cpu().numpy()

            if not (-5.0 <= reward <= 1.0):  # 放宽范围
                print(f"⚠️ 警告：第{episode}回合第{step}步奖励异常：{reward}，超出预期[-5,1]范围")

            # 6.2.3 记录指标
            episode_reward += reward
            cumulative_delay += info.get("current_delay", 0.0)
            cumulative_energy += info.get("current_energy", 0.0)
            step_count = step + 1

            # 6.2.4 计算各智能体局部Q值（不再每步做昂贵梯度提取）
            local_q_values = []
            next_local_q_values = []
            for agent in agents:
                action_dict = cached_action_dicts[agent.es_id]
                local_q = agent.get_local_q_value(agent_input_state, action_dict)
                local_q_values.append(local_q)

                next_action_dict = agent.act(next_global_state_np)
                next_local_q = agent.get_local_q_value(next_global_state, next_action_dict)
                next_local_q_values.append(next_local_q)

            # 6.2.5 存储经验到QMIX缓冲区（保留global_state_np，避免修改存储逻辑）

            experience = {
                "global_state": global_state_np,
                "next_global_state": next_global_state_np,  # 现在变量一定有值
                "local_q_values": local_q_values,
                "next_local_q_values": next_local_q_values,
                "reward": np.float32(reward),
                "terminal": np.bool_(done),
                "agent_grads": [],
                "joint_action": joint_action
            }
            qmix.store_experience(experience)

            # 6.2.6 QMIX执行训练步骤
            if len(qmix.replay_buffer) >= train_cfg.batch_size:
                training_loss = qmix.train_step()
                if training_loss is not None and not np.isnan(training_loss):
                    total_training_loss += training_loss

                    # 只在每个回合的第一步训练时提示一次
                    if episode % train_cfg.log_interval == 0 and step == 0:
                        print(f"🔧 回合{episode}: 开始训练 (缓冲区:{len(qmix.replay_buffer)})")

            # 6.2.7 更新状态（同时更新两个变量，零警告）
            global_state = next_global_state
            global_state_np = global_state.cpu().numpy()
            agent_input_state = global_state  # 同步更新GPU Tensor

            # 6.2.8 终止判断
            if done:
                if info.get("terminated_by_error", False):
                    print(f"[错误终止] 第{episode}回合第{step}步: {info.get('error_stage', 'unknown')} - {info.get('error', '')}")
                # 调试日志：回合提前终止
                if episode % train_cfg.log_interval == 0 or episode == 1:
                    print(f"[调试] 第{episode}回合第{step}步 - 环境返回done=True，提前终止回合")
                break

        # 6.3 回合结束处理
        # 关键：结束所有智能体的episode状态
        for agent in agents:
            if hasattr(agent, "end_episode"):
                agent.end_episode()

        # 计算平均损失
        avg_training_loss = total_training_loss / step_count if step_count > 0 else 0.0
        final_global_loss = info.get("global_loss", 0.0)

        # 记录指标（过滤异常值）
        episode_reward_clipped = max(episode_reward, -train_cfg.max_steps_per_episode)  # 比如max_steps=1000，则阈值=-1000
        cumulative_delay_clipped = max(cumulative_delay, 0.0)
        cumulative_energy_clipped = max(cumulative_energy, 0.0)

        # 调试日志：回合结束核心指标（关键！对比原始奖励和截断后奖励）
        if episode % train_cfg.log_interval == 0 or episode == 1:
            print(
                f"[调试] 第{episode}回合结束 - 原始总奖励：{episode_reward:.4f} | 截断后奖励：{episode_reward_clipped:.4f} | 总步数：{step_count}")

        metric_recorder.record(
            episode=episode,
            total_reward=episode_reward_clipped,
            cumulative_delay=cumulative_delay_clipped,
            cumulative_energy=cumulative_energy_clipped,
            final_global_loss=final_global_loss,
            training_loss=avg_training_loss
        )

        # 打印日志
        if episode % train_cfg.log_interval == 0 or episode == 1:
            print(f"\n=== 第{episode:3d}回合 ===")
            print(f"  总步数：{step_count:3d} | 总奖励：{episode_reward:6.2f}")
            print(f"  累积时延：{cumulative_delay:6.2f}s | 累积能耗：{cumulative_energy:6.2f}")
            print(f"  最终损失：{final_global_loss:.4f} | 平均训练损失：{avg_training_loss:.4f}")

        # 保存最优模型和间隔模型
        if episode_reward > best_reward and not np.isnan(episode_reward):
            best_reward = episode_reward
            save_models(agents, qmix.fusion_net, train_cfg.model_save_dir, episode=f"best_{episode}")
        if episode % train_cfg.save_interval == 0:
            save_models(agents, qmix.fusion_net, train_cfg.model_save_dir, episode=episode)

    # 7. 训练结束后处理
    print("\n" + "=" * 50)
    print("训练完成！")
    print(f"最优回合奖励：{best_reward:.2f}")
    print("=" * 50 + "\n")

    # 保存指标并绘制曲线
    metric_recorder.save()
    plot_path = os.path.join(train_cfg.save_dir, "training_curves.png")
    try:
        metric_recorder.plot(plot_path)
        print(f"训练曲线已保存至：{plot_path}")
    except Exception as e:
        print(f"绘制训练曲线失败：{str(e)}")

    # 保存最终模型
    save_models(agents, qmix.fusion_net, train_cfg.model_save_dir, episode="final")


if __name__ == "__main__":
    train()
