import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import json
import random
from datetime import datetime
from typing import Dict, List, Any
from config.system_config import SystemConfig
from config.environment_config import EnvironmentConfig

# 加载配置
sys_cfg = SystemConfig()
env_cfg = EnvironmentConfig()


class TrainConfig:
    """训练参数配置类（统一管理训练超参数）"""

    def __init__(self):
        # 训练核心参数
        self.num_episodes = 100  # 总训练回合数
        self.max_steps_per_episode = sys_cfg.MAX_GLOBAL_ITERATIONS  # 每回合最大迭代次数
        self.batch_size = 64  # 经验回放批量大小
        self.learning_rate_qmix = 1e-3  # QMIX融合网络学习率
        self.gamma = 0.99  # 折扣因子
        self.beta = 1e-3  # 二阶偏导数惩罚系数
        self.target_update_interval = 10  # 目标网络更新间隔
        self.buffer_capacity = 10000  # 经验回放缓冲区容量
        self.gradient_clip = 10.0  # 梯度裁剪阈值
        self.seed = env_cfg.RANDOM_SEED  # 随机种子（保证可复现）

        # 日志与保存参数
        self.log_interval = 10  # 日志打印间隔（回合）
        self.save_interval = 20  # 模型保存间隔（回合）
        self.save_dir = f"train_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # 结果保存目录
        self.model_save_dir = os.path.join(self.save_dir, "models")  # 模型保存路径
        self.metric_save_path = os.path.join(self.save_dir, "training_metrics.json")  # 指标保存路径

    def create_save_dirs(self):
        """创建保存目录（增强鲁棒性：处理权限/路径异常）"""
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            os.makedirs(self.model_save_dir, exist_ok=True)
            print(f"保存目录已创建：{self.save_dir}")
        except PermissionError as e:
            # 权限不足时切换到用户目录
            user_dir = os.path.expanduser("~")
            self.save_dir = os.path.join(user_dir, self.save_dir)
            self.model_save_dir = os.path.join(self.save_dir, "models")
            self.metric_save_path = os.path.join(self.save_dir, "training_metrics.json")
            os.makedirs(self.save_dir, exist_ok=True)
            os.makedirs(self.model_save_dir, exist_ok=True)
            print(f"权限不足，已切换保存目录至：{self.save_dir}")
        except Exception as e:
            raise RuntimeError(f"创建保存目录失败：{str(e)}")

    def update_config(self, **kwargs):
        """动态更新配置参数（适配不同训练场景）"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
                print(f"配置参数更新：{key} = {value}")
            else:
                print(f"警告：配置参数{key}不存在，跳过更新")


class MetricRecorder:
    """训练指标记录工具（增强鲁棒性：处理NaN/异常值、支持增量保存）"""

    def __init__(self, save_path: str):
        self.save_path = save_path
        self.metrics = {
            "episode": [],
            "total_reward": [],
            "cumulative_delay": [],
            "cumulative_energy": [],
            "final_global_loss": [],
            "training_loss": [],
            "timestamp": []  # 新增：记录每回合时间戳
        }
        # 加载已有指标（支持断点续训）
        self._load_existing_metrics()

    def _load_existing_metrics(self):
        """加载已保存的指标（断点续训时使用）"""
        if os.path.exists(self.save_path):
            try:
                with open(self.save_path, "r", encoding="utf-8") as f:
                    self.metrics = json.load(f)
                print(f"已加载历史指标：{self.save_path}")
            except json.JSONDecodeError:
                print(f"警告：历史指标文件损坏，将重新记录")
                self.metrics = self._reset_metrics()

    def _reset_metrics(self):
        """重置指标字典"""
        return {
            "episode": [],
            "total_reward": [],
            "cumulative_delay": [],
            "cumulative_energy": [],
            "final_global_loss": [],
            "training_loss": [],
            "timestamp": []
        }

    def record(self, episode: int, total_reward: float, cumulative_delay: float, cumulative_energy: float,
               final_global_loss: float, training_loss: float = 0.0):
        """记录单回合指标（过滤异常值）"""
        # 过滤NaN/Inf值，避免绘图异常
        total_reward = float(total_reward) if not np.isnan(total_reward) and not np.isinf(total_reward) else 0.0
        cumulative_delay = max(float(cumulative_delay), 0.0)  # 时延非负
        cumulative_energy = max(float(cumulative_energy), 0.0)  # 能耗非负
        final_global_loss = float(final_global_loss) if not np.isnan(final_global_loss) else 0.0
        training_loss = float(training_loss) if not np.isnan(training_loss) else 0.0

        self.metrics["episode"].append(int(episode))
        self.metrics["total_reward"].append(total_reward)
        self.metrics["cumulative_delay"].append(cumulative_delay)
        self.metrics["cumulative_energy"].append(cumulative_energy)
        self.metrics["final_global_loss"].append(final_global_loss)
        self.metrics["training_loss"].append(training_loss)
        self.metrics["timestamp"].append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    def save(self):
        """保存指标到JSON文件（增加异常处理）"""
        try:
            # 增量保存：先创建临时文件，避免覆盖原有数据
            temp_path = f"{self.save_path}.tmp"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(self.metrics, f, indent=4, ensure_ascii=False)
            # 替换原文件
            os.replace(temp_path, self.save_path)
            print(f"指标已保存至：{self.save_path}")
        except Exception as e:
            print(f"警告：指标保存失败：{str(e)}")

    def plot(self, save_path: str):
        """绘制训练指标曲线（增强鲁棒性：处理空数据/绘图异常）"""
        if len(self.metrics["episode"]) == 0:
            print("警告：无训练指标数据，跳过绘图")
            return

        try:
            plt.figure(figsize=(16, 12))
            plt.style.use('seaborn-v0_8-whitegrid')  # 指定样式避免版本兼容问题

            smooth_window = 20

            # 1. 回合奖励曲线（增加滑动平均）
            plt.subplot(2, 2, 1)
            rewards = np.array(self.metrics["total_reward"])
            if len(rewards) >= smooth_window:
                smooth_rewards = np.convolve(rewards, np.ones(smooth_window) / smooth_window, mode='valid')
                smooth_episodes = self.metrics["episode"][smooth_window - 1:]
                plt.plot(smooth_episodes, smooth_rewards, label=f"Smoothed Reward ({smooth_window}ep)",
                         color="#1f77b4", linewidth=2)
            plt.plot(self.metrics["episode"], rewards, label="Raw Reward", color="#1f77b4", alpha=0.3)
            plt.xlabel("Episode", fontsize=10)
            plt.ylabel("Total Reward", fontsize=10)
            plt.title("Training Reward Over Episodes", fontsize=12)
            plt.legend(fontsize=9)
            plt.grid(alpha=0.3)

            # 2. 累积时延曲线
            plt.subplot(2, 2, 2)
            delays = np.array(self.metrics["cumulative_delay"])
            if len(delays) >= smooth_window:
                smooth_delays = np.convolve(delays, np.ones(smooth_window) / smooth_window, mode='valid')
                smooth_episodes = self.metrics["episode"][smooth_window - 1:]
                plt.plot(smooth_episodes, smooth_delays, label=f"Smoothed Delay ({smooth_window}ep)",
                         color="#ff7f0e", linewidth=2)
            plt.plot(self.metrics["episode"], delays, label="Raw Cumulative Delay (s)", color="#ff7f0e", alpha=0.3)
            plt.xlabel("Episode", fontsize=10)
            plt.ylabel("Cumulative Delay (s)", fontsize=10)
            plt.title("Cumulative Training Delay Over Episodes", fontsize=12)
            plt.legend(fontsize=9)
            plt.grid(alpha=0.3)

            # 3. 累积能耗曲线
            plt.subplot(2, 2, 3)
            energy = np.array(self.metrics["cumulative_energy"])
            if len(energy) >= smooth_window:
                smooth_energy = np.convolve(energy, np.ones(smooth_window) / smooth_window, mode='valid')
                smooth_episodes = self.metrics["episode"][smooth_window - 1:]
                plt.plot(smooth_episodes, smooth_energy, label=f"Smoothed Energy ({smooth_window}ep)",
                         color="#2ca02c", linewidth=2)
            plt.plot(self.metrics["episode"], energy, label="Raw Cumulative Energy", color="#2ca02c", alpha=0.3)
            plt.xlabel("Episode", fontsize=10)
            plt.ylabel("Cumulative Energy", fontsize=10)
            plt.title("Cumulative Training Energy Over Episodes", fontsize=12)
            plt.legend(fontsize=9)
            plt.grid(alpha=0.3)

            # 4. 全局损失+训练损失曲线
            plt.subplot(2, 2, 4)
            global_loss = np.array(self.metrics["final_global_loss"])
            train_loss = np.array(self.metrics["training_loss"])
            if len(global_loss) >= smooth_window:
                smooth_global_loss = np.convolve(global_loss, np.ones(smooth_window) / smooth_window, mode='valid')
                smooth_episodes = self.metrics["episode"][smooth_window - 1:]
                plt.plot(smooth_episodes, smooth_global_loss, label=f"Smoothed Global Loss ({smooth_window}ep)",
                         color="#d62728", linewidth=2)
            plt.plot(self.metrics["episode"], global_loss, label="Raw Final Global Loss", color="#d62728", alpha=0.3)
            plt.plot(self.metrics["episode"], train_loss, label="Avg Training Loss", color="#9467bd", linewidth=1.5,
                     alpha=0.8)
            plt.xlabel("Episode", fontsize=10)
            plt.ylabel("Loss Value", fontsize=10)
            plt.title("Loss Curves Over Episodes", fontsize=12)
            plt.legend(fontsize=9)
            plt.grid(alpha=0.3)

            plt.tight_layout()
            # 保存前检查目录权限
            save_dir = os.path.dirname(save_path)
            os.makedirs(save_dir, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()  # 关闭画布释放内存
            print(f"指标曲线已保存至：{save_path}")
        except Exception as e:
            print(f"绘制训练曲线失败：{str(e)}")

    def get_latest_metrics(self, n: int = 10) -> Dict[str, List[float]]:
        """获取最近n个回合的指标（用于监控）"""
        latest_idx = max(0, len(self.metrics["episode"]) - n)
        return {
            key: value[latest_idx:] for key, value in self.metrics.items()
        }


def set_random_seed(seed: int):
    """固定随机种子（全CPU版本：增强可复现性）"""
    # 基础随机种子（Python/Numpy/Torch）
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 设置Python哈希种子（避免字典遍历顺序随机）
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"随机种子已设置为：{seed}（含Python/Numpy/Torch/CPU）")


def save_models(agents: List, qmix_fusion_net: torch.nn.Module, save_dir: str, episode: Any):
    """保存所有智能体模型和QMIX融合网络（全CPU版本：增强鲁棒性）"""
    try:
        # 检查保存目录
        os.makedirs(save_dir, exist_ok=True)

        # 保存每个ES的MP-DQN模型
        for idx, agent in enumerate(agents):
            if agent is None:
                print(f"警告：智能体{idx}为空，跳过保存")
                continue
            # 全CPU模式：无需转CPU，直接保存（本来就在CPU）
            agent_save_path = os.path.join(save_dir, f"mpdqn_agent_es{idx}_episode{episode}.pt")
            save_dict = {
                "actor_state_dict": agent.actor.state_dict(),  # 删掉.cpu()
                "actor_param_state_dict": agent.actor_param.state_dict(),  # 删掉.cpu()
                "actor_optimiser_state_dict": agent.actor_optimiser.state_dict(),
                "actor_param_optimiser_state_dict": agent.actor_param_optimiser.state_dict(),
                "episode": episode,
                "seed": env_cfg.RANDOM_SEED
            }
            torch.save(save_dict, agent_save_path)

        # 保存QMIX融合网络
        if qmix_fusion_net is not None:
            qmix_save_path = os.path.join(save_dir, f"qmix_fusion_net_episode{episode}.pt")
            torch.save({
                "fusion_net_state_dict": qmix_fusion_net.state_dict(),  # 删掉.cpu()
                "episode": episode
            }, qmix_save_path)

        print(f"模型已保存至：{save_dir}（标识：{episode}）")
    except Exception as e:
        print(f"警告：模型保存失败：{str(e)}")


def hard_update_target_network(local_net: torch.nn.Module, target_net: torch.nn.Module):
    """硬更新目标网络（直接复制参数）"""
    if local_net is None or target_net is None:
        print("警告：本地网络/目标网络为空，跳过硬更新")
        return
    with torch.no_grad():
        for target_param, local_param in zip(target_net.parameters(), local_net.parameters()):
            target_param.data.copy_(local_param.data)


def soft_update_target_network(local_net: torch.nn.Module, target_net: torch.nn.Module, tau: float = 0.01):
    """软更新目标网络（Polyak平均）"""
    if local_net is None or target_net is None:
        print("警告：本地网络/目标网络为空，跳过软更新")
        return
    if not 0.0 <= tau <= 1.0:
        print(f"警告：软更新系数tau={tau}超出范围[0,1]，已重置为0.01")
        tau = 0.01
    with torch.no_grad():
        for target_param, local_param in zip(target_net.parameters(), local_net.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)