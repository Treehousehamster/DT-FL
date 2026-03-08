import numpy as np
from abc import ABCMeta, abstractmethod  # 新增：规范抽象类
from utils.noise import OrnsteinUhlenbeckActionNoise


class Agent(object, metaclass=ABCMeta):
    """
    Defines a basic reinforcement learning agent for OpenAI Gym environments
    适配DT-FL环境的多层级Dict动作格式：[{
        "es_id": int,
        "sat_actions": [{"sat_id": int, "edge_select": int, "cpu_freq": float}, ...]
    }]
    """

    NAME = "Abstract Agent"

    def __init__(self, observation_space, action_space,
                 use_action_noise=False, noise_params=None,
                 random_seed=None):
        super().__init__()
        self.observation_space = observation_space
        self.action_space = action_space
        self.random = np.random.RandomState(random_seed) if random_seed else np.random
        self.episode_started = False  # 标记episode是否开始

        # 动作噪声配置（适配连续动作：CPU频率）
        self.use_action_noise = use_action_noise
        self.noise = None
        if self.use_action_noise:
            # 默认噪声参数
            default_noise_params = {
                "mu": 0.0,
                "theta": 0.15,
                "sigma": 0.2,
                "action_dim": 1  # 默认CPU频率是单维度连续动作
            }
            self.noise_params = default_noise_params if noise_params is None else noise_params
            self._init_action_noise()

    def _init_action_noise(self):
        """初始化动作噪声（仅用于连续动作：CPU频率）"""
        self.noise = OrnsteinUhlenbeckActionNoise(
            action_dim=self.noise_params["action_dim"],
            mu=self.noise_params["mu"],
            theta=self.noise_params["theta"],
            sigma=self.noise_params["sigma"],
            random_machine=self.random
        )

    @abstractmethod
    def act(self, state):
        """
        Determines the action to take in the given state.
        适配DT-FL环境：返回多层级Dict格式动作

        :param state: 当前观测状态 (s)
        :return: DT-FL环境适配的动作格式：
            [{
                "es_id": int,  # 边缘服务器ID
                "sat_actions": [{"sat_id": int, "edge_select": int, "cpu_freq": float}, ...]  # 卫星动作列表
            }]
        """
        raise NotImplementedError

    @abstractmethod
    def step(self, state, joint_action, reward, next_state, terminal, time_steps=1):
        """
        Performs a learning step given a (s, a, r, s') sample（适配DT-FL环境动作格式）

        :param state: 前一观测状态 (s)
        :param joint_action: 环境适配的动作格式，格式为：
            [{
                "es_id": int,
                "sat_actions": [{"sat_id": int, "edge_select": int, "cpu_freq": float}, ...]
            }]
        :param reward: 转移奖励 (r)
        :param next_state: 转移后的观测状态 (s')
        :param terminal: episode是否结束
        :param time_steps: 动作执行的时间步（默认=1）
        :return: None
        """
        raise NotImplementedError

    def start_episode(self):
        """开始新episode：重置噪声、标记状态"""
        self.episode_started = True
        if self.noise is not None:
            self.noise.reset()

    def end_episode(self):
        """结束episode：重置标记"""
        self.episode_started = False

    def add_action_noise(self, cpu_freq):
        """
        为连续动作（CPU频率）添加OrnsteinUhlenbeck噪声
        :param cpu_freq: 原始CPU频率（float）
        :return: 加噪声后的CPU频率（确保在动作空间范围内）
        """
        if not self.use_action_noise or self.noise is None:
            return cpu_freq

        # 生成噪声并加到CPU频率上
        noise = self.noise.sample()[0]  # 单维度噪声
        noisy_freq = cpu_freq + noise

        # 限制在动作空间范围内（假设CPU频率范围是[0, 1]，可根据实际调整）
        if hasattr(self.action_space, "low") and hasattr(self.action_space, "high"):
            noisy_freq = np.clip(noisy_freq, self.action_space.low, self.action_space.high)
        else:
            noisy_freq = np.clip(noisy_freq, 0.0, 1.0)

        return noisy_freq

    def __str__(self):
        desc = f"{self.NAME} (Obs Space: {self.observation_space}, Act Space: {self.action_space})"
        return desc
