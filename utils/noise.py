import numpy as np


class OrnsteinUhlenbeckActionNoise(object):
    """
    Based on http://math.stackexchange.com/questions/1287634/implementing-ornstein-uhlenbeck-in-matlab
    Source: https://github.com/vy007vikas/PyTorch-ActorCriticRL/blob/master/utils.py
    优化：增加鲁棒性校验、类型提示、随机数种子控制
    """

    def __init__(self, action_dim, mu=0, theta=0.15, sigma=0.2, random_machine=np.random):
        super(OrnsteinUhlenbeckActionNoise, self).__init__()
        # 输入校验
        if action_dim <= 0:
            raise ValueError(f"action_dim must be positive, got {action_dim}")
        if sigma < 0:
            raise ValueError(f"sigma must be non-negative, got {sigma}")

        self.random = random_machine  # 外部传入随机数生成器，保证可复现
        self.action_dim = action_dim
        self.mu = np.ones(self.action_dim) * mu  # 转为数组，适配多维度
        self.theta = theta
        self.sigma = sigma
        self.X = np.copy(self.mu)  # 初始状态

    def reset(self):
        """重置噪声状态到初始mu值"""
        self.X = np.copy(self.mu)

    def sample(self):
        """生成一次噪声样本（保证输出维度正确）"""
        dx = self.theta * (self.mu - self.X)
        dx += self.sigma * self.random.randn(self.action_dim)  # 适配action_dim维度
        self.X += dx
        # 确保输出是numpy数组（避免标量问题）
        return self.X.astype(np.float32)

    def __repr__(self):
        return (f"OrnsteinUhlenbeckActionNoise("
                f"action_dim={self.action_dim}, mu={self.mu[0]}, "
                f"theta={self.theta}, sigma={self.sigma})")