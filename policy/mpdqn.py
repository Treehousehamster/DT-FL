import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from gym import spaces

from config.system_config import SystemConfig

from policy.pdqn import PDQNAgent
from utils import hard_update_target_network, soft_update_target_network
from typing import Union

sys_cfg = SystemConfig()


# 定义多路径 Q 网络的 Actor 类，继承自 PyTorch 的 nn.Module
class MultiPassQActor(nn.Module):

    def __init__(self, state_size, action_size, action_parameter_size_list, hidden_layers=(100,),
                 output_layer_init_std=None, activation="relu", **kwargs):
        # 调用父类的构造函数
        super().__init__()
        # 状态的维度
        self.state_size = state_size
        # 离散动作的数量
        self.action_size = action_size
        # 每个连续动作参数的维度列表
        self.action_parameter_size_list = action_parameter_size_list
        # 所有连续动作参数的总维度
        self.action_parameter_size = sum(action_parameter_size_list)
        # 激活函数的名称
        self.activation = activation

        # 创建神经网络的层
        self.layers = nn.ModuleList()
        # 输入层的维度，为状态维度和动作参数总维度之和
        inputSize = self.state_size + self.action_parameter_size
        # 最后一个隐藏层的维度，初始化为输入层维度
        lastHiddenLayerSize = inputSize
        if hidden_layers is not None:
            # 隐藏层的数量
            nh = len(hidden_layers)
            # 添加第一个隐藏层
            self.layers.append(nn.Linear(inputSize, hidden_layers[0]))
            # 依次添加其他隐藏层
            for i in range(1, nh):
                self.layers.append(nn.Linear(hidden_layers[i - 1], hidden_layers[i]))
            # 更新最后一个隐藏层的维度
            lastHiddenLayerSize = hidden_layers[nh - 1]
        # 添加输出层，输出维度为动作的数量
        self.layers.append(nn.Linear(lastHiddenLayerSize, self.action_size))

        # 初始化层的权重
        for i in range(0, len(self.layers) - 1):
            # 使用 Kaiming 初始化方法初始化隐藏层的权重
            nn.init.kaiming_normal_(self.layers[i].weight, nonlinearity=activation)
            # 将隐藏层的偏置初始化为 0
            nn.init.zeros_(self.layers[i].bias)
        if output_layer_init_std is not None:
            # 如果指定了输出层的初始化标准差，则使用正态分布初始化输出层的权重
            nn.init.normal_(self.layers[-1].weight, mean=0., std=output_layer_init_std)
        # 将输出层的偏置初始化为 0
        nn.init.zeros_(self.layers[-1].bias)

        # 计算每个动作参数的偏移量
        self.offsets = np.cumsum(self.action_parameter_size_list)  # 修复：原代码用了tensor的cumsum，改为numpy
        # 在偏移量列表的开头插入 0
        self.offsets = np.insert(self.offsets, 0, 0)

    def forward(self, state, action_parameters):

        # ========== 核心：彻底抛弃循环切片，直接生成正确形状的Q值 ==========
        if isinstance(action_parameters, dict):
            action_parameters = action_parameters["continuous"]

        # 强制修正输入形状（必做）
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if action_parameters.dim() == 1:
            action_parameters = action_parameters.unsqueeze(0)
        # 强制batch_size=1，列数匹配
        state = state[:1, :]  # [1,20]
        action_parameters = action_parameters[:1, :1]  # [1,1]（只保留第一列）

        negative_slope = 0.01
        batch_size = 1

        # ========== 直接拼接生成2个输入（对应2个离散动作），避免循环切片 ==========
        # 动作0的输入：state + 完整action_parameters
        x0 = torch.cat([state, action_parameters], dim=1)  # [1,21]
        # 动作1的输入：state + 全0的action_parameters（避免切片索引）
        x1 = torch.cat([state, torch.zeros_like(action_parameters)], dim=1)  # [1,21]
        # 合并2个输入 → [2,21]
        x = torch.cat([x0, x1], dim=0)

        # 网络前向传播（保留原有逻辑）
        num_layers = len(self.layers)
        for i in range(num_layers - 1):
            x = self.layers[i](x)
            if self.activation == "relu":
                x = F.relu(x)
            elif self.activation == "leaky_relu":
                x = F.leaky_relu(x, negative_slope)
        Qall = self.layers[-1](x)  # [2,2]

        # ========== 直接提取2个动作的Q值，生成[1,2]的输出 ==========
        # 动作0的Q值：取Qall第一行第一列
        Q0 = Qall[0:1, 0:1]  # [1,1]
        # 动作1的Q值：取Qall第二行第二列
        Q1 = Qall[1:2, 1:2]  # [1,1]
        # 拼接成最终Q值 → [1,2]
        Q = torch.cat([Q0, Q1], dim=1)

        return Q


class MultiPassPDQNAgent(PDQNAgent):
    NAME = "Multi-Pass P-DQN Agent"

    # 明确参数列表（不再用*args，彻底避免传参冲突）
    def __init__(self,
                 observation_space,  # 外部传入的观测空间
                 action_space,  # 外部传入的动作空间
                 es_id=0,  # 外部传入的ES编号
                 cluster_sat_ids=None,  # 外部传入的卫星集群ID
                 state_dim=20,  # 备用维度参数
                 num_actions=2,  # 离散动作数
                 action_param_sizes=1,  # 连续动作维度
                 actor_kwargs=None,  # Actor网络参数
                 actor_param_kwargs=None,
                 actor_kwargs_extra=None,
                 epsilon_initial=0.1,
                 epsilon_final=0.01,
                 epsilon_steps=1000,
                 learning_rate_actor=1e-4,
                 device=None,  # 外部传入的设备
                 **kwargs):

        # 1. 提取/初始化核心属性（全部来自外部传参，零冲突）
        if cluster_sat_ids is None:
            cluster_sat_ids = []
        self.es_id = es_id
        self.cluster_sat_ids = cluster_sat_ids
        self.num_actions = num_actions
        self.action_parameter_sizes = action_param_sizes if isinstance(action_param_sizes, (list, tuple)) else [
            action_param_sizes]
        self.device = device if device is not None else sys_cfg.DEVICE
        # 2. 超参数初始化
        self.epsilon_initial = epsilon_initial
        self.epsilon_final = epsilon_final
        self.epsilon_steps = epsilon_steps
        self.epsilon_decay = (self.epsilon_initial - self.epsilon_final) / self.epsilon_steps
        self.actor_kwargs_extra = actor_kwargs_extra or {}
        self.target_update_interval = self.actor_kwargs_extra.get("target_update_interval", 10)

        # 3. 调用父类初始化（只传外部参数，无重复）
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            device=self.device,
            **kwargs
        )

        # 4. 初始化Actor网络（保留你测试成功的逻辑：维度10+GPU）
        actor_kwargs = actor_kwargs or {}
        state_input_dim = self.observation_space.shape[0]
        self.actor = MultiPassQActor(
            state_input_dim,
            self.num_actions,
            self.action_parameter_sizes,
            **actor_kwargs
        ).to(self.device)

        self.actor_target = MultiPassQActor(
            state_input_dim,
            self.num_actions,
            self.action_parameter_sizes,
            **actor_kwargs
        ).to(self.device)
        hard_update_target_network(self.actor, self.actor_target)
        self.actor_target.eval()

        # 5. 优化器初始化
        self.learning_rate_actor = learning_rate_actor
        self.actor_optimiser = optim.Adam(self.actor.parameters(), lr=self.learning_rate_actor)

        # 6. 离散/连续空间属性（适配外部传入的动作空间）
        if isinstance(self.action_space, spaces.Dict):
            self.discrete_space = self.action_space["discrete"]
            self.continuous_space = self.action_space["continuous"]
            self.continuous_low = self.continuous_space.low
            self.continuous_high = self.continuous_space.high

    def _safe_to_tensor(self, data):
        """
        安全将数据转为指定设备的tensor，避免拷贝警告
        处理：tensor/numpy/列表/数值 → 目标设备tensor
        """
        if isinstance(data, torch.Tensor):
            return data.clone().detach().to(self.device)
        elif isinstance(data, np.ndarray):
            # 兼容bool类型
            dtype = torch.float32 if data.dtype != np.bool_ else torch.bool
            return torch.tensor(data, dtype=dtype).to(self.device)
        elif isinstance(data, (list, tuple)):
            return torch.tensor(np.array(data), dtype=torch.float32).to(self.device)
        elif isinstance(data, (int, float)):
            return torch.tensor([data], dtype=torch.float32).to(self.device)
        elif isinstance(data, bool):
            return torch.tensor([data], dtype=torch.bool).to(self.device)
        else:
            return torch.tensor([0.0], dtype=torch.float32).to(self.device)

    # ========== 修复get_local_q_value：解决state+continuous_action警告 ==========
    def get_local_q_value(self, state, action_dict):
        discrete_action = min(action_dict["discrete"], 1)  # 裁剪离散动作
        continuous_action = action_dict["continuous"]

        # 安全转换state（解决212行警告）
        state_tensor = self._safe_to_tensor(state).unsqueeze(0)
        # 安全转换continuous_action（解决224行警告）
        continuous_tensor = self._safe_to_tensor(continuous_action).unsqueeze(0)

        with torch.no_grad():
            q_values = self.actor(state_tensor, continuous_tensor)
            # 维度适配
            batch_dim = 0
            action_dim = 1 if q_values.dim() >= 2 else 0
            discrete_action = min(discrete_action, q_values.shape[action_dim] - 1)

            if q_values.dim() == 1:
                q_value = q_values[discrete_action].detach().cpu().numpy()  # 先cpu再转numpy
            else:
                q_value = q_values[batch_dim, discrete_action].detach().cpu().numpy()  # 先cpu再转numpy
        return q_value

    def calculate_q_grad(self, states, actions, action_parameters, rewards, next_states, terminals):
        # 适配action_parameters格式
        if isinstance(action_parameters, dict):
            action_parameters = action_parameters["continuous"]

        # 计算目标Q值
        next_action_parameters = self.actor_param_target.forward(next_states)
        if next_action_parameters.dim() == 1:
            next_action_parameters = next_action_parameters.unsqueeze(1)

        with torch.no_grad():
            next_q_values = self.actor_target(next_states, next_action_parameters)
            max_next_q_values = next_q_values.max(1)[0].unsqueeze(1)
            target_q_values = rewards + (1 - terminals.float()) * self.gamma * max_next_q_values

        # 计算当前Q值（修复维度不匹配）
        if action_parameters.dim() == 1:
            action_parameters = action_parameters.unsqueeze(0)  # 改为unsqueeze(0)，匹配batch维度
        elif action_parameters.dim() == 2 and action_parameters.shape[0] != states.shape[0]:
            action_parameters = action_parameters.unsqueeze(0)

        # 核心修复：确保actions的维度和Q值匹配
        q_values = self.actor(states, action_parameters)

        # 调整actions维度：如果是2维，转为1维索引；如果是1维，保持
        if actions.dim() == 2:
            actions = actions.squeeze(1)  # [1,1] → [1]
        # 确保索引是long类型
        actions = actions.long()
        # gather的正确用法：dim=1，索引是1维
        current_q_values = q_values.gather(1, actions.unsqueeze(1))  # 此时索引是[1,1]，匹配Q值[1,2]

        # 损失+梯度
        loss = F.mse_loss(current_q_values, target_q_values)
        self.actor_optimiser.zero_grad()
        loss.backward()

        # 处理梯度
        q_grads = []
        for idx, param in enumerate(self.actor.parameters()):
            if param.grad is not None:
                # 强制CPU→numpy
                grad = param.grad.clone().detach().cpu().numpy()
                grad = grad.flatten() if grad.ndim > 0 else np.array([grad])
            else:
                grad = np.zeros_like(param.clone().detach().cpu().numpy()).flatten()
            q_grads.append(grad)

        return q_grads

    def calculate_policy_grad(self, states):
        # 统一转为GPU tensor
        states = self._safe_to_tensor(states)

        # 计算动作参数
        action_parameters = self.actor_param(states)
        if action_parameters.dim() == 1:
            action_parameters = action_parameters.unsqueeze(1)

        # 损失+梯度
        q_values = self.actor(states, action_parameters)
        loss = -q_values.mean()
        self.actor_param_optimiser.zero_grad()
        loss.backward()

        # 处理梯度：GPU→CPU→numpy（终极修复）
        policy_grads = []
        for param in self.actor_param.parameters():
            if param.grad is not None:
                grad = param.grad.clone().detach().cpu().numpy()  # 强制CPU
                grad = grad.flatten() if grad.ndim > 0 else np.array([grad])
            else:
                grad = np.zeros_like(param.clone().detach().cpu().numpy()).flatten()
            policy_grads.append(grad)
        return policy_grads

    def get_local_gradients(self, states, actions_dict_list, rewards, next_states, terminals):
        """修复输入维度，确保batch维度存在 + 全链路日志定位"""
        # ========== 终极修复：所有输入强制转为CPU numpy ==========
        # states
        if isinstance(states, torch.Tensor):
            states = states.detach().cpu().numpy()  # GPU→CPU→numpy
        states = np.array(states).reshape(1, -1) if isinstance(states, (np.ndarray, list)) else np.array(
            [states]).reshape(1, -1)

        # next_states
        if isinstance(next_states, torch.Tensor):
            next_states = next_states.detach().cpu().numpy()
        next_states = np.array(next_states).reshape(1, -1) if isinstance(next_states, (np.ndarray, list)) else np.array(
            [next_states]).reshape(1, -1)

        # rewards
        if isinstance(rewards, torch.Tensor):
            rewards = rewards.detach().cpu().numpy()
        rewards = np.array(rewards).reshape(1, -1) if isinstance(rewards, (np.ndarray, int, float)) else np.array(
            [0.0]).reshape(1, -1)

        # terminals
        if isinstance(terminals, torch.Tensor):
            terminals = terminals.detach().cpu().numpy()
        terminals = np.array(terminals).reshape(1, -1) if isinstance(terminals, (np.ndarray, bool)) else np.array(
            [False]).reshape(1, -1)

        # 转Tensor（从CPU numpy转GPU）
        states_tensor = torch.tensor(states, dtype=torch.float32).to(self.device)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        next_states_tensor = torch.tensor(next_states, dtype=torch.float32).to(self.device)
        terminals_tensor = torch.tensor(terminals, dtype=torch.bool).to(self.device)

        # 提取动作
        actions = np.array([d["discrete"] for d in actions_dict_list]).flatten()  # 转为1维 [1]
        actions_tensor = torch.tensor(actions, dtype=torch.long).to(self.device)
        action_parameters = np.array([d["continuous"] for d in actions_dict_list]).reshape(-1, 1)
        action_parameters_tensor = torch.tensor(action_parameters, dtype=torch.float32).to(self.device)

        # 计算梯度（关键：加try-except捕获具体报错行）
        try:
            q_grad = self.calculate_q_grad(states_tensor, actions_tensor, action_parameters_tensor, rewards_tensor,
                                           next_states_tensor, terminals_tensor)
            policy_grad = self.calculate_policy_grad(states_tensor)
        except Exception as e:
            print(f"\n❌ 梯度计算报错：{str(e)}")
            raise e  # 抛出错误，方便定位

        # 处理梯度
        def process_grad(grad_list):
            processed = []
            for grad in grad_list:
                if isinstance(grad, np.ndarray):
                    if grad.ndim == 0:
                        processed.append(grad.reshape(1))
                    elif grad.ndim >= 1:
                        processed.append(grad.flatten()[:1])
                else:
                    processed.append(np.array([0.0]))
            return processed

        q_grad = process_grad(q_grad)
        policy_grad = process_grad(policy_grad)

        return {"q_grad": q_grad, "policy_grad": policy_grad}

    def step(self, state, joint_action, reward, next_state, terminal, time_steps=1):
        """
        处理单步经验（适配Dict格式的joint_action）
        :param joint_action: Dict格式的联合动作 {es_id: {"discrete":..., "continuous":...}}
        """
        # 适配Dict格式：解析joint_action为父类需要的格式
        if isinstance(joint_action, dict):
            # 转换为父类PDQNAgent能处理的格式（保持兼容）
            joint_action_converted = []
            for es_id, action_dict in joint_action.items():
                # 拼接为原代码的数组格式 [sat_id, discrete, continuous...]
                sat_id = getattr(self, "sat_id", 0)  # 取当前智能体的sat_id（根据实际逻辑调整）
                action_arr = [sat_id, action_dict["discrete"]] + list(action_dict["continuous"])
                joint_action_converted.append(action_arr)
            joint_action = joint_action_converted

        # 调用父类step方法
        super().step(state, joint_action, reward, next_state, terminal, time_steps)

    def _optimize_td_loss(self, lambda_s=None, lambda_d=None, lambda_me=None, mixed_q_params=None, lambda_c=None,
                          mixed_policy_params=None):
        """
        子类重写：保持签名与父类一致，内部执行多通道相关逻辑（适配Dict格式）
        冗余参数（lambda_s/lambda_d等）忽略，仅在需要与QMIX对接时启用
        """
        # 1. 父类相同的前置校验
        if self._step < self.batch_size or self._step < self.initial_memory_threshold:
            return

        # 2. 经验回放采样（复用父类逻辑，或子类自定义）
        states, actions, rewards, next_states, terminals = self.replay_memory.sample(
            self.batch_size, random_machine=self.np_random
        )

        # 3. 数据格式转换（适配Dict格式的动作）
        states = torch.from_numpy(states).to(self.device)

        # 适配Dict格式的动作：如果actions是Dict列表，解析为离散/连续动作
        if isinstance(actions[0], dict):
            actions_combined = []
            for action_dict in actions:
                # 拼接为原代码的数组格式 [sat_id, discrete, continuous...]
                sat_id = action_dict.get("sat_id", 0)
                discrete = action_dict["discrete"]
                continuous = action_dict["continuous"]
                if not isinstance(continuous, list):
                    continuous = [continuous]
                actions_combined.append([sat_id, discrete] + continuous)
            actions_combined = np.array(actions_combined)
        else:
            actions_combined = actions

        # 转换为tensor并解析离散/连续动作
        actions_combined = torch.from_numpy(actions_combined).to(self.device)
        actions = actions_combined[:, 1].long()  # 离散动作（edge_select）在第2列（第1列是sat_id）
        action_parameters = actions_combined[:, 2:]  # 连续动作参数（CPU频率）从第3列开始

        rewards = torch.from_numpy(rewards).to(self.device).squeeze()
        next_states = torch.from_numpy(next_states).to(self.device)
        terminals = torch.from_numpy(terminals).to(self.device).squeeze()

        # 4. 子类特有：多通道Q网络梯度计算
        q_grad = self.calculate_q_grad(states, actions, action_parameters, rewards, next_states, terminals)
        policy_grad = self.calculate_policy_grad(states)

        # 5. 参数更新（子类特有逻辑：多通道参数更新）
        # 修复：先将numpy梯度转为GPU tensor，再和param运算
        q_grad_tensors = [self._safe_to_tensor(grad) for grad in q_grad]
        self.update_q_params([
            param - self.learning_rate_actor * grad_tensor
            for param, grad_tensor in zip(self.actor.parameters(), q_grad_tensors)
        ])

        policy_grad_tensors = [self._safe_to_tensor(grad) for grad in policy_grad]
        self.update_policy_params([
            param - self.learning_rate_actor_param * grad_tensor
            for param, grad_tensor in zip(self.actor_param.parameters(), policy_grad_tensors)
        ])

        # 6. 目标网络更新（按文档步骤S7：每N轮更新）
        if self.updates % self.target_update_interval == 0:
            soft_update_target_network(self.actor, self.actor_target, self.tau_actor)
            soft_update_target_network(self.actor_param, self.actor_param_target, self.tau_actor_param)

    def _to_device(self, data: Union[torch.Tensor, np.ndarray, int, float]) -> torch.Tensor:
        """
        统一将数据转为GPU tensor（核心兜底函数）
        处理：numpy数组/CPU tensor/数值 → GPU tensor
        """
        if isinstance(data, np.ndarray):
            # numpy数组 → GPU tensor
            return torch.tensor(data, dtype=torch.float32).to(self.device)
        elif isinstance(data, torch.Tensor):
            # CPU tensor → GPU tensor
            return data.to(self.device)
        elif isinstance(data, (int, float, bool)):
            # 数值 → GPU tensor
            return torch.tensor(data).to(self.device)
        else:
            raise ValueError(f"不支持的数据类型：{type(data)}")

    def update_q_params(self, updated_q_params, mixed_q_params=None, lambda_s=1.0, lambda_d=0.01, lambda_me=0.0):
        """对接QMIX时启用混合参数更新（文档步骤S7）"""
        with torch.no_grad():
            for idx, (param, updated_param) in enumerate(zip(self.actor.parameters(), updated_q_params)):
                if mixed_q_params is not None:
                    # 按文档公式更新：param = lambda_s*(param - lambda_d*grad) + lambda_me*mixed_param
                    param.copy_(lambda_s * (param - lambda_d * updated_param) + lambda_me * mixed_q_params[idx])
                else:
                    param.copy_(updated_param)
        soft_update_target_network(self.actor, self.actor_target, self.tau_actor)

    def update_policy_params(self, updated_policy_params):
        """更新策略网络的参数"""
        with torch.no_grad():
            for param, updated_param in zip(self.actor_param.parameters(), updated_policy_params):
                param.copy_(updated_param)
        soft_update_target_network(self.actor_param, self.actor_param_target, self.tau_actor_param)

    def get_action_parameters(self, state):
        self.actor_param = self.actor_param.to(self.device)

        if isinstance(state, np.ndarray):
            state = torch.tensor(state, dtype=torch.float32).to(self.device)
        elif isinstance(state, torch.Tensor):
            state = state.to(self.device)
        else:
            state = torch.tensor([state], dtype=torch.float32).to(self.device)

        # 3. 确保batch维度存在（保留你的逻辑）
        if len(state.shape) == 1:
            state = state.unsqueeze(0)

        # 4. 评估模式+禁用梯度（保留你的核心逻辑）
        self.actor_param.eval()
        with torch.no_grad():
            # 最终兜底：state和actor_param绝对同设备
            state = state.to(next(self.actor_param.parameters()).device)
            action_parameters = self.actor_param(state)
            # 转CPU numpy仅用于返回，不影响计算
            continuous_action = action_parameters.detach().cpu().numpy()[0]
        self.actor_param.train()

        # 保留你的Dict返回格式
        return {
            "continuous": continuous_action
        }

    def act(self, state):
        """生成动作（保留网络选动作，且杜绝索引2）"""
        if np.random.rand() < self.epsilon:
            # 探索阶段
            discrete_action = np.random.choice([0, 1])

            # 增加探索的多样性
            if hasattr(self, 'continuous_space') and self.continuous_space is not None:
                # 方法1: 完全随机采样
                continuous_action = self.continuous_space.sample()

                # 方法2: 增加扰动（可选）
                if hasattr(self, 'exploration_noise'):
                    noise = np.random.normal(0, self.exploration_noise, continuous_action.shape)
                    continuous_action = np.clip(continuous_action + noise,
                                                self.continuous_space.low,
                                                self.continuous_space.high)
            else:
                continuous_action = np.array([2.0])

            continuous_action = torch.tensor(continuous_action, dtype=torch.float32).to(self.device)
        else:
            # 利用阶段
            if isinstance(state, torch.Tensor):
                state_tensor = state.clone().detach().float().to(self.device).unsqueeze(0)
            else:
                state_tensor = torch.tensor(state, dtype=torch.float32).to(self.device).unsqueeze(0)

            continuous_action = self.get_action_parameters(state)["continuous"]

            # 在利用阶段添加高斯噪声（探索性扰动）
            if hasattr(self, 'exploitation_noise_scale'):
                if isinstance(continuous_action, np.ndarray):
                    noise = np.random.normal(0, self.exploitation_noise_scale, continuous_action.shape)
                    continuous_action = continuous_action + noise
                else:
                    noise = torch.randn_like(continuous_action) * self.exploitation_noise_scale
                    continuous_action = continuous_action + noise
            # 确保是GPU张量（如果是numpy则转换）
            if isinstance(continuous_action, np.ndarray):
                continuous_action = torch.tensor(continuous_action, dtype=torch.float32).to(self.device)
            elif torch.is_tensor(continuous_action) and continuous_action.device != self.device:
                continuous_action = continuous_action.to(self.device)
            continuous_tensor = continuous_action.unsqueeze(0)  # 直接用张量，不用再转
            q_values = self.actor(state_tensor, continuous_tensor)

            if q_values.dim() == 1:
                q_values = q_values.unsqueeze(0)
            discrete_action_idx = torch.argmax(q_values, dim=1)
            discrete_action = discrete_action_idx.item()
            discrete_action = min(discrete_action, 1)
            discrete_action = max(discrete_action, 0)

        if isinstance(continuous_action, torch.Tensor):
            continuous_action = torch.clamp(
                continuous_action,
                float(self.continuous_low[0]),  # Numpy数组→Python浮点数
                float(self.continuous_high[0])
            )
        else:
            continuous_action = np.clip(continuous_action, self.continuous_low, self.continuous_high)
            continuous_action = torch.tensor(continuous_action, dtype=torch.float32).to(self.device)

        if self.epsilon > self.epsilon_final:
            self.epsilon -= self.epsilon_decay

        if isinstance(continuous_action, torch.Tensor):
            continuous_action = continuous_action.detach().cpu().numpy()

        return {
            "discrete": discrete_action,
            "continuous": continuous_action
        }
