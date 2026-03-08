import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import Counter
from torch.autograd import Variable

from agents.agent import Agent

from memory.memory import Memory
from utils import soft_update_target_network, hard_update_target_network
from utils.noise import OrnsteinUhlenbeckActionNoise
from config.system_config import SystemConfig

sys_cfg = SystemConfig()


# 这个类可以充当Q值类，输入层为状态区间加连续动作区间的大小，输出层为离散动作大小
class QActor(nn.Module):

    def __init__(self, state_size, action_size, action_parameter_size, hidden_layers=(100,), action_input_layer=0,
                 output_layer_init_std=None, activation="relu", **kwargs):
        super(QActor, self).__init__()
        self.state_size = state_size
        self.action_size = action_size
        self.action_parameter_size = action_parameter_size
        self.activation = activation

        # create layers
        self.layers = nn.ModuleList()
        inputSize = self.state_size + self.action_parameter_size
        lastHiddenLayerSize = inputSize
        if hidden_layers is not None:
            nh = len(hidden_layers)
            self.layers.append(nn.Linear(inputSize, hidden_layers[0]))
            for i in range(1, nh):
                self.layers.append(nn.Linear(hidden_layers[i - 1], hidden_layers[i]))
            lastHiddenLayerSize = hidden_layers[nh - 1]
        self.layers.append(nn.Linear(lastHiddenLayerSize, self.action_size))
        # 最后一层可以根据标准差初始化权重
        # initialise layer weights
        for i in range(0, len(self.layers) - 1):
            nn.init.kaiming_normal_(self.layers[i].weight, nonlinearity=activation)
            nn.init.zeros_(self.layers[i].bias)
        if output_layer_init_std is not None:
            nn.init.normal_(self.layers[-1].weight, mean=0., std=output_layer_init_std)
        # else:
        #     nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, state, action_parameters):
        print(f"父类QActor.forward被调用！输入形状：state={state.shape}, action_params={action_parameters.shape}")
        """前向传播：适配Dict格式的action_parameters输入"""
        # 适配Dict格式：提取continuous键对应的张量
        if isinstance(action_parameters, dict):
            action_parameters = action_parameters["continuous"]

        # implement forward
        negative_slope = 0.01

        x = torch.cat((state, action_parameters), dim=1)
        num_layers = len(self.layers)
        for i in range(0, num_layers - 1):
            if self.activation == "relu":
                x = F.relu(self.layers[i](x))
            elif self.activation == "leaky_relu":
                x = F.leaky_relu(self.layers[i](x), negative_slope)
            else:
                raise ValueError("Unknown activation function " + str(self.activation))
        Q = self.layers[-1](x)
        return Q


# 用给定的状态生成动作参数，作为策略网络使用
class ParamActor(nn.Module):

    def __init__(self, state_size, action_size, action_parameter_size, hidden_layers, squashing_function=False,
                 output_layer_init_std=None, init_type="kaiming", activation="relu", init_std=None):
        super(ParamActor, self).__init__()

        # 1. 初始化时强制绑定DEVICE（核心！）
        self.DEVICE = sys_cfg.DEVICE
        self.to(self.DEVICE)

        self.state_size = state_size
        self.action_size = action_size
        self.action_parameter_size = action_parameter_size
        self.squashing_function = squashing_function
        self.activation = activation
        if init_type == "normal":
            assert init_std is not None and init_std > 0
        assert self.squashing_function is False  # unsupported, cannot get scaling right yet

        # create layers
        self.layers = nn.ModuleList()
        inputSize = self.state_size
        lastHiddenLayerSize = inputSize
        if hidden_layers is not None:
            nh = len(hidden_layers)
            self.layers.append(nn.Linear(inputSize, hidden_layers[0]))
            for i in range(1, nh):
                self.layers.append(nn.Linear(hidden_layers[i - 1], hidden_layers[i]))
            lastHiddenLayerSize = hidden_layers[nh - 1]
        self.action_parameters_output_layer = nn.Linear(lastHiddenLayerSize, self.action_parameter_size)
        self.action_parameters_passthrough_layer = nn.Linear(self.state_size, self.action_parameter_size)

        # initialise layer weights(权重和偏置)
        # 根据初始化类型选择初始化权重的方式，可以使用Kaiming正态化也可以自定义标差初始化，偏置都设置为0
        for i in range(0, len(self.layers)):
            if init_type == "kaiming":
                nn.init.kaiming_normal_(self.layers[i].weight, nonlinearity=activation)
            elif init_type == "normal":
                nn.init.normal_(self.layers[i].weight, std=init_std)
            else:
                raise ValueError("Unknown init_type " + str(init_type))
            nn.init.zeros_(self.layers[i].bias)
        # 初始化输出层的权重和偏置。如果output_layer_init_std不为None，则使用正态分布初始化权重，否则将权重初始化为0。偏置被初始化为0。
        if output_layer_init_std is not None:
            nn.init.normal_(self.action_parameters_output_layer.weight, std=output_layer_init_std)
        else:
            nn.init.zeros_(self.action_parameters_output_layer.weight)
        nn.init.zeros_(self.action_parameters_output_layer.bias)

        # 初始化直通层的权重和偏置为0
        nn.init.zeros_(self.action_parameters_passthrough_layer.weight)
        nn.init.zeros_(self.action_parameters_passthrough_layer.bias)

        # 设置了直通层的权重和偏置不参与梯度更新，主要目的是为了避免训练过程中的不稳定性
        # fix passthrough layer to avoid instability, rest of network can compensate
        self.action_parameters_passthrough_layer.requires_grad = False
        self.action_parameters_passthrough_layer.weight.requires_grad = False
        self.action_parameters_passthrough_layer.bias.requires_grad = False

    def forward(self, state):
        state = state.to(self.DEVICE)
        x = state
        # 用于leaky ReLU激活函数的负斜率
        negative_slope = 0.01
        num_hidden_layers = len(self.layers)
        # 遍历所有隐藏层，并应用ReLU或Leaky ReLU激活函数。
        for i in range(0, num_hidden_layers):
            if self.activation == "relu":
                x = F.relu(self.layers[i](x))
            elif self.activation == "leaky_relu":
                x = F.leaky_relu(self.layers[i](x), negative_slope)
            else:
                raise ValueError("Unknown activation function " + str(self.activation))
        # 先将隐藏层的输出给输出层得到动作参数，再将直通层的输出（即原始状态）加到动作参数上
        action_params = self.action_parameters_output_layer(x)
        action_params += self.action_parameters_passthrough_layer(state)
        #
        if self.squashing_function:
            # 抛出带上下文的异常，替代assert False
            raise NotImplementedError(
                "squashing_function is not supported yet (cannot get scaling right). "
                "Please set squashing_function=False."
            )
            # 后续代码可保留（作为TODO），但不会触发警告（因为raise会终止执行）
            # action_params = torch.tanh(action_params)  # 建议用torch.tanh替代numpy的tanh
            # action_params = action_params * self.action_param_lim
        return action_params


# 实现一个基于参数化动作的强化学习代理，用于解决具有连续或复杂动作的强化学习类问题
"""
对额外参数的解释
epsilon贪婪策略：这是一种在训练过程中平衡探索和利用的方法。随着训练的进行，epsilon值会从初始值逐渐减小到最终值，使得智能体从完全全随机探索转向基于模型预测的行动。
学习率：这些参数用于实现epsilon（回合）贪婪策略，这是一种在训练过程中平衡探索和利用的方法。随着训练的进行，epsilon值会从初始值逐渐减小到最终值，使得智能体从完全随机探索转向基于模型预测的行动。
优化器：用于更新神经网络权重的优化器。
损失函数：用于计算预测值和目标值之间均方误差的损失函数。损失函数是指导网络权重更新的关键
梯度裁剪：在优化过程中，如果梯度变得过大，可能会导致训练不稳定。梯度裁剪是一种常见的技巧，用于限制梯度的最大值，从而避免这种问题。
重放记忆：有助于打破数据之间的相关性并提高样本效率。
噪声：在某些强化学习算法中，向动作中添加噪声可以增加探索。
"""


class PDQNAgent(Agent):
    """
    DDPG actor-critic agent for parameterised action spaces
    [Hausknecht and Stone 2016]
    全量适配Dict格式：动作输入/输出均改为 {"discrete": 离散动作, "continuous": 连续动作参数, "all_continuous": 全量连续参数}
    """

    NAME = "P-DQN Agent"

    def __init__(self,
                 observation_space,
                 action_space,
                 actor_class=QActor,
                 actor_kwargs=None,
                 actor_param_class=ParamActor,
                 actor_param_kwargs=None,
                 epsilon_initial=1.0,
                 epsilon_final=0.05,
                 epsilon_steps=10000,
                 batch_size=64,
                 gamma=0.99,
                 tau_actor=0.01,  # Polyak averaging factor for copying target weights
                 tau_actor_param=0.001,
                 replay_memory_size=1000000,
                 learning_rate_actor=0.0001,
                 learning_rate_actor_param=0.00001,
                 initial_memory_threshold=0,
                 use_ornstein_noise=False,
                 # if false, uses epsilon-greedy with uniform-random action-parameter exploration
                 loss_func=F.mse_loss,  # F.mse_loss
                 clip_grad=10,
                 inverting_gradients=False,
                 zero_index_gradients=False,
                 indexed=False,
                 weighted=False,
                 average=False,
                 random_weighted=False,
                 device=None,
                 seed=None):
        actor_kwargs = actor_kwargs or {}  # 把None转为空字典
        actor_param_kwargs = actor_param_kwargs or {}  # 把None转为空字典
        # 补充必须的hidden_layers参数（用你测试成功的配置）
        actor_param_kwargs.setdefault("hidden_layers", [128, 64])
        actor_param_kwargs.setdefault("activation", "relu")
        actor_param_kwargs.setdefault("init_type", "kaiming")
        super(PDQNAgent, self).__init__(observation_space, action_space)
        self.device = torch.device(device) if device is not None else sys_cfg.DEVICE

        # 适配Dict类型动作空间（原代码按索引访问spaces[0]，改为按键名访问）
        if isinstance(action_space, dict) or hasattr(action_space, 'spaces') and isinstance(action_space.spaces, dict):
            # Dict动作空间：{"discrete": Discrete(2), "continuous": Box(...)}
            self.discrete_action_space = action_space["discrete"]
            self.continuous_action_space = action_space["continuous"]
            self.num_actions = self.discrete_action_space.n
            # 连续动作参数维度（CPU频率是1维）
            self.action_parameter_sizes = np.array([self.continuous_action_space.shape[0]])
        else:
            # 兼容原有列表式动作空间（保留原逻辑）
            self.num_actions = self.action_space.spaces[0].n
            self.action_parameter_sizes = np.array(
                [self.action_space.spaces[i].shape[0] for i in range(1, self.num_actions + 1)])

        self.action_parameter_size = int(self.action_parameter_sizes.sum())
        self.action_max = torch.from_numpy(np.ones((self.num_actions,))).float().to(device)
        self.action_min = -self.action_max.detach()
        self.action_range = (self.action_max - self.action_min).detach()

        # 适配Dict动作空间的连续参数范围
        if isinstance(action_space, dict) or hasattr(action_space, 'spaces') and isinstance(action_space.spaces, dict):
            self.action_parameter_max_numpy = self.continuous_action_space.high.ravel()
            self.action_parameter_min_numpy = self.continuous_action_space.low.ravel()
        else:
            # 兼容原有列表式动作空间
            print([self.action_space.spaces[i].high for i in range(1, self.num_actions + 1)])
            self.action_parameter_max_numpy = np.concatenate(
                [self.action_space.spaces[i].high for i in range(1, self.num_actions + 1)]).ravel()
            self.action_parameter_min_numpy = np.concatenate(
                [self.action_space.spaces[i].low for i in range(1, self.num_actions + 1)]).ravel()

        self.action_parameter_range_numpy = (self.action_parameter_max_numpy - self.action_parameter_min_numpy)
        self.action_parameter_max = torch.from_numpy(self.action_parameter_max_numpy).float().to(device)
        self.action_parameter_min = torch.from_numpy(self.action_parameter_min_numpy).float().to(device)
        self.action_parameter_range = torch.from_numpy(self.action_parameter_range_numpy).float().to(device)
        self.epsilon = epsilon_initial
        self.epsilon_initial = epsilon_initial
        self.epsilon_final = epsilon_final
        self.epsilon_steps = epsilon_steps
        self.indexed = indexed
        self.weighted = weighted
        self.average = average
        self.random_weighted = random_weighted
        assert (weighted ^ average ^ random_weighted) or not (weighted or average or random_weighted)

        self.action_parameter_offsets = self.action_parameter_sizes.cumsum()
        self.action_parameter_offsets = np.insert(self.action_parameter_offsets, 0, 0)

        self.batch_size = batch_size
        self.gamma = gamma
        self.replay_memory_size = replay_memory_size
        self.initial_memory_threshold = initial_memory_threshold
        self.learning_rate_actor = learning_rate_actor
        self.learning_rate_actor_param = learning_rate_actor_param
        self.inverting_gradients = inverting_gradients
        self.tau_actor = tau_actor
        self.tau_actor_param = tau_actor_param
        self._step = 0
        self._episode = 0
        self.updates = 0
        self.clip_grad = clip_grad
        self.zero_index_gradients = zero_index_gradients

        self.np_random = None
        self.seed = seed
        self._seed(seed)

        self.use_ornstein_noise = use_ornstein_noise
        self.noise = OrnsteinUhlenbeckActionNoise(self.action_parameter_size, random_machine=self.np_random, mu=0.,
                                                  theta=0.15, sigma=0.0001)  # , theta=0.01, sigma=0.01)

        print(self.num_actions + self.action_parameter_size)
        self.replay_memory = Memory(replay_memory_size, observation_space.shape, (1 + self.action_parameter_size,),
                                    next_actions=False)
        self.actor = actor_class(self.observation_space.shape[0], self.num_actions, self.action_parameter_size,
                                 **actor_kwargs).to(self.device)
        self.actor_target = actor_class(self.observation_space.shape[0], self.num_actions, self.action_parameter_size,
                                        **actor_kwargs).to(self.device)
        hard_update_target_network(self.actor, self.actor_target)
        self.actor_target.eval()

        self.actor_param = actor_param_class(self.observation_space.shape[0], self.num_actions,
                                             self.action_parameter_size, **actor_param_kwargs).to(self.device)
        self.actor_param_target = actor_param_class(self.observation_space.shape[0], self.num_actions,
                                                    self.action_parameter_size, **actor_param_kwargs).to(self.device)
        hard_update_target_network(self.actor_param, self.actor_param_target)
        self.actor_param_target.eval()

        self.loss_func = loss_func  # l1_smooth_loss performs better but original paper used MSE

        self.actor_optimiser = optim.Adam(self.actor.parameters(),
                                          lr=self.learning_rate_actor)  # , betas=(0.95, 0.999))
        self.actor_param_optimiser = optim.Adam(self.actor_param.parameters(),
                                                lr=self.learning_rate_actor_param)  # , betas=(0.95, 0.999)) #, weight_decay=critic_l2_reg)
        # 新增：文档约束G3（单个ES最大孪生体数量）
        self.max_dt_per_es = sys_cfg.MAX_DT_CAPACITY_PER_ES
        # 新增：文档约束G4（CPU频率范围）
        self.cpu_freq_min = sys_cfg.MIN_CPU_FREQ_PER_DT
        self.cpu_freq_max = sys_cfg.MAX_CPU_FREQ_PER_DT
        # 新增：记录当前ES的孪生体数量（需外部传入或从环境获取）
        self.current_dt_count = 0

    def __str__(self):
        desc = super().__str__() + "\n"
        desc += "Actor Network {}\n".format(self.actor) + \
                "Param Network {}\n".format(self.actor_param) + \
                "Actor Alpha: {}\n".format(self.learning_rate_actor) + \
                "Actor Param Alpha: {}\n".format(self.learning_rate_actor_param) + \
                "Gamma: {}\n".format(self.gamma) + \
                "Tau (actor): {}\n".format(self.tau_actor) + \
                "Tau (actor-params): {}\n".format(self.tau_actor_param) + \
                "Inverting Gradients: {}\n".format(self.inverting_gradients) + \
                "Replay Memory: {}\n".format(self.replay_memory_size) + \
                "Batch Size: {}\n".format(self.batch_size) + \
                "Initial memory: {}\n".format(self.initial_memory_threshold) + \
                "epsilon_initial: {}\n".format(self.epsilon_initial) + \
                "epsilon_final: {}\n".format(self.epsilon_final) + \
                "epsilon_steps: {}\n".format(self.epsilon_steps) + \
                "Clip Grad: {}\n".format(self.clip_grad) + \
                "Ornstein Noise?: {}\n".format(self.use_ornstein_noise) + \
                "Zero Index Grads?: {}\n".format(self.zero_index_gradients) + \
                "Seed: {}\n".format(self.seed)
        return desc

    def set_action_parameter_passthrough_weights(self, initial_weights, initial_bias=None):
        passthrough_layer = self.actor_param.action_parameters_passthrough_layer
        print(initial_weights.shape)
        print(passthrough_layer.weight.data.size())  # 分别打印出传入的初始权重和层的当前权重的形状
        assert initial_weights.shape == passthrough_layer.weight.data.size()  # 断言传入的初始权重形状必须与层的权重形状相同，以确保权重可以正确地被初始化。
        passthrough_layer.weight.data = torch.Tensor(initial_weights).float().to(self.device)  # 将传入的权重初始化为赋给层的权重
        if initial_bias is not None:  # 初始化偏置
            print(initial_bias.shape)
            print(passthrough_layer.bias.data.size())
            assert initial_bias.shape == passthrough_layer.bias.data.size()
            passthrough_layer.bias.data = torch.Tensor(initial_bias).float().to(self.device)
        passthrough_layer.requires_grad = False  # 禁用了梯度计算
        passthrough_layer.weight.requires_grad = False  # 禁用了层的权重和偏置的梯度计算。
        passthrough_layer.bias.requires_grad = False  # 禁用了层的权重和偏置的梯度计算。
        hard_update_target_network(self.actor_param,
                                   self.actor_param_target)  # 码执行了一个硬更新操作，将 actor_param 网络的参数复制到 actor_param_target 网络中。

    """
    种子是一个数字，当你用它来初始化随机数生成器时，该生成器会输出一系列可以预测的随机数。
    这意味着，如果你每次都使用同一个种子来初始化随机数生成器，那么每次生成的随机数序列将会是相同的。
    """

    def _seed(self, seed=None):
        """
        NOTE: this will not reset the randomly initialised weights; use the seed parameter in the constructor instead.

        :param seed:
        :return:
        """
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        self.np_random = np.random.RandomState(seed=seed)
        if seed is not None:
            torch.manual_seed(seed)

    # （可能需要在qmix文件内写相关方法）
    def _ornstein_uhlenbeck_noise(self, all_action_parameters):
        """ Continuous action exploration using an Ornstein–Uhlenbeck process. """
        return all_action_parameters.data.numpy() + (self.noise.sample() * self.action_parameter_range_numpy)

    # 开始回合
    def start_episode(self):
        pass

    # 回合被结束时候调用
    def end_episode(self):
        self._episode += 1  # 计数器，用来追踪智能体已经经历了多少个完整的回合

        ep = self._episode
        # 在强化学习的训练过程中，通常希望智能体在开始时进行更多的探索，而在训练后期则更多地利用其学到的策略。
        if ep < self.epsilon_steps:  # 如果当前回合数数量少于预设的定值
            self.epsilon = self.epsilon_initial - (self.epsilon_initial - self.epsilon_final) * (
                    ep / self.epsilon_steps)
        else:
            self.epsilon = self.epsilon_final

    def act(self, state):
        """
        根据当前状态选择动作（全量改为Dict格式输出）
        :param state: 智能体状态（numpy数组）
        :return: Dict格式动作 {
            "discrete": 离散动作（0/1）,
            "continuous": 当前动作对应的连续参数,
            "all_continuous": 全量连续参数（所有动作的参数）
        }
        """
        # PyTorch 默认也会跟踪计算图中的所有操作，以便于后续可能的梯度计算。而我们目前不需要梯度信息
        with torch.no_grad():  # 禁用梯度计算，因为我们在这里只进行推断，不需要计算梯度。
            if isinstance(state, torch.Tensor):
                state = state.detach().to(self.device).float()
            elif isinstance(state, np.ndarray):
                state = torch.from_numpy(state).to(self.device).float()
            else:
                state = torch.tensor(state, dtype=torch.float32, device=self.device)
            all_action_parameters = self.actor_param.forward(state)  # 使用 actor_param 网络前向传播状态，以获取所有动作的参数

            # Hausknecht and Stone [2016] use epsilon greedy actions with uniform random action-parameter exploration
            rnd = self.np_random.uniform()  # 生成一个 0 到 1 之间的随机数，用于决定是探索还是利用。
            if rnd < self.epsilon:  # 如果随机数小于 epsilon，执行探索。
                discrete_action = self.np_random.choice(self.num_actions)  # 从所有可能动作中随机选择一个动作
                if not self.use_ornstein_noise:
                    all_action_parameters = torch.from_numpy(np.random.uniform(self.action_parameter_min_numpy,
                                                                               self.action_parameter_max_numpy))
                    # 如果没有使用 Ornstein-Uhlenbeck 噪声，则生成新的随机数作为连续动作。
            else:
                # select maximum action选择具有最大最大Q值的动作
                Q_a = self.actor.forward(state.unsqueeze(0), all_action_parameters.unsqueeze(0))
                Q_a = Q_a.detach().cpu().data.numpy()
                discrete_action = np.argmax(Q_a)  # ：使用NumPy的argmax函数找到Q值数组中最大值的索引，这个索引对应于最佳动作。

            # add noise only to parameters of chosen action
            all_action_parameters_np = all_action_parameters.cpu().data.numpy()
            offset = np.array([self.action_parameter_sizes[i] for i in range(discrete_action)],
                              dtype=int).sum()  # 偏移量在处理动作参数数组时用于确定特定动作参数的起始位置
            if self.use_ornstein_noise and self.noise is not None:
                all_action_parameters_np[
                offset:offset + self.action_parameter_sizes[discrete_action]] += self.noise.sample()[
                                                                                 offset:offset +
                                                                                        self.action_parameter_sizes[
                                                                                            discrete_action]]
            continuous_action = all_action_parameters_np[offset:offset + self.action_parameter_sizes[discrete_action]]

            # 新增：CPU频率裁剪到文档要求范围（约束G4）
            continuous_action = np.clip(continuous_action, self.cpu_freq_min, self.cpu_freq_max)
            # 新增：若选择孪生体训练（discrete_action=1），校验孪生体数量约束（G3）
            if discrete_action == 1 and self.current_dt_count >= self.max_dt_per_es:
                # 违反约束时强制切换为本地训练
                discrete_action = 0
                continuous_action = np.array([])  # 本地训练无需CPU频率参数

        # 返回Dict格式动作（核心修改）
        return {
            "discrete": discrete_action,
            "continuous": continuous_action,
            "all_continuous": all_action_parameters_np
        }

    def _zero_index_gradients(self, grad, batch_action_indices, inplace=True):
        assert grad.shape[0] == batch_action_indices.shape[0]  # 批量动作的索引数量等价于梯度一维的数量
        grad = grad.cpu()

        if not inplace:  # 判断是否保留原始梯度数据，如果需要则复制一份新的张量进行修改
            grad = grad.clone()
        with torch.no_grad():
            ind = torch.zeros(self.action_parameter_size, dtype=torch.long)
            for a in range(self.num_actions):
                ind[self.action_parameter_offsets[a]:self.action_parameter_offsets[a + 1]] = a
            # ind_tile = np.tile(ind, (self.batch_size, 1))
            ind_tile = ind.repeat(self.batch_size, 1).to(self.device)
            actual_index = ind_tile != batch_action_indices[:, np.newaxis]
            grad[actual_index] = 0.
        return grad

    def _invert_gradients(self, grad, vals, grad_type, inplace=True):
        # 5x faster on CPU (for Soccer, slightly slower for Goal, Platform?)
        if grad_type == "actions":
            max_p = self.action_max
            min_p = self.action_min
            rnge = self.action_range
        elif grad_type == "action_parameters":
            max_p = self.action_parameter_max
            min_p = self.action_parameter_min
            rnge = self.action_parameter_range
        else:
            raise ValueError("Unhandled grad_type: '" + str(grad_type) + "'")

        max_p = max_p.cpu()
        min_p = min_p.cpu()
        rnge = rnge.cpu()
        grad = grad.cpu()
        vals = vals.cpu()

        assert grad.shape == vals.shape

        if not inplace:
            grad = grad.clone()
        with torch.no_grad():
            # index = grad < 0  # actually > but Adam minimises, so reversed (could also double negate the grad)
            index = grad > 0
            grad[index] *= (index.float() * (max_p - vals) / rnge)[index]
            grad[~index] *= ((~index).float() * (vals - min_p) / rnge)[~index]

        return grad

    def step(self, state, joint_action, reward, next_state, terminal, time_steps=1):
        """
        处理单步经验（全量适配Dict格式）
        :param joint_action: Dict格式动作，支持两种输入：
            1. 环境输出格式：{"es_id": xxx, "sat_actions": [{"sat_id": xxx, "edge_select": xxx, "cpu_freq": xxx}, ...]}
            2. 智能体输出格式：{"discrete": xxx, "continuous": xxx, "all_continuous": xxx}
        """
        self._step += 1

        # 适配环境输出的joint_action格式
        if "es_id" in joint_action and "sat_actions" in joint_action:
            es_id = joint_action["es_id"]
            sat_actions = joint_action["sat_actions"]
            for sat_action in sat_actions:
                sat_id = sat_action["sat_id"]
                discrete_action = sat_action["edge_select"]
                continuous_action = sat_action["cpu_freq"] if discrete_action == 1 else np.array([])
                # 拼接为经验存储格式：[sat_id, discrete_action, 连续动作参数]
                action_combined = np.hstack(([sat_id, discrete_action], continuous_action)).ravel()
                self._add_sample(state, action_combined, reward, next_state, terminal=terminal)

        # 适配智能体输出的Dict格式动作
        elif "discrete" in joint_action and "continuous" in joint_action:
            # 补充sat_id（默认0，可外部指定）
            sat_id = getattr(self, "sat_id", 0)
            discrete_action = joint_action["discrete"]
            continuous_action = joint_action["continuous"]
            # 拼接为经验存储格式
            action_combined = np.hstack(([sat_id, discrete_action], continuous_action)).ravel()
            self._add_sample(state, action_combined, reward, next_state, terminal=terminal)

        # 兼容原始数组格式（兜底）
        else:
            self._add_sample(state, joint_action, reward, next_state, terminal=terminal)

        if self._step >= self.batch_size and self._step >= self.initial_memory_threshold:
            self._optimize_td_loss(None, None, None, None, None, None)  # 传入默认None，兼容原签名
            self.updates += 1

    def _add_sample(self, state, action, reward, next_state, terminal):
        """添加经验到回放记忆（兼容Dict/数组格式的action）"""
        # 适配Dict格式的action
        if isinstance(action, dict):
            sat_id = getattr(self, "sat_id", 0)
            discrete_action = action["discrete"]
            continuous_action = action["continuous"]
            action = np.hstack(([sat_id, discrete_action], continuous_action)).ravel()

        assert len(action) >= 2  # 至少包含sat_id和discrete_action
        self.replay_memory.append(state, action, reward, next_state, terminal=terminal)

    def _optimize_td_loss(self, lambda_s=None, lambda_d=None, lambda_me=None, mixed_q_params=None, lambda_c=None,
                          mixed_policy_params=None):
        """优化TD损失（内部适配Dict格式的经验）"""
        if self._step < self.batch_size or self._step < self.initial_memory_threshold:
            return
        # Sample a batch from replay memory
        states, actions, rewards, next_states, terminals = self.replay_memory.sample(self.batch_size,
                                                                                     random_machine=self.np_random)

        # 适配Dict格式的actions
        if isinstance(actions[0], dict):
            actions_combined = []
            for action_dict in actions:
                sat_id = action_dict.get("sat_id", 0)
                discrete = action_dict["discrete"]
                continuous = action_dict["continuous"]
                if not isinstance(continuous, list):
                    continuous = continuous.tolist() if hasattr(continuous, "tolist") else [continuous]
                actions_combined.append([sat_id, discrete] + continuous)
            actions_combined = np.array(actions_combined)
        else:
            actions_combined = actions

        # 数据转换（核心逻辑不变）
        states = torch.from_numpy(states).to(self.device)
        actions_combined = torch.from_numpy(actions_combined).to(
            self.device)  # make sure to separate actions and parameters
        actions = actions_combined[:, 1].long()  # 修正：原代码取[:,0]是sat_id，离散动作在[:,1]
        action_parameters = actions_combined[:, 2:]

        # 适配Dict格式的action_parameters（兜底）
        if isinstance(action_parameters, dict):
            action_parameters = action_parameters["continuous"]

        rewards = torch.from_numpy(rewards).to(self.device).squeeze()
        next_states = torch.from_numpy(next_states).to(self.device)
        terminals = torch.from_numpy(terminals).to(self.device).squeeze()

        # ---------------------- optimize Q-network ----------------------
        with torch.no_grad():
            pred_next_action_parameters = self.actor_param_target.forward(next_states)
            pred_Q_a = self.actor_target(next_states, pred_next_action_parameters)
            Qprime = torch.max(pred_Q_a, 1, keepdim=True)[0].squeeze()

            # Compute the TD error
            target = rewards + (1 - terminals) * self.gamma * Qprime

        # Compute current Q-values using policy network
        q_values = self.actor(states, action_parameters)
        y_predicted = q_values.gather(1, actions.view(-1, 1)).squeeze()
        y_expected = target
        loss_Q = self.loss_func(y_predicted, y_expected)

        self.actor_optimiser.zero_grad()
        loss_Q.backward()
        if self.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.clip_grad)
        self.actor_optimiser.step()

        # ---------------------- optimize actor ----------------------
        with torch.no_grad():
            action_params = self.actor_param(states)
        action_params.requires_grad = True
        assert (self.weighted ^ self.average ^ self.random_weighted) or \
               not (self.weighted or self.average or self.random_weighted)
        Q = self.actor(states, action_params)
        Q_val = Q
        if self.weighted:
            # approximate categorical probability density (i.e. counting)
            counts = Counter(actions.cpu().numpy())
            weights = torch.from_numpy(
                np.array([counts[a] / actions.shape[0] for a in range(self.num_actions)])).float().to(self.device)
            Q_val = weights * Q
        elif self.average:
            Q_val = Q / self.num_actions
        elif self.random_weighted:
            weights = np.random.uniform(0, 1., self.num_actions)
            weights /= np.linalg.norm(weights)
            weights = torch.from_numpy(weights).float().to(self.device)
            Q_val = weights * Q
        if self.indexed:
            Q_indexed = Q_val.gather(1, actions.unsqueeze(1))
            Q_loss = torch.mean(Q_indexed)
        else:
            Q_loss = torch.mean(torch.sum(Q_val, 1))
        self.actor.zero_grad()
        Q_loss.backward()
        from copy import deepcopy
        delta_a = deepcopy(action_params.grad.data)
        # step 2
        action_params = self.actor_param(Variable(states))
        delta_a[:] = self._invert_gradients(delta_a, action_params, grad_type="action_parameters", inplace=True)
        if self.zero_index_gradients:
            delta_a[:] = self._zero_index_gradients(delta_a, batch_action_indices=actions, inplace=True)

        out = -torch.mul(delta_a, action_params)
        self.actor_param.zero_grad()
        out.backward(torch.ones(out.shape).to(self.device))
        if self.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(self.actor_param.parameters(), self.clip_grad)

        self.actor_param_optimiser.step()

        soft_update_target_network(self.actor, self.actor_target, self.tau_actor)
        soft_update_target_network(self.actor_param, self.actor_param_target, self.tau_actor_param)

    def save_models(self, prefix):
        """
        saves the target actor and critic models
        :param prefix: the count of episodes iterated
        :return:
        """
        torch.save(self.actor.state_dict(), prefix + '_actor.pt')
        torch.save(self.actor_param.state_dict(), prefix + '_actor_param.pt')
        print('Models saved successfully')

    def load_models(self, prefix):
        """
        loads the target actor and critic models, and copies them onto actor and critic models
        :param prefix: the count of episodes iterated (used to find the file name)
        :return:
        """
        # also try load on CPU if no GPU available?
        self.actor.load_state_dict(torch.load(prefix + '_actor.pt', map_location=self.device))
        self.actor_param.load_state_dict(torch.load(prefix + '_actor_param.pt', map_location=self.device))
        print('Models loaded successfully')
