import random

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Any

from config.system_config import SystemConfig
import itertools

sys_cfg = SystemConfig()


class QMIXConfig:
    """QMIX算法专属配置（对接文档步骤S7）"""
    # 目标网络更新参数（核心：添加TAU）
    TAU: float = 0.01  # 软更新系数（关键！解决报错）
    MIX_NET_HIDDEN = [128, 64]
    LR_MIX = 1e-3
    GAMMA = 0.99
    BETA = 1e-3
    BATCH_SIZE = 64
    TARGET_UPDATE_INTERVAL = 10
    DEVICE = sys_cfg.DEVICE


class QMIXFusionNetwork(nn.Module):

    def __init__(self, num_agents, global_state_dim, config, hidden_dim=64):
        super(QMIXFusionNetwork, self).__init__()
        self.num_agents = num_agents
        self.global_state_dim = global_state_dim
        self.config = config
        self.hidden_dim = hidden_dim

        # 核心修正：input_dim = 智能体Q值维度 + 全局状态维度
        # 智能体Q值维度 = num_agents（每个智能体1个Q值）
        self.agent_q_dim = self.num_agents
        self.input_dim = self.agent_q_dim + self.global_state_dim  # 关键修正
        print(
            f"融合网络初始化：input_dim={self.input_dim}, num_agents={num_agents}, global_state_dim={global_state_dim}")

        # 重新定义全连接层（匹配新的input_dim）
        self.fc1 = nn.Linear(in_features=self.input_dim, out_features=self.hidden_dim)
        self.fc2 = nn.Linear(in_features=self.hidden_dim, out_features=self.hidden_dim)
        self.fc3 = nn.Linear(in_features=self.hidden_dim, out_features=1)
        self.relu = nn.ReLU()

    def forward(self, agent_q_values, global_states):
        """
        QMIX核心融合逻辑：拼接智能体Q值和全局状态
        :param agent_q_values: 智能体本地Q值，shape=[batch_size, num_agents]
        :param global_states: 全局状态，shape=[batch_size, global_state_dim]
        :return: 全局Q值，shape=[batch_size, 1]
        """
        agent_q_values = agent_q_values.float()  # Double→Float
        global_states = global_states.float()  # Double→Float
        # 1. 维度校验与调整（确保batch维度一致）
        batch_size = agent_q_values.shape[0]
        # 确保agent_q_values是2维：[batch_size, num_agents]
        if len(agent_q_values.shape) == 1:
            agent_q_values = agent_q_values.unsqueeze(0)
        # 确保global_states是2维：[batch_size, global_state_dim]
        if len(global_states.shape) == 1:
            global_states = global_states.unsqueeze(0)
        # 裁剪/扩展维度到匹配（防止维度不匹配）
        agent_q_values = agent_q_values[:, :self.num_agents]  # 只取前num_agents列
        global_states = global_states[:, :self.global_state_dim]  # 只取前global_state_dim列

        # 2. 拼接智能体Q值和全局状态（QMIX核心操作）
        input_tensor = torch.cat([agent_q_values, global_states], dim=1)  # [batch_size, num_agents + global_state_dim]

        # 3. 最后校验输入维度
        if input_tensor.shape[1] != self.input_dim:
            raise ValueError(f"输入维度不匹配！期望{self.input_dim}，实际{input_tensor.shape[1]}")

        # 4. 前向传播
        x = self.relu(self.fc1(input_tensor))
        x = self.relu(self.fc2(x))
        global_q = self.fc3(x)
        return global_q


class QMIX:
    """文档步骤S7：QMIX多智能体融合框架（适配Dict动作格式）"""

    def __init__(self, global_state_dim: int, agents: List, config: QMIXConfig = QMIXConfig()):
        self.global_state_dim = global_state_dim
        self.agents = agents
        self.num_agents = len(agents)
        self.config = config

        self.fusion_net = QMIXFusionNetwork(
            self.num_agents, global_state_dim, config
        ).to(config.DEVICE)
        self.target_fusion_net = QMIXFusionNetwork(
            self.num_agents, global_state_dim, config
        ).to(config.DEVICE)

        self._hard_update_target_network()
        self.target_fusion_net.eval()

        self.optimizer = optim.Adam(self.fusion_net.parameters(), lr=config.LR_MIX)
        self.replay_buffer = []
        self.buffer_capacity = 10000
        self.update_count = 0
        # 定义类型注解，让静态检查工具识别
        self.device: torch.device
        self.device = config.DEVICE

    def _hard_update_target_network(self):
        for target_param, param in zip(self.target_fusion_net.parameters(), self.fusion_net.parameters()):
            target_param.data.copy_(param.data)

    def _soft_update_target_network(self):
        """软更新目标网络（原生方式）"""
        tau = self.config.TAU
        for target_param, param in zip(self.target_fusion_net.parameters(), self.fusion_net.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    def store_experience(self, experience: Dict):
        """优化：统一存储为NUMPY（不是Tensor），彻底杜绝GPU tensor问题"""
        if isinstance(experience["agent_grads"], list) and len(experience["agent_grads"]) > 0:
            experience["agent_grads"] = list(itertools.chain.from_iterable(
                [x] if isinstance(x, dict) else x for x in experience["agent_grads"]
            ))

        # 处理基础数据（统一转为2维NUMPY，不是Tensor！）
        def process_to_2d_np(data):
            if torch.is_tensor(data):
                data = data.detach().cpu().numpy()  # GPU→CPU→NUMPY
            data = np.array(data)
            return data.reshape(1, -1) if data.ndim < 2 else data

        # ========== 核心修复：只存NUMPY，不存GPU Tensor ==========
        experience["global_state"] = process_to_2d_np(experience["global_state"])  # 直接存NUMPY
        experience["next_global_state"] = process_to_2d_np(experience["next_global_state"])
        experience["local_q_values"] = process_to_2d_np(experience["local_q_values"])
        experience["reward"] = np.array([[experience["reward"]]], dtype=np.float32)  # NUMPY
        experience["terminal"] = np.array([[experience["terminal"]]], dtype=np.float32)  # NUMPY

        # 处理joint_action的维度（保留你的逻辑）
        if "joint_action" in experience:
            joint_action = experience["joint_action"]
            if isinstance(joint_action, list):
                for i, action in enumerate(joint_action):
                    if isinstance(action, dict):
                        for k, v in action.items():
                            if torch.is_tensor(v):
                                joint_action[i][k] = v.detach().cpu().numpy()
            experience["joint_action"] = joint_action

        # 存储到缓冲区（此时所有数据都是CPU NUMPY）
        if len(self.replay_buffer) >= self.buffer_capacity:
            self.replay_buffer.pop(0)
        self.replay_buffer.append(experience)

    def sample_batch(self) -> Dict[str, torch.Tensor]:
        """采样批量数据（从numpy转GPU tensor）- 适配local_q_values键名"""
        batch_size = min(self.config.BATCH_SIZE, len(self.replay_buffer))
        batch_data = random.sample(self.replay_buffer, batch_size)

        # 初始化批量数据（收集numpy）
        global_states = []
        next_global_states = []
        local_q_values = []
        next_local_q_values = []  # 新增：存储下一个时刻的local_q_values
        rewards = []
        terminals = []

        for data in batch_data:
            global_states.append(data["global_state"])
            next_global_states.append(data["next_global_state"])
            local_q_values.append(data["local_q_values"])

            if "next_local_q_values" not in data:
                raise KeyError("Replay experience is missing 'next_local_q_values'.")
            next_local_q = data["next_local_q_values"]
            next_local_q_values.append(next_local_q)

            rewards.append(data["reward"])
            terminals.append(data["terminal"])

        # 转GPU Tensor（所有键名和train_step完全匹配）
        batch = {
            "global_states": torch.tensor(np.concatenate(global_states), dtype=torch.float32).to(self.config.DEVICE),
            "next_global_states": torch.tensor(np.concatenate(next_global_states), dtype=torch.float32).to(
                self.config.DEVICE),
            "local_q_values": torch.tensor(np.concatenate(local_q_values), dtype=torch.float32).to(self.config.DEVICE),
            "rewards": torch.tensor(np.concatenate(rewards), dtype=torch.float32).to(self.config.DEVICE),
            "dones": torch.tensor(np.concatenate(terminals), dtype=torch.float32).to(self.config.DEVICE),
            "next_local_q_values": torch.tensor(np.concatenate(next_local_q_values), dtype=torch.float32).to(
                self.config.DEVICE)
        }

        return batch

    def compute_local_q_values(self, global_state: torch.Tensor) -> torch.Tensor:
        """核心修改：适配Dict格式的agent.act()返回值"""
        if len(global_state.shape) == 1:
            global_state = global_state.unsqueeze(0)
        batch_size = global_state.shape[0]

        local_q_values = torch.zeros((batch_size, self.num_agents), dtype=torch.float32).to(self.config.DEVICE)

        for agent_idx in range(self.num_agents):
            agent = self.agents[agent_idx]
            for b_idx in range(batch_size):
                single_state = global_state[b_idx].cpu().numpy()
                # 适配Dict格式：act()返回{"discrete":..., "continuous":...}
                action_dict = agent.act(single_state)
                local_q = agent.get_local_q_value(single_state, action_dict)
                local_q_values[b_idx, agent_idx] = local_q

        return local_q_values

    def compute_global_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        最终稳定版：修复所有语法坑，保留核心逻辑（无需修改）
        """
        # 1. 提取数据+基础校验
        global_states = batch["global_states"]
        local_q_values = batch["local_q_values"]  # 暂时关闭梯度（模拟数据无需求二阶导）
        rewards = batch["rewards"].unsqueeze(1)
        next_global_states = batch["next_global_states"]
        terminals = batch["terminals"].unsqueeze(1)

        batch_size = global_states.shape[0]
        # 维度校验（保留核心）
        assert local_q_values.shape[1] == self.num_agents, f"智能体维度错：{local_q_values.shape[1]}≠{self.num_agents}"
        assert global_states.shape[0] == local_q_values.shape[0], f"批量维度错"
        assert global_states.shape[
                   1] == self.global_state_dim, f"全局状态维度错：{global_states.shape[1]}≠{self.global_state_dim}"

        # 2. 张量拼接（clone避免隐式修改）
        global_state_repeat = global_states.unsqueeze(1).repeat(1, self.num_agents, 1).clone()
        local_q_unsqueeze = local_q_values.unsqueeze(-1).clone()
        input_tensor = torch.cat([global_state_repeat, local_q_unsqueeze], dim=-1).clone()
        input_tensor = input_tensor.view(batch_size, -1)

        # 3. 强制维度对齐
        expected_input_dim = self.num_agents * (self.global_state_dim + 1)
        if input_tensor.shape[1] != expected_input_dim:
            if input_tensor.shape[1] < expected_input_dim:
                padding = torch.zeros((batch_size, expected_input_dim - input_tensor.shape[1]),
                                      device=input_tensor.device)
                input_tensor = torch.cat([input_tensor, padding], dim=1)
            else:
                input_tensor = input_tensor[:, :expected_input_dim]

        # 4. 计算当前Q值
        current_global_q = self.fusion_net(input_tensor)

        # 5. 计算目标Q值
        with torch.no_grad():
            next_local_q_values = self.compute_local_q_values(next_global_states)
            next_global_state_repeat = next_global_states.unsqueeze(1).repeat(1, self.num_agents, 1).clone()
            next_local_q_unsqueeze = next_local_q_values.unsqueeze(-1).clone()
            next_input_tensor = torch.cat([next_global_state_repeat, next_local_q_unsqueeze], dim=-1).clone()
            next_input_tensor = next_input_tensor.view(batch_size, -1)

            if next_input_tensor.shape[1] != expected_input_dim:
                if next_input_tensor.shape[1] < expected_input_dim:
                    padding = torch.zeros((batch_size, expected_input_dim - next_input_tensor.shape[1]),
                                          device=next_input_tensor.device)
                    next_input_tensor = torch.cat([next_input_tensor, padding], dim=1)
                else:
                    next_input_tensor = next_input_tensor[:, :expected_input_dim]

            next_target_global_q = self.target_fusion_net(next_input_tensor)
            target_global_q = rewards + (1 - terminals) * self.config.GAMMA * next_target_global_q

        # 6. Q值损失（核心）
        l_q = nn.MSELoss()(current_global_q, target_global_q)

        # ---- 真实环境/正式模拟下开启：二阶偏导数惩罚 ----
        try:
            # 1. 强制开启local_q_values的梯度追踪（关键！）
            local_q_values.requires_grad_(True)

            # 2. 重新计算current_global_q（确保和local_q_values的计算图关联）
            # 重新拼接输入张量
            global_state_repeat = global_states.unsqueeze(1).repeat(1, self.num_agents, 1).clone()
            local_q_unsqueeze = local_q_values.unsqueeze(-1).clone()
            input_tensor = torch.cat([global_state_repeat, local_q_unsqueeze], dim=-1).clone()
            input_tensor = input_tensor.view(batch_size, -1)
            # 重新计算current_global_q，建立计算图关联
            current_global_q = self.fusion_net(input_tensor)

            l_penalty = 0.0
            for i in range(self.num_agents):
                for j in range(i + 1, self.num_agents):
                    # 3. 一阶偏导数：∂Q_global / ∂Q_i
                    grad1 = torch.autograd.grad(
                        current_global_q.sum(),  # 求和为标量，满足求导要求
                        local_q_values[:, i],
                        create_graph=True,  # 保留计算图用于二阶导
                        retain_graph=True,  # 不销毁计算图
                        allow_unused=True  # 允许未使用的张量，避免崩溃
                    )[0]

                    if grad1 is not None and torch.numel(grad1) > 0:  # 校验梯度非空
                        # 4. 二阶偏导数：∂²Q_global / ∂Q_i∂Q_j
                        grad2 = torch.autograd.grad(
                            grad1.sum(),
                            local_q_values[:, j],
                            create_graph=True,
                            allow_unused=True
                        )[0]

                        if grad2 is not None and torch.numel(grad2) > 0:
                            l_penalty += torch.sum(grad2 ** 2)

            # 5. 转换为tensor并移到对应设备
            l_penalty = torch.tensor(l_penalty, dtype=torch.float32, device=self.config.DEVICE)

        except Exception as e:
            print(f"[警告] 二阶偏导数计算失败：{str(e)[:100]}，惩罚项设为0")  # 截断过长报错信息
            l_penalty = torch.tensor(0.0, dtype=torch.float32, device=self.config.DEVICE)

        # 8. 总损失（确保所有项都是tensor）
        if isinstance(l_penalty, float):
            l_penalty = torch.tensor(l_penalty, dtype=torch.float32, device=self.config.DEVICE)
        total_loss = l_q + self.config.BETA * l_penalty

        # 9. 打印损失（修复.item()报错：先判断类型）
        l_q_val = l_q.item() if isinstance(l_q, torch.Tensor) else l_q
        l_penalty_val = l_penalty.item() if isinstance(l_penalty, torch.Tensor) else l_penalty
        total_loss_val = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        print(f"[Loss分解] L_q={l_q_val:.4f}, L_penalty={l_penalty_val:.4f}, 总损失={total_loss_val:.4f}")

        return total_loss

    def aggregate_gradients(self, agent_grads_list: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        聚合智能体梯度到融合网络（终极修复：直接返回GPU tensor，杜绝numpy）
        :param agent_grads_list: 智能体梯度列表（每个元素是字典）
        :return: 聚合后的梯度字典（key=参数名, value=GPU tensor）
        """
        # 初始化总梯度（直接为GPU tensor）
        total_grads: Dict[str, torch.Tensor] = {}
        for name, param in self.fusion_net.named_parameters():
            total_grads[name] = torch.zeros_like(param, device=self.config.DEVICE)

        # 遍历每个智能体的梯度
        for agent_grads in agent_grads_list:
            if not isinstance(agent_grads, dict):
                print(f"[警告] 梯度数据格式错误，跳过：{type(agent_grads)}")
                continue

            q_grads: List[Any] = agent_grads.get("q_grad", [])
            policy_grads: List[Any] = agent_grads.get("policy_grad", [])

            if not isinstance(q_grads, list):
                q_grads = []
            if not isinstance(policy_grads, list):
                policy_grads = []

            # 遍历融合网络参数，聚合梯度
            param_names = list(self.fusion_net.named_parameters())
            for idx, (name, _) in enumerate(param_names):
                # 处理q_grad（直接转为GPU tensor）
                if isinstance(q_grads, list) and idx < len(q_grads):
                    grad_val = q_grads[idx]
                    if isinstance(grad_val, (int, float, np.ndarray)):
                        # 核心修复：直接转为GPU tensor，不保留numpy
                        grad_np = np.array(grad_val).flatten()
                        target_shape = total_grads[name].shape
                        grad_np = grad_np[:np.prod(target_shape)].reshape(target_shape)
                        # 直接转GPU tensor
                        grad_tensor = torch.tensor(grad_np, dtype=torch.float32, device=self.config.DEVICE)
                        total_grads[name] += grad_tensor

                # 处理policy_grad（同上）
                if isinstance(policy_grads, list) and idx < len(policy_grads):
                    grad_val = policy_grads[idx]
                    if isinstance(grad_val, (int, float, np.ndarray)):
                        grad_np = np.array(grad_val).flatten()
                        target_shape = total_grads[name].shape
                        grad_np = grad_np[:np.prod(target_shape)].reshape(target_shape)
                        grad_tensor = torch.tensor(grad_np, dtype=torch.float32, device=self.config.DEVICE)
                        total_grads[name] += grad_tensor

            # 验证聚合后的梯度类型
            print(f"\n===== 聚合梯度后验证 =====")
            for name, grad in total_grads.items():
                print(
                    f"参数{name}: 类型={type(grad)}, 设备={grad.device if isinstance(grad, torch.Tensor) else '非Tensor'}")
        return total_grads


    def train_step(self) -> float:
        """
        终极修复版：适配QMIXFusionNetwork的forward参数
        """
        if len(self.replay_buffer) < self.config.BATCH_SIZE:
            return 0.0

        # 1. 采样批量数据并移到GPU
        batch = self.sample_batch()
        global_states = batch["global_states"].to(self.config.DEVICE)
        local_q_values = batch["local_q_values"].to(self.config.DEVICE)
        rewards = batch["rewards"].to(self.config.DEVICE)
        next_global_states = batch["next_global_states"].to(self.config.DEVICE)
        dones = batch["dones"].to(self.config.DEVICE)
        next_local_q_values = batch["next_local_q_values"].to(self.config.DEVICE)

        # 核心微调：确保local_q_values是[batch_size, num_agents]
        local_q_values = local_q_values.view(-1, self.num_agents)  # 新增：num_agents是你的智能体数量（比如4）
        next_local_q_values = next_local_q_values.view(-1, self.num_agents)  # 新增

        # 2. 清零梯度
        self.optimizer.zero_grad()

        # 3. 计算当前Q_total（现在传2个参数，匹配forward）
        current_q_total = self.fusion_net(local_q_values, global_states)

        # 4. 计算目标Q_total（用目标网络）
        with torch.no_grad():
            next_local_q_values = next_local_q_values.float()
            next_global_states = next_global_states.float()
            next_q_total = self.target_fusion_net(next_local_q_values, next_global_states)
            target_q_total = rewards.float() + self.config.GAMMA * (1 - dones.float()) * next_q_total.float()

        # 5. 计算损失
        loss = torch.nn.functional.mse_loss(current_q_total, target_q_total)

        # 6. 反向传播
        loss.backward()

        # 7. 梯度裁剪 + 更新
        torch.nn.utils.clip_grad_norm_(self.fusion_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.update_count += 1

        # 8. 更新目标网络
        if self.update_count % self.config.TARGET_UPDATE_INTERVAL == 0:
            self._soft_update_target_network()

        return loss.item()

    def _get_update_count(self) -> int:
        """获取更新次数（兼容多智能体）"""
        return self.update_count

    def select_joint_action(self, global_state: torch.Tensor) -> List[Dict]:
        """核心修改：确保返回值无张量，全为基础类型"""
        if len(global_state.shape) == 1:
            global_state = global_state.unsqueeze(0)

        joint_action = []
        for agent in self.agents:
            es_id = agent.es_id
            cluster_sat_ids = agent.cluster_sat_ids
            sat_actions = []

            for sat_id in cluster_sat_ids:
                # ========== 修复：确保state是numpy数组，且维度正确 ==========
                agent_state = global_state.detach().cpu().numpy()[0]  # 转为1维numpy，适配act()
                action_dict = agent.act(agent_state)

                # ========== 强制转为基础类型，杜绝张量/numpy类型 ==========
                discrete_action = int(action_dict["discrete"])
                continuous_action = float(action_dict["continuous"][0]) if isinstance(action_dict["continuous"],
                                                                                      np.ndarray) else float(
                    action_dict["continuous"])

                # 裁剪+确保是基础类型
                continuous_action = float(
                    np.clip(continuous_action, sys_cfg.MIN_CPU_FREQ_PER_DT, sys_cfg.MAX_CPU_FREQ_PER_DT))

                sat_actions.append({
                    "sat_id": int(sat_id),
                    "edge_select": discrete_action,
                    "cpu_freq": continuous_action if discrete_action == 1 else 0.0
                })

            joint_action.append({
                "es_id": int(es_id),
                "sat_actions": sat_actions
            })

        return joint_action
