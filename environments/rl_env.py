# environments/rl_env.py
import math

import torch
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import sys
import os

# 添加路径，确保能导入health_model
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# 加载配置
from config.system_config import SystemConfig
from config.environment_config import EnvironmentConfig

sys_cfg = SystemConfig()
env_cfg = EnvironmentConfig()

# 导入实体类和分簇模块
from environments.entities import LEO_Satellite, Edge_Server, Central_Cloud, HealthTrainingError
from environments.cluster import SatelliteClustering

# 导入健康模型组件
try:
    from health_model import DatasetManager, HealthClassifier
    HEALTH_MODEL_AVAILABLE = True
except ImportError as e:
    # 在except块中定义变量
    DatasetManager = None
    HealthClassifier = None
    HEALTH_MODEL_AVAILABLE = False
    print(f"⚠️  RL环境: 无法导入健康模型组件: {e}，将使用原始仿真模式")
except Exception as e:
    # 处理其他异常
    DatasetManager = None
    HealthClassifier = None
    HEALTH_MODEL_AVAILABLE = False
    print(f"⚠️  RL环境: 导入健康模型组件时发生错误: {e}，将使用原始仿真模式")


class DTFL_SatelliteEnv:
    """DT-FL卫星健康管理强化学习环境 - 集成健康模型产生真实训练动态"""

    def __init__(self, use_health_model: bool = True):
        """
        初始化环境

        参数:
            use_health_model: 是否使用健康模型组件
        """
        self.use_health_model = use_health_model and HEALTH_MODEL_AVAILABLE

        # 初始化健康模型组件
        self.dataset_manager = None
        self.health_model_class = None

        if self.use_health_model:
            self._init_health_model_components()

        # 初始化三层实体
        self.leo_satellites: List[LEO_Satellite] = self._init_leo_satellites()
        self.edge_servers: List[Edge_Server] = self._init_edge_servers()
        self.central_cloud = self._init_central_cloud()

        # 初始化分簇模块
        self.clustering = SatelliteClustering(self.leo_satellites, self.edge_servers)
        self.cluster_result: Dict[int, set] = {}  # {es_id: 簇内卫星id集合}
        self.sat_to_es: Dict[int, int] = {}  # {sat_id: 对应的es_id}

        # 环境状态变量
        self.current_iteration = 0  # 当前全局迭代次数（对应文档k）
        self.total_cumulative_delay = 0.0  # 累积总时延
        self.total_cumulative_energy = 0.0  # 累积总能耗
        
        # 性能优化：训练间隔控制
        self.health_train_interval = env_cfg.HEALTH_TRAIN_INTERVAL  # 每N步训练一次
        self.current_step = 0  # 当前步数计数器（用于控制训练频率）

        # 新增：缓存分簇结果（供创建智能体用）
        self._cluster_result_cache = None
        # 初始化分簇（文档步骤S1）
        self._perform_initial_clustering()

    def _init_health_model_components(self) -> None:
        """初始化健康模型组件"""
        # 创建数据集管理器
        self.dataset_manager = DatasetManager('E:\\python_workplace\\DT-FL\\health_model\\satellite_health_dataset.csv')

        # 获取健康模型类（用于创建实例）
        self.health_model_class = HealthClassifier

    def _create_satellite_health_model(self) -> Optional[Any]:
        """为卫星创建健康模型实例"""
        if self.health_model_class and self.use_health_model:
            return self.health_model_class()
        return None

    def _create_edge_health_model(self) -> Optional[Any]:
        """为边缘服务器创建健康模型实例"""
        if self.health_model_class and self.use_health_model:
            return self.health_model_class()
        return None

    def _create_central_health_model(self) -> Optional[Any]:
        """为中心云创建健康模型实例"""
        if self.health_model_class and self.use_health_model:
            return self.health_model_class()
        return None

    def get_cluster_template(self):
        """【新增】仅获取分簇模板（供创建智能体用，不重置环境）"""
        if self._cluster_result_cache is None:
            # 临时创建卫星/ES，生成分簇模板（不影响正式训练的环境状态）
            temp_sats = [LEO_Satellite(i) for i in range(env_cfg.NUM_LEO_SATELLITES)]
            temp_es = [Edge_Server(es_id=i) for i in range(env_cfg.NUM_EDGE_SERVERS)]
            temp_clustering = SatelliteClustering(temp_sats, temp_es)
            self._cluster_result_cache = temp_clustering.perform_clustering()
            print(f"📋 生成分簇模板（供创建智能体）：{self._cluster_result_cache}")
        return self._cluster_result_cache

    def _init_leo_satellites(self) -> List[LEO_Satellite]:
        """初始化LEO卫星集合"""
        satellites = []

        for i in range(env_cfg.NUM_LEO_SATELLITES):
            if self.use_health_model and hasattr(self, 'dataset_manager'):
                # 获取卫星数据
                sat_data = self.dataset_manager.get_data_for_satellite(i, 200, 'train')

                # 创建健康模型实例
                health_model = HealthClassifier()

                # 创建卫星
                satellite = LEO_Satellite(
                    satellite_id=i,
                    dataset_manager=self.dataset_manager,
                    health_model=health_model
                )

                # 设置训练数据
                satellite.train_data = sat_data
                satellite.local_data_size = sat_data.get_data_size_mb()
            else:
                satellite = LEO_Satellite(i)

            satellites.append(satellite)

        return satellites

    def _init_edge_servers(self) -> List[Edge_Server]:
        """初始化边缘服务器集合（文档步骤S1：ES={ES1,ES2,...,ESB}）"""
        edge_servers = []
        for i in range(env_cfg.NUM_EDGE_SERVERS):
            if self.use_health_model and self.dataset_manager:
                # 使用健康模型模式
                health_model = self._create_edge_health_model()
                if not health_model:
                    raise RuntimeError(f"ES {i} health model creation failed.")
                edge_server = Edge_Server(
                    es_id=i,
                    dataset_manager=self.dataset_manager,
                    health_model=health_model
                )
            else:
                # 原始模式
                edge_server = Edge_Server(i)
            edge_servers.append(edge_server)
        return edge_servers

    def _init_central_cloud(self) -> Central_Cloud:
        """初始化中心云"""
        if self.use_health_model and self.dataset_manager:
            # 使用健康模型模式
            health_model = self._create_central_health_model()
            if not health_model:
                raise RuntimeError("Central cloud health model creation failed.")
            return Central_Cloud(
                dataset_manager=self.dataset_manager,
                health_model=health_model
            )

        # 非健康模型模式
        return Central_Cloud()

    def _perform_initial_clustering(self) -> None:
        """执行初始分簇（文档步骤S1）"""
        self.cluster_result = self.clustering.perform_clustering()
        self.sat_to_es = {sat.id: sat.es_id for sat in self.leo_satellites}
        print(f"📊 初始分簇完成: 共{len(self.edge_servers)}个边缘服务器")

    def _get_global_state(self) -> torch.Tensor:
        """获取全局状态空间（文档步骤S6：S(k) = {R_ES, R_comm, L(k), T(k), E(k)}）"""
        state_list = []

        # 1. 所有ES的可用计算资源（R_ES）
        for es in self.edge_servers:
            state_list.append(es.available_cpu_freq / es.total_cpu_freq)  # 归一化

        # 2. 通信资源状态（R_comm：用信噪比归一化表示）
        state_list.append(sys_cfg.SNR_ISL / 40.0)  # 星间SNR归一化（假设最大40）
        state_list.append(sys_cfg.SNR_LEO_ES / 40.0)  # LEO-ES SNR归一化
        state_list.append(sys_cfg.SNR_ES_CC / 40.0)  # ES-CC SNR归一化

        # 3. 全局模型损失（L(k)）：现在可能是真实损失
        state_list.append(self.central_cloud.global_model_loss)

        # 4. 当前轮时延和能耗（T(k), E(k)）
        current_delay = self._calculate_current_round_delay()
        current_energy = self._calculate_current_round_energy()
        state_list.append(current_delay / 100.0)  # 时延归一化（假设最大100秒）
        state_list.append(current_energy / 100.0)  # 能耗归一化（假设最大100单位）

        # 转换为Tensor（适配PyTorch）
        return torch.tensor(state_list, dtype=torch.float32)

    def _parse_joint_action(self, joint_action: List[Dict]) -> Tuple[Dict[int, int], Dict[int, Dict[int, float]]]:
        """解析多智能体联合动作（文档步骤S6：动作空间A = {E, F}）"""
        edge_selection = {}  # {sat_id: E_ob（0=本地训练，1=孪生体训练）}
        resource_allocation = {}  # {es_id: {sat_id: 分配的CPU频率}}

        for es_action in joint_action:
            es_id = es_action["es_id"]
            es = next(e for e in self.edge_servers if e.id == es_id)
            sat_actions = es_action["sat_actions"]

            # 初始化ES的资源分配字典
            resource_allocation[es_id] = {}

            for sat_action in sat_actions:
                sat_id = sat_action["sat_id"]
                # 边缘选择（E_ob）
                edge_selection[sat_id] = sat_action["edge_select"]
                # 资源分配（F_ob：仅当边缘选择为1时有效）
                if sat_action["edge_select"] == 1:
                    resource_allocation[es_id][sat_id] = sat_action["cpu_freq"]

        return edge_selection, resource_allocation

    def _execute_action(self, edge_selection: Dict[int, int], resource_allocation: Dict[int, Dict[int, float]]) -> None:
        """执行动作（边缘选择+资源分配）- 文档步骤S2/S3/S4"""
        # 判断本步是否需要执行健康模型训练（性能优化）
        should_train_health_model = (self.current_step % self.health_train_interval == 0)
        
        for sat_id, e_ob in edge_selection.items():
            sat = next(s for s in self.leo_satellites if s.id == sat_id)
            es_id = self.sat_to_es[sat_id]
            es = next(e for e in self.edge_servers if e.id == es_id)

            # 更新边缘选择结果
            sat.is_local_train = (e_ob == 0)

            # 执行训练逻辑
            if e_ob == 0:
                # 动作0：星上本地训练（文档步骤S2：E_ob=0）
                # 🔄 现在使用健康模型产生真实损失
                # 性能优化：只在指定间隔步数时训练
                if should_train_health_model:
                    sat.train_local()
                # 传输参数到ES（文档步骤S4：LEO→ES通信）
                sat_es_distance = self.clustering.get_sat_es_distance(sat_id, es_id)
                sat.transfer_param_to_es(sat_es_distance)
            else:
                # 动作1：孪生体训练（文档步骤S2：E_ob=1）
                # 1. 创建孪生体（若未创建）
                if sat_id not in es.dt_satellites:
                    es.create_dt(sat_id, sys_cfg.DT_CREATION_DATA_SIZE)

                # 2. 分配CPU资源（文档步骤S3：约束G4）
                raw_freq = resource_allocation[es_id].get(sat_id, sys_cfg.MIN_CPU_FREQ_PER_DT)
                try:
                    allocated_freq = float(raw_freq)
                except (ValueError, TypeError):
                    allocated_freq = sys_cfg.MIN_CPU_FREQ_PER_DT

                # 分配资源
                allocate_success = es.allocate_dt_cpu(sat_id, allocated_freq)

                # 分配失败时的兜底重试
                if not allocate_success:
                    allocate_success = es.allocate_dt_cpu(sat_id, sys_cfg.MIN_CPU_FREQ_PER_DT)

                # 若仍失败，跳过当前卫星的训练
                if not allocate_success:
                    continue

                # 3. 孪生体训练（现在使用健康模型产生真实训练效果）
                # 性能优化：只在指定间隔步数时训练
                if should_train_health_model:
                    es.train_dt(sat_id, sat.local_data_size)

                # 4. 维护孪生体
                es.maintain_dt()

        # 执行局部聚合（文档步骤S3：ES局部聚合）
        for es in self.edge_servers:
            es.local_aggregate(len(es.cluster_satellites))
            # 传输局部参数到CC（文档步骤S4：ES→CC通信）
            es.transfer_param_to_cc()

        # 执行全局聚合（文档步骤S3：CC全局聚合）
        # 🔄 现在使用健康模型产生真实全局损失
        self.central_cloud.global_aggregate(len(self.edge_servers), self.edge_servers)

    def _calculate_current_round_delay(self) -> float:
        """计算当前轮总时延（文档步骤S5：T_total(k) = T_cluster + T_ES + T_CC）"""
        # 1. 簇内卫星训练时延（取最慢卫星的训练时延，文档半异步聚合）
        cluster_delays = []
        for es in self.edge_servers:
            sat_delays = []
            for sat_id in es.cluster_satellites:
                sat = next(s for s in self.leo_satellites if s.id == sat_id)
                if sat.is_local_train:
                    # 本地训练时延 + 传输时延
                    sat_delays.append(sat.training_delay + sat.param_transfer_delay)
                else:
                    # 孪生体训练时延（ES侧）
                    sat_delays.append(es.edge_training_delay / len(es.dt_satellites) if es.dt_satellites else 0)
            cluster_delays.append(max(sat_delays) if sat_delays else 0)
        T_cluster = max(cluster_delays)

        # 2. ES局部聚合时延（取最慢ES的聚合时延）
        T_ES = max(es.local_aggregate_delay + es.param_transfer_delay_to_cc for es in self.edge_servers)

        # 3. CC全局聚合时延
        T_CC = self.central_cloud.global_aggregate_delay

        # 总时延（文档步骤S5公式）
        return T_cluster + T_ES + T_CC

    def _calculate_current_round_energy(self) -> float:
        """计算当前轮总能耗（文档步骤S5：E_total(k) = E_LEO + E_ES + E_CC）"""
        # 1. LEO卫星能耗（训练+传输）
        E_LEO = sum(
            sat.training_energy + sat.param_transfer_energy
            for sat in self.leo_satellites
        )

        # 2. ES能耗（孪生体创建+训练+维护+聚合+传输）
        E_ES = sum(
            es.dt_creation_energy + es.edge_training_energy + es.dt_maintain_energy +
            es.local_aggregate_energy + es.param_transfer_energy_to_cc
            for es in self.edge_servers
        )

        # 3. CC能耗（全局聚合）
        E_CC = self.central_cloud.global_aggregate_energy

        # 总能耗（文档步骤S5公式）
        return E_LEO + E_ES + E_CC

    def _calculate_reward(self) -> float:
        """计算瞬时奖励 - 调整以适应真实损失范围"""
        # 1. 基础参数
        L_star = sys_cfg.CONVERGENCE_THRESHOLD  # 0.01
        ϑ1 = -0.7
        ϑ2 = -0.3
        μ1 = 0.6
        μ2 = 0.4

        # 2. 获取当前值
        current_delay = self._calculate_current_round_delay()
        current_energy = self._calculate_current_round_energy()
        current_loss = self.central_cloud.global_model_loss
        penalty = self._check_constraint_violation()

        # 3. 对损失进行归一化 - 因为真实损失可能在4-5之间，而不是0-1
        # 使用log变换或缩放
        if current_loss > 1.0:
            # 如果损失大于1，使用log变换
            scaled_loss = math.log(current_loss + 1)
        else:
            scaled_loss = current_loss

        # 4. 子项归一化
        # 归一化上界按当前实测量级设置，避免时延/能耗项长期饱和
        T_max = 1_000_000
        T_norm = current_delay / T_max if T_max != 0 else 0.0

        E_max = 60_000_000
        E_norm = current_energy / E_max if E_max != 0 else 0.0

        if L_star != 0:
            L_norm = (scaled_loss - L_star) / L_star
        else:
            L_norm = 0.0

        # 5. 计算总奖励
        te_reward = ϑ1 * (μ1 * T_norm + μ2 * E_norm)
        loss_reward = ϑ2 * L_norm

        # 惩罚项处理
        penalty_max = 10.0  # 收敛奖励最大10
        if penalty != 0:
            penalty_norm = penalty / penalty_max
        else:
            penalty_norm = 0.0

        total_reward = te_reward + loss_reward + penalty_norm

        return total_reward

    def _reset_health_models_for_new_episode(self) -> None:
        """仅重置任务模型参数，不重建物理实体。"""
        if not self.use_health_model:
            return

        # 重新创建组件引用，保证每个episode使用新任务模型。
        self._init_health_model_components()

        for sat in self.leo_satellites:
            sat.health_model = self._create_satellite_health_model()
            sat.current_loss = env_cfg.INITIAL_GLOBAL_LOSS

        for es in self.edge_servers:
            if self.dataset_manager and self.health_model_class:
                from health_model.trainer import HealthModelTrainer

                es.edge_model = self._create_edge_health_model()
                es.edge_trainer = HealthModelTrainer(es.edge_model)

        if self.dataset_manager and self.health_model_class:
            from health_model.trainer import HealthModelTrainer
            from environments.aggregator import FederatedAggregator

            self.central_cloud.health_model = self._create_central_health_model()
            self.central_cloud.dataset_manager = self.dataset_manager
            self.central_cloud.global_model = self._create_central_health_model()
            self.central_cloud.global_trainer = HealthModelTrainer(self.central_cloud.global_model)
            self.central_cloud.federated_aggregator = FederatedAggregator('fedavg')
            self.central_cloud.test_data = self.dataset_manager.get_data_loader('test', batch_size=32, shuffle=False)

    def _reset_episode_runtime_state(self) -> None:
        """重置任务运行态，保留物理实体和分簇结构。"""
        self.current_iteration = 0
        self.total_cumulative_delay = 0.0
        self.total_cumulative_energy = 0.0
        self.current_step = 0

        for sat in self.leo_satellites:
            sat.is_local_train = False
            sat.current_loss = env_cfg.INITIAL_GLOBAL_LOSS
            sat.training_delay = 0.0
            sat.training_energy = 0.0
            sat.param_transfer_delay = 0.0
            sat.param_transfer_energy = 0.0
            if not self.use_health_model:
                sat.local_data_size = sat._init_local_data_size()

        for es in self.edge_servers:
            es.dt_satellites.clear()
            es.reset_cpu_freq()
            es.reset_per_iteration()

        self.central_cloud.global_model_loss = env_cfg.INITIAL_GLOBAL_LOSS
        self.central_cloud.global_aggregate_delay = 0.0
        self.central_cloud.global_aggregate_energy = 0.0

    def _check_constraint_violation(self) -> float:
        """检查约束条件（文档步骤S5：G1-G4）- 违反则添加惩罚"""
        penalty = 0.0

        for es in self.edge_servers:
            # 约束G3：孪生体数量不超过上限
            if len(es.dt_satellites) > es.max_dt_count:
                penalty -= 5.0

            # 约束G4：CPU频率分配在[min, max]范围内
            for sat_id, freq in es.dt_cpu_allocation.items():
                if not (sys_cfg.MIN_CPU_FREQ_PER_DT <= freq <= sys_cfg.MAX_CPU_FREQ_PER_DT):
                    penalty -= 2.0

        # 约束G1：模型收敛（使用真实损失判断收敛）
        if self.central_cloud.check_convergence():
            penalty += 10.0

        return penalty

    def _is_terminal(self) -> bool:
        """判断是否终止（使用真实损失判断收敛）"""
        return (self.current_iteration >= sys_cfg.MAX_GLOBAL_ITERATIONS) or self.central_cloud.check_convergence()

    def step(self, joint_action: List[Dict]) -> Tuple[torch.Tensor, float, bool, Dict]:
        """环境交互核心接口（动作→状态→奖励）"""
        # 1. 解析联合动作
        edge_selection, resource_allocation = self._parse_joint_action(joint_action)

        # 补充：校验智能体动作是否符合约束
        for sat_id, e_ob in edge_selection.items():
            es_id = self.sat_to_es[sat_id]
            es = next(e for e in self.edge_servers if e.id == es_id)
            if e_ob == 1 and len(es.dt_satellites) >= sys_cfg.MAX_DT_CAPACITY_PER_ES:
                edge_selection[sat_id] = 0
                resource_allocation[es_id].pop(sat_id, None)
            if e_ob == 1:
                freq = resource_allocation[es_id].get(sat_id, sys_cfg.MIN_CPU_FREQ_PER_DT)
                resource_allocation[es_id][sat_id] = np.clip(freq, sys_cfg.MIN_CPU_FREQ_PER_DT,
                                                             sys_cfg.MAX_CPU_FREQ_PER_DT)
        # 2. 执行动作
        try:
            self._execute_action(edge_selection, resource_allocation)
        except HealthTrainingError as e:
            # 局部 fail-fast：结束当前episode并返回可读错误信息
            info = {
                "iteration": self.current_iteration,
                "current_delay": 0.0,
                "current_energy": 0.0,
                "global_loss": self.central_cloud.global_model_loss,
                "cumulative_delay": self.total_cumulative_delay,
                "cumulative_energy": self.total_cumulative_energy,
                "uses_health_model": self.use_health_model,
                "terminated_by_error": True,
                "error_stage": "health_training",
                "error": str(e)
            }
            next_state = self._get_global_state()
            return next_state, -10.0, True, info

        # 3. 计算当前轮时延和能耗并累积
        current_delay = self._calculate_current_round_delay()
        current_energy = self._calculate_current_round_energy()
        self.total_cumulative_delay += current_delay
        self.total_cumulative_energy += current_energy

        # 4. 计算奖励
        reward = self._calculate_reward()

        # 5. 判断是否终止
        done = self._is_terminal()

        # 6. 获取下一轮状态
        next_state = self._get_global_state()

        # 7. 迭代次数+1，更新卫星数据
        self.current_iteration += 1
        self.current_step += 1  # 更新步数计数器（性能优化）
        for sat in self.leo_satellites:
            sat.update_local_data()
        for es in self.edge_servers:
            es.reset_per_iteration()

        # 7.1 恢复ES的CPU频率
        for es in self.edge_servers:
            es.reset_cpu_freq()

        # 8. 额外信息
        info = {
            "iteration": self.current_iteration,
            "current_delay": current_delay,
            "current_energy": current_energy,
            "global_loss": self.central_cloud.global_model_loss,  # 🔄 现在是真实损失
            "cumulative_delay": self.total_cumulative_delay,
            "cumulative_energy": self.total_cumulative_energy,
            "uses_health_model": self.use_health_model,
            "terminated_by_error": False
        }

        return next_state, reward, done, info

    def reset(self) -> torch.Tensor:
        """重置环境（新一轮任务）- 不重建物理实体，仅重置任务状态。"""
        print(f"🔄 重置环境, 使用健康模型={self.use_health_model}")

        if self.use_health_model:
            self._reset_health_models_for_new_episode()

        self._reset_episode_runtime_state()

        # 返回初始状态
        return self._get_global_state()

    def render(self) -> None:
        """打印环境状态（调试用）"""
        print(f"\n=== 迭代 {self.current_iteration} 状态 ===")
        print(
            f"全局模型损失：{self.central_cloud.global_model_loss:.4f} {'(真实)' if self.use_health_model else '(模拟)'}")
        print(f"当前轮时延：{self._calculate_current_round_delay():.2f}s")
        print(f"当前轮能耗：{self._calculate_current_round_energy():.2f}")
        print(f"累积时延：{self.total_cumulative_delay:.2f}s")
        print(f"累积能耗：{self.total_cumulative_energy:.2f}")
        print(f"是否收敛：{self.central_cloud.check_convergence()}")
        print(f"使用健康模型：{self.use_health_model}")


# 测试代码
if __name__ == "__main__":
    # 测试两种模式
    print("🧪 测试RL环境集成健康模型...")

    # 测试1: 使用健康模型
    print("\n1. 测试健康模型模式...")
    try:
        env_health = DTFL_SatelliteEnv(use_health_model=True)
        initial_state = env_health.reset()
        state_value = initial_state.numpy()

        if state_value.ndim == 0:
            print(f"初始状态：{state_value:.1f}")
        else:
            formatted_state = np.vectorize(lambda x: f"{x:.1f}")(state_value)
            print(f"初始状态：{formatted_state}")


        # 生成测试动作
        def generate_test_joint_action(env):
            joint_action = []
            for es in env.edge_servers:
                sat_actions = []
                for sat_id in es.cluster_satellites:
                    edge_select = np.random.choice([0, 1])
                    cpu_freq = np.random.uniform(sys_cfg.MIN_CPU_FREQ_PER_DT, sys_cfg.MAX_CPU_FREQ_PER_DT)
                    sat_actions.append({
                        "sat_id": sat_id,
                        "edge_select": edge_select,
                        "cpu_freq": cpu_freq
                    })
                joint_action.append({
                    "es_id": es.id,
                    "sat_actions": sat_actions
                })
            return joint_action


        # 运行几轮
        for i in range(3):
            joint_action = generate_test_joint_action(env_health)
            next_state, reward, done, info = env_health.step(joint_action)
            env_health.render()

            if done:
                print("\n实验终止！")
                break

    except Exception as e:
        print(f"⚠️  健康模型模式测试失败: {e}")

    # 测试2: 原始模式
    print("\n2. 测试原始模式...")
    env_original = DTFL_SatelliteEnv(use_health_model=False)
    env_original.reset()

    print("\n🎉 RL环境测试完成！")
