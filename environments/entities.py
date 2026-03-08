import os
import sys
import logging
from typing import Tuple

import torch
import math
from config.system_config import SystemConfig
from config.environment_config import EnvironmentConfig

# 添加路径，确保能导入health_model
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# 加载配置
sys_cfg = SystemConfig()
env_cfg = EnvironmentConfig()

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HealthTrainingError(RuntimeError):
    """Raised when health-model driven training fails and the episode should terminate."""



class LEO_Satellite:
    """
    LEO卫星实体类（终端层）- 对应文档步骤S2/S3/S4
    集成健康模型产生真实数据
    """

    def __init__(self, satellite_id: int, dataset_manager=None, health_model=None):
        self.id = satellite_id
        self.cluster_id = -1
        self.es_id = -1

        # 存储健康模型和数据集管理器
        self.health_model = health_model
        self.dataset_manager = dataset_manager
        self.train_data = None

        if dataset_manager and health_model:
            # 每个卫星获取不同数量的样本
            self.train_data = dataset_manager.get_data_for_satellite(
                satellite_id=satellite_id,
                num_samples=200,  # 基础200个样本
                split='train',
                random_state=satellite_id,
                variation=0.2,  # ±20%的变异
            )
            self.model_param_size = health_model.get_model_size_mb()
            self.local_data_size = self.train_data.get_data_size_mb()  # 这里已经是放大后的
        else:
            # 没有提供健康模型组件，使用原始假值
            self.local_data_size = self._init_local_data_size()
            self.model_param_size = sys_cfg.MODEL_PARAM_SIZE

        # 其他状态参数保持原样
        self.local_cpu_freq = self._init_local_cpu_freq()
        self.current_loss = env_cfg.INITIAL_GLOBAL_LOSS
        self.is_local_train = False

        # 动态记录参数保持原样
        self.training_delay = 0.0
        self.training_energy = 0.0
        self.param_transfer_delay = 0.0
        self.param_transfer_energy = 0.0

    def _init_local_data_size(self) -> float:
        """初始化本地训练数据大小（文档步骤S3）"""
        if env_cfg.FIX_INIT_PARAMS:
            return sys_cfg.LOCAL_TRAINING_DATA_SIZE
        return torch.rand(1).item() * (
                env_cfg.LEO_DATA_SIZE_MAX - env_cfg.LEO_DATA_SIZE_MIN) + env_cfg.LEO_DATA_SIZE_MIN

    def _init_local_cpu_freq(self) -> float:
        """初始化星上CPU频率（文档步骤S3）"""
        if env_cfg.FIX_INIT_PARAMS:
            return (env_cfg.LEO_CPU_FREQ_MIN + env_cfg.LEO_CPU_FREQ_MAX) / 2
        return torch.rand(1).item() * (env_cfg.LEO_CPU_FREQ_MAX - env_cfg.LEO_CPU_FREQ_MIN) + env_cfg.LEO_CPU_FREQ_MIN

    def update_local_data(self) -> None:
        """每轮迭代更新本地数据大小（模拟数据增长，文档环境动态性）"""
        # 如果使用健康模型，从训练数据重新获取大小
        if self.train_data:
            self.local_data_size = self.train_data.get_data_size_mb()
        else:
            # 原始数据增长模式
            self.local_data_size *= (1 + env_cfg.DATA_GROWTH_RATE)

    # 在LEO_Satellite类的train_local方法中
    def train_local(self) -> Tuple[float, float]:
        """星上本地训练"""
        if self.health_model and hasattr(self, 'train_data'):
            from torch.utils.data import DataLoader
            from health_model.trainer import HealthModelTrainer

            # 创建DataLoader
            train_loader = DataLoader(self.train_data, batch_size=32, shuffle=True)

            # 训练
            trainer = HealthModelTrainer(self.health_model)
            results = trainer.train_one_epoch(train_loader)
            if 'loss' not in results:
                raise HealthTrainingError(f"Satellite {self.id} local training did not return loss.")

            self.current_loss = float(results['loss'])
        else:
            # 原始训练模式
            self.current_loss *= 0.95

        # 时延计算
        training_delay = sys_cfg.LAMBDA_LOCAL_TRAINING * self.local_data_size / self.local_cpu_freq
        training_energy = sys_cfg.LEO_COMPUTE_POWER * training_delay

        self.training_delay = training_delay
        self.training_energy = training_energy

        return training_delay, training_energy

    def transfer_param_to_es(self, distance_to_es: float) -> tuple[float, float]:
        """向所属ES传输模型参数 - 使用真实模型大小"""
        # 1. 计算LEO-ES通信速率：R_ob = W_ob * log2(1 + η_ob)
        snr = sys_cfg.SNR_LEO_ES + torch.normal(0, env_cfg.CHANNEL_VARIATION_STD, size=(1,)).item()
        comm_rate = sys_cfg.LEO_ES_CHANNEL_WIDTH * math.log2(1 + snr)
        # 2. 传输时延：T_trans = |w_o(k)| / R_ob
        transfer_delay = self.model_param_size / comm_rate
        # 3. 传输能耗：E_trans = P_ob^tran * T_trans
        transfer_energy = sys_cfg.LEO_ES_TRANSMIT_POWER * transfer_delay

        # 更新动态参数
        self.param_transfer_delay = transfer_delay
        self.param_transfer_energy = transfer_energy

        return transfer_delay, transfer_energy

    def get_state(self) -> dict:
        """获取卫星当前状态（供环境类汇总，文档POMDP状态空间）"""
        # 保持原有的所有状态字段不变
        return {
            "id": self.id,
            "cluster_id": self.cluster_id,
            "es_id": self.es_id,
            "local_data_size": self.local_data_size,  # 现在可能是真实值
            "local_cpu_freq": self.local_cpu_freq,
            "current_loss": self.current_loss,  # 现在可能是真实损失
            "is_local_train": self.is_local_train,
            "training_delay": self.training_delay,
            "training_energy": self.training_energy,
            "param_transfer_delay": self.param_transfer_delay,
            "param_transfer_energy": self.param_transfer_energy
        }


class Edge_Server:
    """边缘服务器（ES）实体类（边缘层）- 对应文档步骤S2/S3/S4/S5"""

    def __init__(self, es_id: int, dataset_manager=None, health_model=None):
        self.id = es_id
        self.total_cpu_freq = self._init_total_cpu_freq()
        self.available_cpu_freq = self.total_cpu_freq
        self.max_dt_count = sys_cfg.MAX_DT_CAPACITY_PER_ES

        # 存储健康模型和数据集管理器
        self.health_model = health_model
        self.dataset_manager = dataset_manager

        # 为边缘服务器创建独立的健康模型（用于孪生体训练）
        if health_model and dataset_manager:
            from health_model.model import HealthClassifier
            from health_model.trainer import HealthModelTrainer
            self.edge_model = HealthClassifier()  # 边缘服务器自己的模型
            self.edge_trainer = HealthModelTrainer(self.edge_model)
        else:
            self.edge_model = None

        # 孪生体管理
        self.dt_satellites = set()
        self.dt_cpu_allocation = {}

        # 分簇管理
        self.cluster_satellites = set()

        # 动态记录参数
        self.dt_creation_delay = 0.0
        self.dt_creation_energy = 0.0
        self.dt_maintain_energy = 0.0
        self.edge_training_delay = 0.0
        self.edge_training_energy = 0.0
        self.local_aggregate_delay = 0.0
        self.local_aggregate_energy = 0.0
        self.param_transfer_delay_to_cc = 0.0
        self.param_transfer_energy_to_cc = 0.0

    def _init_total_cpu_freq(self) -> float:
        """初始化ES总CPU频率（文档步骤S3）"""
        if env_cfg.FIX_INIT_PARAMS:
            return (env_cfg.ES_CPU_FREQ_MIN + env_cfg.ES_CPU_FREQ_MAX) / 2
        return torch.rand(1).item() * (env_cfg.ES_CPU_FREQ_MAX - env_cfg.ES_CPU_FREQ_MIN) + env_cfg.ES_CPU_FREQ_MIN

    def add_cluster_satellite(self, satellite_id: int) -> None:
        """添加卫星到当前簇（文档步骤S1）"""
        self.cluster_satellites.add(satellite_id)

    def create_dt(self, satellite_id: int, sat_data_size: float) -> tuple[bool, float, float]:
        """创建卫星孪生体 - 检查约束并计算时延/能耗（文档步骤S2/S3）"""
        # 约束G3：孪生体数量不超过上限
        if len(self.dt_satellites) >= self.max_dt_count:
            return False, 0.0, 0.0

        # 孪生体创建时延：T_dt_create = λ3 * |d_b,o(k)| / f_b^total
        creation_delay = sys_cfg.LAMBDA_DT_PROCESSING * sat_data_size / self.total_cpu_freq
        # 孪生体创建能耗：E_dt_create = P_ES * T_dt_create
        creation_energy = sys_cfg.ES_COMPUTE_POWER * creation_delay

        # 更新孪生体管理参数
        self.dt_satellites.add(satellite_id)
        self.dt_creation_delay = creation_delay
        self.dt_creation_energy = creation_energy

        return True, creation_delay, creation_energy

    def allocate_dt_cpu(self, satellite_id: int, allocated_freq: float) -> bool:
        """
        为孪生体分配CPU频率（约束G4：f_min ≤ freq ≤ f_max）
        返回值：True=分配成功，False=分配失败
        """
        # 1. 类型兜底（避免numpy类型/字符串导致的比较错误）
        try:
            allocated_freq = float(allocated_freq)
            satellite_id = int(satellite_id)
        except (ValueError, TypeError):
            print(f"❌ ES{self.id} 卫星{satellite_id}频率类型错误：{allocated_freq}")
            return False

        # 2. 约束G4：频率范围校验
        min_freq = sys_cfg.MIN_CPU_FREQ_PER_DT
        max_freq = sys_cfg.MAX_CPU_FREQ_PER_DT
        if not (min_freq <= allocated_freq <= max_freq):
            print(f"❌ ES{self.id} 卫星{satellite_id}频率超出范围：{allocated_freq}（要求{min_freq}-{max_freq}）")
            return False

        # 3. 约束：可用CPU频率充足
        if allocated_freq > self.available_cpu_freq:
            print(f"❌ ES{self.id} 卫星{satellite_id}可用频率不足：需{allocated_freq}，剩余{self.available_cpu_freq}")
            return False

        # 4. 统一字典名：和train_dt中的检查字典保持一致（关键修复！）
        # 先确保字典初始化（避免None）
        if not hasattr(self, 'dt_cpu_allocation'):
            self.dt_cpu_allocation = {}
        # 更新资源分配（存入正确的字典）
        self.dt_cpu_allocation[satellite_id] = allocated_freq
        self.available_cpu_freq -= allocated_freq

        return True

    def train_dt(self, satellite_id: int, sat_data_size: float) -> tuple[float, float]:
        """基于孪生体训练 - 使用健康模型进行真实训练"""
        if satellite_id not in self.dt_cpu_allocation:
            raise ValueError(f"Satellite {satellite_id} has no allocated CPU frequency for DT training")

        # 如果启用了健康模型，进行真实训练
        if self.edge_model and self.dataset_manager and self.edge_trainer:
            from torch.utils.data import DataLoader

            # 获取该卫星的真实训练数据
            dt_data = self.dataset_manager.get_data_for_satellite(satellite_id, 200, 'train')

            # 使用真实数据量
            real_data_size = dt_data.get_data_size_mb()  # 放大后的

            # 进行真实训练
            dt_loader = DataLoader(dt_data, batch_size=32, shuffle=True)
            training_results = self.edge_trainer.train_one_epoch(dt_loader)
            if 'loss' not in training_results:
                raise HealthTrainingError(f"ES{self.id} DT training for sat {satellite_id} returned no loss.")

            # 使用真实数据量计算时延能耗
            data_size_for_calculation = real_data_size
        else:
            # 原始训练模式
            data_size_for_calculation = sat_data_size

        # 孪生体训练时延：T_dt_train = λ1 * |D_o(k)| / f_b,o(k)
        allocated_freq = self.dt_cpu_allocation[satellite_id]
        training_delay = sys_cfg.LAMBDA_LOCAL_TRAINING * data_size_for_calculation / allocated_freq
        # 孪生体训练能耗：E_dt_train = P_ES * T_dt_train
        training_energy = sys_cfg.ES_COMPUTE_POWER * training_delay

        # 更新动态参数
        self.edge_training_delay += training_delay
        self.edge_training_energy += training_energy

        return training_delay, training_energy

    def maintain_dt(self) -> float:
        """维护所有孪生体 - 计算能耗（文档步骤S3公式）"""
        # 孪生体维护能耗：E_dt_maintain = P_maintain * T_maintain * N_dt
        maintain_energy = sys_cfg.DT_MAINTAIN_POWER * sys_cfg.DT_MAINTAIN_DURATION_PER_ITER * len(self.dt_satellites)
        self.dt_maintain_energy = maintain_energy
        return maintain_energy

    def local_aggregate(self, cluster_sat_count: int) -> tuple[float, float]:
        """局部聚合 - 使用真实模型大小计算时延能耗"""
        # 使用真实模型大小
        if self.edge_model:
            real_model_size = self.edge_model.get_model_size_mb()
        else:
            real_model_size = sys_cfg.MODEL_PARAM_SIZE

        # 聚合时延：T_agg_local = λ2 * cluster_sat_count * |w_o(k)| / f_b^total
        aggregate_delay = sys_cfg.LAMBDA_MODEL_AGGREGATION * cluster_sat_count * real_model_size / self.total_cpu_freq
        # 聚合能耗：E_agg_local = P_agg_ES * T_agg_local
        aggregate_energy = sys_cfg.ES_AGGREGATE_POWER * aggregate_delay

        # 更新动态参数
        self.local_aggregate_delay = aggregate_delay
        self.local_aggregate_energy = aggregate_energy

        return aggregate_delay, aggregate_energy

    def transfer_param_to_cc(self) -> tuple[float, float]:
        """向CC传输局部聚合参数 - 使用真实模型大小计算时延能耗"""
        # 使用真实模型大小
        if self.edge_model:
            real_model_size = self.edge_model.get_model_size_mb()
        else:
            real_model_size = sys_cfg.ES_AGGREGATED_MODEL_SIZE

        # 1. 计算ES-CC通信速率：R_b = W_b * log2(1 + η_b,C)
        snr = sys_cfg.SNR_ES_CC + torch.normal(0, env_cfg.CHANNEL_VARIATION_STD, size=(1,)).item()
        comm_rate = sys_cfg.ES_CC_CHANNEL_WIDTH * math.log2(1 + snr)
        # 2. 传输时延：T_trans_cc = |w_b(k)| / R_b
        transfer_delay = real_model_size / comm_rate
        # 3. 传输能耗：E_trans_cc = P_b^tran * T_trans_cc
        transfer_energy = sys_cfg.ES_CC_TRANSMIT_POWER * transfer_delay

        # 更新动态参数
        self.param_transfer_delay_to_cc = transfer_delay
        self.param_transfer_energy_to_cc = transfer_energy

        return transfer_delay, transfer_energy

    def reset_per_iteration(self) -> None:
        """每轮迭代后重置动态参数（保留孪生体和资源分配）"""
        self.dt_creation_delay = 0.0
        self.dt_creation_energy = 0.0
        self.dt_maintain_energy = 0.0
        self.edge_training_delay = 0.0
        self.edge_training_energy = 0.0
        self.local_aggregate_delay = 0.0
        self.local_aggregate_energy = 0.0
        self.param_transfer_delay_to_cc = 0.0
        self.param_transfer_energy_to_cc = 0.0

    def reset_cpu_freq(self) -> None:
        """重置CPU频率状态：恢复可用频率 + 清空孪生体频率分配记录"""
        # 1. 恢复可用CPU频率为总频率（释放所有已分配的孪生体CPU资源）
        self.available_cpu_freq = self.total_cpu_freq
        # 2. 清空孪生体的CPU分配记录（避免下一轮迭代读取到旧数据）
        self.dt_cpu_allocation.clear()

    def get_state(self) -> dict:
        """获取ES当前状态（供环境类汇总，文档POMDP状态空间）"""
        return {
            "id": self.id,
            "total_cpu_freq": self.total_cpu_freq,
            "available_cpu_freq": self.available_cpu_freq,
            "dt_count": len(self.dt_satellites),
            "max_dt_count": self.max_dt_count,
            "cluster_sat_count": len(self.cluster_satellites),
            "dt_cpu_allocation": self.dt_cpu_allocation,
            "dt_creation_delay": self.dt_creation_delay,
            "dt_creation_energy": self.dt_creation_energy,
            "dt_maintain_energy": self.dt_maintain_energy,
            "edge_training_delay": self.edge_training_delay,
            "edge_training_energy": self.edge_training_energy,
            "local_aggregate_delay": self.local_aggregate_delay,
            "local_aggregate_energy": self.local_aggregate_energy,
            "param_transfer_delay_to_cc": self.param_transfer_delay_to_cc,
            "param_transfer_energy_to_cc": self.param_transfer_energy_to_cc,
            "uses_real_model": self.edge_model is not None  # 新增：标记是否使用真实模型
        }


class Central_Cloud:
    """中心云（CC）实体类（云层）- 集成健康模型产生真实全局损失"""

    def __init__(self, dataset_manager=None, health_model=None):
        self.global_model_loss = env_cfg.INITIAL_GLOBAL_LOSS
        self.global_aggregate_delay = 0.0
        self.global_aggregate_energy = 0.0
        self.cc_cpu_freq = 50.0  # CC聚合CPU频率（远高于ES，文档隐含）

        # 存储健康模型和数据集管理器
        self.health_model = health_model
        self.dataset_manager = dataset_manager

        # 为中心云创建全局健康模型
        if health_model and dataset_manager:
            from health_model.model import HealthClassifier
            from health_model.trainer import HealthModelTrainer
            from .aggregator import FederatedAggregator

            self.global_model = HealthClassifier()  # 中心云全局模型
            self.global_trainer = HealthModelTrainer(self.global_model)
            self.federated_aggregator = FederatedAggregator('fedavg')

            # 加载测试数据用于评估全局模型
            self.test_data = dataset_manager.get_data_loader('test', batch_size=32, shuffle=False)
        else:
            self.global_model = None
            print("ℹ️  中心云使用原始聚合模式")

    def global_aggregate(self, es_count: int, edge_servers=None) -> tuple[float, float]:
        """全局聚合 - 简化版本"""
        # 如果启用了健康模型，进行真实的联邦聚合
        if hasattr(self, 'global_model') and self.global_model and edge_servers:
            # 收集所有边缘服务器的模型参数
            client_models = {}
            sample_counts = {}
            total_loss = 0.0
            loss_count = 0

            for es in edge_servers:
                if hasattr(es, 'edge_model') and es.edge_model is not None:
                    client_models[es.id] = es.edge_model.state_dict()
                    sample_counts[es.id] = 100

                    if hasattr(es, 'edge_trainer') and es.edge_trainer.train_loss_history:
                        total_loss += float(es.edge_trainer.train_loss_history[-1])
                        loss_count += 1

            # 执行联邦聚合
            if client_models:
                global_params = self.federated_aggregator.federated_average(client_models, sample_counts)
                self.global_model.load_state_dict(global_params)

            if loss_count > 0:
                self.global_model_loss = total_loss / loss_count
            else:
                # 没有可用训练结果时，保持上一轮损失
                self.global_model_loss = float(self.global_model_loss)
        else:
            # 原始聚合模式
            self.global_model_loss *= 0.92

        # 使用真实模型大小计算时延能耗
        if hasattr(self, 'global_model') and self.global_model:
            real_model_size = self.global_model.get_model_size_mb()
        else:
            real_model_size = sys_cfg.ES_AGGREGATED_MODEL_SIZE

        # 全局聚合时延能耗计算
        aggregate_delay = sys_cfg.LAMBDA_MODEL_AGGREGATION * es_count * real_model_size / self.cc_cpu_freq
        aggregate_energy = sys_cfg.CC_AGGREGATE_POWER * aggregate_delay

        self.global_aggregate_delay = aggregate_delay
        self.global_aggregate_energy = aggregate_energy

        return aggregate_delay, aggregate_energy

    def check_convergence(self) -> bool:
        """检查全局模型是否收敛（文档约束G1）"""
        return self.global_model_loss <= sys_cfg.CONVERGENCE_THRESHOLD

    def get_state(self) -> dict:
        """获取CC当前状态（供环境类汇总，文档POMDP状态空间）"""
        state = {
            "global_model_loss": self.global_model_loss,
            "global_aggregate_delay": self.global_aggregate_delay,
            "global_aggregate_energy": self.global_aggregate_energy,
            "is_converged": self.check_convergence()
        }

        # 新增：标记是否使用真实模型
        if self.global_model:
            state["uses_real_model"] = True
            state["global_model_size"] = self.global_model.get_model_size_mb()
        else:
            state["uses_real_model"] = False
            state["global_model_size"] = sys_cfg.ES_AGGREGATED_MODEL_SIZE

        return state

    def evaluate_global_model(self) -> dict:
        """评估全局模型性能"""
        if self.global_model and hasattr(self, 'global_trainer') and hasattr(self, 'test_data'):
            try:
                eval_results = self.global_trainer.evaluate(self.test_data)
                return {
                    "loss": eval_results['loss'],
                    "accuracy": eval_results.get('accuracy', 0.0),
                    "samples_evaluated": eval_results.get('samples_evaluated', 0)
                }
            except Exception as e:
                print(f"⚠️  全局模型评估失败: {e}")
                return {"error": str(e)}
        else:
            return {"error": "全局模型未初始化"}
