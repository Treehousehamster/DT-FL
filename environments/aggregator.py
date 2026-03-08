# health_model/aggregator.py
"""
联邦学习聚合算法
专注于模型参数聚合，不涉及时延能耗计算
"""

import torch
import torch.nn as nn
from typing import Dict, List, Any
import numpy as np
import logging
from collections import OrderedDict

logger = logging.getLogger(__name__)


class FederatedAggregator:
    """
    联邦学习聚合器
    负责聚合多个本地模型的参数
    """

    def __init__(self, aggregation_method: str = 'fedavg', weighting_scheme: str = 'sample_size'):
        """
        初始化聚合器

        参数:
            aggregation_method: 聚合方法 ('fedavg', 'weighted_avg', 'momentum')
            weighting_scheme: 权重方案 ('sample_size', 'equal', 'custom')
        """
        self.aggregation_method = aggregation_method
        self.weighting_scheme = weighting_scheme
        self.global_round = 0
        self.aggregation_history = []

        logger.info(f"✅ 联邦聚合器初始化: 方法={aggregation_method}, 权重={weighting_scheme}")

    def federated_average(self, client_models: Dict[int, Dict], sample_counts: Dict[int, int] = None) -> Dict[
        str, torch.Tensor]:
        """联邦平均算法 (FedAvg) - 修复类型转换"""
        if not client_models:
            raise ValueError("没有客户端模型可聚合")

        logger.info(f"🌐 开始联邦平均聚合, 客户端数: {len(client_models)}")

        # 如果没有提供样本数，使用等权重
        if sample_counts is None:
            sample_counts = {cid: 1 for cid in client_models.keys()}

        # 计算总样本数
        total_samples = sum(sample_counts.values())
        if total_samples == 0:
            raise ValueError("总样本数为0")

        logger.info(f"📊 聚合样本统计: 总样本={total_samples}, 各客户端样本={sample_counts}")

        # 初始化全局模型参数
        global_params = OrderedDict()
        first_client_id = list(client_models.keys())[0]

        # 初始化参数结构，确保使用float32
        for key in client_models[first_client_id].keys():
            # 使用第一个客户端的参数作为模板，但转换为float32
            param = client_models[first_client_id][key]
            global_params[key] = torch.zeros_like(param, dtype=torch.float32)

        # 加权平均
        for client_id, model_params in client_models.items():
            client_weight = sample_counts[client_id] / total_samples

            logger.debug(f"  客户端 {client_id}: 权重={client_weight:.4f}, 样本数={sample_counts[client_id]}")

            for key in global_params.keys():
                if key in model_params:
                    # 确保参数是float32类型
                    param = model_params[key]
                    if param.dtype != torch.float32:
                        param = param.float()
                    global_params[key] += client_weight * param
                else:
                    logger.warning(f"⚠️  客户端 {client_id} 缺少参数 {key}")

        # 记录聚合历史
        aggregation_info = {
            'round': self.global_round,
            'num_clients': len(client_models),
            'total_samples': total_samples,
            'method': 'fedavg'
        }
        self.aggregation_history.append(aggregation_info)
        self.global_round += 1

        logger.info(f"✅ 联邦平均完成: 轮次={self.global_round}, 聚合参数数={len(global_params)}")

        return global_params

    def weighted_federated_average(self, client_models: Dict[int, Dict],
                                   client_weights: Dict[int, float]) -> Dict[str, torch.Tensor]:
        """
        加权联邦平均

        参数:
            client_models: 客户端模型参数
            client_weights: 客户端权重 {client_id: weight}

        返回:
            聚合后的全局模型参数
        """
        # 权重归一化
        total_weight = sum(client_weights.values())
        if total_weight == 0:
            raise ValueError("权重总和为0")

        normalized_weights = {cid: w / total_weight for cid, w in client_weights.items()}

        logger.info(f"⚖️ 开始加权联邦平均, 权重: {normalized_weights}")

        # 初始化全局参数
        global_params = OrderedDict()
        first_client_id = list(client_models.keys())[0]

        for key in client_models[first_client_id].keys():
            global_params[key] = torch.zeros_like(client_models[first_client_id][key])

        # 加权聚合
        for client_id, model_params in client_models.items():
            weight = normalized_weights[client_id]

            for key in global_params.keys():
                if key in model_params:
                    global_params[key] += weight * model_params[key]

        logger.info("✅ 加权联邦平均完成")
        return global_params

    def momentum_aggregation(self, client_models: Dict[int, Dict],
                             sample_counts: Dict[int, int],
                             previous_global_model: Dict[str, torch.Tensor],
                             momentum: float = 0.9) -> Dict[str, torch.Tensor]:
        """
        带动量的联邦平均

        参数:
            client_models: 客户端模型参数
            sample_counts: 样本数量
            previous_global_model: 上一轮全局模型
            momentum: 动量系数

        返回:
            聚合后的全局模型参数
        """
        # 先进行普通联邦平均
        fedavg_params = self.federated_average(client_models, sample_counts)

        # 应用动量
        momentum_params = OrderedDict()

        for key in fedavg_params.keys():
            if key in previous_global_model:
                # 新参数 = momentum * 旧参数 + (1 - momentum) * 新平均参数
                momentum_params[key] = (momentum * previous_global_model[key] +
                                        (1 - momentum) * fedavg_params[key])
            else:
                momentum_params[key] = fedavg_params[key]
                logger.warning(f"⚠️  上一轮全局模型缺少参数 {key}，使用新参数")

        logger.info(f"🎯 动量聚合完成: momentum={momentum}")
        return momentum_params

    def aggregate(self, client_models: Dict[int, Dict],
                  aggregation_weights: Dict[int, Any] = None,
                  **kwargs) -> Dict[str, torch.Tensor]:
        """
        通用聚合接口

        参数:
            client_models: 客户端模型参数
            aggregation_weights: 聚合权重（样本数或自定义权重）
            **kwargs: 其他参数

        返回:
            聚合后的全局模型参数
        """
        if self.aggregation_method == 'fedavg':
            return self.federated_average(client_models, aggregation_weights)

        elif self.aggregation_method == 'weighted_avg':
            if aggregation_weights is None:
                logger.warning("⚠️  加权平均需要权重，回退到联邦平均")
                return self.federated_average(client_models)
            return self.weighted_federated_average(client_models, aggregation_weights)

        elif self.aggregation_method == 'momentum':
            previous_model = kwargs.get('previous_global_model')
            momentum = kwargs.get('momentum', 0.9)

            if previous_model is None:
                logger.warning("⚠️  动量聚合需要上一轮模型，回退到联邦平均")
                return self.federated_average(client_models, aggregation_weights)

            return self.momentum_aggregation(client_models, aggregation_weights,
                                             previous_model, momentum)

        else:
            logger.warning(f"⚠️  未知聚合方法: {self.aggregation_method}，使用联邦平均")
            return self.federated_average(client_models, aggregation_weights)

    def compute_model_similarity(self, model1: Dict[str, torch.Tensor],
                                 model2: Dict[str, torch.Tensor]) -> float:
        """
        计算两个模型的相似度（余弦相似度）

        参数:
            model1: 第一个模型参数
            model2: 第二个模型参数

        返回:
            相似度得分 (0-1)
        """
        if model1.keys() != model2.keys():
            logger.warning("⚠️  模型结构不匹配，无法计算相似度")
            return 0.0

        similarities = []

        for key in model1.keys():
            # 展平参数
            params1 = model1[key].flatten()
            params2 = model2[key].flatten()

            # 计算余弦相似度
            if torch.norm(params1) > 0 and torch.norm(params2) > 0:
                cosine_sim = torch.dot(params1, params2) / (torch.norm(params1) * torch.norm(params2))
                similarities.append(cosine_sim.item())
            else:
                similarities.append(0.0)

        avg_similarity = np.mean(similarities) if similarities else 0.0
        return max(0.0, min(1.0, avg_similarity))

    def detect_anomalous_clients(self, client_models: Dict[int, Dict],
                                 global_model: Dict[str, torch.Tensor],
                                 similarity_threshold: float = 0.5) -> List[int]:
        """
        检测异常客户端（与全局模型差异过大）

        参数:
            client_models: 客户端模型
            global_model: 全局模型
            similarity_threshold: 相似度阈值

        返回:
            异常客户端ID列表
        """
        anomalous_clients = []

        for client_id, client_model in client_models.items():
            similarity = self.compute_model_similarity(client_model, global_model)

            if similarity < similarity_threshold:
                anomalous_clients.append(client_id)
                logger.warning(f"🚨 检测到异常客户端 {client_id}: 相似度={similarity:.3f}")

        if anomalous_clients:
            logger.info(f"🔍 检测到 {len(anomalous_clients)} 个异常客户端: {anomalous_clients}")

        return anomalous_clients

    def robust_aggregation(self, client_models: Dict[int, Dict],
                           sample_counts: Dict[int, int],
                           robustness_threshold: float = 0.3) -> Dict[str, torch.Tensor]:
        """
        鲁棒聚合（排除异常客户端）

        参数:
            client_models: 客户端模型
            sample_counts: 样本数量
            robustness_threshold: 鲁棒性阈值

        返回:
            聚合后的全局模型参数
        """
        if len(client_models) < 2:
            logger.warning("⚠️  客户端数不足，无法进行鲁棒聚合")
            return self.federated_average(client_models, sample_counts)

        # 先进行普通聚合得到参考模型
        reference_model = self.federated_average(client_models, sample_counts)

        # 检测异常客户端
        anomalous_clients = self.detect_anomalous_clients(client_models, reference_model, robustness_threshold)

        # 排除异常客户端后重新聚合
        valid_clients = {cid: model for cid, model in client_models.items()
                         if cid not in anomalous_clients}
        valid_sample_counts = {cid: count for cid, count in sample_counts.items()
                               if cid not in anomalous_clients}

        if not valid_clients:
            logger.warning("⚠️  所有客户端都被排除，使用原始聚合")
            return reference_model

        logger.info(f"🛡️  鲁棒聚合: 排除 {len(anomalous_clients)} 个异常客户端")
        robust_model = self.federated_average(valid_clients, valid_sample_counts)

        return robust_model

    def get_aggregation_statistics(self) -> Dict[str, Any]:
        """获取聚合统计信息"""
        if not self.aggregation_history:
            return {"rounds": 0}

        recent_round = self.aggregation_history[-1]
        stats = {
            "total_rounds": len(self.aggregation_history),
            "recent_round": recent_round,
            "average_clients_per_round": np.mean([r['num_clients'] for r in self.aggregation_history]),
            "total_samples_aggregated": sum([r.get('total_samples', 0) for r in self.aggregation_history])
        }

        return stats

    def reset(self):
        """重置聚合器状态"""
        self.global_round = 0
        self.aggregation_history = []
        logger.info("🔄 聚合器状态已重置")


# 便捷函数
def create_aggregator(method: str = 'fedavg', **kwargs) -> FederatedAggregator:
    """创建聚合器工厂函数"""
    return FederatedAggregator(aggregation_method=method, **kwargs)


def average_models(client_models: List[Dict[str, torch.Tensor]],
                   weights: List[float] = None) -> Dict[str, torch.Tensor]:
    """
    简单模型平均（便捷函数）

    参数:
        client_models: 客户端模型列表
        weights: 权重列表（可选）

    返回:
        平均后的模型参数
    """
    if not client_models:
        raise ValueError("模型列表为空")

    if weights is None:
        weights = [1.0 / len(client_models)] * len(client_models)

    if len(client_models) != len(weights):
        raise ValueError("模型数和权重数不匹配")

    # 归一化权重
    total_weight = sum(weights)
    normalized_weights = [w / total_weight for w in weights]

    # 平均参数
    averaged_params = OrderedDict()
    for key in client_models[0].keys():
        averaged_params[key] = torch.zeros_like(client_models[0][key])

        for i, model in enumerate(client_models):
            if key in model:
                averaged_params[key] += normalized_weights[i] * model[key]

    return averaged_params


# 测试代码
if __name__ == "__main__":
    print("🧪 测试联邦聚合器...")

    try:
        # 创建测试模型参数
        def create_dummy_model_params():
            """创建虚拟模型参数用于测试"""
            return {
                'layer1.weight': torch.randn(10, 5),
                'layer1.bias': torch.randn(10),
                'layer2.weight': torch.randn(2, 10),
                'layer2.bias': torch.randn(2)
            }


        # 创建多个客户端模型
        client_models = {
            1: create_dummy_model_params(),
            2: create_dummy_model_params(),
            3: create_dummy_model_params()
        }

        sample_counts = {1: 100, 2: 150, 3: 200}  # 客户端样本数

        # 测试联邦平均
        aggregator = create_aggregator('fedavg')
        global_model = aggregator.federated_average(client_models, sample_counts)
        print("✅ 联邦平均测试通过")

        # 测试加权平均
        client_weights = {1: 0.2, 2: 0.3, 3: 0.5}
        weighted_model = aggregator.weighted_federated_average(client_models, client_weights)
        print("✅ 加权联邦平均测试通过")

        # 测试模型相似度
        similarity = aggregator.compute_model_similarity(client_models[1], client_models[2])
        print(f"✅ 模型相似度计算: {similarity:.3f}")

        # 测试异常检测
        anomalous_clients = aggregator.detect_anomalous_clients(client_models, global_model)
        print(f"✅ 异常检测测试通过: 检测到 {len(anomalous_clients)} 个异常客户端")

        # 测试鲁棒聚合
        robust_model = aggregator.robust_aggregation(client_models, sample_counts)
        print("✅ 鲁棒聚合测试通过")

        # 测试统计信息
        stats = aggregator.get_aggregation_statistics()
        print(f"📊 聚合统计: {stats}")

        # 测试便捷函数
        models_list = list(client_models.values())
        simple_avg = average_models(models_list)
        print("✅ 便捷函数测试通过")

        print("🎉 所有聚合器测试通过！")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback

        traceback.print_exc()
