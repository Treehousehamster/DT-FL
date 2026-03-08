# health_model/__init__.py
"""
健康模型模块
提供卫星健康分类模型的数据集、模型、训练器和聚合器
"""

from .dataset import DatasetManager, SatelliteHealthDataset
from .model import HealthClassifier,  create_health_model
from .trainer import HealthModelTrainer

# 定义导出的公共接口
__all__ = [
    # 数据集相关
    'DatasetManager',
    'SatelliteHealthDataset',

    # 模型相关
    'HealthClassifier',
    'create_health_model',

    # 训练相关
    'HealthModelTrainer',

]

# 版本信息
__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "卫星健康分类模型模块"

# 导入时的初始化日志
import logging

logging.getLogger(__name__).info("✅ 健康模型模块加载完成")