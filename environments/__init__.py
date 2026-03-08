# environments/__init__.py
"""
环境模块
包含强化学习环境、实体类和联邦聚合算法
"""

from .entities import LEO_Satellite, Edge_Server, Central_Cloud
from .aggregator import FederatedAggregator, average_models
from .rl_env import DTFL_SatelliteEnv
from .cluster import SatelliteClustering

__all__ = [
    'LEO_Satellite',
    'Edge_Server',
    'Central_Cloud',
    'FederatedAggregator',
    'average_models',
    'DTFL_SatelliteEnv',
    'SatelliteClustering'
]

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "卫星联邦学习环境模块"
