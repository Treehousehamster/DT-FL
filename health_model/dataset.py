# health_model/dataset.py
"""
卫星健康数据集加载和预处理
专注于提供真实数据量用于时延计算
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config.environment_config import EnvironmentConfig
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SatelliteHealthDataset(Dataset):
    """
    卫星健康数据集PyTorch封装
    提供真实数据用于模型训练
    """

    def __init__(self, features, labels, feature_names=None):
        """
        参数:
            features: 特征数组 [n_samples, n_features]
            labels: 标签数组 [n_samples]
            feature_names: 特征名称列表
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.feature_names = feature_names
        self.num_samples = len(features)

        logger.info(f"📊 创建数据集: {self.num_samples} 样本, {self.features.shape[1]} 特征")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

    def get_feature_dim(self):
        """获取特征维度"""
        return self.features.shape[1]

    def get_data_size_mb(self, scaling_factor=None) -> float:
        """计算数据集大小（MB）- 应用放大因子"""
        # 计算真实内存占用
        features_size_bytes = self.features.nelement() * self.features.element_size()
        labels_size_bytes = self.labels.nelement() * self.labels.element_size()
        real_size_bytes = features_size_bytes + labels_size_bytes

        # 转换为MB
        real_size_mb = real_size_bytes / (1024 * 1024)

        # 使用放大因子
        if scaling_factor is None:
            env_cfg = EnvironmentConfig()
            scaling_factor = env_cfg.DATA_SCALING_FACTOR

        # 放大数据量
        scaled_size_mb = real_size_mb * scaling_factor

        logger.info(f"📊 数据大小: 原始={real_size_mb:.6f}MB, 放大{scaling_factor}倍={scaled_size_mb:.2f}MB")

        return scaled_size_mb

    def get_sample_count(self):
        """获取样本数量 - 用于时延计算"""
        return self.num_samples

    def get_class_distribution(self):
        """获取类别分布"""
        unique, counts = torch.unique(self.labels, return_counts=True)
        distribution = dict(zip(unique.tolist(), counts.tolist()))
        logger.info(f"📈 类别分布: {distribution}")
        return distribution


class DatasetManager:
    """
    数据集管理器
    负责加载、预处理和分配卫星健康数据
    """

    def __init__(self, csv_path='E:\python_workplace\DT-FL\health_model\satellite_health_dataset.csv', config=None):
        """
        参数:
            csv_path: CSV文件路径
            config: 数据配置（可选）
        """
        self.csv_path = csv_path
        self.config = config or {}

        # 数据存储
        self.raw_df = None
        self.processed_data = None
        self.scaler = None
        self.splits = {}  # 存储划分后的数据集

        # 加载数据
        self._load_data()
        self._preprocess_data()

        logger.info("✅ 数据集管理器初始化完成")

    def _load_data(self):
        """加载CSV数据"""
        try:
            self.raw_df = pd.read_csv(self.csv_path)
            logger.info(f"📁 成功加载数据: {self.csv_path}")
            logger.info(f"📊 数据形状: {self.raw_df.shape}")

            # 显示基本信息
            if self.raw_df is not None:
                logger.info(f"📋 数据列: {list(self.raw_df.columns)}")
                logger.info(f"📋 前5行数据:\n{self.raw_df.head()}")

        except Exception as e:
            logger.error(f"❌ 加载数据失败: {e}")
            raise

    def _preprocess_data(self):
        """数据预处理"""
        if self.raw_df is None:
            raise ValueError("未加载数据，无法进行预处理")

        logger.info("🔧 开始数据预处理...")

        # 配置参数
        feature_columns = self.config.get('feature_columns', [
            'time_since_launch', 'orbital_altitude', 'battery_voltage',
            'solar_panel_temperature', 'attitude_control_error',
            'data_transmission_rate', 'thermal_control_status'
        ])
        label_column = self.config.get('label_column', 'satellite_health')

        # 检查必要的列
        missing_features = [col for col in feature_columns if col not in self.raw_df.columns]
        if missing_features:
            logger.warning(f"⚠️  缺失特征列: {missing_features}，使用可用列")
            feature_columns = [col for col in feature_columns if col in self.raw_df.columns]

        if label_column not in self.raw_df.columns:
            raise ValueError(f"标签列 '{label_column}' 不存在")

        # 提取特征和标签
        features = self.raw_df[feature_columns].values
        labels = self.raw_df[label_column].values

        # 处理缺失值
        if np.isnan(features).any():
            logger.info("🔧 处理缺失值...")
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy='median')
            features = imputer.fit_transform(features)

        # 特征标准化
        if self.config.get('normalize_features', True):
            logger.info("🔧 标准化特征...")
            self.scaler = StandardScaler()
            features = self.scaler.fit_transform(features)

        self.processed_data = {
            'features': features,
            'labels': labels,
            'feature_names': feature_columns,
            'label_name': label_column
        }

        logger.info(f"✅ 预处理完成: {features.shape[0]} 样本, {features.shape[1]} 特征")
        logger.info(f"📊 标签分布: {np.unique(labels, return_counts=True)}")

    def split_dataset(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_state=42):
        """
        划分训练集、验证集、测试集

        参数:
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            random_state: 随机种子
        """
        if self.processed_data is None:
            raise ValueError("数据未处理，请先调用_preprocess_data()")

        # 验证比例
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"比例之和必须为1.0，当前为{total_ratio}")

        features = self.processed_data['features']
        labels = self.processed_data['labels']

        logger.info("🔀 划分数据集...")

        # 先分训练集和临时集
        X_temp, X_test, y_temp, y_test = train_test_split(
            features, labels,
            test_size=test_ratio,
            random_state=random_state,
            stratify=labels
        )

        # 从临时集中分验证集
        val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_ratio_adjusted,
            random_state=random_state,
            stratify=y_temp
        )

        # 创建数据集对象
        self.splits = {
            'train': SatelliteHealthDataset(X_train, y_train, self.processed_data['feature_names']),
            'val': SatelliteHealthDataset(X_val, y_val, self.processed_data['feature_names']),
            'test': SatelliteHealthDataset(X_test, y_test, self.processed_data['feature_names'])
        }

        # 记录划分结果
        logger.info("✅ 数据集划分完成")
        for split_name, dataset in self.splits.items():
            dist = dataset.get_class_distribution()
            size_mb = dataset.get_data_size_mb()
            logger.info(f"   {split_name}: {len(dataset)} 样本, {size_mb:.2f} MB, 分布: {dist}")

        return self.splits

    def get_data_for_satellite(self, satellite_id, num_samples=200, split='train',
                               random_state=None, variation=0.2):
        """
        为指定卫星分配数据

        参数:
            satellite_id: 卫星ID
            num_samples: 基础样本数量
            split: 数据分割
            random_state: 随机种子
            variation: 变异系数，0.0表示无变异，0.2表示±20%
        """
        if split not in self.splits:
            self.split_dataset()

        dataset = self.splits[split]

        # 如果指定了变异系数，计算实际样本数
        if variation > 0:
            # 使用卫星ID作为种子，确保可重复
            rng = np.random.RandomState(random_state or satellite_id)
            min_samples = int(num_samples * (1 - variation))
            max_samples = int(num_samples * (1 + variation))
            actual_samples = rng.randint(min_samples, max_samples + 1)
        else:
            actual_samples = num_samples

        # 确保不超过可用样本数
        actual_samples = min(actual_samples, len(dataset))

        rng = np.random.RandomState(random_state or satellite_id)
        indices = rng.choice(len(dataset), actual_samples, replace=False)
        features = dataset.features[indices]
        labels = dataset.labels[indices]

        satellite_dataset = SatelliteHealthDataset(
            features.numpy(),
            labels.numpy(),
            dataset.feature_names
        )

        logger.info(f"📡 为卫星{satellite_id}分配{actual_samples}个{split}样本 "
                    f"({satellite_dataset.get_data_size_mb():.2f} MB)")

        return satellite_dataset

    def get_data_loader(self, split='train', batch_size=32, shuffle=True, num_workers=0):
        """
        获取PyTorch DataLoader

        参数:
            split: 数据分割
            batch_size: 批次大小
            shuffle: 是否打乱
            num_workers: 工作进程数
        """
        if split not in self.splits:
            self.split_dataset()

        dataset = self.splits[split]
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers
        )

    def get_dataset_info(self):
        """获取数据集完整信息"""
        if self.processed_data is None:
            return {"状态": "数据未处理"}

        info = {
            '总样本数': len(self.processed_data['features']),
            '特征数': self.processed_data['features'].shape[1],
            '特征名': self.processed_data['feature_names'],
            '标签名': self.processed_data['label_name'],
            '类别数': len(np.unique(self.processed_data['labels']))
        }

        if self.splits:
            for split_name, dataset in self.splits.items():
                info[f'{split_name}_样本数'] = len(dataset)
                info[f'{split_name}_大小_MB'] = dataset.get_data_size_mb()

        return info

    def get_feature_statistics(self):
        """获取特征统计信息"""
        if self.processed_data is None:
            return {}

        features = self.processed_data['features']
        stats = {}

        for i, feature_name in enumerate(self.processed_data['feature_names']):
            feature_data = features[:, i]
            stats[feature_name] = {
                '均值': np.mean(feature_data),
                '标准差': np.std(feature_data),
                '最小值': np.min(feature_data),
                '最大值': np.max(feature_data)
            }

        return stats


# 测试代码
if __name__ == "__main__":
    print("🧪 测试数据集管理器...")

    try:
        # 创建数据集管理器
        manager = DatasetManager()

        # 显示基本信息
        info = manager.get_dataset_info()
        print("📊 数据集信息:")
        for key, value in info.items():
            print(f"  {key}: {value}")

        # 显示特征统计
        stats = manager.get_feature_statistics()
        print("\n📈 特征统计:")
        for feature, stat in stats.items():
            print(f"  {feature}: 均值={stat['均值']:.2f}, 标准差={stat['标准差']:.2f}")

        # 划分数据集
        splits = manager.split_dataset()

        # 测试为卫星分配数据
        satellite_data = manager.get_data_for_satellite(
            satellite_id=1,
            num_samples=200,
            split='train'
        )
        print(f"\n✅ 卫星数据分配测试通过")
        print(f"   样本数: {len(satellite_data)}")
        print(f"   数据大小: {satellite_data.get_data_size_mb():.2f} MB")
        print(f"   特征维度: {satellite_data.get_feature_dim()}")

        # 测试数据加载器
        train_loader = manager.get_data_loader('train', batch_size=16)
        print(f"\n✅ 数据加载器创建成功")

        # 测试一个批次
        for batch_idx, (features, labels) in enumerate(train_loader):
            print(f"📦 批次 {batch_idx}: 特征{features.shape}, 标签{labels.shape}")
            if batch_idx == 0:  # 只显示第一个批次
                break

        print("\n🎉 数据集管理器测试通过！")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback

        traceback.print_exc()
