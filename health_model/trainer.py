# health_model/trainer.py
"""
简洁高效的健康模型训练器
专注于产生真实的训练损失和准确率
只计算两个核心指标：损失（loss）和准确率（accuracy）
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
from typing import Dict, List, Optional
from torch.utils.data import DataLoader, Dataset

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HealthModelTrainer:
    """
    健康模型训练器
    只做两件事：
    1. 训练模型，返回损失和准确率
    2. 评估模型，返回损失和准确率
    """

    def __init__(self, model, learning_rate: float = 0.001, device: str = None):
        """
        初始化训练器

        参数:
            model: 健康分类模型实例
            learning_rate: 学习率
            device: 训练设备 ('cpu' 或 'cuda')
        """
        self.model = model

        # 设备选择：优先GPU
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.model.to(self.device)

        # 训练组件 - 简化到最基本
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # 训练历史 - 只记录损失和准确率
        self.train_loss_history = []
        self.train_acc_history = []
        self.val_loss_history = []
        self.val_acc_history = []

        logger.info(f"✅ 健康模型训练器初始化完成 (设备: {self.device})")

    def compute_metrics(self, data_loader: DataLoader) -> Dict[str, float]:
        """
        计算模型在一个数据加载器上的损失和准确率

        参数:
            data_loader: 数据加载器

        返回:
            包含损失和准确率的字典
        """
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for data, targets in data_loader:
                data, targets = data.to(self.device), targets.to(self.device)

                # 前向传播
                outputs = self.model(data)

                # 计算损失
                loss = self.criterion(outputs, targets)
                total_loss += loss.item() * data.size(0)

                # 计算准确率
                _, predicted = outputs.max(1)
                total_correct += predicted.eq(targets).sum().item()
                total_samples += targets.size(0)

        # 计算平均指标
        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        accuracy = 100.0 * total_correct / total_samples if total_samples > 0 else 0

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'samples': total_samples,
            'correct': total_correct
        }

    def train_one_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        训练一个epoch

        参数:
            train_loader: 训练数据加载器

        返回:
            当前epoch的训练指标
        """
        self.model.train()
        epoch_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_idx, (data, targets) in enumerate(train_loader):
            # 移动到设备
            data, targets = data.to(self.device), targets.to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(data)

            # 计算损失
            loss = self.criterion(outputs, targets)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 统计
            epoch_loss += loss.item() * data.size(0)
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(targets).sum().item()
            total_samples += targets.size(0)

        # 计算epoch指标
        avg_loss = epoch_loss / total_samples if total_samples > 0 else 0
        accuracy = 100.0 * total_correct / total_samples if total_samples > 0 else 0

        # 记录历史
        self.train_loss_history.append(avg_loss)
        self.train_acc_history.append(accuracy)

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'samples': total_samples
        }

    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        验证模型

        参数:
            val_loader: 验证数据加载器

        返回:
            验证指标
        """
        metrics = self.compute_metrics(val_loader)

        # 记录验证历史
        self.val_loss_history.append(metrics['loss'])
        self.val_acc_history.append(metrics['accuracy'])

        return metrics

    def train(self,
              train_dataset: Dataset,
              val_dataset: Optional[Dataset] = None,
              epochs: int = 10,
              batch_size: int = 32,
              early_stop_patience: int = 5) -> Dict[str, List[float]]:
        """
        训练模型

        参数:
            train_dataset: 训练数据集
            val_dataset: 验证数据集（可选）
            epochs: 训练轮数
            batch_size: 批次大小
            early_stop_patience: 早停耐心值

        返回:
            训练历史（损失和准确率）
        """
        logger.info(f"🚀 开始训练模型")
        logger.info(f"   训练样本: {len(train_dataset)}")
        logger.info(f"   验证样本: {len(val_dataset) if val_dataset else '无'}")
        logger.info(f"   训练轮数: {epochs}")

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )

        val_loader = None
        if val_dataset:
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False
            )

        # 训练循环
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):
            # 训练一个epoch
            train_metrics = self.train_one_epoch(train_loader)

            # 验证（如果有）
            if val_loader:
                val_metrics = self.validate(val_loader)

                # 输出进度
                logger.info(f"Epoch {epoch+1:3d}/{epochs} | "
                           f"训练损失: {train_metrics['loss']:.4f} | "
                           f"训练准确率: {train_metrics['accuracy']:.2f}% | "
                           f"验证损失: {val_metrics['loss']:.4f} | "
                           f"验证准确率: {val_metrics['accuracy']:.2f}%")

                # 早停检查
                if val_metrics['loss'] < best_val_loss:
                    best_val_loss = val_metrics['loss']
                    patience_counter = 0
                    # 保存最佳模型
                    self.best_model_state = self.model.state_dict()
                else:
                    patience_counter += 1
                    if patience_counter >= early_stop_patience:
                        logger.info(f"🛑 早停触发于epoch {epoch+1}")
                        # 加载最佳模型
                        self.model.load_state_dict(self.best_model_state)
                        break
            else:
                # 如果没有验证集，只输出训练指标
                logger.info(f"Epoch {epoch+1:3d}/{epochs} | "
                           f"训练损失: {train_metrics['loss']:.4f} | "
                           f"训练准确率: {train_metrics['accuracy']:.2f}%")

        logger.info(f"🎯 训练完成")

        # 返回训练历史
        return {
            'train_loss': self.train_loss_history,
            'train_acc': self.train_acc_history,
            'val_loss': self.val_loss_history,
            'val_acc': self.val_acc_history
        }

    def evaluate(self, test_dataset: Dataset, batch_size: int = 32) -> Dict[str, float]:
        """
        评估模型

        参数:
            test_dataset: 测试数据集
            batch_size: 批次大小

        返回:
            评估指标（损失和准确率）
        """
        logger.info(f"🔍 评估模型")

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False
        )

        test_metrics = self.compute_metrics(test_loader)

        logger.info(f"✅ 评估完成:")
        logger.info(f"   测试损失: {test_metrics['loss']:.4f}")
        logger.info(f"   测试准确率: {test_metrics['accuracy']:.2f}%")

        return test_metrics

    def get_final_metrics(self) -> Dict[str, float]:
        """
        获取最终训练指标

        返回:
            最终训练和验证指标
        """
        if not self.train_loss_history:
            return {
                'train_loss': 0.0,
                'train_acc': 0.0,
                'val_loss': 0.0,
                'val_acc': 0.0
            }

        result = {
            'final_train_loss': self.train_loss_history[-1],
            'final_train_acc': self.train_acc_history[-1],
            'epochs_trained': len(self.train_loss_history)
        }

        if self.val_loss_history:
            result['final_val_loss'] = self.val_loss_history[-1]
            result['final_val_acc'] = self.val_acc_history[-1]
            result['best_val_loss'] = min(self.val_loss_history)
            result['best_val_acc'] = max(self.val_acc_history)

        return result


# 简单训练器（用于快速测试）
class SimpleTrainer:
    """
    极简训练器
    用于联邦学习场景中的本地训练
    """

    def __init__(self, model, learning_rate: float = 0.001):
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

    def train_local(self, train_data: Dataset, epochs: int = 3) -> Dict[str, float]:
        """
        本地训练

        参数:
            train_data: 训练数据
            epochs: 训练轮数

        返回:
            训练指标
        """
        self.model.train()
        train_loader = DataLoader(train_data, batch_size=16, shuffle=True)

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for epoch in range(epochs):
            for data, targets in train_loader:
                data, targets = data.to(self.device), targets.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(data)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()

                # 统计（只计算最后一个epoch的）
                if epoch == epochs - 1:
                    total_loss += loss.item() * data.size(0)
                    _, predicted = outputs.max(1)
                    total_correct += predicted.eq(targets).sum().item()
                    total_samples += targets.size(0)

        # 计算最终指标
        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        accuracy = 100.0 * total_correct / total_samples if total_samples > 0 else 0

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'samples': total_samples
        }


# 测试代码
if __name__ == "__main__":
    print("🧪 测试简洁健康模型训练器...")
    print("=" * 60)

    try:
        # 导入必要的模块
        from health_model.dataset import DatasetManager
        from health_model.model import HealthClassifier

        # 1. 创建数据集管理器
        print("📊 创建数据集管理器...")
        dataset_manager = DatasetManager()

        # 2. 划分数据集
        print("🔀 划分数据集...")
        splits = dataset_manager.split_dataset(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15
        )

        # 3. 为卫星分配数据
        print("📡 为卫星分配训练数据...")
        satellite_train_data = dataset_manager.get_data_for_satellite(
            satellite_id=1,
            num_samples=200,
            split='train',
            variation=0.2
        )

        satellite_val_data = dataset_manager.get_data_for_satellite(
            satellite_id=1001,
            num_samples=50,
            split='val',
            variation=0.1
        )

        satellite_test_data = dataset_manager.get_data_for_satellite(
            satellite_id=2001,
            num_samples=50,
            split='test',
            variation=0.1
        )

        print(f"✅ 数据分配完成:")
        print(f"   训练数据: {len(satellite_train_data)} 样本")
        print(f"   验证数据: {len(satellite_val_data)} 样本")
        print(f"   测试数据: {len(satellite_test_data)} 样本")

        # 4. 检查数据类别分布
        train_labels = satellite_train_data.labels.numpy()
        unique, counts = np.unique(train_labels, return_counts=True)
        print(f"   训练集类别分布: {dict(zip(unique, counts))}")

        # 5. 创建模型
        print("🔧 创建健康分类模型...")
        model = HealthClassifier(mode='standard')  # 使用标准模式

        # 6. 创建训练器
        print("⚙️ 创建训练器...")
        trainer = HealthModelTrainer(model, learning_rate=0.001)

        # 7. 训练模型
        print("\n🚀 开始训练模型...")
        print("-" * 80)

        history = trainer.train(
            train_dataset=satellite_train_data,
            val_dataset=satellite_val_data,
            epochs=30,  # 增加训练轮数
            batch_size=16,
            early_stop_patience=10
        )

        # 8. 评估模型
        print("\n🔍 在测试集上评估模型...")
        test_metrics = trainer.evaluate(satellite_test_data, batch_size=16)

        # 9. 获取最终指标
        final_metrics = trainer.get_final_metrics()

        # 10. 显示结果
        print("\n" + "=" * 60)
        print("📊 训练结果总结:")
        print("-" * 60)

        print(f"📈 最终训练损失: {final_metrics['final_train_loss']:.4f}")
        print(f"📈 最终训练准确率: {final_metrics['final_train_acc']:.2f}%")

        if 'final_val_loss' in final_metrics:
            print(f"📊 最终验证损失: {final_metrics['final_val_loss']:.4f}")
            print(f"📊 最终验证准确率: {final_metrics['final_val_acc']:.2f}%")
            print(f"🏆 最佳验证损失: {final_metrics['best_val_loss']:.4f}")
            print(f"🏆 最佳验证准确率: {final_metrics['best_val_acc']:.2f}%")

        print(f"🎯 测试损失: {test_metrics['loss']:.4f}")
        print(f"🎯 测试准确率: {test_metrics['accuracy']:.2f}%")
        print(f"⏱️  实际训练轮数: {final_metrics['epochs_trained']}")

        print("\n" + "=" * 60)
        print("✅ 训练器测试完成！")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
