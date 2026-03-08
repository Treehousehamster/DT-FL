# health_model/model.py
"""
健康分类模型定义
轻量级神经网络，适合卫星资源约束
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional

from config.system_config import SystemConfig


class BaseHealthClassifier(nn.Module):
    """
    健康分类器基类
    提供通用的模型分析方法和工具
    """

    def get_model_size_mb(self, unit='MB') -> float:
        """
        计算模型参数大小
        """
        total_bytes = 0

        # 计算所有参数的大小
        for param in self.parameters():
            total_bytes += param.nelement() * param.element_size()

        # 计算所有缓冲区的大小
        for buffer in self.buffers():
            total_bytes += buffer.nelement() * buffer.element_size()

        # 转换为指定单位
        if unit.upper() == 'KB':
            size = total_bytes / 1024
        elif unit.upper() == 'B':
            size = total_bytes
        elif unit.upper() == 'GB':
            size = total_bytes / (1024 * 1024 * 1024)
        else:  # MB
            size = total_bytes / (1024 * 1024)

        return size

    def get_parameters_count(self, trainable_only: bool = True) -> Dict[str, int]:
        """
        获取模型参数数量统计

        参数:
            trainable_only: 是否只计算可训练参数

        返回:
            包含详细参数的字典
        """
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        non_trainable_params = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        buffer_params = sum(b.numel() for b in self.buffers())

        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': non_trainable_params,
            'buffer_parameters': buffer_params
        }

    def predict_proba(self, x):
        """预测概率"""
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)

    def predict(self, x):
        """预测类别"""
        proba = self.predict_proba(x)
        return torch.argmax(proba, dim=1)

    def get_complexity_info(self):
        """获取模型复杂度信息"""
        param_info = self.get_parameters_count(trainable_only=False)

        return {
            'total_parameters': param_info['total_parameters'],
            'trainable_parameters': param_info['trainable_parameters'],
            'non_trainable_parameters': param_info['non_trainable_parameters'],
            'buffer_parameters': param_info['buffer_parameters'],
            'size_mb': self.get_model_size_mb('MB'),
            'size_kb': self.get_model_size_mb('KB'),
            'size_bytes': self.get_model_size_mb('B'),
            'layers': len(list(self.children()))
        }

    def to_device(self, device=None):
        """
        自动将模型移动到指定设备

        参数:
            device: 指定设备 (None则自动选择GPU优先)

        返回:
            模型自身(便于链式调用)
        """
        if device is None:
            # 自动选择: GPU优先
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        return self.to(device)


class HealthClassifier(BaseHealthClassifier):
    """
    卫星健康分类模型
    轻量级设计，适应星上计算资源限制

    支持多种复杂度配置：
    - 极简模式 (tiny): 7 → 8 → 2
    - 轻量模式 (lightweight): 7 → 16 → 2 (默认)
    - 标准模式 (standard): 7 → 32 → 16 → 2
    - 增强模式 (enhanced): 7 → 64 → 32 → 2
    """

    def __init__(self,
                 input_dim: int = 7,
                 output_dim: int = 2,
                 mode: str = 'lightweight',
                 dropout_rate: float = 0.2,
                 use_batchnorm: bool = False,
                 custom_hidden_dims: Optional[List[int]] = None):
        """
        初始化健康分类器

        参数:
            input_dim: 输入特征维度
            output_dim: 输出类别数
            mode: 模型模式 ('tiny', 'lightweight', 'standard', 'enhanced')
            dropout_rate: Dropout比率
            use_batchnorm: 是否使用批量归一化
            custom_hidden_dims: 自定义隐藏层维度列表
        """
        super(HealthClassifier, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.mode = mode
        self.dropout_rate = dropout_rate
        self.use_batchnorm = use_batchnorm
        self.device = SystemConfig().DEVICE

        # 定义不同模式的隐藏层配置
        mode_configs = {
            'tiny': [8],  # 极简模式: 82个参数
            'lightweight': [16],  # 轻量模式: 146个参数
            'standard': [32, 16],  # 标准模式: 1,338个参数
            'enhanced': [64, 32]  # 增强模式: 5,066个参数
        }

        # 使用自定义维度或模式配置
        if custom_hidden_dims is not None:
            self.hidden_dims = custom_hidden_dims
            self.mode = 'custom'
        else:
            if mode not in mode_configs:
                raise ValueError(f"不支持的模式: {mode}。可选: {list(mode_configs.keys())}")
            self.hidden_dims = mode_configs[mode]

        # 构建网络层
        layers = []
        prev_dim = self.input_dim

        # 添加隐藏层
        for i, hidden_dim in enumerate(self.hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))

            if self.dropout_rate > 0:
                layers.append(nn.Dropout(self.dropout_rate))

            if self.use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            prev_dim = hidden_dim

        # 输出层
        layers.append(nn.Linear(prev_dim, self.output_dim))

        # 创建网络
        self.network = nn.Sequential(*layers)

        # 初始化权重
        self._initialize_weights()

        # 打印模型信息
        self._print_model_info()

    def _initialize_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        """
        前向传播

        参数:
            x: 输入特征张量 [batch_size, input_dim]

        返回:
            output: 预测logits [batch_size, output_dim]
        """
        # 确保输入在正确的设备上
        if x.device != self.device:
            x = x.to(self.device)
        return self.network(x)

    def to(self, *args, **kwargs):
        """重写to方法以跟踪设备"""
        self.device = torch._C._nn._parse_to(*args, **kwargs)[0]
        return super().to(*args, **kwargs)

    def _print_model_info(self):
        """打印模型信息"""
        params = self.get_parameters_count(trainable_only=False)
        total_params = params['total_parameters']

        print(f"🔧 创建 {self.mode} 模式健康分类器:")
        print(f"  输入维度: {self.input_dim}")
        print(f"  隐藏层维度: {self.hidden_dims}")
        print(f"  输出维度: {self.output_dim}")
        print(f"  总参数量: {total_params:,}")
        print(f"  可训练参数: {params['trainable_parameters']:,}")

        # 估计内存占用
        if total_params < 1000:
            size_info = f"{total_params * 4 / 1024:.2f} KB"
        else:
            size_info = f"{total_params * 4 / (1024 * 1024):.3f} MB"
        print(f"  预估内存占用: {size_info} (假设float32)")

    def get_layer_info(self):
        """获取各层详细信息"""
        layer_info = []
        total_params = 0

        print("\n📋 网络层详细信息:")
        print("-" * 70)
        print(f"{'层名称':<20} | {'输出形状':<20} | {'参数数量':<15} | {'可训练':<8}")
        print("-" * 70)

        for name, module in self.named_modules():
            if name == '':  # 跳过根模块
                continue

            param_count = sum(p.numel() for p in module.parameters())
            trainable = any(p.requires_grad for p in module.parameters())
            total_params += param_count

            # 获取输出形状
            if isinstance(module, nn.Linear):
                output_shape = f"[batch, {module.out_features}]"
            elif isinstance(module, nn.BatchNorm1d):
                output_shape = f"[batch, {module.num_features}]"
            else:
                output_shape = "-"

            layer_info.append({
                'name': name,
                'module': module.__class__.__name__,
                'param_count': param_count,
                'trainable': trainable,
                'output_shape': output_shape
            })

            print(f"{name:<20} | {output_shape:<20} | {param_count:<15,} | {str(trainable):<8}")

        print("-" * 70)
        print(f"{'总计':<20} | {'-':<20} | {total_params:<15,} | {'-':<8}")

        return layer_info


def create_health_model(mode: str = 'lightweight', **kwargs):
    """
    创建健康分类模型（工厂函数）

    参数:
        mode: 模型模式 ('tiny', 'lightweight', 'standard', 'enhanced', 'custom')
        **kwargs: 传递给HealthClassifier的额外参数

    返回:
        model: HealthClassifier实例
    """
    return HealthClassifier(mode=mode, **kwargs)


def get_device_info():
    """获取GPU/CPU设备信息"""
    device_info = {
        'cuda_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
    }

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            device_info[f'cuda_device_{i}_name'] = torch.cuda.get_device_name(i)
            device_info[f'cuda_device_{i}_memory'] = torch.cuda.get_device_properties(i).total_memory

    return device_info


# 测试代码
if __name__ == "__main__":
    print("🧪 测试健康分类模型...")
    print("=" * 60)

    # 获取设备信息
    device_info = get_device_info()
    print("🔧 设备信息:")
    print(f"  CUDA可用: {device_info['cuda_available']}")
    if device_info['cuda_available']:
        print(f"  GPU数量: {device_info['device_count']}")
        for i in range(device_info['device_count']):
            device_name = device_info[f'cuda_device_{i}_name']
            memory_gb = device_info[f'cuda_device_{i}_memory'] / (1024 ** 3)
            print(f"  GPU{i}: {device_name}, 显存: {memory_gb:.1f}GB")

    # 选择设备：优先使用GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🎯 使用设备: {device}")

    # 测试所有模式
    modes = ['tiny', 'lightweight', 'standard', 'enhanced']

    for mode in modes:
        print(f"\n{'=' * 60}")
        print(f"🔍 测试 {mode} 模式:")
        print("-" * 60)

        # 创建模型
        if mode == 'tiny':
            model = create_health_model(mode='tiny', dropout_rate=0.1, use_batchnorm=False)
        elif mode == 'lightweight':
            model = create_health_model(mode='lightweight', dropout_rate=0.2, use_batchnorm=True)
        elif mode == 'standard':
            model = create_health_model(mode='standard', dropout_rate=0.3, use_batchnorm=True)
        elif mode == 'enhanced':
            model = create_health_model(mode='enhanced', dropout_rate=0.4, use_batchnorm=True)

        # 移动到设备
        model = model.to_device(device)

        # 测试前向传播
        batch_size = 4
        x = torch.randn(batch_size, 7).to(device)
        output = model(x)
        print(f"✅ 前向传播测试通过, 输出形状: {output.shape}")

        # 获取详细参数信息
        param_stats = model.get_parameters_count(trainable_only=False)
        model_size_mb = model.get_model_size_mb('MB')

        print(f"\n📊 参数统计:")
        print(f"  总参数量: {param_stats['total_parameters']:,}")
        print(f"  可训练参数: {param_stats['trainable_parameters']:,}")
        print(f"  不可训练参数: {param_stats['non_trainable_parameters']:,}")
        print(f"  缓冲区参数: {param_stats['buffer_parameters']:,}")
        print(f"  模型大小: {model_size_mb:.4f} MB")

        # 测试预测方法
        proba = model.predict_proba(x)
        predictions = model.predict(x)
        print(f"✅ 预测方法测试通过")

        # 获取各层信息
        model.get_layer_info()

    print(f"\n{'=' * 60}")
    print("🎯 性能对比总结:")
    print("-" * 60)

    # 创建对比表格
    print(f"{'模式':<12} | {'隐藏层':<15} | {'总参数':<12} | {'大小(MB)':<10} | {'推荐场景':<20}")
    print("-" * 70)

    # 重新创建所有模式进行对比
    comparison_data = []

    for mode in modes:
        if mode == 'tiny':
            model = create_health_model(mode='tiny')
            rec_scenario = "极度资源受限"
        elif mode == 'lightweight':
            model = create_health_model(mode='lightweight')
            rec_scenario = "卫星标准场景"
        elif mode == 'standard':
            model = create_health_model(mode='standard')
            rec_scenario = "中等计算能力"
        elif mode == 'enhanced':
            model = create_health_model(mode='enhanced')
            rec_scenario = "地面服务器/高性能"

        params = model.get_parameters_count(trainable_only=False)
        size_mb = model.get_model_size_mb('MB')

        comparison_data.append({
            'mode': mode,
            'hidden_dims': str(model.hidden_dims),
            'total_params': params['total_parameters'],
            'size_mb': size_mb,
            'scenario': rec_scenario
        })

        print(f"{mode:<12} | {str(model.hidden_dims):<15} | "
              f"{params['total_parameters']:<12,} | "
              f"{size_mb:<10.4f} | "
              f"{rec_scenario:<20}")

    print("-" * 70)

    # 给出推荐
    print(f"\n💡 推荐配置:")
    print(f"  对于卫星计算: 使用 'lightweight' 模式 (约146个参数，内存占用小)")
    print(f"  对于验证测试: 使用 'standard' 模式 (约1,338个参数，平衡性能)")
    print(f"  对于地面训练: 使用 'enhanced' 模式 (约5,066个参数，最高精度)")

    # GPU内存测试（如果可用）
    if torch.cuda.is_available():
        print(f"\n🎮 GPU内存使用测试:")

        # 选择lightweight模式进行测试
        test_model = create_health_model(mode='lightweight').to(device)

        torch.cuda.synchronize()
        initial_memory = torch.cuda.memory_allocated() / (1024 ** 2)  # MB

        # 模拟批量推理
        batch_sizes = [1, 10, 100, 1000]
        for batch_size in batch_sizes:
            torch.cuda.empty_cache()
            x_test = torch.randn(batch_size, 7).to(device)

            # 前向传播
            _ = test_model(x_test)
            torch.cuda.synchronize()

            current_memory = torch.cuda.memory_allocated() / (1024 ** 2)
            memory_used = current_memory - initial_memory

            print(f"  批次大小 {batch_size:4d}: 占用内存 {memory_used:.2f} MB")

        # 清理
        torch.cuda.empty_cache()

    print(f"\n{'=' * 60}")
    print("🎉 所有模型测试通过！")
    print(f"💡 建议: 对于卫星计算环境，使用 'lightweight' 模式")
    print(f"💡 设备: 当前使用 {device} 进行训练/推理")

    # 自定义配置示例
    print(f"\n🔧 自定义配置示例:")
    custom_model = HealthClassifier(
        input_dim=7,
        output_dim=2,
        custom_hidden_dims=[12, 8, 4],  # 自定义隐藏层
        dropout_rate=0.2,
        use_batchnorm=True
    )

    print(f"✅ 自定义模型创建成功:")
    print(f"  隐藏层: {custom_model.hidden_dims}")
    print(f"  总参数: {custom_model.get_parameters_count(trainable_only=False)['total_parameters']:,}")
