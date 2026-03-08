"""
10 Episodes测试脚本
用于验证优化后的训练性能和收敛情况
"""
import time
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.train_utils import TrainConfig
from health_model.model import HealthClassifier
import main as train_main


_original_init = TrainConfig.__init__


def _patched_init(self):
    _original_init(self)
    # 测试配置：10 episodes，适中的steps以观察收敛
    self.num_episodes = 10
    self.max_steps_per_episode = 50  # 每episode 50步（避免运行过久）
    self.batch_size = 32
    self.log_interval = 1  # 每回合都打印日志
    self.save_interval = 5  # 每5回合保存一次模型


TrainConfig.__init__ = _patched_init

# 简化模型打印输出
HealthClassifier._print_model_info = lambda self: None


if __name__ == "__main__":
    print("=" * 60)
    print("🧪 开始10 Episodes性能验证测试")
    print("=" * 60)
    print(f"测试配置：")
    print(f"  - Episode数: 10")
    print(f"  - 每Episode步数: 50")
    print(f"  - 健康模型训练间隔: 5步/次 (HEALTH_TRAIN_INTERVAL)")
    print(f"  - 预计训练频率降低: ~80%")
    print("=" * 60 + "\n")
    
    start = time.time()
    train_main.train()
    end = time.time()
    
    duration_sec = end - start
    duration_min = duration_sec / 60
    
    print("\n" + "=" * 60)
    print("✅ 测试完成!")
    print(f"总耗时: {duration_sec:.2f} 秒 ({duration_min:.2f} 分钟)")
    print(f"每Episode平均耗时: {duration_sec/10:.2f} 秒")
    print("=" * 60)
