# test_health_model_integration.py
import torch
import numpy as np
from health_model import DatasetManager, HealthClassifier
from environments.rl_env import DTFL_SatelliteEnv
import logging

# 设置日志级别
logging.basicConfig(level=logging.WARNING)  # 只显示警告和错误


def test_health_model_integration():
    """测试健康模型集成"""
    print("🧪 测试健康模型集成...")

    try:
        # 创建环境
        env = DTFL_SatelliteEnv(use_health_model=True)

        # 重置环境
        state = env.reset()
        print(f"✅ 环境重置成功, 状态形状: {state.shape}")

        # 生成一个简单动作
        def generate_simple_action():
            joint_action = []
            for es in env.edge_servers:
                sat_actions = []
                for sat_id in es.cluster_satellites:
                    # 50%概率本地训练，50%概率孪生体训练
                    edge_select = np.random.choice([0, 1])
                    cpu_freq = 2.0  # 固定频率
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
            print(f"\n=== 第 {i + 1} 轮 ===")
            action = generate_simple_action()
            state, reward, done, info = env.step(action)

            print(f"奖励: {reward:.4f}")
            print(f"损失: {info['global_loss']:.4f}")
            print(f"时延: {info['current_delay']:.2f}s")
            print(f"能耗: {info['current_energy']:.2f}J")

            if done:
                print("✅ 实验完成!")
                break

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_health_model_integration()