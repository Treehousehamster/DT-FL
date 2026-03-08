import torch


class SystemConfig:
    """系统常量定义 - 仅包含专利文档中明确提到的参数"""

    # ========== 分簇参数 (对应文档步骤S1) ==========
    CLUSTER_HOP_THRESHOLD = 3  # H: 分簇跳数阈值（离接入卫星≤H跳的卫星划入簇）
    ISL_COMM_RANGE = 1000  # 星间直接通信距离阈值(km)：超过则需多跳

    # ========== 边缘选择参数 (对应文档步骤S2) ==========
    MAX_DT_CAPACITY_PER_ES = 5  # O_max: 单个ES最大孪生体数量（约束G3）

    # ========== 计算模型参数 (对应文档步骤S3) ==========
    # CPU周期参数 (λ参数 - 文档中明确定义)
    LAMBDA_LOCAL_TRAINING = 15.0  # λ1: 训练一个字节数据所需CPU周期数
    LAMBDA_MODEL_AGGREGATION = 2.0  # λ2: 聚合一个字节数据所需CPU周期数
    LAMBDA_DT_PROCESSING = 1.0  # λ3: ES处理一个字节数据所需CPU周期数

    # CPU频率约束 (对应文档约束条件G4)
    MIN_CPU_FREQ_PER_DT = 1.0  # f_min: 分配给单个孪生体的最小CPU频率
    MAX_CPU_FREQ_PER_DT = 3.0  # f_max: 分配给单个孪生体的最大CPU频率

    # 功率参数 (σ参数 - 文档中明确定义)
    ES_COMPUTE_POWER = 10.0  # σ1: ES计算功率
    LEO_COMPUTE_POWER = 5.0  # σ2: LEO星上计算功率
    ES_AGGREGATE_POWER = 3.0  # σ3: ES聚合功率
    DT_MAINTAIN_POWER = 2.0  # σ4: 孪生体维护功率
    CC_AGGREGATE_POWER = 15.0  # σ5: CC聚合功率
    DT_MAINTAIN_DURATION_PER_ITER = 1.0  # 每轮迭代中孪生体维护时长(秒)

    # ========== 通信模型参数 (对应文档步骤S4) ==========
    # 传输功率参数 (P参数 - 文档中明确定义)
    ISL_TRANSMIT_POWER = 2.0  # P_{ISL}^{tran}: 星间链路传输功率
    LEO_ES_TRANSMIT_POWER = 2.0  # P_{o,b}^{tran}: LEO-ES传输功率
    ES_CC_TRANSMIT_POWER = 5.0  # P_b^{tran}: ES-CC传输功率

    # 信道带宽参数 (W参数 - 文档中明确定义)
    ISL_CHANNEL_WIDTH = 20.0  # W_{ISL}: 星间链路信道宽度
    LEO_ES_CHANNEL_WIDTH = 50.0  # W_{o,b}: LEO-ES信道宽度
    ES_CC_CHANNEL_WIDTH = 100.0  # W_b: ES-CC信道宽度

    # 信噪比参数 (η参数 - 文档中明确定义)
    SNR_ISL = 18.0  # η_{SN}: 星间通信信噪比
    SNR_LEO_ES = 20.0  # η_{o,b}: LEO-ES信噪比
    SNR_ES_CC = 25.0  # η_{b,C}: ES-CC信噪比

    # ========== 数据大小参数 (文档中明确符号定义) ==========
    DT_CREATION_DATA_SIZE = 2.0  # |d_{b,o}(k)|: 第k轮ES_b为LEO_o创建孪生体的数据量
    LOCAL_TRAINING_DATA_SIZE = 50.0  # |D_{o}(k)|: 第k轮LEO_o本地训练数据大小
    MODEL_PARAM_SIZE = 5.0  # |w_{o}(k)|: 第k轮LEO_o的模型参数大小
    ES_AGGREGATED_MODEL_SIZE = 10.0  # |w_{b}(k)|: 第k轮ES_b聚合后的局部模型参数大小

    # ========== 系统约束参数 (对应文档约束条件G1-G4) ==========
    MAX_WAIT_TIME = 60.0  # t_max: 半异步聚合最大等待时间(秒)
    CONVERGENCE_THRESHOLD = 0.5  # ε: 模型收敛阈值（约束G1）
    MAX_GLOBAL_ITERATIONS = 1000  # K: 最大全局迭代次数

    # ========== 设备配置 ==========
    # 自动模式：优先GPU，不可用时自动回退CPU
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
