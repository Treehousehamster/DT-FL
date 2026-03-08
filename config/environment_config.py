class EnvironmentConfig:
    """环境初始化配置 - 仅包含环境构建所需参数"""

    # ========== 系统规模配置 (基于文档中的集合定义) ==========
    NUM_LEO_SATELLITES = 20  # I: LEO卫星总数（文档中LEO={LEO1,LEO2,...,LEOI}）
    NUM_EDGE_SERVERS = 4  # B: 边缘服务器数量（文档中ES={ES1,ES2,...,ESB}）= 分簇数量

    # ========== 位置相关配置（分簇必需，文档隐含依赖） ==========
    # LEO卫星轨道参数（LEO轨道高度500-2000km）
    LEO_ORBIT_ALTITUDE_MIN = 500  # 最小轨道高度(km)
    LEO_ORBIT_ALTITUDE_MAX = 1800  # 最大轨道高度(km)
    # ES地面网关位置范围（文档示例：南北纬50-60度）
    ES_LATITUDE_MIN = 50.0  # 最小纬度(°)
    ES_LATITUDE_MAX = 60.0  # 最大纬度(°)
    ES_LONGITUDE_MIN = -180.0  # 最小经度(°)
    ES_LONGITUDE_MAX = 180.0  # 最大经度(°)

    # ========== 初始化范围配置 (为仿真提供合理的初始值范围) ==========
    # LEO卫星初始CPU频率范围 (对应文档中的f_o^total：LEO自身总CPU频率)
    LEO_CPU_FREQ_MIN = 1.5  # 最小初始CPU频率(GHz)
    LEO_CPU_FREQ_MAX = 2.5  # 最大初始CPU频率(GHz)

    # LEO卫星本地数据大小范围 (对应文档中的|D_{o}(k)|)
    LEO_DATA_SIZE_MIN = 10  # 最小本地训练数据大小(MB)
    LEO_DATA_SIZE_MAX = 100  # 最大本地训练数据大小(MB)

    # ES初始CPU频率范围 (对应文档中的f_b^total：ES自身总CPU频率)
    ES_CPU_FREQ_MIN = 12.0  # 最小总CPU频率(GHz)
    ES_CPU_FREQ_MAX = 20.0  # 最大总CPU频率(GHz)

    # ========== 模型初始状态（POMDP状态空间必需） ==========
    INITIAL_GLOBAL_LOSS = 1.0  # 全局模型初始损失值（需大于收敛阈值）

    # ========== 环境动态配置 (支持环境的状态变化) ==========
    CHANNEL_VARIATION_STD = 0.1  # 信噪比变化标准差(模拟信道波动)
    DATA_GROWTH_RATE = 0.05  # 数据大小增长率(模拟数据积累)

    # ========== 训练环境配置 (仿真控制参数) ==========
    MAX_EPISODE_STEPS = 200  # 每回合最大步数(仿真控制)
    RANDOM_SEED = 42  # 随机种子(保证实验可复现)
    FIX_INIT_PARAMS = True  # 是否固定初始参数（True=便于调试，False=贴近真实）
    
    # ========== 性能优化配置 ==========
    # 健康模型训练间隔（每N步训练一次，降低训练频率以加速运行）
    # N=1: 每步都训练（最慢，最精确）
    # N=5: 每5步训练一次（推荐平衡点，约快80%）
    # N=10: 每10步训练一次（最快，约快90%）
    HEALTH_TRAIN_INTERVAL = 5  # 健康模型训练间隔

    # 数据量放大因子
    DATA_SCALING_FACTOR = 10000  # 放大10000倍

    # 或者根据不同场景设置不同的放大因子
    DATA_SCALING_METHOD = 'fixed_factor'  # 'fixed_factor', 'log_scale', 'range_based'
    MIN_SCALED_SIZE_MB = 10.0
    MAX_SCALED_SIZE_MB = 200.0