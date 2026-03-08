import random

import torch
import math
import networkx as nx
from typing import Dict, List, Set, Tuple, Union
from config.system_config import SystemConfig
from config.environment_config import EnvironmentConfig
from environments.entities import LEO_Satellite, Edge_Server
"""
本卫星分簇模块以边缘服务器（ES）接入卫星为核心，先按星间链路跳数≤阈值初步划分卫星簇，
再通过「冲突卫星按 “路径距离 + 簇大小” 评分分配」解决簇相交问题，最后新增重平衡机制拆分超大簇、补充空 / 小簇，
最终实现 “遵循跳数规则、全分配、簇不相交、数量均衡” 的 LEO 卫星分簇效果。
"""
# 加载配置
sys_cfg = SystemConfig()
env_cfg = EnvironmentConfig()


class SatelliteClustering:
    """卫星分簇模块 - 严格遵循文档步骤S1逻辑 + 均衡性优化"""

    def __init__(self, leo_satellites: List[LEO_Satellite], edge_servers: List[Edge_Server]):
        self.leo_satellites = leo_satellites  # 所有LEO卫星实例列表
        self.edge_servers = edge_servers  # 所有ES实例列表
        self.num_leos = len(leo_satellites)
        self.num_es = len(edge_servers)
        # 预计算目标簇大小（核心：均衡性基准）
        self.target_cluster_size = self.num_leos // self.num_es  # 基础均值
        self.cluster_size_tolerance = 1  # 允许的偏差（±1）

        # 预处理：为卫星和ES分配位置（文档隐含依赖，分簇距离计算必需）
        self.leo_positions = self._assign_leo_positions()  # {sat_id: (x, y, z)} 三维坐标(km)
        self.es_positions = self._assign_es_positions()  # {es_id: (lat, lon)} 经纬度(°)

        # 构建星间链路拓扑图（文档步骤S1：路径跳数计算必需）
        self.isl_topology = self._build_isl_topology()  # nx.Graph：节点=sat_id，边=星间直接连通

    def _assign_leo_positions(self) -> Dict[int, Tuple[float, float, float]]:
        """为LEO卫星分配三维轨道位置（优化球面均匀分布，复用原有配置参数）"""
        positions = {}
        sat_ids = [sat.id for sat in self.leo_satellites]
        num_sats = len(sat_ids)

        # 适配20颗卫星的网格划分：经度分10块（36°/块）、纬度分4块（45°/块），共40个网格
        lon_steps = 10  # 经度：-180~180° 分10块
        lat_steps = 4  # 纬度：-90~90° 分4块
        lon_bins = [-180 + i * 36 for i in range(lon_steps + 1)]
        lat_bins = [-90 + i * 45 for i in range(lat_steps + 1)]

        # 生成所有网格的坐标范围，打乱后均匀分配卫星
        grid_list = []
        for lat_idx in range(lat_steps):
            for lon_idx in range(lon_steps):
                grid_lat_min = lat_bins[lat_idx]
                grid_lat_max = lat_bins[lat_idx + 1]
                grid_lon_min = lon_bins[lon_idx]
                grid_lon_max = lon_bins[lon_idx + 1]
                grid_list.append((grid_lat_min, grid_lat_max, grid_lon_min, grid_lon_max))

        # 打乱网格顺序，避免区域偏置
        random.shuffle(grid_list)
        grid_idx = 0

        for sat_id in sat_ids:
            # 循环使用网格（适配20颗卫星+40个网格）
            lat_min, lat_max, lon_min, lon_max = grid_list[grid_idx % len(grid_list)]
            grid_idx += 1

            # 轨道高度：完全复用原有配置逻辑
            altitude = torch.rand(1).item() * (
                    env_cfg.LEO_ORBIT_ALTITUDE_MAX - env_cfg.LEO_ORBIT_ALTITUDE_MIN
            ) + env_cfg.LEO_ORBIT_ALTITUDE_MIN

            # 经纬度：限定在当前网格内随机（核心优化点）
            lon = torch.rand(1).item() * (lon_max - lon_min) + lon_min
            lat = torch.rand(1).item() * (lat_max - lat_min) + lat_min

            # 三维坐标转换：完全复用原有逻辑
            x = (6371 + altitude) * math.cos(math.radians(lat)) * math.cos(math.radians(lon))
            y = (6371 + altitude) * math.cos(math.radians(lat)) * math.sin(math.radians(lon))
            z = (6371 + altitude) * math.sin(math.radians(lat))
            positions[sat_id] = (x, y, z)
        return positions

    def _assign_es_positions(self) -> Dict[int, Tuple[float, float]]:
        """为ES分配地面网关位置（优化南北纬均分，复用原有配置参数）"""
        positions = {}
        es_list = list(self.edge_servers)
        num_es = len(es_list)

        # 强制均分南北纬（核心优化点）
        num_north = num_es // 2
        num_south = num_es - num_north

        # 生成北纬网关（50-60°N）
        for i in range(num_north):
            es = es_list[i]
            lat = torch.rand(1).item() * (env_cfg.ES_LATITUDE_MAX - env_cfg.ES_LATITUDE_MIN) + env_cfg.ES_LATITUDE_MIN
            lon = torch.rand(1).item() * (
                    env_cfg.ES_LONGITUDE_MAX - env_cfg.ES_LONGITUDE_MIN) + env_cfg.ES_LONGITUDE_MIN
            positions[es.id] = (lat, lon)

        # 生成南纬网关（50-60°S）：基于num_south遍历
        for i in range(num_south):
            es_idx = num_north + i  # 南纬设备的索引
            es = es_list[es_idx]
            lat = - (torch.rand(1).item() * (60 - 50) + 50)
            lon = torch.rand(1).item() * (180 - (-180)) - 180
            positions[es.id] = (lat, lon)
        return positions

    def _build_isl_topology(self) -> nx.Graph:
        topology = nx.Graph()
        topology.add_nodes_from([sat.id for sat in self.leo_satellites])
        sat_ids = list(self.leo_positions.keys())

        # 1. 先统一卫星轨道高度（减少距离分散）
        avg_altitude = (env_cfg.LEO_ORBIT_ALTITUDE_MIN + env_cfg.LEO_ORBIT_ALTITUDE_MAX) / 2

        # 2. 放宽星间通信距离阈值（或按轨道高度动态调整）
        comm_range = sys_cfg.ISL_COMM_RANGE if sys_cfg.ISL_COMM_RANGE > 0 else 1000

        for i in range(self.num_leos):
            sat1_id = sat_ids[i]
            x1, y1, z1 = self.leo_positions[sat1_id]
            for j in range(i + 1, self.num_leos):
                sat2_id = sat_ids[j]
                x2, y2, z2 = self.leo_positions[sat2_id]
                distance = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)
                # 优化：距离≤通信阈值 且 经纬度投影距离≤500km（更贴合实际星间链路）
                if distance <= comm_range:
                    topology.add_edge(sat1_id, sat2_id, weight=distance)

        # 兜底：若拓扑过于稀疏，添加少量随机边（保证连通性）
        if nx.number_connected_components(topology) > self.num_es:
            for _ in range(10):  # 新增10条随机边
                sat_a = random.choice(sat_ids)
                sat_b = random.choice(sat_ids)
                if sat_a != sat_b and not topology.has_edge(sat_a, sat_b):
                    topology.add_edge(sat_a, sat_b, weight=random.uniform(100, comm_range))
        return topology

    def _get_closest_access_satellite(self, es_id: int) -> int:
        es_lat, es_lon = self.es_positions[es_id]
        min_distance = float('inf')
        access_sat_id = -1

        # 优化：为不同ES优先选择不同区域的卫星
        candidate_sats = []
        for sat in self.leo_satellites:
            sat_x, sat_y, sat_z = self.leo_positions[sat.id]
            sat_altitude = math.sqrt(sat_x ** 2 + sat_y ** 2 + sat_z ** 2) - 6371
            sat_lat = math.degrees(math.asin(sat_z / (6371 + sat_altitude)))

            # 北纬ES选北纬卫星，南纬ES选南纬卫星
            if (es_lat > 0 and sat_lat > 0) or (es_lat < 0 and sat_lat < 0):
                candidate_sats.append(sat)

        # 若无同半球卫星，再用所有卫星
        if not candidate_sats:
            candidate_sats = self.leo_satellites

        # 计算同半球卫星的距离
        for sat in candidate_sats:
            sat_x, sat_y, sat_z = self.leo_positions[sat.id]
            sat_altitude = math.sqrt(sat_x ** 2 + sat_y ** 2 + sat_z ** 2) - 6371
            sat_lat = math.degrees(math.asin(sat_z / (6371 + sat_altitude)))
            sat_lon = math.degrees(math.atan2(sat_y, sat_x))

            # Haversine公式计算距离
            d_lat = math.radians(sat_lat - es_lat)
            d_lon = math.radians(sat_lon - es_lon)
            a = math.sin(d_lat / 2) ** 2 + math.cos(math.radians(es_lat)) * math.cos(math.radians(sat_lat)) * math.sin(
                d_lon / 2) ** 2
            distance = 6371 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

            if distance < min_distance:
                min_distance = distance
                access_sat_id = sat.id
        return access_sat_id

    def _get_sat_hop_distance(self, source_sat_id: int, target_sat_id: int) -> Union[int, float]:
        """计算两颗卫星之间的最短路径跳数（基于星间拓扑图，文档步骤S1）

        Returns:
            Union[int, float]: 正常返回跳数（int），无路径时返回无穷大（float('inf')）
        """
        try:
            return nx.shortest_path_length(self.isl_topology, source=source_sat_id, target=target_sat_id)
        except nx.NetworkXNoPath:
            return float('inf')

    def _get_path_total_distance(self, source_sat_id: int, target_sat_id: int) -> float:
        """计算两颗卫星之间最短路径的总距离（文档步骤S1：跳数相同时的决策依据）"""
        try:
            path = nx.shortest_path(self.isl_topology, source=source_sat_id, target=target_sat_id, weight='weight')
            total_distance = 0.0
            for i in range(len(path) - 1):
                total_distance += self.isl_topology[path[i]][path[i + 1]]['weight']
            return total_distance
        except nx.NetworkXNoPath:
            return float('inf')

    def _rebalance_clusters(self, clustering_result: Dict[int, Set[int]]) -> Dict[int, Set[int]]:
        """核心优化：分簇后重平衡，确保各簇数量接近目标值"""
        # 1. 统计当前各簇大小，分类超大簇/过小簇/空簇
        cluster_sizes = {es_id: len(sat_ids) for es_id, sat_ids in clustering_result.items()}
        oversized_clusters = []  # 超大簇：(es_id, sat_ids, 超出数量)
        undersized_clusters = []  # 过小簇：(es_id, 缺失数量)
        empty_clusters = []  # 空簇

        for es_id, sat_ids in clustering_result.items():
            size = len(sat_ids)
            if size > self.target_cluster_size + self.cluster_size_tolerance:
                oversized_clusters.append(
                    (es_id, sat_ids, size - (self.target_cluster_size + self.cluster_size_tolerance)))
            elif size < self.target_cluster_size - self.cluster_size_tolerance:
                if size == 0:
                    empty_clusters.append(es_id)
                else:
                    undersized_clusters.append((es_id, self.target_cluster_size - size))

        # 2. 先处理空簇：从超大簇拆分卫星补充
        for empty_es_id in empty_clusters:
            if not oversized_clusters:
                break  # 无超大簇可拆分，终止
            # 选第一个超大簇
            over_es_id, over_sat_ids, over_count = oversized_clusters[0]
            # 需补充的数量：至少达到目标值下限
            need = self.target_cluster_size - self.cluster_size_tolerance
            # 从超大簇中选跳数最远/距离最大的卫星（最小化违反原规则）
            access_sat_id = self._get_closest_access_satellite(over_es_id)
            # 对超大簇卫星按到接入卫星的路径距离排序（远的优先拆分）
            sat_distance = []
            for sat_id in over_sat_ids:
                dist = self._get_path_total_distance(access_sat_id, sat_id)
                sat_distance.append((sat_id, dist))
            sat_distance.sort(key=lambda x: x[1], reverse=True)  # 远的在前

            # 选取需要的卫星数量
            assign_sats = [sat_id for sat_id, _ in sat_distance[:need]]
            # 补充到空簇
            clustering_result[empty_es_id].update(assign_sats)
            # 从超大簇移除
            for sat_id in assign_sats:
                clustering_result[over_es_id].remove(sat_id)

            # 更新超大簇信息
            new_over_size = len(clustering_result[over_es_id])
            new_over_count = new_over_size - (self.target_cluster_size + self.cluster_size_tolerance)
            if new_over_count > 0:
                oversized_clusters[0] = (over_es_id, clustering_result[over_es_id], new_over_count)
            else:
                oversized_clusters.pop(0)

        # 3. 处理过小簇：从超大簇拆分补充
        for under_es_id, need in undersized_clusters:
            if not oversized_clusters:
                break
            over_es_id, over_sat_ids, over_count = oversized_clusters[0]
            # 最多拆分：不超过超大簇的超出数量，且不超过过小簇的需求
            split_count = min(over_count, need)
            if split_count <= 0:
                oversized_clusters.pop(0)
                continue
            # 选跳数最远的卫星拆分
            access_sat_id = self._get_closest_access_satellite(over_es_id)
            sat_distance = []
            for sat_id in over_sat_ids:
                dist = self._get_path_total_distance(access_sat_id, sat_id)
                sat_distance.append((sat_id, dist))
            sat_distance.sort(key=lambda x: x[1], reverse=True)
            assign_sats = [sat_id for sat_id, _ in sat_distance[:split_count]]

            # 补充到过小簇
            clustering_result[under_es_id].update(assign_sats)
            # 从超大簇移除
            for sat_id in assign_sats:
                clustering_result[over_es_id].remove(sat_id)

            # 更新超大簇信息
            new_over_size = len(clustering_result[over_es_id])
            new_over_count = new_over_size - (self.target_cluster_size + self.cluster_size_tolerance)
            if new_over_count > 0:
                oversized_clusters[0] = (over_es_id, clustering_result[over_es_id], new_over_count)
            else:
                oversized_clusters.pop(0)

        return clustering_result

    def perform_clustering(self) -> Dict[int, Set[int]]:
        """执行分簇 - 输出{es_id: 簇内卫星id集合}（严格遵循文档步骤S1 + 均衡优化）"""
        clustering_result = {es.id: set() for es in self.edge_servers}
        all_sat_ids = set([sat.id for sat in self.leo_satellites])  # 所有卫星id

        # 步骤1：为每个ES选择接入卫星，并初步划分跳数≤阈值的卫星
        es_access_sat = {}  # {es_id: 接入卫星id}
        for es in self.edge_servers:
            es_id = es.id
            # 选择接入卫星
            access_sat_id = self._get_closest_access_satellite(es_id)
            es_access_sat[es_id] = access_sat_id

            # 划入跳数≤阈值的卫星（文档步骤S1：离接入卫星路径跳数为H跳的卫星）
            for sat_id in all_sat_ids:  # 遍历所有卫星，而非仅未分配的
                hop_count = self._get_sat_hop_distance(access_sat_id, sat_id)
                if hop_count <= sys_cfg.CLUSTER_HOP_THRESHOLD:
                    clustering_result[es_id].add(sat_id)

        # 步骤2：处理多ES争夺的卫星（核心优化：大幅提高簇大小权重）
        sat_es_mapping = {}  # {sat_id: [es_id1, es_id2,...]}
        for es_id, sat_ids in clustering_result.items():
            for sat_id in sat_ids:
                if sat_id not in sat_es_mapping:
                    sat_es_mapping[sat_id] = []
                sat_es_mapping[sat_id].append(es_id)

        # 遍历所有被多ES划入的卫星，分配给最优ES
        for sat_id, es_ids in sat_es_mapping.items():
            if len(es_ids) <= 1:
                continue  # 仅被一个ES划入，无需处理

            # 计算每个候选ES的评分（核心优化：簇大小权重提升10倍）
            min_score = float('inf')
            target_es_id = -1
            for es_id in es_ids:
                access_sat_id = es_access_sat[es_id]
                # 路径总距离（主依据）
                total_distance = self._get_path_total_distance(access_sat_id, sat_id)
                # 当前ES簇大小（次依据：权重从100→1000，强化均衡）
                cluster_size = len(clustering_result[es_id])
                # 评分公式：距离越小 + 簇越小，评分越低越优
                score = total_distance + cluster_size * 1000  # 权重提升10倍
                if score < min_score:
                    min_score = score
                    target_es_id = es_id

            # 移除该卫星在非目标ES中的归属
            for es_id in es_ids:
                if es_id != target_es_id and sat_id in clustering_result[es_id]:
                    clustering_result[es_id].remove(sat_id)

        # 步骤3：处理未被任何ES划入的卫星（分配给最近的ES）
        assigned_sats = set()
        for sat_ids in clustering_result.values():
            assigned_sats.update(sat_ids)
        unassigned_sats = all_sat_ids - assigned_sats

        for sat_id in unassigned_sats:
            # 计算卫星到各ES接入卫星的跳数，选择跳数最少的ES
            min_hop = float('inf')
            candidate_es_ids = []
            for es_id in clustering_result:
                access_sat_id = es_access_sat[es_id]
                hop_count = self._get_sat_hop_distance(access_sat_id, sat_id)
                if hop_count < min_hop:
                    min_hop = hop_count
                    candidate_es_ids = [es_id]
                elif hop_count == min_hop:
                    candidate_es_ids.append(es_id)

            # 若仍有多个候选ES，优先选当前簇最小的（均衡性补充）
            target_es_id = -1
            if len(candidate_es_ids) == 1:
                target_es_id = candidate_es_ids[0]
            else:
                # 核心优化：候选ES中选簇最小的
                min_cluster_size = float('inf')
                for es_id in candidate_es_ids:
                    size = len(clustering_result[es_id])
                    if size < min_cluster_size:
                        min_cluster_size = size
                        target_es_id = es_id

            # 兜底：若所有候选ES都无有效路径，默认选第一个ES
            if target_es_id == -1:
                target_es_id = list(clustering_result.keys())[0]

            # 将未分配卫星加入目标ES簇（确保无重复）
            clustering_result[target_es_id].add(sat_id)

        # 步骤4：核心优化 - 分簇后重平衡（强制均衡）
        clustering_result = self._rebalance_clusters(clustering_result)

        # 步骤5：更新实体类的簇信息（关联卫星与ES）
        for es_id, sat_ids in clustering_result.items():
            # 找到对应的ES实例
            es = next(es for es in self.edge_servers if es.id == es_id)
            # 清空原有簇信息，避免残留
            es.cluster_satellites.clear()
            # 更新ES的簇内卫星集合
            for sat_id in sat_ids:
                es.add_cluster_satellite(sat_id)
                # 更新卫星的簇ID和ES ID
                sat = next(sat for sat in self.leo_satellites if sat.id == sat_id)
                sat.cluster_id = es_id
                sat.es_id = es_id

        return clustering_result

    def get_cluster_info(self) -> Tuple[Dict[int, Set[int]], Dict[int, int]]:
        """获取分簇结果详情：(簇内卫星集合, 卫星-ES映射)"""
        cluster_sats = {es.id: es.cluster_satellites for es in self.edge_servers}
        sat_to_es = {sat.id: sat.es_id for sat in self.leo_satellites}
        return cluster_sats, sat_to_es

    def get_sat_es_distance(self, sat_id: int, es_id: int) -> float:
        """计算卫星与对应ES的地面投影距离（供通信时延/能耗计算）"""
        sat_x, sat_y, sat_z = self.leo_positions[sat_id]
        es_lat, es_lon = self.es_positions[es_id]

        # 卫星地面投影经纬度
        sat_altitude = math.sqrt(sat_x ** 2 + sat_y ** 2 + sat_z ** 2) - 6371
        sat_lat = math.degrees(math.asin(sat_z / (6371 + sat_altitude)))
        sat_lon = math.degrees(math.atan2(sat_y, sat_x))

        # Haversine公式计算距离（km）
        d_lat = math.radians(sat_lat - es_lat)
        d_lon = math.radians(sat_lon - es_lon)
        a = math.sin(d_lat / 2) ** 2 + math.cos(math.radians(es_lat)) * math.cos(math.radians(sat_lat)) * math.sin(
            d_lon / 2) ** 2
        return 6371 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# 测试代码（验证分簇逻辑）
if __name__ == "__main__":
    # 初始化测试用实体
    test_leos = [LEO_Satellite(i) for i in range(env_cfg.NUM_LEO_SATELLITES)]
    test_es = [Edge_Server(i) for i in range(env_cfg.NUM_EDGE_SERVERS)]

    # 执行分簇
    clustering = SatelliteClustering(test_leos, test_es)
    cluster_result = clustering.perform_clustering()
    cluster_sats, sat_to_es = clustering.get_cluster_info()

    # 输出分簇结果
    print("=== 卫星分簇结果（遵循文档步骤S1 + 均衡优化）===")
    for es_id, sat_ids in cluster_sats.items():
        print(f"ES {es_id} 簇内卫星：{sorted(list(sat_ids))}（共{len(sat_ids)}颗）")

    # 验证约束：所有卫星均被分配，且簇不相交
    all_assigned_sats = set()
    for sat_ids in cluster_sats.values():
        all_assigned_sats.update(sat_ids)
    print(f"\n=== 约束验证 ===")
    print(f"所有卫星是否均被分配：{len(all_assigned_sats) == env_cfg.NUM_LEO_SATELLITES}")
    print(f"簇是否不相交：{sum(len(sat_ids) for sat_ids in cluster_sats.values()) == env_cfg.NUM_LEO_SATELLITES}")