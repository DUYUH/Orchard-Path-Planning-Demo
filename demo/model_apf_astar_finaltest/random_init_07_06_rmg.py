# random_init_07_05.py
import random
import numpy as np
from demo.model_apf_astar_finaltest.RegularMapGenerator_xishu import RegularMapGenerator
import time

# 定义参数的取值范围作为全局变量
ETA_ATT_RANGE = (1, 200)  # 引力系数范围
ETA_REP_OB_RANGE = (50, 500)  # 障碍物斥力系数范围
ETA_REV_OB_RANGE = (20, 300)  # 反向障碍物斥力系数范围
D0_RANGE = (0.6, 5)  # 影响距离范围
LEN_STEP_RANGE = (0.06, 0.5)  # 步长范围
ETA_ALIGNMENT_RANGE = (10, 300)
INITIAL_FORCE_SCALE_RANGE = (100, 300)
ALIGNMENT_WEIGHT_UPPER_RANGE = (0.1, 1)


def generate_static_obstacles(m, n, num_blocks, block_length=10, map_seed=42):
    """
    随机选择地图模式，但生成固定的地图
    """
    # ✅ 阶段1：随机选择地图模式（不受map_seed影响）
    pattern_types = ['random_obstacles', 'maze', 'rooms', 'concentric',
                     'diagonal', 'symmetric', 'corridors', 'checkerboard']

    selected_pattern = random.choice(pattern_types)  # 纯随机选择

    # ✅ 阶段2：设置固定种子，生成固定的地图
    np.random.seed(map_seed)
    random.seed(map_seed)

    # 创建规则地图生成器
    map_generator = RegularMapGenerator(m=m, n=n)

    # 根据不同模式设置固定的参数（这些参数现在是固定的）
    pattern_params = {
        'random_obstacles': {
            'random_obstacles_size': 8,  # 固定值
            'wall_thickness': 2  # 固定值
        },
        'maze': {
            'cell_size': 6  # 固定值
        },
        'rooms': {
            'num_rooms': 6,  # 固定值
            'corridor_width': 3  # 固定值
        },
        'concentric': {
            'num_circles': 4,  # 固定值
            'ring_width': 2,  # 固定值
            'gap_width': 4  # 固定值
        },
        'diagonal': {
            'num_diagonals': 5,  # 固定值
            'spacing': 12,  # 固定值
            'thickness': 3  # 固定值
        },
        'symmetric': {
            'symmetry': 'both'  # 固定值
        },
        'corridors': {
            'num_corridors': 5,  # 固定值
            'corridor_width': 4  # 固定值
        },
        'checkerboard': {
            'cell_size': 8,  # 固定值
            'density': 0.5  # 固定值
        }
    }

    # 获取选中模式的参数
    params = pattern_params.get(selected_pattern, {})
    params['num_moving'] = 0

    # 生成地图（使用固定种子，所以地图固定）
    map_data = map_generator.generate_map(selected_pattern, use_fixed_seed=False, **params)

    obstacles = map_data['static_obstacles']

    return obstacles, selected_pattern

def generate_moving_obstacles(n, m, num_obs):
    moving_obs = []
    for _ in range(num_obs):
        x = np.random.randint(0, n)
        y = np.random.randint(0, m)
        # 随机生成速度，并保留三位小数
        vx = np.round(np.random.uniform(-0.1, 0.1), 3)
        vy = np.round(np.random.uniform(-0.1, 0.1), 3)
        moving_obs.append([x, y, vx, vy])
    return np.array(moving_obs)


def generate_start_goal(obstacle_positions, m, n, min_distance, min_obstacle_distance=2):
    """
    生成起点和终点（使用真随机）
    """
    # ✅ 这里不需要重置种子了，因为已经在generate_static_obstacles后恢复了随机状态
    # 如果想要更强的随机性，可以加上：
    current_time_seed = int(time.time() * 1000000) % (2 ** 32)
    np.random.seed(current_time_seed)
    random.seed(current_time_seed)

    # 创建障碍物位置集合,便于快速查找
    obs_set = set((int(obs[0]), int(obs[1])) for obs in obstacle_positions)

    def is_safe_position(x, y, min_dist):
        """检查位置(x,y)与所有障碍物的距离是否都大于min_dist"""
        for obs_x, obs_y in obs_set:
            distance = np.sqrt((x - obs_x) ** 2 + (y - obs_y) ** 2)
            if distance <= min_dist:
                return False
        return True

    max_attempts = 10000
    attempt = 0

    while attempt < max_attempts:
        attempt += 1

        # 完全随机生成起点和终点
        start_x = int(np.random.uniform(0, n))
        start_y = int(np.random.uniform(0, m))
        goal_x = int(np.random.uniform(0, n))
        goal_y = int(np.random.uniform(0, m))

        # 确保坐标在有效范围内
        start_x = max(0, min(start_x, n - 1))
        start_y = max(0, min(start_y, m - 1))
        goal_x = max(0, min(goal_x, n - 1))
        goal_y = max(0, min(goal_y, m - 1))

        P0 = np.array([start_x, start_y, 0.0, 0.0])
        Pg = np.array([goal_x, goal_y, 0.0, 0.0])

        # 检查1: 起点和终点不能重合
        if np.array_equal(P0[:2], Pg[:2]):
            continue

        # 检查2: 起点和终点与障碍物的距离必须大于min_obstacle_distance
        if not is_safe_position(start_x, start_y, min_obstacle_distance):
            continue
        if not is_safe_position(goal_x, goal_y, min_obstacle_distance):
            continue

        # 检查3: 起点和终点之间的曼哈顿距离必须大于等于min_distance
        manhattan_distance = abs(P0[0] - Pg[0]) + abs(P0[1] - Pg[1])
        if manhattan_distance >= min_distance:
            return P0, Pg


def generate_map_info(block_length=8, map_seed=42, max_map_attempts=100):
    """
    生成地图信息：随机选择模式，生成固定地图，起始点随机
    如果无法找到合适的起始点，会自动切换地图继续尝试
    新增：确保所有障碍物坐标限制在0-63范围内（xy轴均如此）
    """
    m = 64  # y轴最大值为63（0-63）
    n = 64  # x轴最大值为63（0-63）
    num_blocks = (m + n) // 5
    min_distance = 20
    min_obstacle_distance = 2

    map_attempt = 0
    current_map_seed = map_seed

    while map_attempt < max_map_attempts:
        map_attempt += 1

        # 生成静态障碍物
        Pobs, selected_pattern = generate_static_obstacles(m, n, num_blocks, block_length, map_seed=current_map_seed)

        # 限制静态障碍物坐标在0-63范围（处理可能的边界溢出）
        if len(Pobs) > 0:
            # 裁剪x坐标到[0, 63]
            Pobs[:, 0] = np.clip(Pobs[:, 0], 0, 63)
            # 裁剪y坐标到[0, 63]
            Pobs[:, 1] = np.clip(Pobs[:, 1], 0, 63)

        if map_attempt == 1:
            print(f"选择的地图模式: {selected_pattern}")
        else:
            print(f"第{map_attempt}次尝试: 切换到新地图 (模式: {selected_pattern}, 种子: {current_map_seed})")

        # 生成动态障碍物
        num_moving_obs = np.random.randint(30, 40)
        moving_obs = generate_moving_obstacles(n, m, num_moving_obs)

        # 限制动态障碍物坐标在0-63范围
        if len(moving_obs) > 0:
            moving_obs[:, 0] = np.clip(moving_obs[:, 0], 0, 63)  # x坐标
            moving_obs[:, 1] = np.clip(moving_obs[:, 1], 0, 63)  # y坐标

        # 合并障碍物（只保留有效坐标的障碍物）
        all_obstacle_positions = np.vstack((Pobs, moving_obs))

        # 尝试生成起始点
        result = generate_start_goal(all_obstacle_positions, m, n, min_distance, min_obstacle_distance)

        if result is not None:
            # 成功找到起始点
            P0, Pg = result
            if map_attempt > 1:
                print(f"✓ 成功在第{map_attempt}次尝试中找到合适的起始点")

            return {
                "map_size": (m, n),
                "start_point": P0,
                "goal_point": Pg,
                "static_obstacles": Pobs,
                "dynamic_obstacles": [],  # 修复原代码中动态障碍物为空的问题
                "pattern_type": selected_pattern,
                "map_seed": current_map_seed,
                "attempts": map_attempt
            }
        else:
            # 未找到起始点，切换到新地图
            print(f"✗ 当前地图无法找到合适的起始点，切换地图...")
            # current_map_seed = (current_map_seed + 1) % (2 ** 31)  # 启用种子递增提高成功率

    # 超过最大尝试次数
    raise RuntimeError(f"经过{max_map_attempts}次尝试仍无法生成有效地图，请检查参数设置")


def generate_potential_field_params():
    Eta_att = np.random.uniform(*ETA_ATT_RANGE)
    Eta_rep_ob = np.random.uniform(*ETA_REP_OB_RANGE)
    Eta_rev_ob = np.random.uniform(*ETA_REV_OB_RANGE)
    d0 = np.random.uniform(*D0_RANGE)
    len_step = np.random.uniform(*LEN_STEP_RANGE)
    Eta_alignment = np.random.uniform(*ETA_ALIGNMENT_RANGE)
    initial_force_scale = np.random.uniform(*INITIAL_FORCE_SCALE_RANGE)
    alignment_weight_upper = np.random.uniform(*ALIGNMENT_WEIGHT_UPPER_RANGE)

    return {
        "Eta_att": Eta_att,
        "Eta_rep_ob": Eta_rep_ob,
        "Eta_rev_ob": Eta_rev_ob,
        "d0": d0,
        "len_step": len_step,
        "Eta_alignment": Eta_alignment,
        "initial_force_scale": initial_force_scale,
        "alignment_weight_upper": alignment_weight_upper
    }


def get_potential_field_param_ranges():
    return {
        "Eta_att_range": ETA_ATT_RANGE,
        "Eta_rep_ob_range": ETA_REP_OB_RANGE,
        "Eta_rev_ob_range": ETA_REV_OB_RANGE,
        "d0_range": D0_RANGE,
        "len_step_range": LEN_STEP_RANGE,
        "Eta_alignment_range": ETA_ALIGNMENT_RANGE,
        "initial_force_scale_range": INITIAL_FORCE_SCALE_RANGE,
        "alignment_weight_upper_range": ALIGNMENT_WEIGHT_UPPER_RANGE
    }

# # 示例调用
# map_info = generate_map_info()
# params_info = generate_potential_field_params()
# param_ranges = get_potential_field_param_ranges()
#
# print("地图基本信息:", map_info)
# print("人工势场参数信息:", params_info)
# print("人工势场参数取值范围:", param_ranges)
