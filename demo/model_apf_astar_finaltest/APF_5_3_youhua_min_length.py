import numpy as np
from scipy.interpolate import interp1d
import math


def ensure_4d(coords):
    """
    将输入坐标转换为4维格式（x, y, vx, vy）
    如果输入是2维，则速度分量补0；如果是4维则保持不变
    """
    coords = np.array(coords)
    if coords.ndim == 1:  # 单个点
        if len(coords) == 2:
            return np.array([coords[0], coords[1], 0.0, 0.0])
        elif len(coords) == 4:
            return coords
        else:
            raise ValueError(f"坐标必须是2维或4维，实际是{len(coords)}维")
    elif coords.ndim == 2:  # 点集合
        if coords.shape[1] == 2:
            # 为每个点添加速度分量(0,0)
            return np.hstack([coords, np.zeros((coords.shape[0], 2))])
        elif coords.shape[1] == 4:
            return coords
        else:
            raise ValueError(f"坐标集合必须是(N,2)或(N,4)格式，实际是{coords.shape}")
    else:
        raise ValueError(f"坐标维度必须是1或2，实际是{coords.ndim}")


# 路径插值函数（保持不变）
def interpolate_path(path, num_points=100):
    if path is None or len(path) < 2:
        return path
    path = np.array(path)
    x = path[:, 0]
    y = path[:, 1]
    t = np.linspace(0, 1, len(x))
    t_new = np.linspace(0, 1, num_points)
    f_x = interp1d(t, x, kind='linear')
    f_y = interp1d(t, y, kind='linear')
    x_new = f_x(t_new)
    y_new = f_y(t_new)
    new_path = np.column_stack((x_new, y_new, np.zeros(num_points), np.zeros(num_points)))
    return new_path


# 人工势场算法实现（新增最小避障距离返回）
def apf(m, n, P0, Pg, moving_obs, Pobs, target_direction, initial_direction, Eta_alignment=0.5,
        initial_force_scale=100, alignment_weight_upper=0.5,
        Eta_att=5, Eta_rep_ob=15, Eta_rev_ob=20,
        d0=6, len_step=0.1, max_iter=1000, epsilon=1e-5,
        num_interpolation_points=100):
    # 处理 moving_obs 和 Pobs 为空的情况（保持不变）
    if len(moving_obs) == 0:
        moving_obs = np.empty((0, 4))
    if len(Pobs) == 0:
        Pobs = np.empty((0, 4))

    # 确保 P0 是 4 维的
    P0 = ensure_4d(P0)
    Pg = ensure_4d(Pg)
    moving_obs = ensure_4d(moving_obs)
    Pobs = ensure_4d(Pobs)

    Pg = np.array(Pg).reshape(1, -1)

    # 初始化路径和状态变量（新增：最小避障距离追踪）
    Pi = P0.copy()
    path = [Pi.copy()]
    reached_goal = False
    path_length_accumulator = 0.0  # 累加路径长度
    min_obstacle_distance = float('inf')  # 新增：初始化最小距离为无穷大

    # 计算起点到目标点的距离和相关参数（保持不变）
    start_goal_dist = np.linalg.norm(Pg[0, :2] - P0[:2])
    max_alignment_steps = int(start_goal_dist / len_step)
    initial_force_steps = int(0.2 * max_alignment_steps)
    direction_flip_count = 0
    first_direction = None
    last_direction = None
    prev_unit_F = None

    max_step=0.2
    # ✅ 就在这里加（最合适）
    # 工程稳定性约束：限制势场最大影响范围
    d0 = min(d0, 10.0 * max_step)

    # 主循环（保持不变）
    for step in range(max_iter):
        # 动态障碍物更新（向量化优化）
        if len(moving_obs) > 0:
            # 批量更新位置
            moving_obs[:, :2] += moving_obs[:, 2:]
            # 批量筛选有效障碍物（在地图范围内）
            in_bounds = (moving_obs[:, 0] >= 0) & (moving_obs[:, 0] < n) & \
                        (moving_obs[:, 1] >= 0) & (moving_obs[:, 1] < m)
            moving_obs = moving_obs[in_bounds]
        # 合并障碍物（保持不变）
        P = np.vstack([Pobs, moving_obs, Pg])
        N = P.shape[0]

        # 到达目标判断（保持不变）
        goal_vec = Pg[0, :2] - Pi[:2]
        dist_goal = np.linalg.norm(goal_vec)
        if dist_goal < 0.5:
            reached_goal = True
            break

        # 力初始化（保持不变）
        F_att = np.zeros(2)
        F_rep_total = np.zeros(2)
        F_align = np.zeros(2)
        F_initial = np.zeros(2)

        # 计算引力（保持不变）
        if dist_goal > epsilon:
            F_att = Eta_att * dist_goal * (goal_vec / dist_goal)

        # 筛选影响范围内的障碍物（向量化优化）
        current_min_dist = float('inf')  # 新增：当前步骤的最小距离
        if N - 1 > 0:  # 存在障碍物时
            # 批量计算当前位置到所有障碍物的距离
            obs_positions = P[:-1, :2]  # 所有障碍物的位置（不含目标点）
            delta_pos = Pi[:2] - obs_positions  # 向量差（批量计算）
            dist_pos = np.linalg.norm(delta_pos, axis=1)  # 距离（批量计算）
            # 筛选距离 < d0 的障碍物索引
            nearby_indices = np.where((dist_pos < d0) & (dist_pos > epsilon))[0]

            # 新增：更新当前步骤的最小距离
            if len(dist_pos) > 0:
                current_min_dist = np.min(dist_pos)

        # 计算斥力（仅遍历筛选后的障碍物）
        for j in nearby_indices:
            obs = P[j]
            delta_pos_j = delta_pos[j]  # 直接使用已计算的向量差
            dist_pos_j = dist_pos[j]  # 直接使用已计算的距离
            unit_pos = delta_pos_j / dist_pos_j
            # 斥力分量1（位置势场）
            rep1_mag = Eta_rep_ob * (1 / dist_pos_j - 1 / d0) * dist_goal / (dist_pos_j ** 2 + epsilon)
            F_rep1 = rep1_mag * unit_pos
            # 斥力分量2（速度势场）
            delta_vel = Pi[2:] - obs[2:]
            dist_vel = np.linalg.norm(delta_vel)
            if dist_vel > epsilon:
                unit_vel = delta_vel / dist_vel
                rep2_mag = Eta_rev_ob * dist_vel / (dist_pos_j ** 2 + epsilon)
                F_rep2 = rep2_mag * unit_vel
            else:
                F_rep2 = np.zeros(2)
            F_rep_total += F_rep1 + F_rep2

        # 新增：更新全局最小距离
        if current_min_dist < min_obstacle_distance:
            min_obstacle_distance = current_min_dist

        # 步长计算（保持不变）
        goal_ratio = 0.5 + (1 - 0.5) * (dist_goal / start_goal_dist)
        if min_obstacle_distance < d0:  # 修改：使用全局最小距离
            obs_ratio = 0.5 + (1 - 0.5) * ((3 * d0 - min_obstacle_distance) / (3 * d0))
        else:
            obs_ratio = 1
        current_len_step = len_step * goal_ratio * obs_ratio
        # 工程约束：限制最大步长，防止过冲 / 来不及纠正
        current_len_step = min(current_len_step, max_step)
        # 累加路径长度
        path_length_accumulator += current_len_step

        # 方向纠正力（保持不变）
        target_dir = np.array(target_direction)
        dir_norm = np.linalg.norm(target_dir)
        if dir_norm > 1e-5:
            dir_normalized = target_dir / dir_norm
            x_p, y_p = Pi[:2]
            x_g, y_g = Pg[0, :2]
            vertical_distance = (x_p - x_g) * dir_normalized[1] - (y_p - y_g) * dir_normalized[0]
            mid_point = max_alignment_steps
            alignment_weight = alignment_weight_upper / (1 + np.exp(-(step - mid_point) / (max_alignment_steps / 4)))
            if min_obstacle_distance >= d0 / 2:  # 修改：使用全局最小距离
                mid_dist = d0
                alignment_obs_weight = 1 / (1 + np.exp(-(min_obstacle_distance - mid_dist) / (d0 / 4)))
            else:
                alignment_obs_weight = 0
            if Eta_alignment > 0.0:
                aligned_dir = np.array([-dir_normalized[1], dir_normalized[0]])
                F_align = Eta_alignment * vertical_distance * aligned_dir
                F_align *= alignment_weight * alignment_obs_weight

        # ===== 平滑初始力（方案 A：指数衰减，不再硬切换）=====
        initial_dir = np.array(initial_direction)
        dir_norm_init = np.linalg.norm(initial_dir)

        if dir_norm_init > 1e-5 and min_obstacle_distance >= d0 / 2:
            unit_initial_dir = initial_dir / dir_norm_init

            # 指数衰减权重（C∞ 连续）
            tau = max(initial_force_steps, 1)  # 防止除 0
            w_init = np.exp(-step / tau)

            # 平滑初始力（永远不直接为 0）
            F_initial = initial_force_scale * unit_initial_dir * w_init
        else:
            F_initial = np.zeros(2)

        # 合力计算与防卡死机制（保持不变）
        if step < 10:
            factor = 1 / (1 + np.exp(-(step - 4.5)))
        else:
            factor = 1
        F_total = factor * (F_att + F_rep_total + F_align) + F_initial
        F_norm = np.linalg.norm(F_total)

        # 防卡死机制（保持不变）
        if F_norm < epsilon:
            # （代码逻辑不变，此处省略）
            print("防卡死机制生效")
            safe = False
            max_trials = 100
            trial = 0
            shorter_len_step = current_len_step * 0.1
            target_dir = Pg[:2] - Pi[:2]
            target_dir_norm = np.linalg.norm(target_dir)
            if target_dir_norm > 1e-5:
                unit_target_dir = target_dir / target_dir_norm
            else:
                unit_target_dir = np.array([0, 0])
            tried_angles = []
            while not safe and trial < max_trials:
                valid_angle = False
                while not valid_angle:
                    angle_offset = np.random.uniform(-np.pi / 4, np.pi / 4)
                    if angle_offset not in tried_angles:
                        valid_angle = True
                        tried_angles.append(angle_offset)
                rotation_matrix = np.array([[np.cos(angle_offset), -np.sin(angle_offset)],
                                            [np.sin(angle_offset), np.cos(angle_offset)]])
                if target_dir_norm > 1e-5:
                    random_dir = np.dot(rotation_matrix, unit_target_dir)
                else:
                    random_dir = np.random.randn(2)
                    random_dir = random_dir / np.linalg.norm(random_dir)
                obstacle_repulsion = np.array([0, 0])
                for obs in Pobs:
                    obs_dir = Pi[:2] - obs[:2]
                    obs_dist = np.linalg.norm(obs_dir)
                    if obs_dist <= 2:
                        obstacle_repulsion += obs_dir / (obs_dist ** 2)
                if np.linalg.norm(obstacle_repulsion) > 1e-5:
                    obstacle_repulsion = obstacle_repulsion / np.linalg.norm(obstacle_repulsion)
                    random_dir = random_dir + obstacle_repulsion
                    random_dir = random_dir / np.linalg.norm(random_dir)
                F_total = 0.1 * random_dir
                F_norm = np.linalg.norm(F_total)
                if F_norm < 1e-5:
                    continue
                next_pos = Pi[:2] + shorter_len_step * (F_total / F_norm)
                in_map = (0 <= next_pos[0] < n) and (0 <= next_pos[1] < m)
                if not in_map:
                    continue
                safe = True
                obstacle_safe_ranges = [(obs[:2], 0.7071) for obs in Pobs]
                for obs_pos, safe_dist in obstacle_safe_ranges:
                    distance = np.linalg.norm(next_pos - obs_pos)
                    if distance <= safe_dist:
                        safe = False
                        break
                trial += 1
            if trial < max_trials:
                F_total = F_total
                F_norm = np.linalg.norm(F_total)
            else:
                target_dir = Pg[:2] - Pi[:2]
                target_dir_norm = np.linalg.norm(target_dir)
                if target_dir_norm > 1e-5:
                    F_total = 0.1 * (target_dir / target_dir_norm)
                else:
                    F_total = 0.1 * np.random.randn(2)
                F_norm = np.linalg.norm(F_total)

        # 更新位置和速度（保持不变）
        unit_F = F_total / F_norm
        if step == 0:
            first_direction = unit_F.copy()
        last_direction = unit_F.copy()
        if prev_unit_F is not None:
            dot_product = np.dot(unit_F, prev_unit_F)
            if dot_product < 0:
                direction_flip_count += 1
        prev_unit_F = unit_F.copy()
        Pi[:2] += current_len_step * unit_F
        Pi[2:] = 0.3 * unit_F
        path.append(Pi.copy())

    # 路径插值（保持不变）
    interpolated_path = interpolate_path(path, num_interpolation_points)

    # 直接返回累加的路径长度（优化）
    path_length = path_length_accumulator

    # 新增：处理无障碍物的情况（最小距离设为无穷大）
    if min_obstacle_distance == float('inf'):
        min_obstacle_distance = None

    # 新增：将最小避障距离加入返回值
    return interpolated_path, path_length, reached_goal, first_direction, last_direction, direction_flip_count, min_obstacle_distance


# 示例调用（更新返回值接收）
if __name__ == "__main__":
    m, n = 20, 20
    P0 = np.array([14.0, 3.0, 0.0, 0.0])
    Pg = np.array([7.0, 16.0, 0.0, 0.0])
    moving_obs = np.array([[3.0, 9.0, 0.08, 0.0]])
    Pobs = np.array([
        [18, 10, 0, 0], [19, 10, 0, 0], [13, 13, 0, 0], [14, 13, 0, 0],
        [15, 13, 0, 0], [16, 13, 0, 0], [3, 5, 0, 0], [4, 5, 0, 0], [5, 5, 0, 0],
        [3, 12, 0, 0], [4, 12, 0, 0], [5, 12, 0, 0], [6, 12, 0, 0]
    ], dtype=float)
    target_direction = (0, 1)
    initial_direction = (0, 0)
    # 新增：接收最小避障距离返回值
    interpolated_path, path_length, reached_goal, first_direction, last_direction, direction_flip_count, min_obs_dist = apf(
        m, n, P0, Pg, moving_obs, Pobs, target_direction, initial_direction,
        Eta_alignment=10, initial_force_scale=200, alignment_weight_upper=0.7,
        Eta_att=5, Eta_rep_ob=15, Eta_rev_ob=20, d0=6, len_step=0.1, max_iter=500,
        num_interpolation_points=100
    )
    print(f"路径总长度: {path_length:.2f}")
    print(f"是否到达终点: {reached_goal}")
    print(f"最小避障距离: {min_obs_dist:.2f}")  # 新增：打印最小避障距离