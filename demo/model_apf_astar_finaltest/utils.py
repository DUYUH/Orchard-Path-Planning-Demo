import numpy as np
import torch
import torch.nn as nn
from matplotlib.animation import FuncAnimation
import time
import random
import matplotlib
from pathlib import Path
import torch.nn.functional as F

# 设置matplotlib后端
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from demo.model_apf_astar_finaltest.APF_5_3_youhua_min_length import apf
from demo.model_apf_astar_finaltest.Generation_Parameters_adjust_06 import APFParametersGenerator
from demo.model_apf_astar_finaltest.bidirectional_astar_16dir_optimized import run_astar

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

def astar_point(map_2d, start, goal):

    # 1. 准备基础数据
    map_2d = np.asarray(map_2d)
    m, n = map_2d.shape

    # start / goal 是 (row, col)，保持 int
    P0 = np.asarray(start, dtype=float)
    Pg = np.asarray(goal, dtype=float)

    # 静态障碍物和膨胀参数，与你原来的脚本保持一致
    Pobs = np.argwhere(map_2d == 1).tolist()
    param = 1  # 膨胀距离=1

    # 在 eval_benchmark 的场景里，一般没有动态障碍物，就先用空列表
    moving_obs = []

    # 2. 先用 A* 得到一条初始路径（与你原来的 prediction() 一致）
    interpolated_path_As, path_length_As = run_astar(m, n, P0, Pg, Pobs, param)

    return interpolated_path_As

def calculate_direction_vectors(key_points):
    """
    输入：原始关键点序列（如A*路径的关键点），格式为[[x0,y0,...], [x1,y1,...], ...]
    输出：每个关键点的方向向量（相邻两点直连方向，且相邻夹角≤60°）
    核心逻辑：
        - 基础方向：每个点（除最后一个）的方向 = 下一个点 - 当前点（直指下一个点）
        - 夹角约束：相邻方向向量夹角>60°时，小幅旋转后一个向量，使夹角≤60°
        - 最后一个点：沿用前一个点的方向（保证向量数量与关键点一致）
    """
    num_points = len(key_points)
    if num_points < 2:
        # 边界处理：不足2个点时返回默认值（避免报错）
        return np.array([[1.0, 0.0]]) if num_points == 1 else np.array([])

    # 转换为numpy数组，方便批量计算（仅取x,y坐标）
    key_points_np = np.array(key_points)[:, :2]

    # 步骤1：计算初始方向向量（相邻直连、归一化）
    direction_vectors = key_points_np[1:] - key_points_np[:-1]
    norms = np.linalg.norm(direction_vectors, axis=1, keepdims=True)
    direction_vectors = np.where(norms > 1e-8, direction_vectors / norms, direction_vectors)
    # 最后一个点沿用前一个方向
    direction_vectors = np.vstack([direction_vectors, direction_vectors[-1]])

    # 步骤2：调整相邻方向向量夹角（≤60°）
    max_angle_deg = 60
    num_dirs = len(direction_vectors)
    if num_dirs >= 2:
        # 遍历所有相邻方向向量对（从第0对到倒数第2对）
        for i in range(num_dirs - 1):
            v_prev = direction_vectors[i]  # 前一个方向向量
            v_curr = direction_vectors[i + 1]  # 当前（后一个）方向向量

            # 计算两向量的夹角（点积公式，已归一化故简化）
            dot_product = np.dot(v_prev, v_curr)
            dot_product = np.clip(dot_product, -1.0, 1.0)  # 避免数值误差导致cosθ超出[-1,1]
            angle_rad = np.arccos(dot_product)
            angle_deg = np.degrees(angle_rad)

            # 若夹角超过60°，进行小幅旋转调整
            if angle_deg > max_angle_deg:
                # 1. 计算需要旋转的角度（仅旋转超出60°的部分，最小幅度）
                rotate_angle_deg = angle_deg - max_angle_deg

                # 2. 确定旋转方向（按最小角度旋转，朝向前一个向量）
                # 叉积符号判断v_curr相对于v_prev的位置：正=逆时针，负=顺时针
                cross_product = np.cross(v_prev, v_curr)
                # 叉积为正→顺时针旋转（负角度），叉积为负→逆时针旋转（正角度）
                rotate_angle_deg = -rotate_angle_deg if cross_product > 0 else rotate_angle_deg
                rotate_angle_rad = np.radians(rotate_angle_deg)

                # 3. 2D向量旋转公式：[xcosθ - ysinθ, xsinθ + ycosθ]
                cos_rot = np.cos(rotate_angle_rad)
                sin_rot = np.sin(rotate_angle_rad)
                v_curr_rotated = np.array([
                    v_curr[0] * cos_rot - v_curr[1] * sin_rot,
                    v_curr[0] * sin_rot + v_curr[1] * cos_rot
                ])

                # 4. 归一化旋转后的向量（保证方向纯净）
                v_curr_rotated = v_curr_rotated / np.linalg.norm(v_curr_rotated)

                # 5. 更新方向向量（小幅度偏移后的结果）
                direction_vectors[i + 1] = v_curr_rotated

    return direction_vectors

# 反归一化函数（与训练代码一致）
def denormalize_params(norm_param, param_ranges):
    param_names = ["Eta_att_range", "Eta_rep_ob_range", "Eta_rev_ob_range",
                   "d0_range", "len_step_range", "Eta_alignment_range",
                   "initial_force_scale_range", "alignment_weight_upper_range"]
    denorm_params = []
    for i, name in enumerate(param_names):
        min_val, max_val = param_ranges[name]
        denorm = min_val + norm_param[i] * (max_val - min_val)
        denorm_params.append(denorm)
    return np.array(denorm_params)


# 路径插值与方向向量计算
def interpolate_path(key_points):
    interpolated_points = []
    for i in range(len(key_points) - 1):
        start = key_points[i][:2]
        end = key_points[i + 1][:2]
        dist = np.linalg.norm(end - start)
        steps = max(1, int(dist * 6))
        for t in np.linspace(0, 1, steps + 2)[1:-1]:
            interpolated_points.append(start + t * (end - start))
    return np.array([key_points[0][:2]] + interpolated_points + [key_points[-1][:2]])


# def calculate_direction_vectors(interpolated_path_As, interpolated_points):
#     direction_vectors = []
#     for i in range(len(interpolated_path_As)):
#         if i == len(interpolated_path_As) - 1:
#             direction_vectors.append(np.array([0, 0]))
#         else:
#             current = interpolated_path_As[i][:2]
#             idx = np.argmin(np.linalg.norm(interpolated_points - current, axis=1))
#             next_idx = min(idx + 5, len(interpolated_points) - 1)
#             direction_vectors.append(interpolated_points[next_idx] - interpolated_points[idx])
#     return np.array(direction_vectors)


# 路径可视化函数
def visualize_path(all_points, map_info, pred_dir_vectors=None, raw_dir_vectors=None, save_fig=None, show=True):
    m, n = map_info["map_size"]
    P0 = map_info["start_point"]
    Pg = map_info["goal_point"]
    Pobs = map_info["static_obstacles"]
    moving_obs = map_info["dynamic_obstacles"]
    interpolated_path_As = map_info.get("interpolated_path_As", [])

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(0, n)
    ax.set_ylim(0, m)
    ax.set_aspect('equal')
    plt.grid(True)
    plt.title("Path Planning Result and Direction Vectors")

    # 绘制网格线
    for i in range(m + 1):
        ax.plot([0, n], [i, i], 'k', lw=0.5)
    for j in range(n + 1):
        ax.plot([j, j], [0, m], 'k', lw=0.5)

    # Draw obstacles, start, and goal
    ax.add_patch(plt.Rectangle((P0[0] - 0.5, P0[1] - 0.5), 1, 1, color='lime', label='Start'))
    ax.add_patch(plt.Rectangle((Pg[0] - 0.5, Pg[1] - 0.5), 1, 1, color='red', label='Goal'))
    for obs in Pobs:
        ax.add_patch(plt.Rectangle((obs[0] - 0.5, obs[1] - 0.5), 1, 1, color='black',
                                   label='Static Obstacles' if obs == Pobs[0] else ""))
    for obs in moving_obs:
        ax.add_patch(plt.Circle((obs[0] - 0.5, obs[1] - 0.5), 0.3, color='gray',
                                label='Dynamic Obstacles' if obs == moving_obs[0] else ""))

    # 绘制关键点
    if len(interpolated_path_As) > 0:
        key_x, key_y = zip(*[p[:2] for p in interpolated_path_As])
        ax.scatter(key_x, key_y, c='purple', s=50, marker='X', label='Path Keypoints')

    # 绘制方向向量
    if pred_dir_vectors is not None and len(interpolated_path_As) > 0:
        for i in range(len(pred_dir_vectors)):
            if i >= len(interpolated_path_As):
                break
            x, y = interpolated_path_As[i][:2]
            dx, dy = pred_dir_vectors[i] * 2
            ax.arrow(x, y, dx, dy, color='blue', width=0.05, label='Predicted Direction' if i == 0 else "")

    if raw_dir_vectors is not None and len(interpolated_path_As) > 0:
        for i in range(len(raw_dir_vectors)):
            if i >= len(interpolated_path_As):
                break
            x, y = interpolated_path_As[i][:2]
            dx, dy = raw_dir_vectors[i] * 2
            ax.arrow(x, y, dx, dy, color='green', width=0.05, label='Initial Direction' if i == 0 else "")

    # 路径动画
    path_line, = ax.plot([], [], 'b-', lw=1.5, label='Planned Path')
    ax.legend()

    def update(frame):
        path_line.set_data([p[0] for p in all_points[:frame + 1]], [p[1] for p in all_points[:frame + 1]])
        return path_line,

    ani = FuncAnimation(fig, update, frames=len(all_points), init_func=lambda: (path_line,), blit=True, interval=30)
    if save_fig:
        # 保存动画的最终静态帧，避免直接保存空白初始画面
        if len(all_points) > 0:
            update(len(all_points) - 1)
            fig.canvas.draw()

        save_path = Path(save_fig).expanduser()
        if not save_path.is_absolute():
            save_path = Path.cwd() / save_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)


def preprocess_obstacle_distances(points, obstacles):
    """计算路径点到最近障碍物的距离并转换为张量"""
    distances = []
    obstacles_np = np.array(obstacles)
    for point in points:
        if len(obstacles_np) == 0:
            distances.append(0.0)
        else:
            dists = np.linalg.norm(obstacles_np - point[:2], axis=1)
            distances.append(np.min(dists))

    dist_tensor = torch.from_numpy(np.array(distances)).float()
    dist_tensor = dist_tensor.unsqueeze(0)  # 形状 [1, N]
    return dist_tensor

def calculate_curvature(path_points, index):
    """计算曲率，与训练代码保持一致"""
    if index < 1 or index >= len(path_points) - 1:
        return 0
    path_points_2d = [point[:2] for point in path_points]
    v1 = np.array(path_points_2d[index - 1]) - np.array(path_points_2d[index])
    v2 = np.array(path_points_2d[index + 1]) - np.array(path_points_2d[index])
    v1_3d = np.append(v1, 0)
    v2_3d = np.append(v2, 0)
    cross_product = np.cross(v1_3d, v2_3d)
    curvature = np.abs(cross_product) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    return np.sum(curvature)

def extract_path_features(path_points, predicted_dir_vectors, segment_index, prev_last_direction):
    """提取路径特征，与训练代码中的extract_intermediate_features保持一致的计算方式"""
    if len(path_points) < 2:
        return None

    # 计算方向向量
    first_direction = np.array(path_points[1][:2]) - np.array(path_points[0][:2])
    last_direction = np.array(path_points[-1][:2]) - np.array(path_points[-2][:2])

    # 计算起始方向余弦相似度（与训练代码一致）
    if segment_index == 0:
        ref_dir = predicted_dir_vectors[segment_index] if len(
            predicted_dir_vectors) > segment_index else prev_last_direction
    else:
        ref_dir = prev_last_direction

    norm_ref = np.linalg.norm(ref_dir)
    norm_start = np.linalg.norm(first_direction)
    if norm_ref > 0 and norm_start > 0:
        cosine_start = np.dot(ref_dir, first_direction) / (norm_ref * norm_start)
    else:
        cosine_start = 0

    # 计算终点方向余弦相似度（与训练代码一致）
    if segment_index + 1 < len(predicted_dir_vectors):
        end_ref_dir = predicted_dir_vectors[segment_index + 1]
        norm_end_ref = np.linalg.norm(end_ref_dir)
        norm_end = np.linalg.norm(last_direction)
        if norm_end_ref > 0 and norm_end > 0:
            cosine_end = np.dot(end_ref_dir, last_direction) / (norm_end_ref * norm_end)
        else:
            cosine_end = 0
    else:
        cosine_end = 0

    # 计算曲率
    curvatures = [calculate_curvature(path_points, j) for j in range(1, len(path_points) - 1)]
    avg_curvature = np.mean(curvatures) if curvatures else 0
    max_curvature = np.max(curvatures) if curvatures else 0

    # 计算长度相关指标
    start_point = path_points[0][:2]
    end_point = path_points[-1][:2]
    path_length = sum(np.linalg.norm(np.array(path_points[i + 1][:2]) - np.array(path_points[i][:2]))
                      for i in range(len(path_points) - 1))
    straight_distance = np.linalg.norm(np.array(end_point) - np.array(start_point))
    length_efficiency = path_length / straight_distance if straight_distance > 0 else float('inf')

    return {
        "cosine_start": cosine_start,
        "cosine_end": cosine_end,
        "avg_curvature": avg_curvature,
        "max_curvature": max_curvature,
        "path_length": path_length,
        "straight_distance": straight_distance,
        "length_efficiency": length_efficiency,
        "start_point": start_point,
        "end_point": end_point,
        "reached_goal": len(path_points) > 1,
        "first_direction": first_direction,
        "last_direction": last_direction
    }

def generate_apf_path(interpolated_path_As, map_2d, model_dir_vectors, apf_params_denorm, moving_obs=None):
    """
    生成APF路径并返回包含特征和详细信息的结果

    参数:
        interpolated_path_As: 路径关键点数组
        map_2d: 二维地图数据
        model_dir_vectors: 模型预测的方向向量（pred_dir_vectors）
        apf_params_denorm: 反归一化后的APF参数（denorm_params）
        moving_obs: 动态障碍物列表（可选）

    返回:
        包含完整路径信息、特征和状态的字典
    """
    # 初始化参数
    moving_obs = moving_obs if moving_obs is not None else []
    map_size = (map_2d.shape[0], map_2d.shape[1])
    m, n = map_size  # 地图尺寸
    Pobs = np.argwhere(map_2d == 1).tolist()  # 静态障碍物
    seq_length = len(interpolated_path_As) - 1

    # 初始化存储变量
    all_points = []  # 完整路径点
    total_length = 0.0  # 总路径长度
    all_segments = []  # 各路段结果
    all_features = []  # 各路段特征
    min_obstacle_distances = []  # 各路段最小障碍物距离
    prev_last_direction = np.array([0.0, 0.0])  # 上一路段最终方向

    for i in range(seq_length):
        start = interpolated_path_As[i]
        end = interpolated_path_As[i + 1]
        current_params = apf_params_denorm[i]
        print(f"\nProcessing segment {i + 1}/{seq_length}")
        print(f"  Start: {start[:2]}, Goal: {end[:2]}")

        # 选择目标方向向量（与训练代码一致）
        target_dir_idx = min(i + 1, len(model_dir_vectors) - 1)
        target_dir = model_dir_vectors[target_dir_idx]
        success = False
        segment_result = None

        # 多次尝试生成路径，逐步调整参数
        for attempt in range(5):
            scale = 0.8 ** attempt
            try:
                # 调用APF算法（保留原始返回值）
                apf_return = apf(
                    m=map_size[0], n=map_size[1],
                    P0=start, Pg=end,
                    moving_obs=moving_obs, Pobs=Pobs,
                    target_direction=target_dir,
                    initial_direction=prev_last_direction,
                    Eta_alignment=current_params[5],
                    initial_force_scale=current_params[6] * scale,
                    alignment_weight_upper=current_params[7] * scale,
                    Eta_att=current_params[0],
                    Eta_rep_ob=current_params[1] * scale,
                    Eta_rev_ob=current_params[2] * scale,
                    d0=current_params[3],
                    len_step=current_params[4],
                    max_iter=2000,
                    epsilon=1e-4
                )

                # 解析APF返回值
                path, length, reached, first_dir, last_dir, apf_extra, min_dist = apf_return

                # 记录最小障碍物距离（无论是否成功都记录尝试结果）
                min_obstacle_distances.append(min_dist)

                # 检查路径是否有效
                if reached and len(path) > 1:
                    # 提取路径特征（需要确保extract_path_features函数已定义）
                    features = extract_path_features(
                        path, model_dir_vectors, i, prev_last_direction
                    )

                    # 更新全局变量
                    all_points.extend(path)
                    total_length += length
                    prev_last_direction = last_dir
                    all_features.append(features)
                    success = True

                    # 记录当前路段结果
                    segment_result = {
                        "success": True,
                        "path": path,
                        "length": length,
                        "features": features,
                        "min_obstacle_distance": min_dist,
                        "predicted_direction": target_dir,
                        "attempts_used": attempt + 1,
                        "start_point": start[:2],
                        "end_point": end[:2]
                    }
                    print(f"  Segment generated successfully (attempt {attempt + 1}/5), length: {length:.2f}, points: {len(path)}")
                    break

            except Exception as e:
                # 仅在最后一次尝试失败时打印错误
                if attempt == 4:
                    print(f"  Segment {i} generation error: {str(e)}")
                continue

        # 处理路段生成失败情况
        if not success:
            print(f"  Segment {i + 1} failed, stopping path generation")
            return {
                "full_path": all_points,
                "segments": all_segments,
                "total_length": total_length,
                "success": False,
                "features": None,  # 整体特征生成失败
                "min_obstacle_distances": min_obstacle_distances,
                "segment_features": all_features,
                "predicted_directions": model_dir_vectors[:i + 1]  # 已处理的预测方向
            }

        all_segments.append(segment_result)

    # 计算整体特征（所有路段成功时）
    overall_features = {
        "avg_cosine_start": np.mean([f["cosine_start"] for f in all_features]) if all_features else 0,
        "avg_cosine_end": np.mean([f["cosine_end"] for f in all_features]) if all_features else 0,
        "avg_curvature": np.mean([f["avg_curvature"] for f in all_features]) if all_features else 0,
        "max_curvature": np.max([f["max_curvature"] for f in all_features]) if all_features else 0,
        "total_length": total_length,
        "avg_length_efficiency": np.mean([f["length_efficiency"] for f in all_features]) if all_features else 0,
        "avg_min_obstacle_distance": np.mean(min_obstacle_distances) if min_obstacle_distances else 0,
        "success_rate": len(all_features) / seq_length if seq_length > 0 else 0
    }

    # 所有路段成功时的返回结果
    return {
        "full_path": all_points,
        "segments": all_segments,
        "total_length": total_length,
        "success": len(all_features) == seq_length,
        "features": overall_features,
        "min_obstacle_distances": min_obstacle_distances,
        "segment_features": all_features,
        "predicted_directions": model_dir_vectors[:seq_length],
        "params": apf_params_denorm,
        "dirs": model_dir_vectors
    }


def ture_generate_apf_path(interpolated_path_As, map_2d, model_dir_vectors, moving_obs=None):
    """
    生成APF路径并返回包含特征和详细信息的结果

    参数:
        interpolated_path_As: 路径关键点数组
        map_2d: 二维地图数据
        model_dir_vectors: 模型预测的方向向量（pred_dir_vectors）
        apf_params_denorm: 反归一化后的APF参数（denorm_params）
        moving_obs: 动态障碍物列表（可选）

    返回:
        包含完整路径信息、特征和状态的字典
    """

    # 初始化APF参数生成器
    generator = APFParametersGenerator(map_size=(map_2d.shape[0], map_2d.shape[1]))
    apf_params_denorm=[]

    # 初始化参数
    moving_obs = moving_obs if moving_obs is not None else []
    map_size = (map_2d.shape[0], map_2d.shape[1])
    m, n = map_size  # 地图尺寸
    Pobs = np.argwhere(map_2d == 1).tolist()  # 静态障碍物
    seq_length = len(interpolated_path_As) - 1

    # 初始化存储变量
    all_points = []  # 完整路径点
    total_length = 0.0  # 总路径长度
    all_segments = []  # 各路段结果
    all_features = []  # 各路段特征
    min_obstacle_distances = []  # 各路段最小障碍物距离
    prev_last_direction = np.array([0.0, 0.0])  # 上一路段最终方向

    for i in range(seq_length):
        start = interpolated_path_As[i]
        end = interpolated_path_As[i + 1]

        print(f"\nProcessing segment {i + 1}/{seq_length}")
        print(f"  Start: {start[:2]}, Goal: {end[:2]}")

        # 选择目标方向向量（与训练代码一致）
        target_dir_idx = min(i + 1, len(model_dir_vectors) - 1)
        target_dir = model_dir_vectors[target_dir_idx]

        # 动态生成APF参数
        apf_params = generator.generate_apf_params(
            segment_start=start,
            segment_end=end,
            prev_direction=prev_last_direction,
            current_direction=target_dir,  # 使用新计算的方向向量
            obstacles=Pobs,
            moving_obstacles=moving_obs
        )

        Eta_att = apf_params["Eta_att"]
        Eta_rep_ob = apf_params["Eta_rep_ob"]
        Eta_rev_ob = apf_params["Eta_rev_ob"]
        d0 = apf_params["d0"]
        len_step = apf_params["len_step"]
        Eta_alignment = apf_params["Eta_alignment"]
        initial_force_scale = apf_params["initial_force_scale"]
        alignment_weight_upper = apf_params["alignment_weight_upper"]

        success = False
        segment_result = None

        # 多次尝试生成路径，逐步调整参数
        for attempt in range(5):
            scale = 0.8 ** attempt
            try:
                # 调用APF算法（保留原始返回值）
                apf_return = apf(
                    m=map_size[0], n=map_size[1],
                    P0=start, Pg=end,
                    moving_obs=moving_obs, Pobs=Pobs,
                    target_direction=target_dir,
                    initial_direction=prev_last_direction,
                    Eta_alignment=Eta_alignment,
                    initial_force_scale=initial_force_scale * scale,
                    alignment_weight_upper=alignment_weight_upper * scale,
                    Eta_att=Eta_att,
                    Eta_rep_ob=Eta_rep_ob * scale,
                    Eta_rev_ob=Eta_rev_ob * scale,
                    d0=d0,
                    len_step=len_step,
                    max_iter=2000,
                    epsilon=1e-4
                )

                # 解析APF返回值
                path, length, reached, first_dir, last_dir, apf_extra, min_dist = apf_return

                # 记录最小障碍物距离（无论是否成功都记录尝试结果）
                min_obstacle_distances.append(min_dist)
                apf_params_denorm.append(apf_params)

                # 检查路径是否有效
                if reached and len(path) > 1:
                    # 提取路径特征（需要确保extract_path_features函数已定义）
                    features = extract_path_features(
                        path, model_dir_vectors, i, prev_last_direction
                    )

                    # 更新全局变量
                    all_points.extend(path)
                    total_length += length
                    prev_last_direction = last_dir
                    all_features.append(features)
                    success = True

                    # 记录当前路段结果
                    segment_result = {
                        "success": True,
                        "path": path,
                        "length": length,
                        "features": features,
                        "min_obstacle_distance": min_dist,
                        "predicted_direction": target_dir,
                        "attempts_used": attempt + 1,
                        "start_point": start[:2],
                        "end_point": end[:2]
                    }
                    print(f"  Segment generated successfully (attempt {attempt + 1}/5), length: {length:.2f}, points: {len(path)}")
                    break

            except Exception as e:
                # 仅在最后一次尝试失败时打印错误
                if attempt == 4:
                    print(f"  Segment {i} generation error: {str(e)}")
                continue

        # 处理路段生成失败情况
        if not success:
            print(f"  Segment {i + 1} failed, stopping path generation")
            return {
                "full_path": all_points,
                "segments": all_segments,
                "total_length": total_length,
                "success": False,
                "features": None,  # 整体特征生成失败
                "min_obstacle_distances": min_obstacle_distances,
                "segment_features": all_features,
                "predicted_directions": model_dir_vectors[:i + 1]  # 已处理的预测方向
            }

        all_segments.append(segment_result)

    # 计算整体特征（所有路段成功时）
    overall_features = {
        "avg_cosine_start": np.mean([f["cosine_start"] for f in all_features]) if all_features else 0,
        "avg_cosine_end": np.mean([f["cosine_end"] for f in all_features]) if all_features else 0,
        "avg_curvature": np.mean([f["avg_curvature"] for f in all_features]) if all_features else 0,
        "max_curvature": np.max([f["max_curvature"] for f in all_features]) if all_features else 0,
        "total_length": total_length,
        "avg_length_efficiency": np.mean([f["length_efficiency"] for f in all_features]) if all_features else 0,
        "avg_min_obstacle_distance": np.mean(min_obstacle_distances) if min_obstacle_distances else 0,
        "success_rate": len(all_features) / seq_length if seq_length > 0 else 0
    }

    # 所有路段成功时的返回结果
    return {
        "full_path": all_points,
        "segments": all_segments,
        "total_length": total_length,
        "success": len(all_features) == seq_length,
        "features": overall_features,
        "min_obstacle_distances": min_obstacle_distances,
        "segment_features": all_features,
        "predicted_directions": model_dir_vectors[:seq_length],
        "params": apf_params_denorm,
        "dirs": model_dir_vectors
    }
