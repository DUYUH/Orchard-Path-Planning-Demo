import numpy as np
import heapq
from scipy.special import comb
from scipy.ndimage import distance_transform_edt
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# ====================== 基础数据结构 ======================
class Node:
    def __init__(self, position, parent=None, g=0, h=0):
        self.position = position
        self.parent = parent
        self.g = g
        self.h = h
        self.f = g + h

    def __lt__(self, other):
        return self.f < other.f


# ====================== 启发式函数 ======================
def heuristic(a, b, prev_node=None, next_node=None, distance_field=None):
    # 曼哈顿距离
    manhattan_distance = abs(a[0] - b[0]) + abs(a[1] - b[1])

    # 拐点惩罚
    if prev_node is not None and next_node is not None:
        vector1 = np.array([a[0] - prev_node[0], a[1] - prev_node[1]])
        vector2 = np.array([next_node[0] - a[0], next_node[1] - a[1]])
        dot_product = np.dot(vector1, vector2)
        norm_product = np.linalg.norm(vector1) * np.linalg.norm(vector2)
        cos_angle = dot_product / norm_product if norm_product != 0 else 1
        is_turning_point = abs(cos_angle - 1) > 1e-6
    else:
        is_turning_point = False

    if is_turning_point and distance_field is not None:
        min_distance = distance_field[int(a[1]), int(a[0])]
        if min_distance < 3:
            penalty = (3 - min_distance) ** 2 * 100
            manhattan_distance += penalty

    return manhattan_distance


# ====================== 障碍物膨胀 ======================
def expand_obstacles(obstacles, grid_size, influence_distance=0.5):
    expanded_obstacles = set()
    for obs in obstacles:
        x, y = obs
        start_y = int(max(0, y - influence_distance))
        end_y = int(min(grid_size[0], y + influence_distance + 1))
        start_x = int(max(0, x - influence_distance))
        end_x = int(min(grid_size[1], x + influence_distance + 1))
        for i in range(start_y, end_y):
            for j in range(start_x, end_x):
                expanded_obstacles.add((j, i))
    return expanded_obstacles


# ====================== A*双向 主算法 ======================
def a_star(start, goal, grid_size, obstacles, distance_field, influence_distance=0.5):
    """双向A*搜索 - 修复版"""

    def get_move_cost(dx, dy):
        if dx == 0 or dy == 0:
            return 1.0
        elif abs(dx) == 1 and abs(dy) == 1:
            return np.sqrt(2)
        else:
            return np.sqrt(dx ** 2 + dy ** 2)

    def heuristic(pos, target, last_pos=None):
        dx = abs(pos[0] - target[0])
        dy = abs(pos[1] - target[1])
        base = dx + dy

        penalty = 0
        if last_pos:
            last_dx = pos[0] - last_pos[0]
            last_dy = pos[1] - last_pos[1]
            curr_dx = target[0] - pos[0]
            curr_dy = target[1] - pos[1]
            if (last_dx != 0 and curr_dx != 0 and last_dx * curr_dx < 0) or \
                    (last_dy != 0 and curr_dy != 0 and last_dy * curr_dy < 0):
                penalty = 2

        return base + penalty

    obstacle_positions = expand_obstacles(
        [(int(obs[0]), int(obs[1])) for obs in obstacles],
        grid_size,
        influence_distance
    )

    start_pos = (int(start[0]), int(start[1]))
    goal_pos = (int(goal[0]), int(goal[1]))

    start_node = Node(start_pos, g=0, h=heuristic(start_pos, goal_pos))
    open_forward = [start_node]
    closed_forward = {}

    goal_node = Node(goal_pos, g=0, h=heuristic(goal_pos, start_pos))
    open_backward = [goal_node]
    closed_backward = {}

    best_cost = float('inf')
    best_meeting_forward = None  # ========== 修改:保存前向节点 ==========
    best_meeting_backward = None  # ========== 修改:保存后向节点 ==========

    neighbors = [
        (0, 1), (0, -1), (1, 0), (-1, 0),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
        (2, 1), (2, -1), (-2, 1), (-2, -1),
        (1, 2), (1, -2), (-1, 2), (-1, -2)
    ]

    while open_forward and open_backward:
        # ===== 前向扩展 =====
        current_f = heapq.heappop(open_forward)

        if current_f.position in closed_forward:
            continue

        closed_forward[current_f.position] = current_f

        # 检查当前节点是否与后向相遇
        if current_f.position in closed_backward:
            total = current_f.g + closed_backward[current_f.position].g
            if total < best_cost:
                best_cost = total
                best_meeting_forward = current_f  # ========== 保存完整节点 ==========
                best_meeting_backward = closed_backward[current_f.position]

        for dx, dy in neighbors:
            nx, ny = current_f.position[0] + dx, current_f.position[1] + dy
            neighbor_position = (nx, ny)

            if not (0 <= nx < grid_size[1] and 0 <= ny < grid_size[0]):
                continue
            if neighbor_position in obstacle_positions:
                continue
            if neighbor_position in closed_forward:
                continue

            new_g = current_f.g + get_move_cost(dx, dy) + distance_field[int(ny), int(nx)]
            new_h = heuristic(neighbor_position, goal_pos, current_f.position)
            neighbor = Node(neighbor_position, g=new_g, h=new_h, parent=current_f)

            heapq.heappush(open_forward, neighbor)

            # 检查邻居是否与后向相遇
            if neighbor_position in closed_backward:
                total = new_g + closed_backward[neighbor_position].g
                if total < best_cost:
                    best_cost = total
                    best_meeting_forward = neighbor  # ========== 保存邻居节点 ==========
                    best_meeting_backward = closed_backward[neighbor_position]

        # ===== 后向扩展 =====
        if not open_backward:
            break

        current_b = heapq.heappop(open_backward)

        if current_b.position in closed_backward:
            continue

        closed_backward[current_b.position] = current_b

        # 检查当前节点是否与前向相遇
        if current_b.position in closed_forward:
            total = current_b.g + closed_forward[current_b.position].g
            if total < best_cost:
                best_cost = total
                best_meeting_forward = closed_forward[current_b.position]
                best_meeting_backward = current_b  # ========== 保存完整节点 ==========

        for dx, dy in neighbors:
            nx, ny = current_b.position[0] + dx, current_b.position[1] + dy
            neighbor_position = (nx, ny)

            if not (0 <= nx < grid_size[1] and 0 <= ny < grid_size[0]):
                continue
            if neighbor_position in obstacle_positions:
                continue
            if neighbor_position in closed_backward:
                continue

            new_g = current_b.g + get_move_cost(dx, dy) + distance_field[int(ny), int(nx)]
            new_h = heuristic(neighbor_position, start_pos, current_b.position)
            neighbor = Node(neighbor_position, g=new_g, h=new_h, parent=current_b)

            heapq.heappush(open_backward, neighbor)

            # 检查邻居是否与前向相遇
            if neighbor_position in closed_forward:
                total = new_g + closed_forward[neighbor_position].g
                if total < best_cost:
                    best_cost = total
                    best_meeting_forward = closed_forward[neighbor_position]
                    best_meeting_backward = neighbor  # ========== 保存邻居节点 ==========

        # 终止条件
        if open_forward and open_backward:
            if open_forward[0].f + open_backward[0].f >= best_cost:
                break

    if best_meeting_forward is None:
        return None

    # ========== 修改路径重建部分 ==========
    path_forward = []
    node = best_meeting_forward
    while node:
        # ✅ 强制转换为float64
        path_forward.append(np.array([float(node.position[0]),
                                      float(node.position[1]),
                                      0.0, 0.0], dtype=float))
        node = node.parent
    path_forward.reverse()

    path_backward = []
    node = best_meeting_backward
    if node.parent:
        node = node.parent
        while node:
            # ✅ 强制转换为float64
            path_backward.append(np.array([float(node.position[0]),
                                           float(node.position[1]),
                                           0.0, 0.0], dtype=float))
            node = node.parent

    return path_forward + path_backward


# ====================== 路径后处理 ======================
def find_turning_points(path):
    if len(path) < 3:
        return path
    turning_points = [path[0]]
    for i in range(1, len(path) - 1):
        prev = path[i - 1][:2]
        curr = path[i][:2]
        nxt = path[i + 1][:2]
        vec1 = curr - prev
        vec2 = nxt - curr
        cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-12)
        if abs(cos_angle - 1) > 1e-6:
            turning_points.append(path[i])
    turning_points.append(path[-1])
    return turning_points


def line_intersects_obstacle(start, end, obstacles):
    start = np.array(start[:2])
    end = np.array(end[:2])
    seg_len = np.linalg.norm(end - start)
    num_points = max(int(seg_len * 3), 2)
    for t in np.linspace(0, 1, num_points):
        p = start + t * (end - start)
        for obs in obstacles:
            ox, oy = obs[:2]
            if ox - 0.5 <= p[0] <= ox + 0.5 and oy - 0.5 <= p[1] <= oy + 0.5:
                return True
    return False


def reduce_points_by_obstacle(path, obstacles,
                                          max_turn_angle_deg=70,
                                          min_step_dist=0.3,
                                          verbose=False):
    """
    路径优化 - 最终版本

    逻辑：
    1. 第一个点：直接选最远可达
    2. 后续点：
       - 收集所有无碰撞可达点
       - 从最远往前找第一个满足转向角≤70°的点
       - 都不满足则选最远点

    参数：
        path: 路径点列表
        obstacles: 障碍物列表
        max_turn_angle_deg: 最大转向角（默认70°）
        min_step_dist: 最小步进距离（避免选择太近的点）
        verbose: 是否打印调试信息
    """
    if len(path) <= 2:
        return path

    print(f"Original path points: {len(path)}")
    max_turn_angle_rad = np.deg2rad(max_turn_angle_deg)
    new_path = [path[0]]  # 起点
    idx = 0

    while idx < len(path) - 1:
        # ========== 阶段1: 收集所有无碰撞可达点 ==========
        reachable_points = []  # 存储所有可达点的索引

        for j in range(idx + 1, len(path)):
            # 检查是否碰撞
            if line_intersects_obstacle(path[idx], path[j], obstacles):
                break  # 碰到障碍物，后面的点都不可达

            # 检查距离约束
            distance = np.linalg.norm(
                np.array(path[j][:2]) - np.array(path[idx][:2])
            )
            if distance >= min_step_dist:
                reachable_points.append(j)

        # 如果没有可达点，强制前进一步
        if not reachable_points:
            reachable_points = [idx + 1]

        # ========== 阶段2: 选择下一个点 ==========
        # 情况1: 第一段路径（起点后），不需要检查角度
        if len(new_path) == 1:
            best_candidate = reachable_points[-1]  # 直接选最远
            if verbose:
                print(f"✓ Point {idx}: first segment after the start, choose the farthest point {best_candidate}")

        # 情况2: 后续路径，需要检查转向角
        else:
            best_candidate = None
            selected_angle = None

            # 从最远的点开始往前遍历
            for j in reversed(reachable_points):
                # 计算转向角
                vec1 = np.array(path[idx][:2]) - np.array(new_path[-1][:2])
                vec2 = np.array(path[j][:2]) - np.array(path[idx][:2])

                norm1 = np.linalg.norm(vec1)
                norm2 = np.linalg.norm(vec2)

                # 避免零向量
                if norm1 < 1e-12 or norm2 < 1e-12:
                    continue

                # 计算向量夹角
                cos_angle = np.dot(vec1, vec2) / (norm1 * norm2)
                turn_angle = np.arccos(np.clip(cos_angle, -1, 1))
                turn_angle_deg = np.rad2deg(turn_angle)

                # 找到第一个满足角度的点
                if turn_angle <= max_turn_angle_rad:
                    best_candidate = j
                    selected_angle = turn_angle_deg
                    if verbose:
                        print(f"✓ Point {idx}: reachable [{reachable_points[0]}, {reachable_points[-1]}], "
                              f"choose {best_candidate}, "
                              f"turn angle {turn_angle_deg:.1f}°, "
                              f"skip {best_candidate - idx - 1} points")
                    break

            # 如果所有点都不满足角度，选最远的点
            if best_candidate is None:
                best_candidate = reachable_points[-1]
                if verbose:
                    print(f"⚠️ Point {idx}: within range [{reachable_points[0]}, {reachable_points[-1]}], "
                          f"no point satisfies turn angle ≤ {max_turn_angle_deg}°, "
                          f"choose the farthest point {best_candidate} (kept for simplification)")

        # 添加选中的点
        new_path.append(path[best_candidate])
        idx = best_candidate
    print(f"Optimized path points: {len(new_path)}")
    return new_path


# ====================== 可视化 ======================
def visualize_astar(m, n, P0, Pg, Pobs, path):
    plt.figure(figsize=(8, 8))
    ax = plt.gca()
    ax.set_xlim(0, n)
    ax.set_ylim(0, m)
    ax.set_aspect('equal')
    plt.grid(True)
    plt.title("A* Path Planning (16-direction)")
    plt.xlabel("X")
    plt.ylabel("Y")

    for i in range(m + 1):
        ax.plot([0, n], [i, i], 'k', lw=0.5)
    for j in range(n + 1):
        ax.plot([j, j], [0, m], 'k', lw=0.5)

    ax.add_patch(plt.Rectangle((P0[0], P0[1]), 1, 1, color='lime'))
    ax.add_patch(plt.Rectangle((Pg[0], Pg[1]), 1, 1, color='red'))
    for obs in Pobs:
        ax.add_patch(plt.Rectangle((obs[0], obs[1]), 1, 1, color='black'))

    if path is not None:
        path_array = np.array(path)
        plt.plot(path_array[:, 0] + 0.5, path_array[:, 1] + 0.5, 'r-', lw=1.5)
    else:
        print("No path found")
    plt.show()


# ====================== 运行入口 ======================
def run_astar(m, n, P0, Pg, Pobs, influence_distance=1):
    obstacle_map = np.zeros((m, n))
    for obs in Pobs:
        obstacle_map[int(obs[1]), int(obs[0])] = 1
    distance_field = distance_transform_edt(1 - obstacle_map)

    Pobs = np.array(Pobs)
    path = a_star(P0[:2], Pg[:2], (m, n), Pobs[:, :2], distance_field, influence_distance)
    if path is None:
        print("No path found")
        return None, 0

    turning_points = find_turning_points(path)
    turning_points = reduce_points_by_obstacle(turning_points, Pobs)

    path_array = np.array(turning_points)
    path_length = 0 if len(path_array) < 2 else \
        np.sum(np.linalg.norm(np.diff(path_array[:, :2], axis=0), axis=1))

    # visualize_astar(m, n, P0, Pg, Pobs, turning_points)
    return turning_points, path_length


# ====================== 插值 & 贝塞尔 ======================
def interpolate_path(key_points):
    interp = []
    for i in range(len(key_points) - 1):
        start, end = key_points[i][:2], key_points[i + 1][:2]
        dist = np.linalg.norm(np.array(end) - start)
        num = max(int(dist * 5), 1)
        for t in np.linspace(0, 1, num + 2)[1:-1]:
            interp.append(start + t * (end - start))
    return np.vstack([key_points[0][:2], np.array(interp), key_points[-1][:2]])


def bezier_curve(points, num_points=300):
    n = len(points) - 1
    t = np.linspace(0, 1, num_points)
    curve = np.zeros((num_points, 2))
    for i in range(num_points):
        for j in range(n + 1):
            curve[i] += comb(n, j) * ((1 - t[i]) ** (n - j)) * (t[i] ** j) * points[j]
    return curve


# ====================== 主程序 ======================
if __name__ == "__main__":
    # 示例参数
    m, n = 100, 100
    P0 = np.array([84.0, 97.0, 0.0, 0.0])
    Pg = np.array([3.0, 60.0, 0.0, 0.0])
    Pobs = np.array([
        [1, 74], [2, 54], [2, 55], [2, 56], [2, 57], [2, 58], [2, 59], [2, 60], [2, 61], [2, 62], [2, 63], [2, 74], [3, 74], [4, 21], [4, 22], [4, 23], [4, 24], [4, 25], [4, 26], [4, 27], [4, 28], [4, 29], [4, 30], [4, 31], [4, 74], [5, 74], [6, 74], [6, 80], [6, 81], [6, 82], [6, 83], [6, 84], [6, 85], [6, 86], [6, 87], [6, 88], [6, 89], [7, 74], [8, 74], [9, 74], [10, 74], [11, 45], [12, 45], [13, 31], [13, 45], [13, 80], [14, 10], [14, 11], [14, 12], [14, 13], [14, 14], [14, 15], [14, 16], [14, 17], [14, 18], [14, 19], [14, 31], [14, 45], [14, 57], [14, 80], [14, 86], [14, 87], [14, 88], [14, 89], [14, 90], [14, 91], [14, 92], [14, 93], [14, 94], [14, 95], [15, 31], [15, 45], [15, 57], [15, 80], [16, 31], [16, 45], [16, 57], [16, 79], [16, 80], [17, 31], [17, 45], [17, 57], [17, 68], [17, 79], [17, 80], [18, 31], [18, 45], [18, 57], [18, 68], [18, 79], [18, 80], [19, 31], [19, 40], [19, 41], [19, 42], [19, 43], [19, 44], [19, 45], [19, 46], [19, 47], [19, 48], [19, 49], [19, 57], [19, 68], [19, 79], [19, 80], [19, 89], [20, 31], [20, 41], [20, 45], [20, 57], [20, 68], [20, 79], [20, 80], [20, 89], [21, 31], [21, 41], [21, 57], [21, 68], [21, 79], [21, 80], [21, 89], [22, 31], [22, 41], [22, 57], [22, 68], [22, 79], [22, 80], [22, 89], [23, 41], [23, 57], [23, 58], [23, 59], [23, 60], [23, 61], [23, 62], [23, 63], [23, 64], [23, 65], [23, 66], [23, 67], [23, 68], [23, 72], [23, 73], [23, 74], [23, 75], [23, 76], [23, 77], [23, 78], [23, 79], [23, 80], [23, 81], [23, 89], [23, 90], [23, 91], [23, 92], [23, 93], [23, 94], [23, 95], [23, 96], [23, 97], [23, 98], [24, 41], [24, 68], [24, 79], [24, 89], [25, 41], [25, 68], [25, 79], [25, 89], [26, 41], [26, 68], [26, 89], [27, 41], [27, 89], [28, 41], [28, 89], [29, 27], [29, 41], [29, 53], [29, 54], [29, 55], [29, 56], [29, 57], [29, 58], [29, 59], [29, 60], [29, 61], [29, 62], [30, 27], [31, 8], [31, 9], [31, 10], [31, 11], [31, 12], [31, 13], [31, 14], [31, 15], [31, 16], [31, 17], [31, 27], [32, 27], [32, 74], [32, 75], [32, 76], [32, 77], [32, 78], [32, 79], [32, 80], [32, 81], [32, 82], [32, 83], [33, 12], [33, 13], [33, 14], [33, 15], [33, 16], [33, 17], [33, 18], [33, 19], [33, 20], [33, 21], [33, 27], [34, 27], [34, 72], [34, 73], [34, 74], [34, 75], [34, 76], [34, 77], [34, 78], [34, 79], [34, 80], [34, 81], [35, 7], [35, 8], [35, 9], [35, 10], [35, 11], [35, 12], [35, 13], [35, 14], [35, 15], [35, 16], [35, 27], [36, 27], [37, 0], [37, 27], [38, 0], [38, 27], [39, 0], [40, 0], [41, 0], [41, 50], [41, 51], [41, 52], [41, 53], [41, 54], [41, 55], [41, 56], [41, 57], [41, 58], [41, 59], [42, 0], [43, 0], [43, 61], [44, 0], [44, 61], [45, 0], [45, 61], [46, 0], [46, 61], [47, 61], [47, 72], [48, 61], [48, 72], [49, 61], [49, 72], [50, 30], [50, 31], [50, 32], [50, 33], [50, 34], [50, 35], [50, 36], [50, 37], [50, 38], [50, 39], [50, 40], [50, 61], [50, 72], [51, 40], [51, 61], [51, 72], [51, 86], [51, 87], [51, 88], [51, 89], [51, 90], [51, 91], [51, 92], [51, 93], [51, 94], [51, 95], [52, 35], [52, 36], [52, 37], [52, 38], [52, 39], [52, 40], [52, 41], [52, 42], [52, 43], [52, 44], [52, 61], [52, 72], [53, 40], [53, 72], [54, 40], [54, 55], [54, 72], [55, 40], [55, 55], [55, 64], [55, 72], [56, 13], [56, 14], [56, 15], [56, 16], [56, 17], [56, 18], [56, 19], [56, 20], [56, 21], [56, 22], [56, 40], [56, 55], [56, 59], [56, 60], [56, 61], [56, 62], [56, 63], [56, 64], [56, 65], [56, 66], [56, 67], [56, 68], [56, 72], [57, 40], [57, 55], [57, 59], [57, 64], [58, 40], [58, 55], [58, 59], [58, 64], [59, 33], [59, 34], [59, 35], [59, 36], [59, 37], [59, 38], [59, 39], [59, 40], [59, 41], [59, 42], [59, 53], [59, 55], [59, 59], [59, 64], [60, 41], [60, 53], [60, 55], [60, 59], [60, 64], [61, 28], [61, 29], [61, 30], [61, 31], [61, 32], [61, 33], [61, 34], [61, 35], [61, 36], [61, 37], [61, 41], [61, 53], [61, 55], [61, 59], [61, 64], [61, 67], [61, 68], [61, 69], [61, 70], [61, 71], [61, 72], [61, 73], [61, 74], [61, 75], [61, 76], [62, 8], [62, 9], [62, 10], [62, 11], [62, 12], [62, 13], [62, 14], [62, 15], [62, 16], [62, 17], [62, 41], [62, 53], [62, 55], [62, 59], [62, 64], [63, 41], [63, 53], [63, 55], [63, 59], [63, 64], [63, 74], [63, 75], [63, 76], [63, 77], [63, 78], [63, 79], [63, 80], [63, 81], [63, 82], [63, 83], [64, 41], [64, 53], [64, 59], [64, 64], [65, 41], [65, 53], [65, 59], [66, 41], [66, 53], [67, 41], [67, 53], [68, 41], [68, 53], [69, 36], [69, 37], [69, 38], [69, 39], [69, 40], [69, 41], [69, 42], [69, 43], [69, 44], [69, 45], [70, 44], [70, 45], [70, 46], [70, 47], [70, 48], [70, 49], [70, 50], [70, 51], [70, 52], [70, 53], [70, 68], [71, 68], [72, 68], [73, 34], [73, 62], [73, 63], [73, 64], [73, 65], [73, 66], [73, 67], [73, 68], [73, 69], [73, 70], [73, 71], [74, 34], [74, 68], [74, 72], [75, 25], [75, 26], [75, 27], [75, 28], [75, 29], [75, 30], [75, 31], [75, 32], [75, 33], [75, 34], [75, 45], [75, 46], [75, 47], [75, 48], [75, 49], [75, 50], [75, 51], [75, 52], [75, 53], [75, 54], [75, 68], [75, 72], [76, 34], [76, 49], [76, 68], [76, 72], [76, 76], [76, 77], [76, 78], [76, 79], [76, 80], [76, 81], [76, 82], [76, 83], [76, 84], [76, 85], [76, 87], [76, 88], [76, 89], [76, 90], [76, 91], [76, 92], [76, 93], [76, 94], [76, 95], [76, 96], [77, 34], [77, 49], [77, 62], [77, 63], [77, 64], [77, 65], [77, 66], [77, 67], [77, 68], [77, 69], [77, 70], [77, 71], [77, 72], [78, 34], [78, 49], [78, 68], [78, 72], [78, 81], [79, 34], [79, 49], [79, 68], [79, 72], [79, 81], [79, 88], [80, 5], [80, 6], [80, 7], [80, 8], [80, 9], [80, 10], [80, 11], [80, 12], [80, 13], [80, 14], [80, 34], [80, 38], [80, 39], [80, 40], [80, 41], [80, 42], [80, 43], [80, 44], [80, 45], [80, 46], [80, 47], [80, 49], [80, 72], [80, 81], [80, 88], [81, 34], [81, 49], [81, 72], [81, 75], [81, 81], [81, 88], [82, 34], [82, 49], [82, 72], [82, 75], [82, 81], [82, 88], [83, 49], [83, 72], [83, 75], [83, 81], [83, 88], [84, 14], [84, 49], [84, 75], [84, 81], [84, 88], [85, 14], [85, 49], [85, 75], [85, 81], [85, 88], [86, 14], [86, 75], [86, 81], [86, 88], [87, 14], [87, 75], [87, 81], [87, 88], [88, 14], [88, 66], [88, 67], [88, 68], [88, 69], [88, 70], [88, 71], [88, 72], [88, 73], [88, 74], [88, 75], [88, 88], [89, 14], [89, 75], [90, 14], [90, 75], [91, 14], [92, 14], [93, 14], [93, 61], [93, 62], [93, 63], [93, 64], [93, 65], [93, 66], [93, 67], [93, 68], [93, 69], [93, 70]

    ], dtype=float)

    # 运行A*算法并获取路径
    turning_points, path_length = run_astar(m, n, P0, Pg, Pobs,0.5)

    # 对路径进行插值和贝塞尔曲线拟合
    interpolated_points = interpolate_path(turning_points)
    bezier_path = bezier_curve(interpolated_points)

    # 可视化最终路径
    # visualize_astar(m, n, P0, Pg, Pobs, bezier_path)

    if turning_points is not None:
        print(f"Returned path points (including start and turning points):\n{turning_points}")
        print(f"Total path length: {path_length:.2f}")
    else:
        print("No path found")
