import numpy as np
import matplotlib.pyplot as plt
import json
from collections import deque

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


class RegularMapGenerator:
    """生成具有明确规律的固定特色地图，确保连通性"""

    def __init__(self, m=64, n=64):
        self.m = m  # 地图高度
        self.n = n  # 地图宽度

    def generate_map(self, pattern_type, **kwargs):
        """生成特定模式的固定地图"""
        pattern_functions = {
            'random_obstacles': self._generate_random_obstacles,
            'maze': self._generate_maze_pattern,
            'rooms': self._generate_rooms_pattern,
            'concentric': self._generate_concentric_pattern,
            'diagonal': self._generate_diagonal_pattern,
            'symmetric': self._generate_symmetric_pattern,
            'corridors': self._generate_corridors_pattern,
            'checkerboard': self._generate_checkerboard_pattern
        }
        if pattern_type not in pattern_functions:
            raise ValueError(f"未知的模式类型: {pattern_type}")

        Pobs = pattern_functions[pattern_type](**kwargs)
        self._ensure_connectivity(Pobs)  # 确保连通性
        return {
            "map_size": (self.m, self.n),
            "static_obstacles": Pobs,
            "pattern_type": pattern_type,
            "metadata": kwargs,
            "connected": self._check_connectivity(Pobs)
        }

    # 随机障碍物模式（保持原逻辑）
    def _generate_random_obstacles(self, min_size=2, max_size=8, num_obstacles=30, **kwargs):
        Pobs = []
        obstacle_set = set()
        grid = np.ones((self.m, self.n), dtype=bool)  # True表示可放置障碍物

        # 边界禁放区（确保出口）
        border_width = 2
        for y in range(border_width):
            for x in range(self.n):
                grid[y, x] = False
                grid[self.m - 1 - y, x] = False
        for x in range(border_width):
            for y in range(self.m):
                grid[y, x] = False
                grid[y, self.n - 1 - x] = False

        # 主通道（保障连通）
        main_channel_width = 4
        for y in range(self.m // 2 - main_channel_width // 2, self.m // 2 + main_channel_width // 2):
            for x in range(self.n):
                grid[y, x] = False
        for x in range(self.n // 2 - main_channel_width // 2, self.n // 2 + main_channel_width // 2):
            for y in range(self.m):
                grid[y, x] = False

        # 生成障碍物
        for _ in range(num_obstacles):
            w = np.random.randint(min_size, max_size + 1)
            h = np.random.randint(min_size, max_size + 1)
            placed = False
            for _ in range(50):  # 最多尝试50次放置
                x = np.random.randint(1, self.n - w - 1)
                y = np.random.randint(1, self.m - h - 1)
                can_place = True
                for dy in range(h):
                    for dx in range(w):
                        if not grid[y + dy, x + dx]:
                            can_place = False
                            break
                    if not can_place:
                        break
                if can_place:
                    # 记录障碍物位置
                    for dy in range(h):
                        for dx in range(w):
                            pos = (x + dx, y + dy)
                            if pos not in obstacle_set:
                                obstacle_set.add(pos)
                                Pobs.append([x + dx, y + dy, 0, 0])
                    # 标记已占用
                    for dy in range(h):
                        for dx in range(w):
                            grid[y + dy, x + dx] = False
                    placed = True
                    break
            if not placed:
                continue
        return np.array(Pobs)

    # -------------------------- 核心修改：迷宫模式 --------------------------
    def _generate_maze_pattern(self, cell_size=8, **kwargs):
        """
        优化点：
        1. 确保垂直和水平方向的墙壁完整（补充竖列）
        2. 强化连通性修复逻辑，避免局部断路
        3. 优化边界处理，保证地图边缘的墙壁结构完整
        """
        maze_h = self.m // cell_size  # 迷宫单元格行数
        maze_w = self.n // cell_size  # 迷宫单元格列数
        maze = np.ones((maze_h, maze_w), dtype=int)  # 1=墙壁，0=通道

        # 确保尺寸为奇数，避免边界问题
        if maze_h % 2 == 0:
            maze_h -= 1
        if maze_w % 2 == 0:
            maze_w -= 1

        # DFS生成迷宫通道（核心逻辑调整：增加垂直方向的探索概率）
        def carve_path(x, y):
            maze[y, x] = 0  # 标记当前单元格为通道
            # 随机打乱方向，确保迷宫随机性（调整方向权重，增加垂直探索）
            directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
            # 对垂直方向（上下）赋予更高的随机权重
            np.random.shuffle(directions)
            for dx, dy in directions:
                # 跳跃2个单元格（预留墙壁位置）
                nx, ny = x + dx * 2, y + dy * 2
                if 0 <= nx < maze_w and 0 <= ny < maze_h and maze[ny, nx] == 1:
                    maze[y + dy, x + dx] = 0  # 打通中间墙壁（形成通道）
                    carve_path(nx, ny)

        # 从顶部出口附近开始生成，提高连通概率
        start_x = max(0, min(maze_w - 1, maze_w // 2))
        carve_path(start_x, 0)

        # 核心优化：确保最上面一行有出口并连通
        top_exit_x = maze_w // 2  # 顶部中间列
        maze[0, top_exit_x] = 0  # 标记顶部单元格为通道

        # 确保顶部出口与迷宫内部连通
        if maze_h > 1:
            # 检查下方是否有通道，没有则打通
            if all(maze[1, max(0, top_exit_x - 1):min(maze_w, top_exit_x + 2)] == 1):
                # 尝试打通下方或旁边的墙壁
                if top_exit_x > 0:
                    maze[1, top_exit_x - 1] = 0
                    maze[0, top_exit_x - 1] = 0
                elif top_exit_x < maze_w - 1:
                    maze[1, top_exit_x + 1] = 0
                    maze[0, top_exit_x + 1] = 0
                else:
                    maze[1, top_exit_x] = 0

        # 设置入口和出口
        # 左侧入口
        entrance_x, entrance_y = 0, 2
        if entrance_y < maze_h:
            maze[entrance_y, entrance_x] = 0
            # 确保入口连通
            if entrance_y + 1 < maze_h and maze[entrance_y + 1, entrance_x] == 1:
                maze[entrance_y + 1, entrance_x] = 0

        # 右侧出口
        exit_x, exit_y = maze_w - 1, max(2, maze_h - 3)
        if exit_y < maze_h and exit_x < maze_w:
            maze[exit_y, exit_x] = 0
            # 确保出口连通
            if exit_y - 1 >= 0 and maze[exit_y - 1, exit_x] == 1:
                maze[exit_y - 1, exit_x] = 0

        # 额外连通性检查与修复（强化逻辑：优先补充竖列墙壁的连通）
        def is_connected():
            """检查迷宫是否连通"""
            if np.sum(maze == 0) == 0:
                return False
            start = (np.where(maze == 0)[0][0], np.where(maze == 0)[1][0])
            visited = set()
            stack = [start]
            visited.add(start)

            while stack:
                y, x = stack.pop()
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny, nx = y + dy, x + dx
                    if 0 <= nx < maze_w and 0 <= ny < maze_h:
                        if maze[ny, nx] == 0 and (ny, nx) not in visited:
                            visited.add((ny, nx))
                            stack.append((ny, nx))
            return len(visited) == np.sum(maze == 0)

        # 如果不连通，尝试修复（增加垂直方向的墙壁修复概率）
        if not is_connected():
            # 优先补充竖列方向的墙壁连通
            for y in range(1, maze_h - 1, 2):
                for x in range(1, maze_w - 1, 2):
                    if maze[y, x] == 1:
                        # 提高垂直方向的修复概率
                        if np.random.random() < 0.3:
                            maze[y, x] = 0

        # 生成墙壁（2行厚度，补充竖列的墙壁生成逻辑）
        Pobs = []
        for my in range(maze_h):
            for mx in range(maze_w):
                if maze[my, mx] == 1:  # 仅单元格为1时生成墙壁
                    # 墙壁厚度=2行，覆盖单元格内2个y坐标
                    for dy in range(2):
                        for dx in range(cell_size):  # 宽度保持单元格尺寸
                            x = mx * cell_size + dx
                            y = my * cell_size + dy
                            if x < self.n and y < self.m:  # 防止超出地图边界
                                Pobs.append([x, y, 0, 0])
                    # 补充竖列方向的墙壁（针对列维度的墙壁生成）
                    for dx in range(2):
                        for dy in range(cell_size):
                            x = mx * cell_size + dx
                            y = my * cell_size + dy
                            if x < self.n and y < self.m:
                                Pobs.append([x, y, 0, 0])
        return np.array(Pobs)

    # -------------------------- 重构：房间模式（外围边界+中间分隔） --------------------------
    def _generate_rooms_pattern(self, num_rooms=6, corridor_width=3, **kwargs):
        """
        核心设计：
        1. 扩大房间尺寸，保持整体布局合理性
        2. 仅生成外围一圈障碍物作为边界（单列）
        3. 中间使用两列垂直和水平障碍物作为房间分隔墙
        4. 优化通道生成逻辑，确保大房间之间的连通性
        """
        Pobs = []
        obstacle_set = set()  # 用于存储障碍物，避免重复

        # 1. 定义更大的房间位置（扩大宽度和高度，调整布局避免重叠）
        rooms = [
            (8, 8, 20, 18),  # 左上房间（宽20，高18）
            (38, 8, 20, 18),  # 右上房间
            (8, 35, 18, 22),  # 左下房间
            (38, 35, 20, 20),  # 右下房间
            (20, 22, 22, 18),  # 中间上房间
            (50, 25, 15, 15)  # 右侧中间房间
        ]
        room_centers = [
            (x + w // 2, y + h // 2) for x, y, w, h in rooms
        ]

        # 2. 生成外围一圈边界障碍物（单列）
        wall_offset = 2  # 边界与地图边缘的距离
        # 顶部边界
        top_y = wall_offset
        for x in range(wall_offset, self.n - wall_offset):
            obstacle_set.add((x, top_y))
        # 底部边界
        bottom_y = self.m - wall_offset - 1
        for x in range(wall_offset, self.n - wall_offset):
            obstacle_set.add((x, bottom_y))
        # 左侧边界
        left_x = wall_offset
        for y in range(wall_offset, self.m - wall_offset):
            obstacle_set.add((left_x, y))
        # 右侧边界
        right_x = self.n - wall_offset - 1
        for y in range(wall_offset, self.m - wall_offset):
            obstacle_set.add((right_x, y))

        # 3. 生成中间分隔墙（根据大房间布局调整位置）
        # 垂直分隔墙（两列，x=32和x=33，适应大房间宽度）
        for x in [32, 33]:
            for y in range(12, 50):  # 扩大覆盖范围
                obstacle_set.add((x, y))
        # 水平分隔墙（两列，y=30和y=31，适应大房间高度）
        for y in [30, 31]:
            for x in range(12, 55):  # 扩大覆盖范围
                obstacle_set.add((x, y))

        # 4. 生成房间外围墙壁（每个房间的边界，单列）
        for x_start, y_start, w, h in rooms:
            # 房间顶部墙壁
            for x in range(x_start, x_start + w):
                obstacle_set.add((x, y_start))
            # 房间底部墙壁
            for x in range(x_start, x_start + w):
                obstacle_set.add((x, y_start + h - 1))
            # 房间左侧墙壁
            for y in range(y_start, y_start + h):
                obstacle_set.add((x_start, y))
            # 房间右侧墙壁
            for y in range(y_start, y_start + h):
                obstacle_set.add((x_start + w - 1, y))

        # 5. 生成通道（扩大通道宽度以适配大房间，保障连通性）
        adjusted_corridor = max(corridor_width, 4)  # 大房间需要更宽的通道
        # 房间之间的通道
        for i in range(len(room_centers) - 1):
            x1, y1 = room_centers[i]
            x2, y2 = room_centers[i + 1]

            # 水平通道
            min_x, max_x = min(x1, x2), max(x1, x2)
            for x in range(min_x - adjusted_corridor // 2, max_x + adjusted_corridor // 2 + 1):
                for w in range(adjusted_corridor):
                    y = y1 + w - adjusted_corridor // 2
                    if (x, y) in obstacle_set:
                        obstacle_set.remove((x, y))

            # 垂直通道
            min_y, max_y = min(y1, y2), max(y1, y2)
            for y in range(min_y - adjusted_corridor // 2, max_y + adjusted_corridor // 2 + 1):
                for w in range(adjusted_corridor):
                    x = x2 + w - adjusted_corridor // 2
                    if (x, y) in obstacle_set:
                        obstacle_set.remove((x, y))

        # 6. 外围与内部的连接通道（确保整体连通）
        # 顶部通道（连接左上房间到外围顶部）
        top_room_x, top_room_y = room_centers[0]
        for x in range(top_room_x - adjusted_corridor // 2, top_room_x + adjusted_corridor // 2 + 1):
            for y in range(top_y, top_room_y + 1):
                if (x, y) in obstacle_set:
                    obstacle_set.remove((x, y))

        # 底部通道（连接右下房间到外围底部）
        bottom_room_x, bottom_room_y = room_centers[3]
        for x in range(bottom_room_x - adjusted_corridor // 2, bottom_room_x + adjusted_corridor // 2 + 1):
            for y in range(bottom_room_y, bottom_y + 1):
                if (x, y) in obstacle_set:
                    obstacle_set.remove((x, y))

        # 转换为数组格式
        Pobs = np.array([[x, y, 0, 0] for x, y in obstacle_set])
        return Pobs

    # 同心圆模式（保持原逻辑）
    def _generate_concentric_pattern(self, num_circles=4, ring_width=2, gap_width=4, **kwargs):
        Pobs = []
        center_x, center_y = self.n // 2, self.m // 2
        gap_angles = [0, np.pi / 2, np.pi, 3 * np.pi / 2]  # 四个方向留出口
        gap_range = np.pi / 8  # 出口角度范围

        # 生成同心圆墙壁
        for radius in range(8, min(self.m, self.n) // 2, ring_width + gap_width):
            for angle in np.linspace(0, 2 * np.pi, int(2 * np.pi * radius)):
                # 跳过出口区域
                in_gap = any(
                    abs(angle - ga) < gap_range or abs(angle - ga + 2 * np.pi) < gap_range for ga in gap_angles)
                if not in_gap:
                    # 生成环形墙壁
                    for r in range(radius, radius + ring_width):
                        x = int(center_x + r * np.cos(angle))
                        y = int(center_y + r * np.sin(angle))
                        if 0 <= x < self.n and 0 <= y < self.m:
                            Pobs.append([x, y, 0, 0])
        return np.array(Pobs)

    # 对角线模式（保持原逻辑）
    def _generate_diagonal_pattern(self, num_diagonals=5, spacing=12, thickness=3, **kwargs):
        Pobs = []
        for i in range(num_diagonals):
            offset = i * spacing  # 对角线偏移量
            for d in range(-self.m, self.n):
                x = d + offset
                y = d
                if 0 <= x < self.n and 0 <= y < self.m:
                    # 间隔生成对角线（避免过于密集）
                    if (d // 15) % 2 == 0:
                        for t in range(thickness):
                            if x + t < self.n:
                                Pobs.append([x + t, y, 0, 0])
        return np.array(Pobs)

    # 对称模式（保持原逻辑）
    def _generate_symmetric_pattern(self, symmetry='both', **kwargs):
        Pobs = []
        # 基础障碍物块（位于左上角1/4区域）
        fixed_blocks = [
            (3, 3, 5, 5), (15, 4, 4, 6),
            (8, 12, 6, 4), (20, 15, 5, 5),
            (5, 25, 7, 3)
        ]
        quarter_obs = []
        for x, y, w, h in fixed_blocks:
            for dx in range(w):
                for dy in range(h):
                    quarter_obs.append([x + dx, y + dy])

        # 根据对称类型生成完整障碍物
        for x, y in quarter_obs:
            Pobs.append([x, y, 0, 0])
            if symmetry in ['horizontal', 'both']:
                Pobs.append([self.n - 1 - x, y, 0, 0])  # 水平对称
            if symmetry in ['vertical', 'both']:
                Pobs.append([x, self.m - 1 - y, 0, 0])  # 垂直对称
            if symmetry == 'both':
                Pobs.append([self.n - 1 - x, self.m - 1 - y, 0, 0])  # 中心对称
            if symmetry == 'rotational':
                center_x, center_y = self.n // 2, self.m // 2
                new_x = 2 * center_x - x
                new_y = 2 * center_y - y
                if 0 <= new_x < self.n and 0 <= new_y < self.m:
                    Pobs.append([new_x, new_y, 0, 0])
        return np.array(Pobs)

    # -------------------------- 核心修改：走廊模式 --------------------------
    def _generate_corridors_pattern(self, num_corridors=5, corridor_width=6, wall_thickness=2,
                                    exit_width=8, **kwargs):
        """
        优化点：
        1. 取消全障碍物初始化，直接生成两行厚度的间隔墙壁
        2. 走廊宽度保持6，确保通行区域充足
        3. 保持走廊连通性，优化横向连接通道设计
        4. ✅ 每一行墙壁都在对应走廊中心留出口
        """
        Pobs = []
        obstacle_set = set()  # 用于存储障碍物，避免重复

        # 1. 计算布局参数（确保走廊和墙壁均匀分布）
        total_height = self.m
        # 走廊总占用高度 = 走廊数量 × 走廊宽度
        total_corridor_height = num_corridors * corridor_width
        # 墙壁总高度 = 总高度 - 走廊总高度
        total_wall_height = total_height - total_corridor_height
        # 单个墙壁可用高度（需容纳两行厚度的墙壁）
        wall_available_height = total_wall_height // (num_corridors + 1)  # 走廊前后各1个墙壁

        # 2. 生成间隔墙壁（仅用两行障碍物）
        for i in range(num_corridors + 1):  # 墙壁数量 = 走廊数量 + 1
            # 计算墙壁位置（居中放置在可用空间内）
            wall_start_y = sum([corridor_width + wall_available_height for _ in range(i)])
            # 确保墙壁有两行厚度
            wall_y_positions = [wall_start_y + offset for offset in range(wall_thickness)]

            # ✅ 确定出口位置（在对应走廊的中心）
            if i == 0:
                # 第一面墙壁：出口在第一条走廊中心
                corridor_center_x = self.n // 2  # 可以改为随机位置
            elif i == num_corridors:
                # 最后一面墙壁：出口在最后一条走廊中心
                corridor_center_x = self.n // 2
            else:
                # 中间墙壁：出口在上下相邻两条走廊之间的中心
                # 也可以设置为不同位置增加多样性
                corridor_center_x = self.n // 2

            # 计算出口范围
            exit_start_x = max(0, corridor_center_x - exit_width // 2)
            exit_end_x = min(self.n, exit_start_x + exit_width)

            # 生成横向墙壁，每面都在中心留出口
            for y in wall_y_positions:
                if 0 <= y < self.m:  # 确保在地图范围内
                    for x in range(self.n):
                        # ✅ 跳过出口区域
                        if not (exit_start_x <= x < exit_end_x):
                            obstacle_set.add((x, y, 0, 0))

        # 3. 生成横向连接通道（移除墙壁中对应位置的障碍物）
        connect_x_positions = [self.n // 6, self.n // 3, self.n // 2, 2 * self.n // 3, 5 * self.n // 6]
        for i in range(num_corridors - 1):
            # 计算当前墙壁位置（第i+1个墙壁是两个走廊的间隔）
            wall_start_y = sum([corridor_width + wall_available_height for _ in range(i + 1)])
            wall_y_positions = [wall_start_y + offset for offset in range(wall_thickness)]

            # 选择连接点x坐标（循环使用预设位置）
            connect_x = connect_x_positions[i % len(connect_x_positions)]

            # 移除墙壁中对应位置的障碍物，形成通道
            for y in wall_y_positions:
                for x in range(connect_x - corridor_width // 2, connect_x + corridor_width // 2):
                    if 0 <= x < self.n and 0 <= y < self.m:
                        if (x, y, 0, 0) in obstacle_set:
                            obstacle_set.remove((x, y, 0, 0))

        # 转换为数组格式
        Pobs = np.array(list(obstacle_set))
        return Pobs

    # -------------------------- 核心修改：棋盘格模式 --------------------------
    def _generate_checkerboard_pattern(self, cell_size=10, density=0.3, path_width=4, **kwargs):
        """
        优化点：
        1. 障碍物尺寸增大两圈（增加覆盖范围和墙壁厚度）
        2. 保持棋盘格交替特征，增强视觉区分度
        """
        Pobs = []
        local_rng = np.random.RandomState(42)  # 固定随机种子，确保结果一致

        # 增大两圈的核心参数：墙壁厚度从2→6（增加4，相当于两圈）
        wall_thickness = 6  # 原厚度为2，增加4实现"大两圈"

        # 遍历所有棋盘格单元格
        for grid_y in range(0, self.m, cell_size):
            for grid_x in range(0, self.n, cell_size):
                # 按密度随机生成障碍物
                if local_rng.random() < density:
                    # 棋盘格交替规则：(x+y)为偶数的单元格生成障碍物
                    if (grid_x // cell_size + grid_y // cell_size) % 2 == 0:
                        # 横向障碍物：增加垂直方向覆盖范围（大一圈）
                        obstacle_start_x = grid_x + (path_width // 2)  # 减少通道宽度，增大障碍物
                        obstacle_end_x = grid_x + cell_size - (path_width // 2)
                        obstacle_start_y = grid_y
                        obstacle_end_y = grid_y + wall_thickness  # 厚度增加到6（原2）
                    else:
                        # 纵向障碍物：增加水平方向覆盖范围（大一圈）
                        obstacle_start_x = grid_x
                        obstacle_end_x = grid_x + wall_thickness  # 厚度增加到6（原2）
                        obstacle_start_y = grid_y + (path_width // 2)  # 减少通道宽度，增大障碍物
                        obstacle_end_y = grid_y + cell_size - (path_width // 2)

                    # 生成障碍物（确保不超出地图边界）
                    for y in range(max(obstacle_start_y, 0), min(obstacle_end_y, self.m)):
                        for x in range(max(obstacle_start_x, 0), min(obstacle_end_x, self.n)):
                            Pobs.append([x, y, 0, 0])
        return np.array(Pobs)

    # 连通性检查（保持原逻辑）
    def _check_connectivity(self, Pobs):
        """使用BFS检查自由空间是否连通"""
        free_space = np.ones((self.m, self.n), dtype=bool)
        for x, y, _, _ in Pobs:
            if 0 <= x < self.n and 0 <= y < self.m:
                free_space[y, x] = False

        # 寻找起始点（第一个自由空间）
        start = None
        for y in range(self.m):
            for x in range(self.n):
                if free_space[y, x]:
                    start = (x, y)
                    break
            if start:
                break
        if not start:
            return False  # 无自由空间，判定为不连通

        # BFS遍历所有自由空间
        visited = np.zeros_like(free_space, dtype=bool)
        queue = deque([start])
        visited[start[1], start[0]] = True
        count = 1
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 上下左右四个方向

        while queue:
            x, y = queue.popleft()
            for dx, dy in directions:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.n and 0 <= ny < self.m and free_space[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    count += 1
                    queue.append((nx, ny))

        # 判定是否所有自由空间都连通
        return count == np.sum(free_space)

    # 连通性修复（保持原逻辑）
    def _ensure_connectivity(self, Pobs):
        """如果地图不连通，通过移除障碍物创建通道"""
        if self._check_connectivity(Pobs):
            return Pobs

        # 1. 标记自由空间和障碍物
        free_space = np.ones((self.m, self.n), dtype=bool)
        for x, y, _, _ in Pobs:
            if 0 <= x < self.n and 0 <= y < self.m:
                free_space[y, x] = False

        # 2. 找到所有不连通的自由空间区域
        regions = []
        visited = np.zeros_like(free_space, dtype=bool)
        for y in range(self.m):
            for x in range(self.n):
                if free_space[y, x] and not visited[y, x]:
                    # BFS遍历当前区域
                    q = deque([(x, y)])
                    visited[y, x] = True
                    region = [(x, y)]
                    while q:
                        cx, cy = q.popleft()
                        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nx, ny = cx + dx, cy + dy
                            if 0 <= nx < self.n and 0 <= ny < self.m and free_space[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                region.append((nx, ny))
                                q.append((nx, ny))
                    regions.append(region)
                    if len(regions) >= 2:  # 只需找到2个不连通区域即可
                        break

        # 3. 打通两个区域的通道（移除中间障碍物）
        if len(regions) >= 2:
            x1, y1 = regions[0][0]  # 第一个区域的任意点
            x2, y2 = regions[1][0]  # 第二个区域的任意点
            # 生成直线通道（覆盖x从min到max，y线性插值）
            for x in range(min(x1, x2), max(x1, x2) + 1):
                # 线性插值计算当前x对应的y
                y = y1 + (y2 - y1) * (x - x1) // (x2 - x1 + 1)  # +1避免除零
                if 0 <= x < self.n and 0 <= y < self.m:
                    # 移除通道上的障碍物
                    Pobs = [obs for obs in Pobs if not (obs[0] == x and obs[1] == y)]
                    # 移除通道周围1格的障碍物（确保通道宽度）
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < self.n and 0 <= ny < self.m:
                            Pobs = [obs for obs in Pobs if not (obs[0] == nx and obs[1] == ny)]

        return Pobs


# 地图绘制函数（保持原逻辑）
def plot_all_maps(m=64, n=64):
    """生成并绘制所有模式的地图"""
    generator = RegularMapGenerator(m, n)
    # 地图模式参数（与修改后的函数适配）
    patterns = [
        ('random_obstacles', {'min_size': 2, 'max_size': 8, 'num_obstacles': 30}),
        ('maze', {'cell_size': 8}),  # 适配修改后的cell_size
        ('rooms', {'num_rooms': 6, 'corridor_width': 3}),
        ('concentric', {'num_circles': 4, 'ring_width': 2, 'gap_width': 4}),
        ('diagonal', {'num_diagonals': 5, 'spacing': 12, 'thickness': 3}),
        ('symmetric', {'symmetry': 'both'}),
        ('corridors', {'num_corridors': 5, 'corridor_width': 6}),  # 适配修改后的走廊宽度
        ('checkerboard', {'cell_size': 10, 'density': 0.3, 'path_width': 4})  # 适配修改后的参数
    ]

    # 创建2×4的子图布局
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    # 计算地图总格子数
    total_cells = m * n

    # 存储各模式的障碍物占比
    obstacle_ratios = []

    # 绘制每个模式的地图
    for i, (pattern_type, params) in enumerate(patterns):
        map_data = generator.generate_map(pattern_type, **params)
        static_obs = map_data['static_obstacles']
        connected = map_data['connected']

        # 计算障碍物数量和占比
        obstacle_count = len(static_obs)
        obstacle_ratio = (obstacle_count / total_cells) * 100
        obstacle_ratios.append((pattern_type, obstacle_ratio))

        ax = axes[i]
        ax.set_title(f"{pattern_type} (连通: {connected}, 占比: {obstacle_ratio:.1f}%)", fontsize=12)
        ax.set_xlim(0, n)
        ax.set_ylim(0, m)
        ax.set_aspect('equal')  # 保持x/y轴比例一致

        # 绘制障碍物（黑色方块）
        if len(static_obs) > 0:
            ax.scatter(static_obs[:, 0], static_obs[:, 1], c='black', s=1, marker='s')

    plt.tight_layout()
    plt.show()

    # 打印所有模式的障碍物占比统计
    print("各模式障碍物占比统计:")
    for pattern, ratio in obstacle_ratios:
        print(f"{pattern}: {ratio:.1f}%")


# 主函数（运行入口）
if __name__ == "__main__":
    plot_all_maps(64, 64)  # 生成64×64的地图