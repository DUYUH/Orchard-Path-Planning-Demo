import numpy as np


class APFParametersGenerator:
    """
    APF参数生成器，根据环境特征动态计算路径规划参数，并添加随机噪声增强多样性
    """

    def __init__(self, map_size=(100, 100), noise_scale=0.1):
        """
        初始化参数生成器

        Args:
            map_size (tuple): 地图尺寸 (width, height)
            noise_scale (float): 噪声缩放因子，控制噪声强度（0-1之间）
        """
        self.map_size = map_size
        self.interpolation_points = 3  # 插值密度因子
        self.noise_scale = noise_scale  # 噪声强度，建议0.02-0.1之间
        self.INITIAL_FORCE_SCALE_RANGE = (100, 300)
        self.ATTRACTION_FORCE_RANGE = (1, 200)
        self.Dynamic_REPULSION_FORCE_RANGE = (20, 300)
        self.STATIC_REPULSION_FORCE_RANGE = (50, 500)
        self.INFLUENCE_RANGE = (0.6, 5)
        self.STEP_LENGTH_RANGE = (0.06, 0.5)
        self.CORRECTION_FORCE_RANGE = (10, 300)
        self.UPPER_LIMIT_RANGE = (0.1, 1)

    def _get_2d_point(self, point):
        """提取点的前两个元素作为二维坐标"""
        return np.array(point[:2], dtype=float)

    def interpolate_path(self, key_points):
        """对关键点路径进行插值处理"""
        try:
            interpolated_points = []
            for i in range(len(key_points) - 1):
                start_point = self._get_2d_point(key_points[i])
                end_point = self._get_2d_point(key_points[i + 1])

                distance = np.linalg.norm(end_point - start_point)
                num_interpolation = max(1, int(distance * self.interpolation_points))

                # 生成等间距插值点
                for t in range(1, num_interpolation + 1):
                    ratio = t / (num_interpolation + 1)
                    interpolated_point = start_point + ratio * (end_point - start_point)
                    interpolated_points.append(interpolated_point)

            # 添加首尾关键点
            interpolated_points = np.array(interpolated_points)
            interpolated_points = np.concatenate([
                [self._get_2d_point(key_points[0])],
                interpolated_points,
                [self._get_2d_point(key_points[-1])]
            ])
            return interpolated_points
        except IndexError:
            print("Error: Invalid key points provided.")
            return np.array([])

    def compute_density(self, segment_start, segment_end, obstacles):
        """计算路径段周围的障碍物密度"""
        segment_start = self._get_2d_point(segment_start)
        segment_end = self._get_2d_point(segment_end)

        # 动态检测范围
        segment_length = np.linalg.norm(segment_end - segment_start)
        detection_range = 2 + segment_length * 0.1  # 基础范围2，每单位长度增加0.1

        # 计算矩形范围
        x_min = min(segment_start[0], segment_end[0]) - detection_range
        x_max = max(segment_start[0], segment_end[0]) + detection_range
        y_min = min(segment_start[1], segment_end[1]) - detection_range
        y_max = max(segment_start[1], segment_end[1]) + detection_range

        # 应用地图边界限制
        x_min = max(0.0, x_min)
        x_max = min(self.map_size[0], x_max)
        y_min = max(0.0, y_min)
        y_max = min(self.map_size[1], y_max)

        # 计算矩形面积
        area = (x_max - x_min) * (y_max - y_min)

        # 统计障碍物覆盖面积（1x1障碍物）
        occupied_area = 0
        for obs in obstacles:
            obs = self._get_2d_point(obs)
            if (x_min <= obs[0] <= x_max) and (y_min <= obs[1] <= y_max):
                occupied_area += 1.0  # 每个障碍物贡献1单位面积

        return occupied_area / (area + 1e-8)

    def compute_min_channel_width(self, segment_start, segment_end, obstacles):
        """计算路径段最小通道宽度"""
        path_points = self.interpolate_path([segment_start, segment_end])
        try:
            min_distance = float('inf')
            for point in path_points:
                current_min = min(np.linalg.norm(point - self._get_2d_point(obs)) for obs in obstacles)
                if current_min < min_distance:
                    min_distance = current_min
            return max(0, min_distance - 0.4)  # 扣除障碍物尺寸
        except ValueError:
            print("Error: No obstacles provided.")
            return 0

    def compute_direction_cosine(self, prev_direction, current_direction):
        """计算起点和终点方向向量的余弦值"""
        cos_theta = np.dot(prev_direction, current_direction) / (
                np.linalg.norm(prev_direction) * np.linalg.norm(current_direction) + 1e-8
        )
        return (cos_theta + 1) / 2  # 转换到 0 - 1 范围

    def compute_dynamic_obstacle_features(self, segment_start, segment_end, moving_obstacles):
        """计算动态障碍物相关特征"""
        path_points = self.interpolate_path([segment_start, segment_end])
        min_distance = float('inf')
        for point in path_points:
            for obs in moving_obstacles:
                distance = np.linalg.norm(point - self._get_2d_point(obs))
                if distance < min_distance:
                    min_distance = distance
        return len(moving_obstacles), min_distance

    def normalize_min_channel_width(self, min_channel_width):
        """限制最小通道宽度在0 - 5之间，再映射到0 - 1之间"""
        min_channel_width = min(min_channel_width, 5)
        return min_channel_width / 5

    def normalize_density(self, density):
        """限制密度在0 - 0.25之间，再映射到0 - 1之间"""
        density = min(density, 0.25)
        return density / 0.25

    def map_to_range(self, value, input_range, output_range, add_noise=True):
        """
        将值从输入范围映射到输出范围，并可选择添加随机噪声

        Args:
            value (float): 要映射的值
            input_range (tuple): 输入范围 (min, max)
            output_range (tuple): 输出范围 (min, max)
            add_noise (bool): 是否添加噪声

        Returns:
            float: 映射后的值（可能包含噪声）
        """
        input_min, input_max = input_range
        output_min, output_max = output_range

        # 基础映射计算
        mapped = output_min + (value - input_min) / (input_max - input_min + 1e-8) * (output_max - output_min)

        # 添加随机噪声（噪声范围与输出范围成比例）
        if add_noise and self.noise_scale > 0:
            range_width = output_max - output_min
            noise = np.random.uniform(
                -self.noise_scale * range_width,
                self.noise_scale * range_width
            )
            mapped += noise

            # 确保添加噪声后仍在输出范围内
            mapped = np.clip(mapped, output_min, output_max)

        return mapped

    def compute_Eta_att(self, density, min_channel_width, segment_length):
        """计算吸引力系数，仅依赖环境信息加权计算并归一化到0-1"""
        density = self.normalize_density(density)
        min_channel_width = self.normalize_min_channel_width(min_channel_width)
        weight_density = 0.2
        weight_width = 0.2
        weight_length = 0.6

        value = weight_density * density + weight_width * min_channel_width + weight_length * (
                segment_length / 100)
        return max(0, min(1, value))

    def compute_Eta_rep_ob(self, density, min_channel_width):
        """计算静态障碍物斥力系数，仅依赖环境信息加权计算并归一化到0-1"""
        density = self.normalize_density(density)
        min_channel_width = self.normalize_min_channel_width(min_channel_width)
        # 随机调整权重，增加多样性
        weight_density = np.random.uniform(0.4, 0.8)
        weight_width = 1 - weight_density

        value = weight_density * density + weight_width * min_channel_width
        return max(0, min(1, value))

    def compute_d0(self, density, min_channel_width):
        """计算排斥作用范围，仅依赖环境信息加权计算并归一化到0-1"""
        density = self.normalize_density(density)
        min_channel_width = self.normalize_min_channel_width(min_channel_width)
        # 随机调整权重，增加多样性
        weight_density = np.random.uniform(0.3, 0.7)
        weight_width = 1 - weight_density

        value = weight_density * density + weight_width * min_channel_width
        return max(0, min(1, value))

    def compute_len_step(self, min_channel_width, direction_cosine, segment_length):
        """计算步长，仅依赖环境信息加权计算并归一化到0-1"""
        min_channel_width = self.normalize_min_channel_width(min_channel_width)
        # 随机调整权重，增加多样性
        weight_width = np.random.uniform(0.3, 0.5)
        weight_cosine = np.random.uniform(0.2, 0.4)
        weight_length = 1 - weight_width - weight_cosine

        value = weight_width * min_channel_width + weight_cosine * direction_cosine + weight_length * (
                segment_length / 100)
        return max(0, min(1, value))

    def compute_Eta_alignment(self, direction_cosine, min_channel_width):
        """计算方向对齐权重，仅依赖环境信息加权计算并归一化到0-1"""
        min_channel_width = self.normalize_min_channel_width(min_channel_width)
        # 随机调整权重，增加多样性
        weight_cosine = np.random.uniform(0.5, 0.7)
        weight_width = 1 - weight_cosine

        value = weight_cosine * (1 - direction_cosine) + weight_width * min_channel_width
        return max(0, min(1, value))

    def compute_initial_force_scale(self, density, min_channel_width):
        """计算初始力缩放系数，仅依赖环境信息加权计算并归一化到0-1"""
        density = self.normalize_density(density)
        min_channel_width = self.normalize_min_channel_width(min_channel_width)
        # 随机调整权重，增加多样性
        weight_density = np.random.uniform(0.4, 0.6)
        weight_width = 1 - weight_density

        value = weight_density * density + weight_width * min_channel_width
        return max(0, min(1, value))

    def compute_alignment_weight_upper(self, direction_cosine, density, min_channel_width):
        """计算方向对齐权重上限，仅依赖环境信息加权计算并归一化到0-1"""
        density = self.normalize_density(density)
        min_channel_width = self.normalize_min_channel_width(min_channel_width)
        # 随机调整权重，增加多样性
        weight_cosine = np.random.uniform(0.4, 0.6)
        weight_density = np.random.uniform(0.1, 0.3)
        weight_width = 1 - weight_cosine - weight_density

        value = weight_cosine * (1 - direction_cosine) + weight_density * np.sqrt(
            1 - density) + weight_width * min_channel_width
        return max(0, min(1, value))

    def compute_Eta_rev_ob(self, N_ob, min_distance, density, min_channel_width):
        """计算动态障碍物斥力系数，仅依赖环境信息加权计算并归一化到0-1"""
        density = self.normalize_density(density)
        min_channel_width = self.normalize_min_channel_width(min_channel_width)
        weight_ob = 0.3
        weight_distance = 0.3
        weight_density = 0.2
        weight_width = 0.2

        value = weight_ob * (N_ob / 10) + weight_distance * (1 - min_distance / 100) + \
                weight_density * density + weight_width * min_channel_width
        return max(0, min(1, value))

    def generate_apf_params(self, segment_start, segment_end, prev_direction, current_direction, obstacles,
                            moving_obstacles):
        """生成完整的APF参数集合（带随机噪声）"""
        segment_length = np.linalg.norm(np.array(segment_end) - np.array(segment_start))

        # 计算环境特征
        density = self.compute_density(segment_start, segment_end, obstacles)
        min_channel = self.compute_min_channel_width(segment_start, segment_end, obstacles)

        # 计算方向特征
        direction_cosine = self.compute_direction_cosine(prev_direction, current_direction)

        # 计算动态障碍物特征
        N_ob, min_dist = self.compute_dynamic_obstacle_features(segment_start, segment_end, moving_obstacles)

        # 生成归一化参数
        eta_att = self.compute_Eta_att(density, min_channel, segment_length)
        eta_rep_ob = self.compute_Eta_rep_ob(density, min_channel)
        d0 = self.compute_d0(density, min_channel)
        len_step = self.compute_len_step(min_channel, direction_cosine, segment_length)
        eta_alignment = self.compute_Eta_alignment(direction_cosine, min_channel)
        initial_force_scale = self.compute_initial_force_scale(density, min_channel)
        alignment_weight_upper = self.compute_alignment_weight_upper(direction_cosine, density, min_channel)
        eta_rev_ob = self.compute_Eta_rev_ob(N_ob, min_dist, density, min_channel)

        # 映射到真实范围并添加噪声
        eta_att = self.map_to_range(eta_att, (0, 1), self.ATTRACTION_FORCE_RANGE)
        eta_rep_ob = self.map_to_range(eta_rep_ob, (0, 1), self.STATIC_REPULSION_FORCE_RANGE)
        d0 = self.map_to_range(d0, (0, 1), self.INFLUENCE_RANGE)
        len_step = self.map_to_range(len_step, (0, 1), self.STEP_LENGTH_RANGE)
        eta_alignment = self.map_to_range(eta_alignment, (0, 1), self.CORRECTION_FORCE_RANGE)
        initial_force_scale = self.map_to_range(initial_force_scale, (0, 1), self.INITIAL_FORCE_SCALE_RANGE)
        alignment_weight_upper = self.map_to_range(alignment_weight_upper, (0, 1), self.UPPER_LIMIT_RANGE)
        eta_rev_ob = self.map_to_range(eta_rev_ob, (0, 1), self.Dynamic_REPULSION_FORCE_RANGE)

        return {
            "Eta_att": eta_att,
            "Eta_rep_ob": eta_rep_ob,
            "Eta_rev_ob": eta_rev_ob,
            "d0": d0,
            "len_step": len_step,
            "Eta_alignment": eta_alignment,
            "initial_force_scale": initial_force_scale,
            "alignment_weight_upper": alignment_weight_upper
        }


# 使用示例
if __name__ == "__main__":
    # 初始化参数生成器，设置噪声强度（0.05表示5%的范围波动）
    generator = APFParametersGenerator(map_size=(100, 100), noise_scale=0.1)

    # 示例参数
    segment_start = (50, 50)
    segment_end = (60, 60)
    prev_direction = np.array([1, 0])
    current_direction = np.array([1, 1])
    static_obstacles = [(65, 65), (75, 75)]
    moving_obstacles = []

    # 生成3组参数，观察噪声效果
    print("生成3组带噪声的APF参数（相同输入）：")
    for i in range(3):
        print(f"\n第{i + 1}组参数：")
        apf_params = generator.generate_apf_params(
            segment_start,
            segment_end,
            prev_direction,
            current_direction,
            static_obstacles,
            moving_obstacles
        )
        for key, value in apf_params.items():
            print(f"{key}: {value:.4f}")
