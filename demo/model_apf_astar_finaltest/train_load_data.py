import sys
import numpy as np
import torch


# 兼容一些旧环境下由新版本 NumPy 保存的对象文件
if "numpy._core" not in sys.modules:
    import numpy.core as _numpy_core

    sys.modules["numpy._core"] = _numpy_core
    sys.modules.setdefault("numpy._core.multiarray", _numpy_core.multiarray)
    sys.modules.setdefault("numpy._core.numeric", _numpy_core.numeric)


def preprocess_map(map_data):
    """将二维地图转换为特征提取器输入格式（3通道）"""
    map_tensor = torch.from_numpy(map_data).float()
    map_tensor = map_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    map_tensor = map_tensor.repeat(1, 3, 1, 1)  # 复制为3通道
    return map_tensor


def preprocess_points(points_list):
    """将路径点列表转换为张量（添加批次维度）"""
    points = np.array(points_list)
    points_tensor = torch.from_numpy(points).float()
    points_tensor = points_tensor.unsqueeze(0)  # [1, N, 2]
    return points_tensor


def preprocess_direction_vectors(direction_vectors):
    """将方向向量列表转换为张量（添加批次维度）"""
    vectors = np.array(direction_vectors)
    vectors_tensor = torch.from_numpy(vectors).float()
    vectors_tensor = vectors_tensor.unsqueeze(0)  # [1, N, 2]
    return vectors_tensor


def load_data(file_path, is_pretrain):
    """
    加载论文实验样本。
    当前最小复现版本只需要：
    - map_2d
    - interpolated_path_As
    """
    data = np.load(file_path, allow_pickle=True).item()
    map_2d = data["map_2d"]
    points = data["interpolated_path_As"]

    print(f"Loaded sample: {file_path}")
    print(f"Number of path points: {len(points)}")

    return {
        "map_tensor": map_2d,
        "points_tensor": points,
        "interpolated_path_As": points,
        "start": points[0],
        "goal": points[-1],
    }
