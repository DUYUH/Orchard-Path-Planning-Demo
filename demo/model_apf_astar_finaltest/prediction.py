import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.model_apf_astar_finaltest.random_init_07_06_rmg import (
    get_potential_field_param_ranges,
)
from demo.model_apf_astar_finaltest.train_net import (
    PathPlanningNet,
    preprocess_direction_vectors,
    preprocess_map,
    preprocess_points,
)
from demo.model_apf_astar_finaltest.utils import (
    denormalize_params,
    preprocess_obstacle_distances,
)

# ========= 新增：模型缓存 =========
_MODEL_CACHE = {}


def get_model(model_file: str, device: torch.device):
    """
    根据 model_file + device 做缓存：
    - 第一次调用：从磁盘加载，放进 _MODEL_CACHE
    - 之后相同 (model_file, device) 组合直接复用
    """
    global _MODEL_CACHE

    model_path = Path(model_file)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # 用绝对路径 + 设备作为key，防止相对路径不一致
    key = (str(model_path.resolve()), str(device))

    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    print(f"Loading model file for the first time: {model_path}")
    num_params = 8
    model = PathPlanningNet(num_params=num_params, d_model=64, num_transformer_layers=1).to(device)

    # 保持兼容更广泛的 PyTorch 版本
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    _MODEL_CACHE[key] = model
    print("Model loaded and cached")
    return model


def predict(map_2d, interpolated_path_As, raw_direction_vectors, model_file):
    """
    根据地图、A*路径和方向向量预测 APF 参数与方向向量。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    seq_length = len(interpolated_path_As) - 1
    if seq_length < 1:
        raise ValueError("interpolated_path_As requires at least two points")
    print(f"Path keypoints: {len(interpolated_path_As)}, segments: {seq_length}")

    # 计算障碍物距离特征
    Pobs = np.argwhere(map_2d == 1).tolist()
    obstacle_distances = preprocess_obstacle_distances(interpolated_path_As, Pobs).to(device)

    # 获取参数范围
    param_ranges = get_potential_field_param_ranges()
    print("Parameter ranges:")
    for name, (min_val, max_val) in param_ranges.items():
        print(f"  {name}: [{min_val:.2f}, {max_val:.2f}]")

    # 通过缓存获取模型
    try:
        model = get_model(model_file, device)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None, None

    # 预处理输入数据
    map_tensor = preprocess_map(map_2d).to(device)
    points_tensor = preprocess_points(interpolated_path_As).to(device)
    vectors_tensor = preprocess_direction_vectors(raw_direction_vectors).to(device)
    print(
        f"Shapes after preprocessing - map: {map_tensor.shape}, keypoints: {points_tensor.shape}, "
        f"direction vectors: {vectors_tensor.shape}, obstacle distances: {obstacle_distances.shape}"
    )

    # 计算路径段的中点坐标并归一化
    map_w, map_h = map_2d.shape
    seg_xy_norm = []
    for i in range(len(interpolated_path_As) - 1):
        mid_x = (interpolated_path_As[i][0] + interpolated_path_As[i + 1][0]) / 2
        mid_y = (interpolated_path_As[i][1] + interpolated_path_As[i + 1][1]) / 2
        norm_x = (mid_x / (map_w - 1)) * 2 - 1
        norm_y = (mid_y / (map_h - 1)) * 2 - 1
        seg_xy_norm.append([norm_x, norm_y])

    last_x = (interpolated_path_As[-1][0] / (map_w - 1)) * 2 - 1
    last_y = (interpolated_path_As[-1][1] / (map_h - 1)) * 2 - 1
    seg_xy_norm.append([last_x, last_y])

    seg_xy_norm = torch.tensor(seg_xy_norm, dtype=torch.float32).unsqueeze(0)
    lengths = torch.tensor([len(seg_xy_norm[0])], dtype=torch.long)

    print(
        f"Map tensor shape: {map_tensor.shape}, keypoint tensor shape: {points_tensor.shape}, "
        f"direction vector tensor shape: {vectors_tensor.shape}, obstacle distance tensor shape: {obstacle_distances.shape}, "
        f"normalized segment-midpoint tensor shape: {seg_xy_norm.shape}, valid segment count tensor shape: {lengths.shape}"
    )

    # 全部输入数据都 to(device)
    map_tensor = map_tensor.to(device)
    points_tensor = points_tensor.to(device)
    vectors_tensor = vectors_tensor.to(device)
    obstacle_distances = obstacle_distances.to(device)
    seg_xy_norm = seg_xy_norm.to(device)
    lengths = lengths.to(device)

    # 模型预测
    print("Predicting APF parameters and direction vectors...")
    with torch.no_grad():
        model_params_norm, model_dir_vectors = model(
            map_tensor,
            points_tensor,
            vectors_tensor,
            obstacle_distances,
            seq_length,
            seg_xy_norm,
            lengths,
            mix_ratio=0.0,
            is_pretrain=False,
        )

    model_params_norm = model_params_norm.cpu().numpy()
    model_dir_vectors = model_dir_vectors.cpu().numpy()
    print(f"Predicted parameter shape: {model_params_norm.shape}, predicted direction vector shape: {model_dir_vectors.shape}")

    # 反归一化参数
    apf_params_denorm = []
    model_params_norm_squeezed = model_params_norm.squeeze(0)
    for i in range(seq_length):
        denorm = denormalize_params(model_params_norm_squeezed[i], param_ranges)
        apf_params_denorm.append(denorm)
    apf_params_denorm = np.array(apf_params_denorm)

    print("Denormalized APF parameters:")
    np.set_printoptions(suppress=True, precision=3)
    print(apf_params_denorm)
    print("Denormalized direction vectors:")
    print(model_dir_vectors)

    return apf_params_denorm, model_dir_vectors
