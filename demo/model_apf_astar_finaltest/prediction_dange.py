import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 设置matplotlib后端
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from demo.model_apf_astar_finaltest.Astar_8_16_双向_角度优化 import run_astar
from demo.model_apf_astar_finaltest.prediction import predict
from demo.model_apf_astar_finaltest.train_load_data import load_data
from demo.model_apf_astar_finaltest.utils import (
    calculate_direction_vectors,
    generate_apf_path,
    visualize_path,
)

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def prediction(data_file, model_file, visualize=True, save_fig=None):
    """运行一次完整的 A* + 模型预测 + APF 路径生成实验。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    data_path = Path(data_file)
    if not data_path.exists():
        print(f"错误：数据文件不存在 - {data_path.resolve()}")
        return None

    model_path = Path(model_file)
    if not model_path.exists():
        print(f"错误：模型文件不存在 - {model_path.resolve()}")
        return None

    print(f"加载数据文件: {data_path}")
    data = load_data(str(data_path), is_pretrain=False)

    map_2d = np.asarray(data["map_tensor"])
    m, n = map_2d.shape
    P0 = np.asarray(data["start"])
    Pg = np.asarray(data["goal"])
    Pobs = np.argwhere(map_2d == 1).tolist()
    moving_obs = data.get("dynamic_obstacles", [])
    param = 1  # 膨胀距离=1

    # 4. 调用A*规划
    interpolated_path_As, path_length_As = run_astar(m, n, P0, Pg, Pobs, param)
    if interpolated_path_As is None or len(interpolated_path_As) < 2:
        print("A* 未生成有效初始路径")
        return {
            "success": False,
            "full_path": [],
            "segments": [],
            "total_length": 0.0,
            "features": None,
        }

    # 只保留二维坐标
    interpolated_path_As = [path[:2] for path in interpolated_path_As]
    print(type(interpolated_path_As))
    print(interpolated_path_As, path_length_As)

    # 5. 获取输入方向向量
    raw_dir_vectors = calculate_direction_vectors(interpolated_path_As)
    print(raw_dir_vectors)

    apf_params_denorm, model_dir_vectors = predict(
        map_2d,
        interpolated_path_As,
        raw_dir_vectors,
        str(model_path),
    )
    if apf_params_denorm is None or model_dir_vectors is None:
        print("模型预测失败")
        return None

    # 处理方向向量的批次维度
    model_dir_vectors_squeezed = model_dir_vectors.squeeze(0)
    if len(model_dir_vectors_squeezed) > 0 and len(raw_dir_vectors) > 0:
        model_dir_vectors_squeezed[-1] = raw_dir_vectors[-1]

    # 6. 调用路径生成函数
    print("\n开始生成路径...")
    path_result = generate_apf_path(
        interpolated_path_As=interpolated_path_As,
        map_2d=map_2d,
        model_dir_vectors=model_dir_vectors_squeezed,
        apf_params_denorm=apf_params_denorm,
        moving_obs=moving_obs,
    )

    # 7. 输出路径统计信息
    print("\n路径生成完成")
    print(f"总路径长度: {path_result['total_length']:.2f}")
    print(f"总路径点数: {len(path_result['full_path'])}")
    print(f"生成状态: {'成功' if path_result['success'] else '失败'}")

    # 8. 可视化路径
    if path_result["full_path"] and (visualize or save_fig):
        map_info = {
            "map_size": (map_2d.shape[0], map_2d.shape[1]),
            "start_point": interpolated_path_As[0][:2],
            "goal_point": interpolated_path_As[-1][:2],
            "static_obstacles": Pobs,
            "dynamic_obstacles": moving_obs,
            "interpolated_path_As": interpolated_path_As,
        }
        visualize_path(
            all_points=path_result["full_path"],
            map_info=map_info,
            pred_dir_vectors=model_dir_vectors_squeezed,
            raw_dir_vectors=raw_dir_vectors,
            save_fig=save_fig,
            show=visualize,
        )
    elif not path_result["full_path"]:
        print("未生成有效路径，无法可视化")

    return path_result


def build_default_paths():
    repo_root = Path(__file__).resolve().parents[2]
    default_data = repo_root / "data" / "data_zijian" / "guoyuan_01.npy"
    # default_data = repo_root / "data" / "八类地图模板_固定起始点" / "20251113_540.npy"
    default_model = (
        repo_root
        / "demo"
        / "model_apf_astar_finaltest"
        / "model"
        / "finetune_best_reward_model.pth"
    )
    return default_data, default_model


def main():
    default_data, default_model = build_default_paths()

    parser = argparse.ArgumentParser(
        description="Run the A* + APF model experiment on a single map sample."
    )
    parser.add_argument(
        "--data-file",
        default=str(default_data),
        help="Path to a .npy sample file.",
    )
    parser.add_argument(
        "--model-file",
        default=str(default_model),
        help="Path to the trained model checkpoint.",
    )
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Skip plotting the final path.",
    )
    parser.add_argument(
        "--save-fig",
        default=None,
        help="Save the final-frame visualization to an image file, e.g. outputs/example_result.png or an absolute path.",
    )
    args = parser.parse_args()

    start = time.perf_counter()
    result = prediction(
        args.data_file,
        args.model_file,
        visualize=not args.no_visualize,
        save_fig=args.save_fig,
    )
    elapsed = time.perf_counter() - start
    print(f"\n总耗时: {elapsed:.3f}s")

    if result is None:
        return 1
    return 0 if result.get("success", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
