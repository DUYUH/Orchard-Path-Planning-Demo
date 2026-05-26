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

# Configure matplotlib backend
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from demo.model_apf_astar_finaltest.bidirectional_astar_16dir_optimized import run_astar
from demo.model_apf_astar_finaltest.prediction import predict
from demo.model_apf_astar_finaltest.train_load_data import load_data
from demo.model_apf_astar_finaltest.utils import (
    calculate_direction_vectors,
    generate_apf_path,
    visualize_path,
)

# Keep a standard font for the public demo release
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def prediction(data_file, model_file, visualize=True, save_fig=None):
    """Run one full A* + model prediction + APF path-generation demo."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_path = Path(data_file)
    if not data_path.exists():
        print(f"Error: data file not found - {data_path.resolve()}")
        return None

    model_path = Path(model_file)
    if not model_path.exists():
        print(f"Error: model file not found - {model_path.resolve()}")
        return None

    print(f"Loading data file: {data_path}")
    data = load_data(str(data_path), is_pretrain=False)

    map_2d = np.asarray(data["map_tensor"])
    m, n = map_2d.shape
    P0 = np.asarray(data["start"])
    Pg = np.asarray(data["goal"])
    Pobs = np.argwhere(map_2d == 1).tolist()
    moving_obs = data.get("dynamic_obstacles", [])
    param = 1  # 膨胀距离=1

    # 4. Run A* planning
    interpolated_path_As, path_length_As = run_astar(m, n, P0, Pg, Pobs, param)
    if interpolated_path_As is None or len(interpolated_path_As) < 2:
        print("A* did not produce a valid initial path")
        return {
            "success": False,
            "full_path": [],
            "segments": [],
            "total_length": 0.0,
            "features": None,
        }

    # 只保留二维坐标
    interpolated_path_As = [path[:2] for path in interpolated_path_As]
    print(f"Initial path type: {type(interpolated_path_As)}")
    print(f"Initial path and length: {interpolated_path_As}, {path_length_As}")

    # 5. Build input direction vectors
    raw_dir_vectors = calculate_direction_vectors(interpolated_path_As)
    print(raw_dir_vectors)

    apf_params_denorm, model_dir_vectors = predict(
        map_2d,
        interpolated_path_As,
        raw_dir_vectors,
        str(model_path),
    )
    if apf_params_denorm is None or model_dir_vectors is None:
        print("Model prediction failed")
        return None

    # Adjust the batch dimension of the direction vectors
    model_dir_vectors_squeezed = model_dir_vectors.squeeze(0)
    if len(model_dir_vectors_squeezed) > 0 and len(raw_dir_vectors) > 0:
        model_dir_vectors_squeezed[-1] = raw_dir_vectors[-1]

    # 6. Generate the final path
    print("\nGenerating path...")
    path_result = generate_apf_path(
        interpolated_path_As=interpolated_path_As,
        map_2d=map_2d,
        model_dir_vectors=model_dir_vectors_squeezed,
        apf_params_denorm=apf_params_denorm,
        moving_obs=moving_obs,
    )

    # 7. Print path statistics
    print("\nPath generation complete")
    print(f"Total path length: {path_result['total_length']:.2f}")
    print(f"Total path points: {len(path_result['full_path'])}")
    print(f"Status: {'Success' if path_result['success'] else 'Failure'}")

    # 8. Visualize the path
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
        print("No valid path was generated, so nothing can be visualized")

    return path_result


def build_default_paths():
    repo_root = Path(__file__).resolve().parents[2]
    default_data = repo_root / "data" / "data_zijian" / "guoyuan_01.npy"
    # default_data = repo_root / "data" / "eight_map_templates_fixed_start" / "20251113_540.npy"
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
    print(f"\nTotal time: {elapsed:.3f}s")

    if result is None:
        return 1
    return 0 if result.get("success", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
