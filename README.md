# Path Planning with A* + APF

This repository is a lightweight public demo release for the paper.
It contains the minimum code needed to reproduce representative path-planning results and visualizations.

## What This Repo Is

- A lightweight demo repository
- A representative reproduction setup for the main qualitative results in the paper
- A single public inference pipeline, not the full training or full benchmark suite

## Main Entry

The only public entry point is:

```bash
python demo/model_apf_astar_finaltest/prediction_dange.py
```

This script runs the full demo pipeline:

1. Load a `.npy` map sample
2. Run bidirectional A* to obtain an initial path
3. Predict APF parameters and direction vectors with the pretrained model
4. Generate the final path with APF
5. Optionally visualize the result

## Installation

Use `requirements.txt` only:

```bash
pip install -r requirements.txt
```

Recommended Python version: `3.10`

## Default Files

- Default sample: `data/data_zijian/guoyuan_01.npy`
- Default checkpoint: `demo/model_apf_astar_finaltest/model/finetune_best_reward_model.pth`

The folder `data/eight_map_templates_fixed_start/` contains the recovered experimental samples used in the paper’s representative demo cases.

## Run

Run the default reproduction case:

```bash
python demo/model_apf_astar_finaltest/prediction_dange.py
```

Run a specific experimental sample:

```bash
python demo/model_apf_astar_finaltest/prediction_dange.py \
  --data-file data/eight_map_templates_fixed_start/20251113_42.npy \
  --model-file demo/model_apf_astar_finaltest/model/finetune_best_reward_model.pth
```

Disable plotting on headless machines:

```bash
python demo/model_apf_astar_finaltest/prediction_dange.py --no-visualize
```

Save the representative output figure:

```bash
python demo/model_apf_astar_finaltest/prediction_dange.py --save-fig outputs/example_result.png
```

`--save-fig` saves the final static frame of the demo visualization, which is suitable for this dynamic rendering workflow.
You may pass either a relative path or an absolute path.
For headless environments, you can combine it with `--no-visualize`:

```bash
python demo/model_apf_astar_finaltest/prediction_dange.py --save-fig outputs/example_result.png --no-visualize
```

## Data Format

Each `.npy` sample should be a dictionary containing at least:

- `map_2d`: 2D obstacle grid
- `interpolated_path_As`: the A* path used as the model input

## Included Demo Samples

The current repository includes:

- `data/data_zijian/guoyuan_01.npy`
- `data/eight_map_templates_fixed_start/20251113_42.npy`
- `data/eight_map_templates_fixed_start/20251113_429.npy`
- `data/eight_map_templates_fixed_start/20251113_447.npy`
- `data/eight_map_templates_fixed_start/20251113_475.npy`
- `data/eight_map_templates_fixed_start/20251113_476.npy`
- `data/eight_map_templates_fixed_start/20251113_489.npy`
- `data/eight_map_templates_fixed_start/20251113_518.npy`
- `data/eight_map_templates_fixed_start/20251113_540.npy`

## Repository Layout

- `demo/model_apf_astar_finaltest/prediction_dange.py`: main demo entry
- `demo/model_apf_astar_finaltest/prediction.py`: model loading and APF parameter prediction
- `demo/model_apf_astar_finaltest/utils.py`: APF path generation and visualization helpers
- `demo/model_apf_astar_finaltest/bidirectional_astar_16dir_optimized.py`: bidirectional A*
- `demo/model_apf_astar_finaltest/APF_5_3_youhua_min_length.py`: APF solver
- `demo/model_apf_astar_finaltest/train_net.py`: network definition
- `demo/model_apf_astar_finaltest/train_load_data.py`: sample loading

## Notes

- This repository is intentionally lightweight and does not include the full training pipeline or full benchmark suite.
- `prediction_dange.py` is the only public reproduction entry.
- The recovered experimental `.npy` files are included as representative demo cases.
- `__pycache__/`, local IDE files, and temporary outputs should not be committed to GitHub.
- `--no-visualize` is provided for headless servers or CI environments.
- `--save-fig outputs/example_result.png` can be used to generate the example image shown in this README.

## Code Availability

If you cite this repository in the paper or response letter, it should be described as a lightweight public demo release that supports representative reproduction of the main qualitative results, not a complete training or benchmark repository.

## Expected Output

Running the default demo generates a representative path-planning visualization. An example output is shown below:

![Example path-planning result](outputs/example_result.png)
