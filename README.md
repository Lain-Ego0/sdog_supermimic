# 🐾 Quadruped Lab

English | [简体中文](README_zh.md)

A **MjLab**-based quadruped locomotion project supporting **S-Dog V2.01** and **Unitree Go2**: velocity tracking on flat and rough terrain, policy training, visual playback and policy export.

> **Upstream.** This repository is derived from [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic) (MIT License). The Go2 task, the SuperMimic implementation and the original documentation come from upstream; this fork adds the S-Dog robot asset, configuration and task package, and keeps Go2 untouched for regression.

Both robots run the same SuperMimic blind velocity-tracking recipe (mixture-of-experts history encoder plus differentiable world model). Each robot has its own asset, configuration and task package:

- S-Dog: `src/assets/robots/sdog/`, `src/config/sdog/`, `src/tasks/locomotion/sdog_supermimic/`
- Go2: `src/assets/robots/go2/`, `src/config/go2/`, `src/tasks/locomotion/go2_supermimic/`

## 🎬 Demo

S-Dog `model_20000.pt` played back in closed loop; the command sequence is stand, walk forward, then walk while turning (rendered at 1280×720, downscaled to GIF):

Flat-ground blind velocity tracking:

![S-Dog flat blind velocity tracking](docs/assets/sdog_flat_demo.gif)

Rough terrain (`box_random_grid`, difficulty level 2):

![S-Dog rough terrain](docs/assets/sdog_rough_demo.gif)

## 🤖 Robots and tasks

| Robot | Flat task | Rough terrain task |
| --- | --- | --- |
| S-Dog V2.01 | `SDog-SuperMimic-Flat` | `SDog-SuperMimic-Rough` |
| Unitree Go2 | `Unitree-Go2-SuperMimic-Flat` | `Unitree-Go2-SuperMimic-Rough` |

## 🚀 Quick start

Requirements: Linux x86_64, Python 3.11; GPU training needs an NVIDIA driver compatible with CUDA 13.0. Run all commands from the repository root.

```bash
bash setup.sh --torch-backend cu130
export PATH="$HOME/.local/bin:$PATH"
uv run --no-sync python -B tools/check_install.py --device cuda
```

`setup.sh` prepares uv, Python and the project virtual environment. For CPU-only installs and more options see the [installation guide](docs/setup.md); keep `--no-sync` for everyday runs to reuse the installed backend.

## 🧠 Training

```bash
# S-Dog: flat-ground blind velocity tracking
uv run --no-sync python scripts/train.py SDog-SuperMimic-Flat \
  --device cuda:0 --num-envs 2048

# Go2: flat-ground blind velocity tracking
uv run --no-sync python scripts/train.py Unitree-Go2-SuperMimic-Flat \
  --device cuda:0 --num-envs 64 --max-iterations 1000
```

Use the corresponding `Rough` task for uneven terrain. Environment count and iteration budget follow your hardware and experiment target; SuperMimic needs at least two parallel environments.

Default artifact directories:

- **S-Dog**: `logs/supermimic/sdog_supermimic/<run id>/`
- **Go2**: `logs/supermimic/go2_supermimic/<run id>/`

## 🎮 Playback

Replace the checkpoint path with a real file and select the task matching the training run:

```bash
uv run --no-sync python scripts/play.py SDog-SuperMimic-Flat \
  --checkpoint-file '<run dir>/model_1000.pt' --num-envs 1
```

The viewer picks a native MuJoCo window or the Viser browser UI automatically; force one with `--viewer native` or `--viewer viser`. Add `--video True` to save a recording under `videos/play/` in the run directory.

Without a checkpoint, `--agent zero --num-envs 1` opens the environment with zero actions. SuperMimic playback requires the `task_config.json` saved next to the checkpoint. Append `--help` to any train or play command for the full option list.

## 📊 Baseline comparison (Go2 vs S-Dog)

Both robots were trained with the identical SuperMimic recipe: 4096 environments, seed 0, 20000 iterations, 204.8M environment steps in total, and identical rewards, command ranges, terrain and domain randomization. Only the robot asset and configuration differ.

| Run | Wall time | Linear velocity RMSE | Yaw rate RMSE | Mean terrain level |
| --- | --- | --- | --- | --- |
| S-Dog Flat | 50.8 min | 0.145 | 0.178 | – |
| Go2 Flat | 52.8 min | 0.145 | 0.140 | – |
| S-Dog Rough | 62.6 min | 0.297 | 0.263 | 3.41 |
| Go2 Rough | 79.0 min | 0.322 | 0.232 | 3.45 |

Per-level rough-terrain evaluation (64 environments × 1000 control steps, i.e. one full 20 s episode per level, random terrain family):

| Terrain level | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| S-Dog falls | 0 | 0 | 0 | 0 | 0 | 0 |
| S-Dog planar tracking MSE | 0.027 | 0.027 | 0.027 | 0.047 | 0.058 | 0.084 |
| Go2 falls | 0 | 0 | 1 | 0 | 0 | 0 |
| Go2 planar tracking MSE | 0.030 | 0.030 | 0.035 | 0.049 | 0.075 | 0.105 |

![Rough terrain training curves](docs/assets/compare_rough_curves.png)

![Per-level tracking error](docs/assets/compare_level_tracking.png)

Read this as *no regression*, not as a ranking: flat-ground linear tracking is identical, Go2 is slightly better on yaw tracking and total reward, S-Dog is slightly better on every rough-terrain level. Differences are within single-seed noise, `reward` mixes robot-dependent quantities (torque, mass, velocity distribution) and must not be compared across robots, and the Go2 rough run shared the GPU with the Go2 flat run for part of its wall time.

## Project structure

```text
src/tasks/   # task environments, rewards and curricula
src/config/  # robot and task configuration
src/assets/  # robot models and scene resources
agents/      # SuperMimic algorithm
scripts/     # training and playback entry points
tools/       # environment setup and checks
docs/        # installation and task documentation
```

## Docs and license

- [Algorithm notes](agents/README.md): components, interfaces and provenance.
- [S-Dog configuration](src/config/sdog/): robot, control and task parameters.
- [Go2 configuration](src/config/go2/): robot, control and task parameters.

This project is released under the [MIT License](LICENSE); the copyright notice of the upstream project is preserved. Algorithms and robot assets follow the license and provenance notes shipped with each directory.
