# 🐾 Quadruped Lab

English | [简体中文](README_zh.md)

A **MjLab**-based quadruped locomotion project supporting **S-Dog V2.01** and **Unitree Go2**: velocity tracking on flat, rough and parkour terrain, policy training, visual playback and policy export.

> **Upstream.** This repository is derived from [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic) (MIT License). The Go2 task, the SuperMimic implementation and the original documentation come from upstream; this fork adds the S-Dog robot asset, configuration and task package.

Both robots use the PROOF heightmap-teacher recipe: 10 frames of 45-D proprioception, a current 162-point heightmap, the PROOF reward/termination set and the SuperMimic differentiable world model. Parkour is a second stage warm-started from a rough-terrain checkpoint. Each robot has its own asset, configuration and task package:

- S-Dog: `src/assets/robots/sdog/`, `src/config/sdog/`, `src/tasks/locomotion/sdog_supermimic/`
- Go2: `src/assets/robots/go2/`, `src/config/go2/`, `src/tasks/locomotion/go2_supermimic/`

## 🎬 Demo

Legacy S-Dog blind-baseline playback (before the heightmap teacher upgrade), rendered at 1280×720 and downscaled to GIF:

Flat-ground blind velocity tracking:

![S-Dog flat blind velocity tracking](docs/assets/sdog_flat_demo.gif)

Rough terrain (`box_random_grid`, difficulty level 2):

![S-Dog rough terrain](docs/assets/sdog_rough_demo.gif)

### Depth-only obstacle traversal

The distilled S-Dog student uses only 10 frames of 45-D proprioceptive history and two 20 Hz depth frames (48×27, cropped to 23×44). The heightmap is used by the frozen teacher during training only. These are selected successful L9 runs from the 7k-step checkpoint; the top-right inset is the live depth input, and each clip has about two seconds before and after the pass.

| Wall | Tires |
|:---:|:---:|
| <img src="docs/assets/sdog_distill_wall.gif" width="360"> | <img src="docs/assets/sdog_distill_tires.gif" width="360"> |
| **Stepping** | **Plank** |
| <img src="docs/assets/sdog_distill_stepping.gif" width="360"> | <img src="docs/assets/sdog_distill_plank.gif" width="360"> |

```bash
# Train the depth student with the frozen heightmap teacher
uv run --no-sync python scripts/train.py SDog-Proof-Distill-Robocon2027 \
  --teacher-checkpoint '<teacher run>/model_20000.pt' \
  --device cuda:0 --num-envs 4096 --max-iterations 20000

# Play a student checkpoint
uv run --no-sync python scripts/play.py SDog-Proof-Distill-Robocon2027 \
  --checkpoint-file '<student run>/student_7000.pt' --num-envs 1

# Re-record per-obstacle clips with the live depth inset
uv run --no-sync python scripts/record_distill_obstacles.py \
  --checkpoint '<student run>/student_7000.pt' \
  --output-dir logs/videos/distill_obstacles --device cuda:0
```

The student network, distillation losses and export interfaces are described in [agents/proof_distill/NOTICE.md](agents/proof_distill/NOTICE.md).

## 🤖 Robots and tasks

| Robot | Flat | Rough | Parkour |
| --- | --- | --- | --- |
| S-Dog V2.01 | `SDog-SuperMimic-Flat` | `SDog-SuperMimic-Rough` | `SDog-SuperMimic-Parkour` |
| S-Dog V2.01 (legacy blind) | `SDog-SuperMimic-Flat-Blind` | `SDog-SuperMimic-Rough-Blind` | – |
| Unitree Go2 | `Unitree-Go2-SuperMimic-Flat` | `Unitree-Go2-SuperMimic-Rough` | `Unitree-Go2-SuperMimic-Parkour` |

The `-Blind` tasks are the previous `moe_history` pipeline: 47×5 proprioception, no heightmap, old `supermimic_moe_velocity_v1` checkpoints. They are kept as explicit optional tasks; the heightmap tasks above remain the default.

Depth distillation on the ROBOCON2027 course is registered as `SDog-Proof-Distill-Robocon2027`; it keeps the heightmap teacher frozen and trains a depth-only student.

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
# S-Dog rough-terrain heightmap teacher
uv run --no-sync python scripts/train.py SDog-SuperMimic-Rough \
  --device cuda:0 --num-envs 4096 --max-iterations 10000

# S-Dog Parkour: warm start from the rough checkpoint, then train the second stage
uv run --no-sync python scripts/train.py SDog-SuperMimic-Parkour \
  --resume '<rough run>/model_10000.pt' \
  --device cuda:0 --num-envs 4096 --max-iterations 10000

# Optional legacy blind tasks (old moe_history pipeline)
uv run --no-sync python scripts/train.py SDog-SuperMimic-Rough-Blind \
  --device cuda:0 --num-envs 4096 --max-iterations 20000
```

`--resume` loads model parameters and starts from iteration 1 by default; `--continue-run True` continues the iteration counter within the same stage. Parkour is a separate stage: do not use `--continue-run True` across Rough→Parkour. Environment count and iteration budget follow your hardware and experiment target; SuperMimic needs at least two parallel environments.

Default artifact directories:

- **S-Dog Rough / Flat**: `logs/supermimic/sdog_supermimic/<run id>/`
- **S-Dog Parkour**: `logs/supermimic/sdog_supermimic/parkour/<run id>/`
- **Go2**: `logs/supermimic/go2_supermimic/<run id>/`

## 🎮 Playback

Replace the checkpoint path with a real file and select the task matching the training run:

```bash
uv run --no-sync python scripts/play.py SDog-SuperMimic-Rough \
  --checkpoint-file '<run dir>/model_10000.pt' --num-envs 1
uv run --no-sync python scripts/play.py SDog-SuperMimic-Parkour \
  --checkpoint-file '<parkour run dir>/model_10000.pt' --num-envs 20
```

The viewer picks a native MuJoCo window or the Viser browser UI automatically; force one with `--viewer native` or `--viewer viser`. Add `--video True` to save a recording under `videos/play/` in the run directory.

Without a checkpoint, `--agent zero --num-envs 1` opens the environment with zero actions. SuperMimic playback requires the `task_config.json` saved next to the checkpoint. Append `--help` to any train or play command for the full option list.

## 📊 S-Dog heightmap teacher runs

Both runs use 4096 environments, seed 0, and 10000 iterations (102.4M new training transitions each). Parkour is warm-started from the Rough `model_10000.pt`; its metrics cover 10 terrain rows and are not comparable with the 6-row Rough curriculum.

| Run | Wall time | Linear velocity RMSE | Yaw rate RMSE | Mean terrain level | Episode failure fraction |
| --- | --- | --- | --- | --- | --- |
| S-Dog Rough | 32.3 min | 0.299 | 0.279 | 3.44 / 5 | 1.6% |
| S-Dog Parkour | 48.9 min | 0.654 | 0.441 | 2.52 / 9 | 22.7% |

Parkour per-family mean levels at the final checkpoint:

| Family | level | Family | level |
| --- | --- | --- | --- |
| stairs_30 | 5.03 | stairs_30_inv | 4.13 |
| slope | 5.01 | slope_inv | 4.29 |
| stairs_30_straight | 5.35 | stairs_30_inv_straight | 5.97 |
| hurdle | 4.44 | gap | 0.00 |
| climb | 1.23 | stairs_inv_high_straight | 2.02 |

The first-stage Rough policy tracks velocity and traverses the 6-row rough curriculum. The second-stage Parkour policy learns stairs/slopes but does not yet solve the `gap`/`climb` special families within the 10k-iteration budget; the 22.7% failure fraction reflects those episodes. These are single-seed training results, not a paper reproduction or a hardware deployment claim.

## Project structure

```text
src/tasks/   # task environments, rewards and curricula
src/config/  # robot and task configuration
src/assets/  # robot models and scene resources
agents/      # SuperMimic teacher and PROOF depth distillation
scripts/     # training and playback entry points
tools/       # environment setup, checks and offline parkour terrain builder
docs/        # installation and task documentation
```

## Docs and license

- [Algorithm notes](agents/README.md): components, interfaces and provenance.
- [Depth distillation provenance](agents/proof_distill/NOTICE.md): student network, losses and upstream source.
- [S-Dog configuration](src/config/sdog/): robot, control and task parameters.
- [S-Dog task provenance](src/tasks/locomotion/sdog_supermimic/NOTICE.md): PROOF/Parkour adaptation and robot differences.
- [Go2 configuration](src/config/go2/): robot, control and task parameters.
- [Parkour task provenance](src/tasks/locomotion/go2_supermimic/NOTICE.md): upstream terrain and reward sources.

The project uses the MIT license and keeps upstream notices; imported algorithm and robot assets follow the licenses in their own directories.
