# 🐾 Quadruped Lab

[English](README.md) | 简体中文

基于 **MjLab** 的四足机器人运动控制项目，支持 **S-Dog V2.01** 与 **Unitree Go2** 的平地、粗糙地形与 Parkour 速度跟踪、策略训练、可视化播放和策略导出。

> **上游声明。** 本仓库派生自 [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic)（MIT 许可）。Go2 任务、SuperMimic 算法实现与原始文档来自上游；本仓库在上游基础上新增 S-Dog 机器人资产、配置与任务包。

两个机器人共用 PROOF 高程图教师配方：10 帧 45 维本体观测、当前 162 点高程图、PROOF 奖励／终止集合与 SuperMimic 可微世界模型。Parkour 为从 Rough 检查点热启动的二阶段任务。各自拥有独立的资产、配置与任务包：

- S-Dog：`src/assets/robots/sdog/`、`src/config/sdog/`、`src/tasks/locomotion/sdog_supermimic/`
- Go2：`src/assets/robots/go2/`、`src/config/go2/`、`src/tasks/locomotion/go2_supermimic/`

## 🎬 效果演示

以下为高程教师升级前的 S-Dog 盲策略旧基线，原始 1280×720 视频压缩为 GIF：

平地盲速度跟踪：

![S-Dog 平地盲速度跟踪](docs/assets/sdog_flat_demo.gif)

粗糙地形（`box_random_grid`，2 级）：

![S-Dog 粗糙地形](docs/assets/sdog_rough_demo.gif)

### 深度学生越障

蒸馏后的 S-Dog 学生只使用 10 帧 45 维本体历史与两帧 20Hz 深度（48×27，裁剪为 23×44）；高程图只在训练时由冻结教师使用。以下为 7k 步检查点在 L9 的成功片段，右上角是实时深度输入，每条视频前后各保留约两秒。

| 高墙 | 轮胎阵 |
|:---:|:---:|
| <img src="docs/assets/sdog_distill_wall.gif" width="360"> | <img src="docs/assets/sdog_distill_tires.gif" width="360"> |
| **梅花桩** | **单木桥** |
| <img src="docs/assets/sdog_distill_stepping.gif" width="360"> | <img src="docs/assets/sdog_distill_plank.gif" width="360"> |

```bash
# 用冻结的高程教师训练深度学生
uv run --no-sync python scripts/train.py SDog-Proof-Distill-Robocon2027 \
  --teacher-checkpoint '<教师实验目录>/model_20000.pt' \
  --device cuda:0 --num-envs 4096 --max-iterations 20000

# 播放学生检查点
uv run --no-sync python scripts/play.py SDog-Proof-Distill-Robocon2027 \
  --checkpoint-file '<学生实验目录>/student_7000.pt' --num-envs 1

# 重新录制带实时深度图的分障碍片段
uv run --no-sync python scripts/record_distill_obstacles.py \
  --checkpoint '<学生实验目录>/student_7000.pt' \
  --output-dir logs/videos/distill_obstacles --device cuda:0
```

学生网络、蒸馏损失与导出接口见 [agents/proof_distill/NOTICE.md](agents/proof_distill/NOTICE.md)。

## 🤖 机器人与任务

| 机器人 | 平地 | 粗糙地形 | Parkour |
| --- | --- | --- | --- |
| S-Dog V2.01 | `SDog-SuperMimic-Flat` | `SDog-SuperMimic-Rough` | `SDog-SuperMimic-Parkour` |
| S-Dog V2.01（旧版盲策略） | `SDog-SuperMimic-Flat-Blind` | `SDog-SuperMimic-Rough-Blind` | – |
| Unitree Go2 | `Unitree-Go2-SuperMimic-Flat` | `Unitree-Go2-SuperMimic-Rough` | `Unitree-Go2-SuperMimic-Parkour` |

`-Blind` 任务是原来的 `moe_history` 盲策略：47×5 本体观测、无高程图、旧 `supermimic_moe_velocity_v1` 检查点。它们作为显式可选任务保留；上表的高程图任务仍是默认路线。

ROBOCON2027 深度蒸馏任务注册为 `SDog-Proof-Distill-Robocon2027`：保持高程图教师冻结，只训练深度学生。

## 🚀 快速开始

环境要求：Linux x86_64、Python 3.11；GPU 训练使用兼容 CUDA 13.0 的 NVIDIA 驱动。以下命令均在仓库根目录执行。

```bash
bash setup.sh --torch-backend cu130
export PATH="$HOME/.local/bin:$PATH"
uv run --no-sync python -B tools/check_install.py --device cuda
```

安装脚本会准备 uv、Python 和项目虚拟环境。CPU 安装与更多选项见 [安装指南](docs/setup.md)；日常运行保留 `--no-sync`，沿用已安装的后端。

## 🧠 训练

```bash
# S-Dog 粗糙地形高程教师
uv run --no-sync python scripts/train.py SDog-SuperMimic-Rough \
  --device cuda:0 --num-envs 4096 --max-iterations 10000

# S-Dog Parkour：从 Rough 检查点热启动，再训练二阶段
uv run --no-sync python scripts/train.py SDog-SuperMimic-Parkour \
  --resume '<Rough 实验目录>/model_10000.pt' \
  --device cuda:0 --num-envs 4096 --max-iterations 10000

# 可选：旧版盲策略任务
uv run --no-sync python scripts/train.py SDog-SuperMimic-Rough-Blind \
  --device cuda:0 --num-envs 4096 --max-iterations 20000
```

`--resume` 默认加载参数并从第 1 轮开始；同阶段续训使用 `--continue-run True`。Parkour 是独立阶段，跨 Rough→Parkour 不要使用 `--continue-run True`。环境数与训练轮数按资源和实验目标调整；SuperMimic 至少使用 2 个并行环境。

默认产物目录：

- **S-Dog Rough / Flat**：`logs/supermimic/sdog_supermimic/<运行标识>/`
- **S-Dog Parkour**：`logs/supermimic/sdog_supermimic/parkour/<运行标识>/`
- **Go2**：`logs/supermimic/go2_supermimic/<运行标识>/`

## 🎮 策略播放

将检查点路径替换为实际文件，并选择与训练一致的任务：

```bash
uv run --no-sync python scripts/play.py SDog-SuperMimic-Rough \
  --checkpoint-file '<实验目录>/model_10000.pt' --num-envs 1
uv run --no-sync python scripts/play.py SDog-SuperMimic-Parkour \
  --checkpoint-file '<Parkour 实验目录>/model_10000.pt' --num-envs 20
```

查看器默认自动选择 MuJoCo 窗口或 Viser 浏览器界面，也可通过 `--viewer native` / `--viewer viser` 指定。添加 `--video True` 可将录像保存到实验目录的 `videos/play/`。

没有检查点时，可用 `--agent zero --num-envs 1` 查看环境。SuperMimic 播放需要保留检查点同目录的 `task_config.json`。完整参数可在训练或播放命令后添加 `--help` 查看。

## 📊 S-Dog 高程教师训练结果

两次训练均为 4096 环境、seed 0、10000 轮（各新增 102.4M 训练转移）。Parkour 从 Rough `model_10000.pt` 热启动；其指标覆盖 10 行地形，不能与 6 行的 Rough 课程直接比较。

| Run | 墙钟 | 线速度 RMSE | 偏航 RMSE | 平均地形级 | 回合失败比例 |
| --- | --- | --- | --- | --- | --- |
| S-Dog Rough | 32.3 min | 0.299 | 0.279 | 3.44 / 5 | 1.6% |
| S-Dog Parkour | 48.9 min | 0.654 | 0.441 | 2.52 / 9 | 22.7% |

Parkour 末检查点各族平均等级：

| 地形族 | 等级 | 地形族 | 等级 |
| --- | --- | --- | --- |
| stairs_30 | 5.03 | stairs_30_inv | 4.13 |
| slope | 5.01 | slope_inv | 4.29 |
| stairs_30_straight | 5.35 | stairs_30_inv_straight | 5.97 |
| hurdle | 4.44 | gap | 0.00 |
| climb | 1.23 | stairs_inv_high_straight | 2.02 |

一阶段 Rough 策略能够跟踪速度并通过 6 行粗糙地形课程；二阶段 Parkour 策略在 10k 轮预算内学会了台阶与斜坡，但尚未解决 `gap`/`climb` 等特殊地形族，22.7% 的回合失败比例主要来自这些地形。以上为单种子训练结果，不构成论文复现或真机部署结论。

## 项目结构

```text
src/tasks/   # 任务环境、奖励与课程
src/config/  # 机器人与任务配置
src/assets/  # 机器人模型与场景资源
agents/      # SuperMimic 教师与 PROOF 深度蒸馏
scripts/     # 训练与播放入口
tools/       # 训练环境安装、检查与离线 Parkour 地形构建
docs/        # 安装与任务用法
```

## 文档与许可

- [算法说明](agents/README.md)：算法组件、接口与来源。
- [深度蒸馏来源](agents/proof_distill/NOTICE.md)：学生网络、损失与上游来源。
- [S-Dog 配置](src/config/sdog/)：机器人、控制与任务参数。
- [S-Dog 任务来源](src/tasks/locomotion/sdog_supermimic/NOTICE.md)：PROOF/Parkour 适配与机器人差异。
- [Go2 配置](src/config/go2/)：机器人、控制与任务参数。
- [Parkour 任务来源](src/tasks/locomotion/go2_supermimic/NOTICE.md)：上游地形与奖励来源。

项目采用 MIT 许可，并保留上游项目的版权声明；引入的算法与机器人资产遵循各自目录中的许可及来源说明。
