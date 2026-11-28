# 🐾 Quadruped Lab

[English](README.md) | 简体中文

基于 **MjLab** 的四足机器人运动控制项目，支持 **S-Dog V2.01** 与 **Unitree Go2** 的平地与粗糙地形速度跟踪、策略训练、可视化播放和策略导出。

> **上游声明。** 本仓库派生自 [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic)（MIT 许可）。Go2 任务、SuperMimic 算法实现与原始文档来自上游；本仓库在上游基础上新增 S-Dog 机器人资产、配置与任务包，并保持 Go2 原样作为回归对照。

两个机器人共用同一套 SuperMimic 盲速度跟踪配方（混合专家历史编码器 + 可微世界模型），各自拥有独立的资产、配置与任务包：

- S-Dog：`src/assets/robots/sdog/`、`src/config/sdog/`、`src/tasks/locomotion/sdog_supermimic/`
- Go2：`src/assets/robots/go2/`、`src/config/go2/`、`src/tasks/locomotion/go2_supermimic/`

## 🎬 效果演示

S-Dog `model_20000.pt` 闭环播放，命令依次为站立、前进、前进加转向（原始 1280×720 视频，此处为压缩 GIF）：

平地盲速度跟踪：

![S-Dog 平地盲速度跟踪](docs/assets/sdog_flat_demo.gif)

粗糙地形（`box_random_grid`，2 级）：

![S-Dog 粗糙地形](docs/assets/sdog_rough_demo.gif)

## 🤖 机器人与任务

| 机器人 | 平地任务 | 粗糙地形任务 |
| --- | --- | --- |
| S-Dog V2.01 | `SDog-SuperMimic-Flat` | `SDog-SuperMimic-Rough` |
| Unitree Go2 | `Unitree-Go2-SuperMimic-Flat` | `Unitree-Go2-SuperMimic-Rough` |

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
# S-Dog：平地盲速度跟踪
uv run --no-sync python scripts/train.py SDog-SuperMimic-Flat \
  --device cuda:0 --num-envs 2048

# Go2：平地盲速度跟踪
uv run --no-sync python scripts/train.py Unitree-Go2-SuperMimic-Flat \
  --device cuda:0 --num-envs 64 --max-iterations 1000
```

粗糙地形使用表中对应的 `Rough` 任务。环境数与训练轮数按资源和实验目标调整；SuperMimic 至少使用 2 个并行环境。

默认产物目录：

- **S-Dog**：`logs/supermimic/sdog_supermimic/<运行标识>/`
- **Go2**：`logs/supermimic/go2_supermimic/<运行标识>/`

## 🎮 策略播放

将检查点路径替换为实际文件，并选择与训练一致的任务：

```bash
uv run --no-sync python scripts/play.py SDog-SuperMimic-Flat \
  --checkpoint-file '<实验目录>/model_1000.pt' --num-envs 1
```

查看器默认自动选择 MuJoCo 窗口或 Viser 浏览器界面，也可通过 `--viewer native` / `--viewer viser` 指定。添加 `--video True` 可将录像保存到实验目录的 `videos/play/`。

没有检查点时，可用 `--agent zero --num-envs 1` 查看环境。SuperMimic 播放需要保留检查点同目录的 `task_config.json`。完整参数可在训练或播放命令后添加 `--help` 查看。

## 📊 基线对比（Go2 vs S-Dog）

两者使用完全相同的 SuperMimic 配方：4096 环境、seed 0、20000 轮、共 204.8M 环境步，奖励、命令范围、地形与域随机化一致，仅机器人资产与配置不同。

| Run | 墙钟 | 线速度 RMSE | 偏航 RMSE | 平均地形级 |
| --- | --- | --- | --- | --- |
| S-Dog Flat | 50.8 min | 0.145 | 0.178 | – |
| Go2 Flat | 52.8 min | 0.145 | 0.140 | – |
| S-Dog Rough | 62.6 min | 0.297 | 0.263 | 3.41 |
| Go2 Rough | 79.0 min | 0.322 | 0.232 | 3.45 |

粗糙地形逐级评测（每级 64 环境 × 1000 控制步，即一个完整 20 s 回合，随机地形族）：

| 地形等级 | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| S-Dog 跌倒 | 0 | 0 | 0 | 0 | 0 | 0 |
| S-Dog 平面跟踪 MSE | 0.027 | 0.027 | 0.027 | 0.047 | 0.058 | 0.084 |
| Go2 跌倒 | 0 | 0 | 1 | 0 | 0 | 0 |
| Go2 平面跟踪 MSE | 0.030 | 0.030 | 0.035 | 0.049 | 0.075 | 0.105 |

![粗糙地形训练曲线](docs/assets/compare_rough_curves.png)

![逐级跟踪误差](docs/assets/compare_level_tracking.png)

结论应当读作“没有退化”，而不是排名：平地线速度跟踪相同，Go2 偏航跟踪与总奖励略好，S-Dog 在 0–5 级粗糙地形的跟踪误差都略低。差异处于单种子噪声量级；`reward` 混入机器人相关量纲（力矩、质量、速度分布），不能跨机器人直接比较；且 Go2 粗糙地形 run 的墙钟与 Go2 平地 run 存在部分 GPU 资源重叠。

## 项目结构

```text
src/tasks/   # 任务环境、奖励与课程
src/config/  # 机器人与任务配置
src/assets/  # 机器人模型与场景资源
agents/      # SuperMimic 算法
scripts/     # 训练与播放入口
tools/       # 训练环境安装与检查
docs/        # 安装与任务用法
```

## 文档与许可

- [算法说明](agents/README.md)：算法组件、接口与来源。
- [S-Dog 配置](src/config/sdog/)：机器人、控制与任务参数。
- [Go2 配置](src/config/go2/)：机器人、控制与任务参数。

项目采用 [MIT 许可](LICENSE)，并保留上游项目的版权声明；引入的算法与机器人资产遵循各自目录中的许可及来源说明。
