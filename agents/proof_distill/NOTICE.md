# Copyright (c) 2026-2027 zh

# PROOF 深度视觉学生来源

本目录由本项目维护，直接移植 `kkmjj0721/quadruped_supermimic` 的 `parkour` 分支深度蒸馏实现，并把学生模型 ID 改为 `sdog_proof_depth_student_v1`。网络结构、2B 镜像、确定性 RSSM、异方差方差头、迟滞门与在线 DAgger 超参保持上游版本；机器人相关的教师接口、观察维度与检查点格式由本项目提供。

| 来源 | 固定版本与位置 | 采用内容及差异 |
|---|---|---|
| 上游深度蒸馏 | [quadruped_supermimic@82918a4](https://github.com/kkmjj0721/quadruped_supermimic/tree/82918a4a681cd3853f3efd7084f95f78567ed5bf)，`agents/proof_distill/` | `ProofEquivariantRssmStudent`、`DepthCNN`、`DeterministicRSSMMemory`、`hysteresis_gate`、`ProofDistiller`、`DistillRolloutStorage`、`teacher_targets`、Muon+AdamW 分组与 ONNX 导出；仅改学生 model ID 与教师接口注释。 |
| proof-loco | [proof-loco@2cc6875](https://github.com/syw-robotics/proof-loco/tree/2cc6875)，`proof_rl/models/proof_gate_student_{gru,rssm}_model.py`、`proof_rl/modules/rssm_memory.py` | 上游声明的算法来源；本项目未直接加载其权重。 |
| z_rl | [z_rl@c91193a](https://github.com/syw-robotics/z_rl/tree/c91193a)，`z_rl/modules/{cnn,rssm}.py`、`z_rl/algorithms/distillation.py`、`z_rl/utils/opt.py` | 上游声明的 CNN／RSSM／蒸馏与优化器来源。 |

## S-Dog 适配

- 学生从本项目 `checkpoint_actor` 装配的 `supermimic_proof_teacher_v5` 教师继承 normalizer／prop_encoder／actor；教师 `prop_latent_dim=64`、`height_latent_dim=64`，因此 RSSM 输出也是 64 维，不是上游默认配置的 32 维。
- 教师接口新增 `action_and_velocity`，`forward` 委托同一实现，TorchScript 前向数值不变。
- 教师观测为 10 帧 45 维、高程 162 点、动作 12 维；学生不读取教师特权状态或高程，只用本体历史与两帧 23×44 深度。
- 训练、播放、评估与导出中的机器人配置、相机外参和地形由 `src/config/sdog/sdog_distill_config.py` 与 S-Dog 任务包提供。

## 许可

上游仓库为 MIT 许可，原文保留在 [LICENSE_upstream](LICENSE_upstream)。PROOF 与 Z_RL 的 BSD 许可见 `agents/supermimic/LICENSE_proof` 与 `agents/supermimic/LICENSE_z_rl`。
