<!-- Copyright (c) 2026-2027 zh -->

# S-Dog PROOF 教师任务来源

本任务包为 S-Dog V2.01 的 PROOF 高程图教师实现，包含十帧本体观测、当前高程、Parkour 课程与二阶段地形。教师网络与普通地形奖励遵循 PROOF 论文结构，机器人资产、PD、动作尺度与足端碰撞按 S-Dog 适配。

| 本项目位置 | 结构基准 | 对齐内容及 S-Dog 适配 |
|---|---|---|
| `mdp/reference_task.py`、`state_spec.py` | PROOF 教师接口 | 10帧45维本体、当前162点高程、80维特权状态＋高程162＋main式任务记忆43，总285；关节顺序 FL/FR/RL/RR × hip/thigh/calf 与 S-Dog 资产一致。 |
| `mdp/reference_kinematics.py` | PROOF 运动学与 BlinkMimic `d264658` | S-Dog 每足是独立焊接刚体，按完整刚体树递推，并新增 `foot_yaw`、`foot_volume_points`；不假设 Go2 的13刚体结构。 |
| `mdp/reference_rewards.py`、配置 | PROOF 奖励 | 普通地形23项、Parkour 23项权重沿用参考；力矩软限幅的 `torque_limit_nominal` 按 RS02 峰值改为 17 N·m，其余阈值保持参考值。 |
| `mdp/terrains.py` | 原 Ri-5036 HIM 地形与 PROOF 地形配置 | 保留原有地形并追加正反金字塔斜坡；S-Dog 高程扫描采用参考的 9×18、1.7×0.8 m、0.1 m。 |
| `mdp/parkour.py`、`parkour_terrains.py` | PROOF Parkour 地形 | 读取 `src/assets/terrains/proof_parkour_17.npz` 中 `presets.py` 声明的地形族（二十列，含实底梅花桩）；离线几何与许可位于 `tools/parkour_terrain/`。 |
| `sdog_supermimic_env_cfg.py` | PROOF 环境接口 | 传感器、执行器、初始位姿换为 S-Dog；小腿碰撞每腿1个几何体，任务按腿聚合并兼容参考的每腿2个。 |
| `rl/*` | PROOF 训练接口 | 训练/播放/检查点接口保持一致；检查点任务键为 `sdog_task`，日志目录为 `sdog_supermimic`。 |
| `mdp/depth_camera.py`、`mdp/depth_noise.py` | [quadruped_supermimic@82918a4](https://github.com/kkmjj0721/quadruped_supermimic/tree/82918a4a681cd3853f3efd7084f95f78567ed5bf) | 静态地形 Warp 光追、20 Hz 延迟历史、深度裁剪／模糊／伪影／侧边盲带与 OOD 破坏；相机外参改为 S-Dog 已标定值 `(0.25, 0, 0.06)`、30°。 |
| `rl/distill_*` | 同上 | 在线 DAgger 蒸馏适配器、训练主循环、学生播放与 ONNX 导出；教师仍是本项目 v5 检查点，不加载上游 Go2 权重。 |

S-Dog 资产、PD、动作尺度、默认站姿与自碰撞设置沿用本项目原有 S-Dog 接入（见 `src/assets/robots/sdog/REFERENCE_NOTICE.md`）。参考实现为 IsaacLab3／PhysX，本项目为 MjLab1.6／MuJoCo；不将代码对拍或短时训练当作作者性能复现或真机验证。

## 机器人差异

- 自碰撞关闭：碰撞几何 `conaffinity=2`，只与地形碰撞。
- 每条小腿仅一个碰撞几何体；非期望接触按腿净力聚合。
- 默认站姿：base z=0.27 m，髋 ±0.1，大腿 FL/RL=-0.9、FR/RR=+0.9，小腿 FL/RL=+1.8、FR/RR=-1.8。
- 力矩软限幅名义值 17 N·m；base 质量随机化 ±1.0 kg。

## 许可

算法、加速与第三方许可见 [算法来源说明](../../../../agents/supermimic/NOTICE.md)；MjLab 手动重置适配的 Apache-2.0 副本见 `rl/LICENSE_mjlab`，BlinkMimic 运动学许可见 `mdp/LICENSE_blinkmimic`。Parkour 离线地形构建器自带 `tools/parkour_terrain/LICENSE_LocoLab`。
