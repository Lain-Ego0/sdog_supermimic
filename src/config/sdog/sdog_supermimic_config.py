# Copyright (c) 2026-2027 zh
"""内容：声明S-Dog的PROOF官方教师结构、普通地形奖励及SuperMimic训练配方。"""

from dataclasses import dataclass
import math

from agents.supermimic.config import SuperMimicConfig
from src.config.base.base_config import BaseConfig


class SdogCfg(BaseConfig):
    """PROOF普通地形教师与当前S-Dog V2.01仿真设置。"""

    algorithm = "proof_teacher"

    @dataclass
    class algo(SuperMimicConfig):
        """本机器人的实际训练配方；驱动策略参数在runner.driver中维护。"""

        # ---------- 采集与回放 ----------
        replay_capacity: int = 1000
        collect_steps: float = 2.5  # 每轮平均真实控制步，2／3步交替。

        # ---------- 世界模型与想象 ----------
        wm_hidden: tuple[int, ...] = (1024, 1024, 1024)
        wm_window: int = 8
        wm_batch: int = 2048
        wm_updates: int = 5
        imag_batch: int = 2048
        horizon: int = 32
        gamma: float = 0.99
        lam: float = 0.95

        # ---------- 策略与价值网络 ----------
        actor_hidden: tuple[int, ...] = (512, 256, 128)
        critic_hidden: tuple[int, ...] = (512, 256, 128)
        prop_encoder_hidden: tuple[int, ...] = (256, 128)
        height_encoder_hidden: tuple[int, ...] = (128,)
        prop_latent_dim: int = 64  # 前三维直接监督当前机身线速度。
        height_latent_dim: int = 64
        velocity_loss_coef: float = 1.0  # 真实同一时刻机身线速度的MSE监督权重。

        # ---------- 优化与排期 ----------
        learning_rate: float = 4e-4
        actor_lr_scale: float = 4.0
        actor_optimizer: str = "muon_adam"
        wm_optimizer: str = "muon_adam"
        muon_weight_decay: float = 0.1
        warmup_iterations: int = 0
        critic_warmup_iterations: int = 500
        actor_ramp_iterations: int = 1000
        lr_decay_iterations: int = 30000
        lr_final_frac: float = 0.03
        critic_epochs: int = 5
        critic_minibatches: int = 4
        grad_clip: float = 1.0
        grad_clip_element: float = 0.1

        # ---------- 探索噪声 ----------
        action_noise: float = 0.3  # 采用本项目消融配方；标准差为动作缩放前单位，论文表A.5默认0.1。
        collect_det_frac: float = 0.25  # 各地形按比例分配无额外动作探索噪声的环境。

        # ---------- 编译与回滚 ----------
        compile_imagination: bool = True  # 编译想象单步、完整lambda-return与critic损失。
        compile_backend: str = "inductor"

    class env:
        """固定任务协议的维度、环境规模及回合预算。"""

        num_envs = 4096
        num_actions = 12
        scene_extent = 2.0
        seed = 0
        episode_length_s = 20.0
        num_obs_history = 10
        use_feet_height = True  # 世界模型输入追加四足净空。
        history_size = num_obs_history
        num_observations = 45
        num_obs = num_observations * num_obs_history
        num_privileged_obs = 285  # 官方特权80＋高程162＋main式奖励／命令记忆43。
        num_critic_obs = 285
        heightmap_dim = 162

    class teacher:
        """官方普通地形回合级高程latent遮蔽；平地家族保持未遮蔽。"""

        exteroceptive_dropout = 0.4

    class student:
        """PROOF depth student 的相机与预处理；默认关闭，不影响教师训练。"""

        enabled = False
        width = 48
        height = 27
        fovy = 58.0
        pos = (0.25, 0.0, 0.06)
        pitch_down_deg = 30.0
        depth_min = 0.1
        depth_max = 2.0
        crop = 2
        history = 2
        corrupt_prob = 0.5

    class sim:
        """平地和粗糙地形共用的仿真预算；物理步长以秒计。"""

        nconmax = None
        njmax = 300
        broadphase = "nxn"
        solver = "cg"
        timestep = 0.005
        iterations = 10
        ls_iterations = 20
        ccd_iterations = 50  # 凸碰撞迭代上限；EPA临时显存随该值线性增长。

    class reset:
        """回合重置的位姿与速度扰动；不改变真实课程分配的出生地块。"""

        base_offset = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.01, 0.05),
                           "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        }
        joint_offset = {"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)}
        joint_scale_range = (0.7, 1.3)

    class viewer:
        """S-Dog跟随相机；距离以米计，角度以度计。"""

        distance = 1.2
        elevation = -10.0
        azimuth = 90.0

    class noise:
        """只扰动新生成的本体帧，历史帧不重复加噪。"""

        add_noise = True
        noise_level = 1.0

        class noise_scales:
            """对称均匀噪声的半幅，单位与对应观测相同。"""

            base_ang_vel = 0.1  # 角速度均匀噪声半幅，单位rad/s。
            projected_gravity = 0.05
            joint_pos = 0.01  # rad。
            joint_vel = 1.5  # rad/s。

    class runner:
        """本机器人的训练目标、保存节奏与执行预算；命令行可显式覆盖。"""

        max_iterations = 20000
        save_interval = 10000
        log_interval = 1
        metric_interval = 10  # 设备端汇总展示指标，每10轮回读并写TensorBoard。
        imag_microbatch = 4096
        critic_microbatch = 32768
        wm_compile = True  # 编译完整八步监督及损失。
        fused_adam = True
        cuda_graph = True  # CUDA默认捕获模型、actor和critic更新；CPU使用原执行方式。
        detailed_timing = False  # 可显式开启图外采样／更新细分，原有阶段计时继续保留。
        timing_interval = 1  # 正整数；图准备及首次阶段强制采样，其余按此轮数间隔记录。
        replay_history_storage = "frames"  # 默认压缩带噪历史；full保留完整存储作显式对照。
        wm_bf16 = True  # 世界模型MLP默认使用CUDA BF16，监督与想象一致。
        actor_bf16 = True  # 策略编码器与动作MLP默认使用CUDA BF16，观测归一化保留FP32。
        critic_bf16 = True  # 价值MLP默认使用CUDA BF16，输出与返回递推仍为FP32。
        enable_control_updates = True
        standing_zero_noise = True  # 站立命令采集关闭额外动作噪声，保留固定无噪声组。

        class driver:
            """外部策略在真实采集中代替当前策略行动，只贡献数据而不参与更新。"""

            policy = ""
            expert_policy = ""
            # 与参考 driver_frac=0.25 一致；未设置 policy 时该占比不生效。
            frac = 0.25
            expert_frac = 0.0
            fade_iterations = (1_000_000_000, 1_000_000_000)

    class control:
        """RS02 电机峰值17 N·m、空载42.935 rad/s；刚度与阻尼沿用S-Dog现有Isaac Lab配置。"""

        stiffness = {"hip": 25.0, "thigh": 25.0, "calf": 25.0}
        damping = {"hip": 0.5, "thigh": 0.5, "calf": 0.5}
        effort_limit = {"hip": 17.0, "thigh": 17.0, "calf": 17.0}
        armature = {"hip": 0.01, "thigh": 0.01, "calf": 0.01}
        action_scales = {"hip": 0.25, "thigh": 0.5, "calf": 0.5}
        decimation = 4
        soft_joint_pos_limit_factor = 0.9
        delay_min_lag = 0
        delay_max_lag = 4
        delay_hold_prob = 0.5
        delay_update_period = 10

    class collision:
        foot_condim = 3
        body_condim = 1
        foot_priority = 1
        foot_friction = (1.0, 5e-3, 5e-4)  # 沿用 Go2 足端配方，源 S-Dog 名义值为 (1,1,5e-3)。
        solref = (0.01, 1.0)
        enable_self_collision = False  # S-Dog 源模型关闭自碰撞，只与地形碰撞。

    class init_state:
        pos = [0.0, 0.0, 0.27]  # 四足落地高度0.2634 m，留约7 mm沉降余量。
        # 髋轴按前后镜像布置（FL/FR与RL/RR反向），大腿与小腿轴左右镜像，角度取值与S-Dog现有Isaac Lab配置一致。
        default_joint = {
            **{f"{leg}_hip_joint": 0.1 if leg in ("FR", "RL") else -0.1 for leg in ("FL", "FR", "RL", "RR")},
            **{f"{leg}_thigh_joint": -0.9 if leg in ("FL", "RL") else 0.9 for leg in ("FL", "FR", "RL", "RR")},
            **{f"{leg}_calf_joint": 1.8 if leg in ("FL", "RL") else -1.8 for leg in ("FL", "FR", "RL", "RR")},
        }

    class terrain:
        """Ri-5036 HIM地形追加正反金字塔斜坡；难度采用原有行走表现课程。"""

        mode = "flat"
        asset_path = ""
        scale = 1.0  # Parkour 障碍尺寸缩放；1.0 为 PROOF/Go2 原始尺度。
        seed = None
        patch_size_m = (8.0, 8.0)
        core_rows = 6
        num_cols = 20  # 沿用参考配置；MjLab课程模式按十二种子地形实际生成十二列。
        # 逐族环境比例 ((族名, 权重), ...)；缺省按资产列数均分，仅障碍课程使用。
        family_proportions = ()
        outer_flat_width_m = 20.0
        max_init_level = 0
        curriculum = True
        warmup_iterations = 0  # Parkour 前若干轮只使用非特殊地形。
        use_pit_termination = True  # gap/stepping stones 掉坑终止与想象失败。
        use_terrace_termination = False  # 规则"≥1/2 足触地即失败"的障碍带触地终止。
        # 障碍带内膝/小腿触地判定高度（仅奖励项与训练指标使用）。
        knee_clearance_m = 0.05
        terrace_clearance_m = 0.03  # 足端相对地面高于该值才算离开地面。
        # 逐障碍判据表（入口、通行带、触地区、出口目标）；训练与评测共用。
        course_meta_path = ""
        # 规则"入口→出口"：到达出口目标即成功终止并给一次奖励。
        arrive_exit = False
        # 旧训练快照读取用；新代码只读逐族 meta 的 approach。
        approach_range = (0.3, 3.0)
        field_resolution_m = 0.02
        field_half_m = 6.5
        field_cache_dir = "logs/heightfields"
        scan_size_m = (1.7, 0.8)
        scan_resolution_m = 0.1
        scan_forward_offset_m = 0.6
        scan_height_offset_m = 0.25
        heightmap_mask = "none"  # "camera" 时把前视相机视锥外的高程点替换为平地先验。

    class domain_randomization:
        """按指定S-Dog参考的MjLab基类随机化，不加入外力push。"""

        enabled = True
        friction_range = (0.3, 1.5)
        spin_friction_range = (1e-4, 2e-2)
        roll_friction_range = (1e-5, 5e-3)
        encoder_bias_range = (-0.015, 0.015)
        com_range = {"x": (-0.025, 0.025), "y": (-0.025, 0.025), "z": (-0.03, 0.03)}
        parkour_enabled = False
        base_mass_range = (-1.0, 1.0)
        limb_mass_scale_range = (0.8, 1.2)
        pd_gain_range = (0.9, 1.1)
        joint_friction_range = (0.0, 0.2)
        joint_armature_range = (0.0, 0.01)
        joint_parameter_mode = "startup"
        push_enabled = False
        push_interval_s = 10.0
        push_velocity_range = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}

    class commands:
        """保留当前HIM采样与heading反馈，教师奖励评价body平移和body yaw。"""

        reference_steps_per_iteration = 1
        parkour = False  # 障碍课程命令模式（Parkour 与 ROBOCON2027 共用）。
        family_forward_speed = ()  # 逐族前向速度 ((族名, (下限, 上限)), ...)。
        # 逐族全向命令范围 ((族名, (vx_min, vx_max, vy_min, vy_max, wz_min, wz_max)), ...)。
        family_command_ranges = ()
        # 逐族仅正向环境比例 ((族名, 比例), ...)；缺省回退 rel_forward_envs。
        family_forward_fraction = ()
        initial_ranges = ((-1.0, 1.0), (-1.0, 1.0), (-2.0, 2.0))
        forward_ranges = ((0.7, 1.1), (0.0, 0.0), (-0.3, 0.3))
        forward_heading_range = (-0.4, 0.4)
        zero_velocity_threshold = 0.2
        stages = []
        zero_probability_start = 0.1
        zero_probability_end = 0.1
        zero_probability_iterations = 1
        resampling_time = (4.0, 12.0)
        heading_command = True
        heading_range = (-3.14, 3.14)
        heading_control_stiffness = 0.5
        rel_heading_envs = 1.0
        rel_standing_envs = 0.1
        rel_forward_envs = 0.20

    class reward:
        """PROOF普通地形配方追加main的倾斜、站立关节速度与滑移项，各项乘一次控制周期。"""

        tracking_linear_variance = 0.25
        tracking_angular_variance = 0.10
        straight_yaw_command_threshold = 0.05
        straight_yaw_huber_delta = 0.01
        fall_angle = 1.5
        fall_softness_deg = 5.0  # 保留SuperMimic已有的想象倾角软失败。
        base_contact_threshold = 5.0
        gap_pit_depth_m = 0.25
        gap_pit_softness_m = 0.05
        command_threshold = 0.1
        stand_still_command_threshold = 0.1  # main：命令平移模长加偏航绝对值不超过阈值时启用。
        foot_slip_command_threshold = 0.1  # main：命令平移模长加偏航绝对值超过阈值时启用。
        contact_force_threshold = 1.0
        stumble_ratio = 4.0
        torque_limit_nominal = 17.0  # RS02 峰值力矩；软／硬阈值由参考系数换算。
        torque_soft_factor = 0.8
        torque_hard_factor = 0.95
        torque_over_soft_scale = 50.0
        torque_over_hard_scale = 25.0
        torque_clip = 50.0  # 来源奖励明确对限幅前PD力矩设置此上限。
        base_height_target_m = 0.2634  # 名义站姿机身高度（init_state.pos.z）。
        feet_air_time_threshold = 0.5
        contact_time_variance_clip = 0.5

        class scales:
            track_lin_vel_xy_exp = 1.5
            track_ang_vel_z_exp = 1.0
            lin_vel_z_l2 = -1.0
            ang_vel_xy_l2 = -0.05
            body_orientation_l2 = -0.1
            stand_still = -2.0
            stand_still_joint_vel_l2 = -0.1
            foot_slip = -0.1
            joint_hip_deviation_l2 = -0.2
            joint_deviation_l2 = -2.5e-3
            joint_acc_l2 = -2.5e-7
            joint_torques_l2_soft_limit = -1e-4
            joint_power_l1 = -2e-5
            joint_velocity_l2 = -2e-4
            joint_power_variance = -2e-6
            joint_power_limit = -10.0
            joint_pos_limits = -10.0
            action_rate_l2 = -0.1
            action_smoothness_l2 = -0.01
            undesired_contacts = -1.0
            feet_air_time = 0.5
            feet_air_time_variance = -0.1
            feet_stumble = -1.0
            feet_slide = -2.5e-2
            is_alive = 1.0
            termination_penalty = -100.0
            straight_yaw_huber = -0.5
            base_height_l2 = 0.0
            course_success = 0.0
