# Copyright (c) 2026-2027 zh
"""
内容：
    在 ROBOCON2027 完整地图资产上按障碍分段评测策略：固定出生位姿与速度指令，
    统计越线、终止、横向越界、带内多足触地、绕桩踩桩与梅花桩逐块接触。

用法：
    python scripts/eval_field2027.py --checkpoint <teacher>/model_15000.pt \
        --output logs/experiments/robocon2027_field_teacher.json --num-envs 20
    python scripts/eval_field2027.py --checkpoint <teacher>/model_15000.pt --student logs/student/student.pt
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import time

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio.v2 as imageio

from record_common import overlay
from agents.proof_student.data import corrupt_depth, preprocess_depth
from agents.proof_student.model import DepthStudent
from src.tasks.locomotion.sdog_supermimic.mdp.course_rules import (
    BLOCK_XY_TOLERANCE, BLOCK_Z_HIGH, BLOCK_Z_LOW, FRAME_BASE_HALF_HEIGHT, GROUND_CLEARANCE_M,
)
from src.tasks.locomotion.sdog_supermimic.mdp.state_spec import FOOT_NAMES
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, load_playback_source
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter

FIELD_ASSET = "src/assets/terrains/robocon2027_field.npz"
GROUND_FOOT_Z = GROUND_CLEARANCE_M


@dataclass
class Segment:
    """单个障碍的出生位姿、阶段速度指令与判据区域（世界坐标）。"""

    name: str
    spawn: tuple[float, float]
    yaw: float
    phases: tuple[tuple[float, float, float, float], ...] = ()
    axis: int = 0
    direction: int = 1
    band: tuple[float, float] = (0.0, 0.0)
    cross: float | None = None  # 出口平面（沿通行轴的世界坐标）；None 时用 band 远端。
    lateral_band: tuple[float, float] | None = None  # 横向判据的沿轴区间；None 时用 band。
    center: float = 0.0
    half: float = 0.5
    ground_check: bool = True
    spawn_z: float = 0.0
    rect: tuple[float, float, float, float] | None = None
    blocks: tuple[tuple[float, float], ...] = ()
    block_size: float = 0.2
    block_top: float = 0.1
    beams: tuple[float, ...] = ()  # 限高框架梁的世界 x，进入判定带时必须从梁下通过。
    clearance: float = 0.29
    steps: tuple[tuple[float, float, float, float, float], ...] = ()  # 沟壑逐级台阶 (x0,x1,y0,y1,top)。
    pit_rects: tuple[tuple[float, float, float, float], ...] = ()  # 砖木坑内部允许触地的两块区域。
    speed_cap: float = 0.25
    wz_cap: float = 0.3
    waypoints: tuple[tuple[float, float], ...] = field(default_factory=tuple)
    posts: tuple[tuple[float, float], ...] = field(default_factory=tuple)
    discs: tuple[tuple[float, float], ...] = field(default_factory=tuple)


_STEPPING_BLOCKS = ((3.825, 2.2), (4.425, 2.2), (5.025, 2.2), (4.125, 1.8), (4.725, 1.8), (5.325, 1.8))

SEGMENTS = (
    # 高墙：表 2 只要求跃过或攀爬通过，允许跳越不接触墙顶。
    # 高墙：表 2 只要求跃过或攀爬通过，允许跳越不接触墙顶。出生在单木桥桥面东段，
    # 下桥后沿平地助跑至墙约 2.36 m。
    Segment("wall", (-1.20, 2.0), 0.0, ((6.0, 0.8, 0.0, 0.0),), band=(1.16, 1.24), cross=1.76,
            lateral_band=(0.16, 1.76), center=2.0, half=0.45, ground_check=False, spawn_z=0.10),
    # 单木桥即地图 platform_04：3000×400×100，西端 x=-3.5、东端 x=-0.5、桥面 y∈[1.8,2.2]。
    # 按路线走向从东端进、-x 穿过；桥面仅 0.4 m 宽，越过桥侧缘即判失败。
    Segment("plank", (0.55, 2.00), math.pi, ((14.0, 0.40, 0.0, 0.0),), band=(-3.50, -0.50), cross=-3.90,
            lateral_band=(-3.90, 0.50), center=2.0, half=0.20, direction=-1),
    # 地图框架西侧紧邻轮胎阵（助跑仅 1.26 m），东侧有 2.6 m 净空；评估用东侧进、-x 方向通过。
    Segment("frame", (2.60, -2.02), math.pi, ((7.0, 0.35, 0.0, 0.0),), band=(0.54, 1.46), cross=0.18,
            lateral_band=(0.16, 2.46), center=-2.02, half=0.45, ground_check=False, direction=-1,
            beams=(0.58, 1.00, 1.42), clearance=0.29),
    # 路线实际方向：从西侧进入（西侧紧邻轮胎阵，仅 1.06 m 助跑），+x 穿过两道梁。
    Segment("frame_w", (-0.60, -2.02), 0.0, ((7.0, 0.35, 0.0, 0.0),), band=(0.54, 1.46), cross=1.84,
            lateral_band=(-0.44, 1.86), center=-2.02, half=0.45, ground_check=False,
            beams=(0.58, 1.00, 1.42), clearance=0.29),
    Segment("tires", (-3.60, -2.0), 0.0, ((7.0, 0.50, 0.0, 0.0),), band=(-3.10, -0.90), cross=-0.40,
            lateral_band=(-4.10, -0.90), center=-2.0, half=0.55, rect=(-3.10, -2.55, -0.90, -1.45)),
    # 梅花桩：6 块 0.2 m 方块两排交错，y=1.8 排领先西端、y=2.2 排领先东端，两排间隙 0.2 m。
    # 两个方向各一段：规则上从一侧平台进、另一侧出，路线返程是 -x 方向。
    Segment("stepping", (2.50, 2.0), 0.0, ((9.0, 0.45, 0.0, 0.0),), band=(2.90, 6.30), cross=6.725,
            lateral_band=(1.825, 6.725), center=2.0, half=0.45, blocks=_STEPPING_BLOCKS),
    Segment("stepping_w", (6.65, 2.0), math.pi, ((9.0, 0.45, 0.0, 0.0),), band=(2.90, 6.30), cross=2.425,
            lateral_band=(2.425, 7.325), center=2.0, half=0.45, blocks=_STEPPING_BLOCKS, direction=-1),
    Segment("gully", (-3.60, -2.0), math.pi, ((3.5, 0.50, 0.0, 0.0), (2.5, 0.50, 0.0, 0.0)),
            band=(-5.80, -4.00), cross=-6.00, lateral_band=(-6.60, -3.00),
            center=-2.0, half=0.45, direction=-1,
            steps=((-4.32, -4.00, -2.40, -1.60, 0.12), (-4.64, -4.32, -2.40, -1.60, 0.24))),
    Segment("gully_ramp", (-6.20, -1.90), math.pi / 2, ((4.5, 0.40, 0.0, 0.0),), axis=1, band=(-1.60, -0.55),
            cross=-0.20, lateral_band=(-2.40, -0.40), center=-6.20, half=0.42, ground_check=False, spawn_z=0.36),
    # 砖木坑 L 形：从南侧短边进入，沿 +y 到北端后向 +x 从东侧短边离开。
    Segment("pit", (-6.20, 0.20), math.pi / 2, waypoints=((-6.20, 0.20), (-6.20, 1.85), (-4.55, 1.95)),
            discs=((-6.20, 0.60), (-6.20, 1.80)),
            pit_rects=((-6.675, -5.725, 0.475, 1.45), (-6.675, -4.7125, 1.45, 2.425))),
    # 训练分布：短边进、直线跨过内隔板从北侧离开（不要求 L 形转向）。
    Segment("pit_straight", (-6.20, 0.20), math.pi / 2,
            waypoints=((-6.20, 0.20), (-6.20, 1.20), (-6.20, 2.20), (-6.20, 2.90)),
            discs=((-6.20, 0.60), (-6.20, 2.20)),
            pit_rects=((-6.675, -5.725, 0.475, 1.45), (-6.675, -4.7125, 1.45, 2.425))),
    # 绕桩：三个必达区依次经过，足端不得踩上竖桩。
    Segment("slalom", (3.00, -2.0), 0.0, waypoints=(
        (3.00, -1.95), (3.35, -2.65), (3.80, -1.35), (4.20, -2.65), (4.70, -1.35), (5.10, -2.65),
        (5.60, -1.35), (6.55, -2.45), (6.55, -1.05), (5.45, -0.10), (6.00, 0.40),
    ), speed_cap=0.35, wz_cap=1.2, posts=((3.3, -2.0), (4.2, -2.0), (5.1, -2.0), (6.0, -2.0), (6.0, -1.1), (6.0, -0.2)),
        discs=((3.00, -2.00), (6.55, -2.45), (6.00, 0.40))),
)


class SegmentJudge:
    """按通行轴累积越线与违规；绕桩检查三个必达区与踩桩。"""

    def __init__(self, segment: Segment, num_envs: int, device):
        self.segment = segment
        self.device = device
        self.crossed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.lateral = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.ground = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.stepped_post = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.height_violation = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.pit_ground = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.steps = torch.zeros((num_envs, len(segment.steps)), dtype=torch.bool, device=device)
        self.max_lateral = torch.zeros(num_envs, device=device)
        self.blocks = torch.zeros((num_envs, len(segment.blocks)), dtype=torch.bool, device=device)
        self.discs = torch.zeros((num_envs, len(segment.discs)), dtype=torch.bool, device=device)

    def update(self, base_xy: torch.Tensor, base_z: torch.Tensor, foot_xyz: torch.Tensor,
               terminated: torch.Tensor) -> None:
        segment = self.segment
        feet_ground = foot_xyz[..., 2] < GROUND_FOOT_Z
        if segment.beams:
            inside = (base_xy[:, 0] >= min(segment.band)) & (base_xy[:, 0] <= max(segment.band))
            top = (base_z + FRAME_BASE_HALF_HEIGHT)[:, None]
            for beam in segment.beams:
                near = (base_xy[:, 0] - beam).abs() < 0.06
                self.height_violation |= inside & near & (top[:, 0] > segment.clearance + 0.005) & ~terminated
        if segment.pit_rects:
            inside_pit = ((base_xy[:, 0] >= segment.pit_rects[1][0]) & (base_xy[:, 0] <= segment.pit_rects[1][1])
                          & (base_xy[:, 1] >= segment.pit_rects[0][2]) & (base_xy[:, 1] <= segment.pit_rects[1][3]))
            # 只统计"已进入坑内且尚未从东/北短边离开"期间，坑外地面上的 ≥2 足。
            active = inside_pit & (base_xy[:, 1] > 0.65) & ~terminated
            allowed = torch.zeros_like(feet_ground)
            for x0, x1, y0, y1 in segment.pit_rects:
                allowed |= ((foot_xyz[..., 0] >= x0) & (foot_xyz[..., 0] <= x1)
                            & (foot_xyz[..., 1] >= y0) & (foot_xyz[..., 1] <= y1))
            self.pit_ground |= active & ((feet_ground & ~allowed).sum(-1) >= 2)
        for index, (x0, x1, y0, y1, top) in enumerate(segment.steps):
            on_step = ((foot_xyz[..., 0] >= x0 - 0.03) & (foot_xyz[..., 0] <= x1 + 0.03)
                       & (foot_xyz[..., 1] >= y0 - 0.03) & (foot_xyz[..., 1] <= y1 + 0.03)
                       & (foot_xyz[..., 2] >= top - 0.01) & (foot_xyz[..., 2] <= top + 0.12))
            self.steps[:, index] |= on_step.any(-1)
        for post_x, post_y in segment.posts:
            near = ((foot_xyz[..., 0] - post_x).abs() <= 0.06) & ((foot_xyz[..., 1] - post_y).abs() <= 0.06)
            self.stepped_post |= (near & (foot_xyz[..., 2] > 0.08)).any(-1)
        for index, center in enumerate(segment.blocks):
            point = torch.tensor(center, device=self.device)
            on_block = (((foot_xyz[..., :2] - point).abs() <= segment.block_size / 2 + BLOCK_XY_TOLERANCE).all(-1)
                        & (foot_xyz[..., 2] >= segment.block_top - BLOCK_Z_LOW)
                        & (foot_xyz[..., 2] <= segment.block_top + BLOCK_Z_HIGH))
            self.blocks[:, index] |= on_block.any(-1)
        for index, center in enumerate(segment.discs):
            point = torch.tensor(center, device=self.device)
            self.discs[:, index] |= (base_xy - point).norm(dim=-1) < 0.35
        if segment.waypoints:
            goal = torch.tensor(segment.waypoints[-1], device=self.device)
            self.crossed |= (base_xy - goal).norm(dim=-1) < 0.35
            return
        along = base_xy[:, segment.axis]
        across = base_xy[:, 1 - segment.axis]
        low, high = sorted(segment.band)
        inside = (along >= low) & (along <= high) & ~terminated
        finish = segment.cross if segment.cross is not None else (high if segment.direction > 0 else low)
        self.crossed |= (along - finish) * segment.direction > 0
        if segment.lateral_band is None:
            lateral_low, lateral_high = low, high
        else:
            lateral_low, lateral_high = sorted(segment.lateral_band)
        lateral_inside = (along >= lateral_low) & (along <= lateral_high) & ~terminated
        self.max_lateral = torch.maximum(self.max_lateral, (across - segment.center).abs())
        self.lateral |= lateral_inside & ((across - segment.center).abs() > segment.half)
        feet_along = foot_xyz[..., segment.axis]
        feet_in_band = (feet_along >= low) & (feet_along <= high)
        if segment.rect is not None:
            x0, y0, x1, y1 = segment.rect
            inside_rect = ((foot_xyz[..., 0] >= x0) & (foot_xyz[..., 0] <= x1)
                           & (foot_xyz[..., 1] >= y0) & (foot_xyz[..., 1] <= y1))
            feet_ground = feet_ground & ~inside_rect
        if segment.ground_check:
            self.ground |= inside & ((feet_ground & feet_in_band).sum(-1) >= 2)

    def result(self) -> dict:
        passed = (self.crossed & ~self.lateral & ~self.ground & ~self.stepped_post
                  & ~self.height_violation & ~self.pit_ground)
        if self.blocks.numel() > 0:
            passed = passed & self.blocks.all(-1)
        if self.discs.numel() > 0:
            passed = passed & self.discs.all(-1)
        return {"pass": passed, "crossed": self.crossed, "stepped_post": self.stepped_post,
                "lateral_violation": self.lateral, "ground_violation": self.ground,
                "height_violation": self.height_violation, "pit_ground": self.pit_ground,
                "missed": ~self.blocks.all(-1) if self.blocks.numel() > 0 else torch.zeros_like(self.crossed),
                "missed_disc": ~self.discs.all(-1) if self.discs.numel() > 0 else torch.zeros_like(self.crossed),
                "missed_step": ~self.steps.all(-1) if self.steps.numel() > 0 else torch.zeros_like(self.crossed),
                "max_lateral": self.max_lateral}


def _heading_command(speed: float, target_yaw: float, yaw: torch.Tensor) -> torch.Tensor:
    """速度命令 + 航向保持：模拟比赛高层规划器给出的 vx/vy/vw。"""
    error = torch.atan2(torch.sin(target_yaw - yaw), torch.cos(target_yaw - yaw))
    return torch.stack((torch.full_like(yaw, speed), torch.zeros_like(yaw), (0.8 * error).clamp(-0.3, 0.3)), -1)


class WaypointController:
    """单调推进的航点控制器：只前进到下一个航点，避免在已到达航点之间来回摆动。"""

    def __init__(self, waypoints, device):
        self.points = torch.tensor(waypoints, device=device)
        self.index = torch.zeros(1, dtype=torch.long, device=device)

    def expand(self, num_envs):
        self.index = self.index.expand(num_envs).clone()
        return self

    def command(self, base_pos: torch.Tensor, yaw: torch.Tensor, speed_cap: float, wz_cap: float) -> torch.Tensor:
        for order in range(len(self.points) - 1):
            reached = (base_pos[:, :2] - self.points[order]).norm(dim=-1) < 0.30
            self.index = torch.where(reached & (self.index == order), order + 1, self.index)
        error = self.points[self.index] - base_pos[:, :2]
        heading = torch.atan2(error[:, 1], error[:, 0])
        delta = torch.atan2(torch.sin(heading - yaw), torch.cos(heading - yaw))
        distance = error.norm(dim=-1)
        speed = (0.6 * distance).clamp(0.08, speed_cap)
        return torch.stack((speed * torch.cos(delta), speed * torch.sin(delta),
                            (1.6 * delta).clamp(-wz_cap, wz_cap)), -1)


def drive(env, judge, segment, actor, student, steps, args, camera, cfg, task, robot, foot_ids, writer=None):
    """按阶段下发固定速度指令（有航点时分段用航点控制器），返回终止标志。"""
    state = env.reset()
    history = task.observe(state)[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
    terminated = torch.zeros((args.num_envs,), dtype=torch.bool, device=env.device)
    start = robot.data.root_link_pos_w[:, :2].clone()
    if student is not None:
        depth = preprocess_depth(camera.data.depth, cfg)
        depth_history = depth[:, None].expand(-1, cfg.student.history, -1, -1).contiguous()
        student.reset_gate(None)
    phase_index, phase_step = 0, 0
    controller = WaypointController(segment.waypoints, env.device).expand(args.num_envs) if segment.waypoints else None
    for step in range(steps):
        if step < args.settle_steps:
            # 段首静止：让重置落姿先站起到步态高度，之后指令/步态不变。
            env.set_play_commands(torch.zeros((args.num_envs, 3), device=env.device))
        elif segment.waypoints:
            env.set_play_commands(controller.command(robot.data.root_link_pos_w, robot.data.heading_w,
                                                     segment.speed_cap, segment.wz_cap))
        else:
            while phase_index < len(segment.phases) and phase_step >= round(segment.phases[phase_index][0] / task.dt):
                phase_index += 1
                phase_step = 0
            if phase_index < len(segment.phases):
                _, speed, lateral, _ = segment.phases[phase_index]
                command = _heading_command(speed, segment.yaw, robot.data.heading_w)
                env.set_play_commands(torch.cat((command[:, :1], torch.full_like(command[:, :1], lateral),
                                                 command[:, 2:]), -1))
            phase_step += 1
        if student is None:
            with torch.no_grad():
                action = actor(history, task.actor_heightmap(state), task.actor_mask(state))
        else:
            depth_sample = (torch.zeros_like(depth_history) if args.zero_depth else
                            corrupt_depth(depth_history, 1.0)[0] if args.corrupt else depth_history)
            with torch.no_grad():
                action, _, _, _, _ = student(history, depth_sample, use_hysteresis=True)
        result = env.step(action)
        state = result.next_state
        terminated |= result.terminated
        judge.update(robot.data.root_link_pos_w[:, :2], robot.data.root_link_pos_w[:, 2],
                     robot.data.site_pos_w[:, foot_ids], terminated)
        # 越过出口后立即结束分段，避免“已经通过但继续走下落桥/平台”被记失败。
        if bool(judge.crossed.all()):
            break
        if writer is not None:
            distance = float((robot.data.root_link_pos_w[0, :2] - start[0]).norm())
            writer.append_data(overlay(env.raw_env.render(), f"ROBOCON2027 FIELD  {segment.name}",
                                       f"{distance:.2f} m" + ("  TERMINATED" if bool(terminated[0]) else ""),
                                       bool(terminated[0])))
        history = torch.cat((history[:, 1:], task.observe(state)[:, None]), 1)
        if student is not None:
            done = result.terminated | result.truncated
            student.reset_gate(done)
            if (step + 1) % depth_interval == 0:
                depth = preprocess_depth(camera.data.depth, cfg)
                depth_history = torch.cat((depth_history[:, 1:], depth[:, None]), 1)
            depth_history[done] = 0.0
    return terminated


def main() -> None:
    parser = argparse.ArgumentParser(description="ROBOCON2027 full-field segment evaluation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", nargs="+", default=None)
    parser.add_argument("--num-envs", type=int, default=20)
    parser.add_argument("--step-scale", type=float, default=2.0, help="按默认时长比例延长或缩短分段回合。")
    parser.add_argument("--seed", type=int, default=0, help="重置/域随机化种子；用于挑选稳定 take。")
    parser.add_argument("--settle-steps", type=int, default=0,
                        help="段首零指令静止的控制步数；用于遮住重置起身瞬态。")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--student", type=Path, default=None)
    parser.add_argument("--corrupt", action="store_true")
    parser.add_argument("--zero-depth", action="store_true")
    parser.add_argument("--video-dir", type=Path, default=None, help="按分段录制视频（每段一个 mp4）。")
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--video-camera-distance", type=float, default=2.6)
    parser.add_argument("--video-camera-elevation", type=float, default=-25.0)
    args = parser.parse_args()
    source = load_playback_source("SDog-SuperMimic-Robocon2027", args.checkpoint)
    actor, _ = checkpoint_actor(source.checkpoint)
    actor = actor.to(args.device)
    segments = SEGMENTS if args.segments is None else tuple(
        segment for segment in SEGMENTS if segment.name in args.segments)
    if not segments:
        raise ValueError(f"No segment matches {args.segments}")
    student = None
    if args.student is not None:
        checkpoint = torch.load(args.student, map_location="cpu", weights_only=True)
        student_camera = (tuple(checkpoint["camera_pos"]), float(checkpoint["camera_pitch"]),
                          int(checkpoint["depth_interval"]))
        student = DepthStudent(actor, latent_dim=64, history=2).to(args.device)
        student.load_state_dict(checkpoint["student"], strict=True)
        student.eval()
    rows = []
    started = time.perf_counter()
    for segment in segments:
        cfg = source.cfg
        cfg.env.seed = args.seed
        cfg.env.num_envs = args.num_envs
        cfg.terrain.asset_path = str(Path(__file__).resolve().parents[1] / FIELD_ASSET)
        # 完整地图评估用外部规则判定器，关闭课程判据终止与出口成功。
        cfg.terrain.arrive_exit = False
        cfg.terrain.curriculum = False
        cfg.terrain.max_init_level = 0
        cfg.student.enabled = student is not None
        if student is not None:
            cfg.student.pos, cfg.student.pitch_down_deg, depth_interval = student_camera
        cfg.reset.base_offset = {"pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.02),
                                                "yaw": (segment.yaw, segment.yaw)}, "velocity_range": {}}
        env = SdogTransitionAdapter(
            cfg, device=args.device, play=True, num_envs=args.num_envs,
            render_mode="rgb_array" if args.video_dir is not None else None,
            video_height=args.video_height, video_width=args.video_width)
        spawn = torch.tensor((*segment.spawn, segment.spawn_z), device=env.device)

        def fixed(ids, spawn=spawn):
            env.raw_env.scene.env_origins[ids] = spawn

        env._set_origins = fixed
        if args.video_dir is not None:
            camera_model = env.raw_env._offline_renderer._cam
            camera_model.distance = args.video_camera_distance
            camera_model.elevation = args.video_camera_elevation
        task = env.task
        robot = env.raw_env.scene["robot"]
        foot_ids = torch.tensor(robot.find_sites(FOOT_NAMES, preserve_order=True)[0], device=env.device)
        camera = env.raw_env.scene["depth_camera"] if student is not None else None
        judge = SegmentJudge(segment, args.num_envs, env.device)
        default_steps = (round(sum(phase[0] for phase in segment.phases) / task.dt) if segment.phases else 900)
        steps = max(1, round(default_steps * args.step_scale))
        writer = None
        if args.video_dir is not None:
            args.video_dir.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(args.video_dir / f"{segment.name}.mp4", fps=args.video_fps,
                                        codec="libx264", macro_block_size=None)
        terminated = drive(env, judge, segment, actor, student, steps, args, camera, cfg, task, robot, foot_ids,
                           writer)
        if writer is not None:
            writer.close()
            print(f"[INFO] wrote {args.video_dir / (segment.name + '.mp4')}", flush=True)
        outcome = judge.result()
        passed = outcome["pass"] & ~terminated
        row = {"segment": segment.name, "pass_rate": float(passed.float().mean()),
               "terminated_rate": float(terminated.float().mean()),
               "crossed_rate": float(outcome["crossed"].float().mean()),
               "ground_violation_rate": float(outcome["ground_violation"].float().mean()),
               "lateral_violation_rate": float(outcome["lateral_violation"].float().mean()),
               "stepped_post_rate": float(outcome["stepped_post"].float().mean()),
               "height_violation_rate": float(outcome["height_violation"].float().mean()),
               "pit_ground_rate": float(outcome["pit_ground"].float().mean()),
               "missed_step_rate": float(outcome["missed_step"].float().mean()),
               "missed_block_rate": float(outcome["missed"].float().mean()),
               "missed_disc_rate": float(outcome["missed_disc"].float().mean()),
               "mean_max_lateral_m": float(outcome["max_lateral"].mean())}
        rows.append(row)
        print(f"{segment.name:11s} pass={row['pass_rate']:.3f} term={row['terminated_rate']:.3f} "
              f"cross={row['crossed_rate']:.3f} ground={row['ground_violation_rate']:.3f} "
              f"lat={row['lateral_violation_rate']:.3f} post={row['stepped_post_rate']:.3f} "
              f"block={row['missed_block_rate']:.3f} step={row['missed_step_rate']:.3f} "
              f"disc={row['missed_disc_rate']:.3f} height={row['height_violation_rate']:.3f}", flush=True)
        env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "num_envs": args.num_envs,
                                       "seconds": time.perf_counter() - started, "rows": rows}, indent=2),
                           encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
