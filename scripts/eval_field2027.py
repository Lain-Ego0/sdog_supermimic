# Copyright (c) 2026-2027 zh
"""
内容：
    在 ROBOCON2027 完整地图资产上按障碍分段评测策略：固定出生位姿与速度指令，
    统计越线、终止、横向越界、带内多足触地、绕桩投影与梅花桩逐块接触。

用法：
    python scripts/eval_field2027.py --checkpoint <teacher>/model_15000.pt \
        --output logs/experiments/robocon2027_field_teacher.json --num-envs 20
    python scripts/eval_field2027.py --checkpoint <teacher>/model_15000.pt --student logs/student/student.pt --output /tmp/student_field.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio.v2 as imageio

from scripts.record_common import overlay
from agents.proof_student.data import corrupt_depth, preprocess_depth
from agents.proof_student.model import DepthStudent
from scripts.trajectory import WaypointController, heading_command
from src.tasks.locomotion.sdog_supermimic.mdp.field_rules import FIELD_ASSET, SEGMENTS, SegmentJudge
from src.tasks.locomotion.sdog_supermimic.mdp.reference_state import KNEES
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, load_playback_source
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter


@torch.no_grad()
def drive(env, judge, steps, args, make_policy, writer):
    """教师与两种深度学生共用相同的指令、单回合采样和终帧判定。"""
    segment, task, robot = judge.segment, env.task, env.robot
    policy = make_policy(env)
    env.set_play_commands((0.0, 0.0, 0.0))
    state = env.reset()
    streak = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    longest = torch.zeros_like(streak)
    history = task.observe(state)[:, None].expand(-1, task.spec.history_length, -1).contiguous()
    start = robot.data.root_link_pos_w[:, :2].clone()
    phase_index, phase_step = 0, 0
    if segment.waypoints:
        controller = WaypointController(segment.waypoints, env.device).expand(env.num_envs)
    for step in range(steps):
        if step < args.settle_steps:
            command = torch.zeros_like(state.command)
        elif segment.waypoints:
            command = controller.command(robot.data.root_link_pos_w, robot.data.heading_w, segment.speed_cap,
                                         segment.wz_cap, min(segment.target_radius, 0.30), 0.08)
        else:
            if phase_index + 1 < len(segment.phases) and phase_step >= round(segment.phases[phase_index][0] / task.dt):
                phase_index += 1
                phase_step = 0
            _, speed, lateral, _ = segment.phases[phase_index]
            command = heading_command(speed, segment.yaw, robot.data.heading_w)
            command[:, 1] = lateral
            phase_step += 1
        env.set_play_commands(command)
        state.command.copy_(command)
        history = torch.cat((history[:, 1:], task.observe(state)[:, None]), 1)
        result = env.step(policy(state, history, step))
        # 与交接文档口径一致，只统计相对场地地板的低膝，避免悬空横梁干扰。
        knees = task._limbs_world(result.final_state.physical, KNEES)
        low = (knees[..., 2] < 0.04).any(-1) & ~judge.finished
        streak = (streak + 1) * low
        longest = torch.maximum(longest, streak)
        judge.update_transition(task, result)
        if bool(judge.finished.all()):
            break
        if writer is not None and not bool(judge.finished[0]):
            distance = float((robot.data.root_link_pos_w[0, :2] - start[0]).norm())
            writer.append_data(overlay(env.raw_env.render(), f"ROBOCON2027 FIELD  {segment.name}",
                                       f"{distance:.2f} m", False))
        state = result.next_state
    return longest


def field_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", nargs="+", default=None)
    parser.add_argument("--num-envs", type=int, default=20)
    parser.add_argument("--step-scale", type=float, default=2.0, help="按默认时长比例延长或缩短分段回合。")
    parser.add_argument("--seed", type=int, default=0, help="重置/域随机化种子；用于挑选稳定 take。")
    parser.add_argument("--settle-steps", type=int, default=0,
                        help="段首零指令静止的控制步数；用于遮住重置起身瞬态。")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--corrupt", action="store_true")
    parser.add_argument("--zero-depth", action="store_true")
    parser.add_argument("--video-dir", type=Path, default=None, help="按分段录制视频（每段一个 mp4）。")
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--video-camera-distance", type=float, default=2.6)
    parser.add_argument("--video-camera-elevation", type=float, default=-25.0)
    return parser


def evaluate_field(args, cfg, adapter, make_policy, termination_key, metadata):
    """在同一份完整地图上逐段运行并输出统计，保留各入口原有的 JSON 字段名。"""
    segments = SEGMENTS if args.segments is None else tuple(
        segment for segment in SEGMENTS if segment.name in args.segments)
    if not segments:
        raise ValueError(f"No segment matches {args.segments}")
    rows = []
    started = time.perf_counter()
    for segment in segments:
        dt = cfg.sim.timestep * cfg.control.decimation
        default_steps = round(sum(phase[0] for phase in segment.phases) / dt) if segment.phases else 900
        steps = max(1, round(default_steps * args.step_scale))
        cfg.env.seed = args.seed
        cfg.env.num_envs = args.num_envs
        cfg.terrain.asset_path = str(Path(__file__).resolve().parents[1] / FIELD_ASSET)
        # 完整地图评估用外部规则判定器，关闭课程判据终止与出口成功。
        cfg.terrain.arrive_exit = False
        cfg.terrain.curriculum = False
        cfg.terrain.max_init_level = 0
        cfg.reset.base_offset = {"pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.02),
                                                "yaw": (segment.yaw, segment.yaw)}, "velocity_range": {}}
        env = adapter(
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
        judge = SegmentJudge(segment, env.num_envs, env.device)
        writer = None
        try:
            if args.video_dir is not None:
                args.video_dir.mkdir(parents=True, exist_ok=True)
                writer = imageio.get_writer(args.video_dir / f"{segment.name}.mp4", fps=args.video_fps,
                                            codec="libx264", macro_block_size=None)
            longest = drive(env, judge, steps, args, make_policy, writer)
        finally:
            if writer is not None:
                writer.close()
            env.close()
        outcome = judge.result()
        ended = judge.terminated | judge.truncated if termination_key == "finished_rate" else judge.terminated
        row = {"segment": segment.name, "scope": segment.scope,
               "low_knee_max_steps": int(longest.max()),
               "low_knee_episode_rate": float((longest > 0).float().mean()),
               "pass_rate": float(outcome["pass"].float().mean()),
               termination_key: float(ended.float().mean()),
               "truncated_rate": float(judge.truncated.float().mean()),
               "missed_turn_rate": float(outcome["missed_turn"].float().mean()),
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
        print(f"{segment.name:11s} pass={row['pass_rate']:.3f} term={row[termination_key]:.3f} "
              f"cross={row['crossed_rate']:.3f} ground={row['ground_violation_rate']:.3f} "
              f"lat={row['lateral_violation_rate']:.3f} post={row['stepped_post_rate']:.3f} "
              f"block={row['missed_block_rate']:.3f} step={row['missed_step_rate']:.3f} "
              f"disc={row['missed_disc_rate']:.3f} height={row['height_violation_rate']:.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint": str(args.checkpoint), "num_envs": args.num_envs, "seed": args.seed, **metadata,
              "seconds": time.perf_counter() - started, "rows": rows}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


def main() -> None:
    parser = field_parser("ROBOCON2027 full-field segment evaluation.")
    parser.add_argument("--student", type=Path, default=None)
    args = parser.parse_args()
    source = load_playback_source("SDog-SuperMimic-Robocon2027", args.checkpoint)
    actor, _ = checkpoint_actor(source.checkpoint)
    actor = actor.to(args.device)
    cfg = source.cfg
    cfg.student.enabled = args.student is not None
    if args.student is None:
        def make_policy(env):
            return lambda state, history, step: actor(history, env.task.actor_heightmap(state), env.task.actor_mask(state))
    else:
        checkpoint = torch.load(args.student, map_location="cpu", weights_only=True)
        cfg.student.pos = tuple(checkpoint["camera_pos"])
        cfg.student.pitch_down_deg = float(checkpoint["camera_pitch"])
        depth_interval = int(checkpoint["depth_interval"])
        student = DepthStudent(actor, latent_dim=64, history=2).to(args.device)
        student.load_state_dict(checkpoint["student"], strict=True)
        student.eval()

        def make_policy(env):
            student.reset_gate()
            camera = env.raw_env.scene["depth_camera"]
            frames = None

            def policy(state, history, step):
                nonlocal frames
                if step == 0:
                    depth = preprocess_depth(camera.data.depth, cfg)
                    frames = depth[:, None].expand(-1, cfg.student.history, -1, -1).contiguous()
                elif step % depth_interval == 0:
                    frames = torch.cat((frames[:, 1:], preprocess_depth(camera.data.depth, cfg)[:, None]), 1)
                sample = (torch.zeros_like(frames) if args.zero_depth else
                          corrupt_depth(frames, 1.0)[0] if args.corrupt else frames)
                return student(history, sample, use_hysteresis=True)[0]

            return policy

    evaluate_field(args, cfg, SdogTransitionAdapter, make_policy, "terminated_rate", {})


if __name__ == "__main__":
    main()
