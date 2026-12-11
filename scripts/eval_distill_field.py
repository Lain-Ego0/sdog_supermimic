# Copyright (c) 2026-2027 zh
"""
内容：
    在 ROBOCON2027 完整地图资产上按障碍分段评估 PROOF 深度学生，复用 field 分段与判据。

用法：
    python -B scripts/eval_distill_field.py --checkpoint logs/proof_distill/实验目录/student_10000.pt \
        --output logs/experiments/robocon2027_distill_field.json --num-envs 20
    python -B scripts/eval_distill_field.py --checkpoint <student> --segments wall frame --corrupt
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

import imageio.v2 as imageio

from eval_field2027 import FIELD_ASSET, SEGMENTS, SegmentJudge, WaypointController, _heading_command
from record_common import overlay
from src.tasks.locomotion.sdog_supermimic.config.loading import load_task_config
from src.tasks.locomotion.sdog_supermimic.mdp.depth_noise import CORRUPTION_MODES
from src.tasks.locomotion.sdog_supermimic.rl.distill_adapter import SdogDistillAdapter
from src.tasks.locomotion.sdog_supermimic.rl.distill_playback import checkpoint_student


def _freeze_finished(judge, finished):
    """保存已结束环境的全部张量判据，更新后恢复，避免新回合污染分段统计。"""
    return {name: value[finished].clone() for name, value in vars(judge).items() if torch.is_tensor(value)}


def _restore_after_update(judge, frozen, finished):
    for name, value in frozen.items():
        getattr(judge, name)[finished] = value


def drive_distill(env, judge, segment, student, steps, args, task, robot, writer=None):
    """按分段指令运行学生闭环；已结束环境冻结判据，只保留首次终态。"""
    state = env.reset()
    student.reset()
    history = task.observe(state)[:, None].expand(-1, task.spec.history_length, -1).contiguous()
    finished = torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
    start = robot.data.root_link_pos_w[:, :2].clone()
    phase_index, phase_step = 0, 0
    controller = WaypointController(segment.waypoints, env.device).expand(env.num_envs) if segment.waypoints else None
    for step in range(steps):
        if step < args.settle_steps:
            env.set_play_commands(torch.zeros((env.num_envs, 3), device=env.device))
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
        depth_image, _ = env.get_depth_observation()
        sample = torch.zeros_like(depth_image) if args.zero_depth else depth_image
        action = student(history.flatten(1), sample)
        result = env.step(action)
        state = result.next_state
        done = result.terminated | result.truncated
        final = result.final_state
        position = task.world_position(final)
        frozen = _freeze_finished(judge, finished)
        judge.update(position[:, :2], position[:, 2], task._feet_world(final.physical), finished)
        _restore_after_update(judge, frozen, finished)
        finished |= done
        if bool(judge.crossed.all()):
            break
        if writer is not None:
            distance = float((robot.data.root_link_pos_w[0, :2] - start[0]).norm())
            writer.append_data(overlay(env.raw_env.render(), f"ROBOCON2027 DISTILL FIELD  {segment.name}",
                                       f"{distance:.2f} m" + ("  TERMINATED" if bool(finished[0]) else ""),
                                       bool(finished[0])))
        frame = task.observe(state)
        history = torch.cat((history[:, 1:], frame[:, None]), 1)
        if done.any():
            history[done] = frame[done].unsqueeze(1).expand(-1, history.shape[1], -1)
        student.reset(done)
    return finished


def main() -> None:
    parser = argparse.ArgumentParser(description="ROBOCON2027 full-field PROOF depth student evaluation.")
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
    parser.add_argument("--corruption-mode", choices=CORRUPTION_MODES, default="full_frame_mask")
    parser.add_argument("--zero-depth", action="store_true")
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--video-camera-distance", type=float, default=2.6)
    parser.add_argument("--video-camera-elevation", type=float, default=-25.0)
    args = parser.parse_args()
    if args.corrupt and args.zero_depth:
        raise ValueError("--corrupt and --zero-depth are mutually exclusive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    student = checkpoint_student(checkpoint).to(args.device)
    cfg, _ = load_task_config(args.checkpoint.parent / "task_config.json")
    segments = SEGMENTS if args.segments is None else tuple(
        segment for segment in SEGMENTS if segment.name in args.segments)
    if not segments:
        raise ValueError(f"No segment matches {args.segments}")

    rows = []
    started = time.perf_counter()
    for segment in segments:
        cfg.env.seed = args.seed
        cfg.env.num_envs = args.num_envs
        cfg.terrain.asset_path = str(Path(__file__).resolve().parents[1] / FIELD_ASSET)
        cfg.terrain.arrive_exit = False
        cfg.terrain.curriculum = False
        cfg.terrain.max_init_level = 0
        cfg.reset.base_offset = {"pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.02),
                                                "yaw": (segment.yaw, segment.yaw)}, "velocity_range": {}}
        env = SdogDistillAdapter(
            cfg, device=args.device, play=True, num_envs=args.num_envs,
            render_mode="rgb_array" if args.video_dir is not None else None,
            video_height=args.video_height, video_width=args.video_width)
        if args.corrupt:
            env.depth_camera.noise_pipeline.override_corruption_mode = CORRUPTION_MODES.index(args.corruption_mode)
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
        judge = SegmentJudge(segment, args.num_envs, env.device)
        default_steps = (round(sum(phase[0] for phase in segment.phases) / task.dt) if segment.phases else 900)
        steps = max(1, round(default_steps * args.step_scale))
        writer = None
        if args.video_dir is not None:
            args.video_dir.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(args.video_dir / f"{segment.name}.mp4", fps=args.video_fps,
                                        codec="libx264", macro_block_size=None)
        try:
            finished = drive_distill(env, judge, segment, student, steps, args, task, robot, writer)
        finally:
            if writer is not None:
                writer.close()
                print(f"[INFO] wrote {args.video_dir / (segment.name + '.mp4')}", flush=True)
            env.close()
        outcome = judge.result()
        passed = outcome["pass"] & ~finished
        row = {"segment": segment.name, "pass_rate": float(passed.float().mean()),
               "finished_rate": float(finished.float().mean()),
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
        print(f"{segment.name:11s} pass={row['pass_rate']:.3f} term={row['finished_rate']:.3f} "
              f"cross={row['crossed_rate']:.3f} ground={row['ground_violation_rate']:.3f} "
              f"lat={row['lateral_violation_rate']:.3f} post={row['stepped_post_rate']:.3f} "
              f"block={row['missed_block_rate']:.3f} step={row['missed_step_rate']:.3f} "
              f"disc={row['missed_disc_rate']:.3f} height={row['height_violation_rate']:.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "num_envs": args.num_envs,
                                       "corrupt": args.corrupt,
               "corruption_mode": args.corruption_mode if args.corrupt else None,
               "zero_depth": args.zero_depth,
                                       "seconds": time.perf_counter() - started, "rows": rows}, indent=2),
                           encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
