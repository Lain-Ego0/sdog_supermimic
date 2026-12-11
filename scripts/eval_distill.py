# Copyright (c) 2026-2027 zh
"""
内容：
    按 ROBOCON2027 规则判据评估 PROOF 深度学生：固定地形族与等级，支持 clean／OOD 破坏／零深度。

用法：
    python -B scripts/eval_distill.py --checkpoint logs/proof_distill/实验目录/student_10000.pt \
        --output logs/experiments/robocon2027_distill_clean.json --levels 9 --num-envs 100
    python -B scripts/eval_distill.py --checkpoint <student> --corrupt --levels 9 --num-envs 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.sdog.robocon2027_obstacles import FORWARD_RANGES
from src.tasks.locomotion.sdog_supermimic.mdp.depth_noise import CORRUPTION_MODES
from src.tasks.locomotion.sdog_supermimic.mdp.robocon2027_rules import course_judge
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor
from src.tasks.locomotion.sdog_supermimic.rl.distill_adapter import SdogDistillAdapter
from src.tasks.locomotion.sdog_supermimic.rl.distill_playback import checkpoint_student
from src.tasks.locomotion.sdog_supermimic.config.loading import load_task_config


def _heading_command(speed: float, target_yaw: float, yaw: torch.Tensor) -> torch.Tensor:
    """速度命令 + 航向保持：模拟比赛高层规划器给出的 vx/vy/vw。"""
    error = torch.atan2(torch.sin(target_yaw - yaw), torch.cos(target_yaw - yaw))
    return torch.stack((torch.full_like(yaw, speed), torch.zeros_like(yaw), (0.8 * error).clamp(-0.3, 0.3)), -1)


def main() -> None:
    parser = argparse.ArgumentParser(description="ROBOCON2027 rule-based PROOF depth student evaluation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, default=None,
                        help="可选教师检查点；给定后统计学生动作与教师动作的 MSE。")
    parser.add_argument("--levels", type=int, nargs="+", default=None,
                        help="难度行；默认只用规则尺寸行 rows-1。")
    parser.add_argument("--families", nargs="+", default=None)
    parser.add_argument("--num-envs", type=int, default=100)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--approach", type=float, default=None,
                        help="覆盖出生点后移距离（米）；缺省按 meta 采样，与训练一致。")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--corrupt", action="store_true", help="注入所选 OOD 破坏模式。")
    parser.add_argument("--corruption-mode", choices=CORRUPTION_MODES, default="full_frame_mask")
    parser.add_argument("--zero-depth", action="store_true", help="学生输入全零深度。")
    args = parser.parse_args()
    if args.corrupt and args.zero_depth:
        raise ValueError("--corrupt and --zero-depth are mutually exclusive")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    student = checkpoint_student(checkpoint).to(args.device)
    cfg, _ = load_task_config(args.checkpoint.parent / "task_config.json")
    cfg.env.num_envs = args.num_envs
    cfg.terrain.curriculum = False
    cfg.reset.base_offset = {"pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0.0, 0.02),
                                            "yaw": (0.0, 0.0)}, "velocity_range": {}}
    teacher = None
    if args.teacher_checkpoint is not None:
        teacher, _ = checkpoint_actor(torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=False))
        teacher = teacher.to(args.device)

    rows = int(np.load(Path(__file__).resolve().parents[1] / cfg.terrain.asset_path)["num_rows"])
    levels = args.levels if args.levels is not None else (rows - 1,)
    if any(level < 0 or level >= rows for level in levels):
        raise ValueError(f"--levels {levels} out of range for asset with {rows} rows; rule-size row is {rows - 1}")

    env = SdogDistillAdapter(cfg, device=args.device, play=True)
    if args.corrupt:
        env.depth_camera.noise_pipeline.override_corruption_mode = CORRUPTION_MODES.index(args.corruption_mode)
    task = env.task
    robot = env.raw_env.scene["robot"]
    families = tuple(dict.fromkeys(env.map.family_names))
    if args.families is not None:
        missing = [name for name in args.families if name not in families]
        if missing:
            raise ValueError(f"Unknown terrain families: {missing}")
        families = tuple(args.families)

    rows_out = []
    original_set_origins = env._set_origins
    started = time.perf_counter()
    case = 0
    for family in families:
        family_id = env.map.family_names.index(family)
        speed = sum(FORWARD_RANGES[family]) / 2
        for level in levels:
            torch.manual_seed(args.seed * 100000 + case)
            case += 1

            def fixed(ids, base_set_origins=original_set_origins):
                curriculum = env.terrain_curriculum
                curriculum.family_ids[ids] = family_id
                curriculum.levels[ids] = level
                base_set_origins(ids)
                if args.approach is not None:
                    terrain = env.raw_env.scene.terrain
                    entry = terrain.env_origins[ids] + env.spawn_offset[ids]
                    spawn = entry.clone()
                    spawn[:, 0] -= args.approach
                    spawn[:, 2] = env.surface.height(spawn[:, :2])
                    terrain.env_origins[ids] = spawn
                    env.approach[ids] = args.approach
                    env.spawn_offset[ids, 0] = args.approach
                    env.spawn_offset[ids, 2] = entry[:, 2] - spawn[:, 2]

            env._set_origins = fixed
            env.set_play_commands((speed, 0.0, 0.0))
            env.reset()
            env.set_play_commands((speed, 0.0, 0.0))
            state = env.get_state()
            student.reset()
            origins = env.raw_env.scene.env_origins + env.spawn_offset
            judge = course_judge(family, task.rules, level, args.num_envs, env.device)
            judge.reset(origins)
            finished = torch.zeros((args.num_envs,), dtype=torch.bool, device=env.device)
            history = task.observe(state)[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
            gate_sum, gate_count, action_mse, action_mse_count, valid_sum = 0.0, 0, 0.0, 0, 0.0

            for step in range(args.steps):
                env.set_play_commands(_heading_command(speed, 0.0, robot.data.heading_w))
                depth_image, depth_valid = env.get_depth_observation()
                sample = torch.zeros_like(depth_image) if args.zero_depth else depth_image
                with torch.no_grad():
                    action, context = student.forward_with_context(history.flatten(1), sample)
                    if teacher is not None:
                        teacher_action = teacher(history, task.actor_heightmap(state), task.actor_mask(state))
                        action_mse += float((action - teacher_action).square().mean())
                        action_mse_count += 1
                gate_sum += float(context["gate"].mean())
                gate_count += 1
                valid_sum += float(depth_valid.mean())

                result = env.step(action)
                state = result.next_state
                done = result.terminated | result.truncated
                final = result.final_state
                position = task.world_position(final)
                # 已结束环境冻结判据；本步刚结束的环境仍以终态更新一次。
                frozen_block = judge.block_seen[finished].clone()
                frozen_lateral = judge.max_lateral[finished].clone()
                judge.update(position[:, :2], position[:, 2], task._feet_world(final.physical), finished)
                judge.block_seen[finished] = frozen_block
                judge.max_lateral[finished] = frozen_lateral
                finished |= done
                frame = task.observe(state)
                history = torch.cat((history[:, 1:], frame[:, None]), 1)
                if done.any():
                    history[done] = frame[done].unsqueeze(1).expand(-1, history.shape[1], -1)
                student.reset(done)

            outcome = judge.result()
            passed = outcome["pass"] & ~finished
            row = {
                "family": family, "level": level, "command_vx": speed,
                "pass_rate": float(passed.float().mean()),
                "finished_rate": float(finished.float().mean()),
                "crossed_rate": float(outcome["crossed"].float().mean()),
                "ground_violation_rate": float(outcome["ground_violation"].float().mean()),
                "lateral_violation_rate": float(outcome["lateral_violation"].float().mean()),
                "height_violation_rate": float(outcome["height_violation"].float().mean()),
                "missed_rate": float(outcome["missed"].float().mean()),
                "mean_max_lateral_m": float(outcome["max_lateral"].mean()),
                "mean_approach_m": float(env.approach.mean()),
                "proxy": bool(outcome["proxy"]),
                "mean_gate": gate_sum / gate_count,
                "mean_depth_valid": valid_sum / gate_count,
            }
            if teacher is not None:
                row["action_mse"] = action_mse / action_mse_count
            rows_out.append(row)
            print(f"{family:9s} L{level} pass={row['pass_rate']:.3f} term={row['finished_rate']:.3f} "
                  f"cross={row['crossed_rate']:.3f} ground={row['ground_violation_rate']:.3f} "
                  f"lat={row['lateral_violation_rate']:.3f} missed={row['missed_rate']:.3f} "
                  f"max_y={row['mean_max_lateral_m']:.2f} approach={row['mean_approach_m']:.2f} "
                  f"gate={row['mean_gate']:.3f} valid={row['mean_depth_valid']:.3f} proxy={row['proxy']}",
                  flush=True)
    env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "steps": args.steps, "num_envs": args.num_envs,
        "corrupt": args.corrupt, "corruption_mode": args.corruption_mode if args.corrupt else None,
        "zero_depth": args.zero_depth, "seconds": time.perf_counter() - started, "rows": rows_out,
    }, indent=2), encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
