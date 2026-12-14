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

from scripts.eval_robocon2027 import fix_course
from scripts.trajectory import heading_command
from src.config.sdog.robocon2027_obstacles import FORWARD_RANGES
from src.tasks.locomotion.sdog_supermimic.mdp.depth_noise import CORRUPTION_MODES
from src.tasks.locomotion.sdog_supermimic.mdp.robocon2027_rules import course_judge
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor
from src.tasks.locomotion.sdog_supermimic.rl.distill_adapter import SdogDistillAdapter
from src.tasks.locomotion.sdog_supermimic.rl.distill_playback import checkpoint_student
from src.tasks.locomotion.sdog_supermimic.config.loading import load_task_config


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

            fix_course(env, original_set_origins, family_id, level, args.approach)
            env.set_play_commands((speed, 0.0, 0.0))
            state = env.reset()
            mean_approach = float(env.approach.mean())
            student.reset()
            origins = env.raw_env.scene.env_origins + env.spawn_offset
            judge = course_judge(family, task.rules, level, args.num_envs, env.device)
            judge.reset(origins)
            finished = torch.zeros_like(judge.finished)
            history = task.observe(state)[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
            gate_sum, action_mse, valid_sum, samples = 0.0, 0.0, 0.0, 0

            for step in range(args.steps):
                active = ~judge.finished
                command = heading_command(speed, 0.0, robot.data.heading_w)
                env.set_play_commands(command)
                state.command.copy_(command)
                history = torch.cat((history[:, 1:], task.observe(state)[:, None]), 1)
                depth_image, depth_valid = env.get_depth_observation()
                sample = torch.zeros_like(depth_image) if args.zero_depth else depth_image
                with torch.no_grad():
                    action, context = student.forward_with_context(history.flatten(1), sample)
                    if teacher is not None:
                        teacher_action = teacher(history, task.actor_heightmap(state), task.actor_mask(state))
                        action_mse += ((action - teacher_action).square().mean(-1) * active).sum()
                # 上下文按原样本、镜像样本拼成两批，先按环境合并，再排除已结束的回合。
                gate = context["gate"].reshape(2, -1).mean(0)
                gate_sum += (gate * active).sum()
                valid_sum += (depth_valid.squeeze(-1) * active).sum()
                samples += active.sum()

                result = env.step(action)
                done = result.terminated | result.truncated
                finished |= active & done
                judge.update_transition(task, result)
                if judge.finished.all():
                    break
                state = result.next_state
                student.reset(done)

            outcome = judge.result()
            passed = outcome["pass"]
            row = {
                "family": family, "level": level, "command_vx": speed,
                "pass_rate": float(passed.float().mean()),
                "finished_rate": float(finished.float().mean()),
                "crossed_rate": float(outcome["crossed"].float().mean()),
                "ground_violation_rate": float(outcome["ground_violation"].float().mean()),
                "lateral_violation_rate": float(outcome["lateral_violation"].float().mean()),
                "height_violation_rate": float(outcome["height_violation"].float().mean()),
                "missed_rate": float(outcome["missed"].float().mean()),
                "missed_step_rate": float(outcome["missed_step"].float().mean()),
                "mean_max_lateral_m": float(outcome["max_lateral"].mean()),
                "mean_approach_m": mean_approach,
                "proxy": bool(outcome["proxy"]),
                "mean_gate": float(gate_sum / samples),
                "mean_depth_valid": float(valid_sum / samples),
            }
            if teacher is not None:
                row["action_mse"] = float(action_mse / samples)
            rows_out.append(row)
            print(f"{family:9s} L{level} pass={row['pass_rate']:.3f} term={row['finished_rate']:.3f} "
                  f"cross={row['crossed_rate']:.3f} ground={row['ground_violation_rate']:.3f} "
                  f"lat={row['lateral_violation_rate']:.3f} missed={row['missed_rate']:.3f} "
                  f"step_miss={row['missed_step_rate']:.3f} max_y={row['mean_max_lateral_m']:.2f} approach={row['mean_approach_m']:.2f} "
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
