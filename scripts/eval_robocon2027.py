# Copyright (c) 2026-2027 zh
"""
内容：
    按 ROBOCON2027 规则判据评估教师/学生策略：固定地形族与等级，统计通过率与失败原因。

用法：
    python scripts/eval_robocon2027.py --checkpoint <teacher>/model_15000.pt \
        --output logs/experiments/robocon2027_course10_field.json --levels 9
    python scripts/eval_robocon2027.py --checkpoint <teacher>/model_15000.pt \
        --families gully tires --num-envs 100 --steps 1000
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

from agents.proof_student.data import corrupt_depth, preprocess_depth
from src.config.sdog.robocon2027_obstacles import FORWARD_RANGES
from src.tasks.locomotion.sdog_supermimic.mdp.robocon2027_rules import course_judge
from src.tasks.locomotion.sdog_supermimic.mdp.state_spec import FOOT_NAMES
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, load_playback_source
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter


def _heading_command(speed: float, target_yaw: float, yaw: torch.Tensor) -> torch.Tensor:
    """速度命令 + 航向保持：模拟比赛高层规划器给出的 vx/vy/vw。"""
    error = torch.atan2(torch.sin(target_yaw - yaw), torch.cos(target_yaw - yaw))
    return torch.stack((torch.full_like(yaw, speed), torch.zeros_like(yaw), (0.8 * error).clamp(-0.3, 0.3)), -1)


def main() -> None:
    parser = argparse.ArgumentParser(description="ROBOCON2027 rule-based teacher evaluation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=None,
                        help="难度行；默认只用规则尺寸行 rows-1。")
    parser.add_argument("--families", nargs="+", default=None)
    parser.add_argument("--num-envs", type=int, default=100)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--approach", type=float, default=None,
                        help="覆盖出生点后移距离（米）；缺省按 meta 采样，与训练一致。")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--student", type=Path, default=None, help="depth 学生检查点；给定后评估学生闭环。")
    parser.add_argument("--action-student", type=Path, default=None, help="动作级 depth 学生检查点。")
    parser.add_argument("--corrupt", action="store_true", help="学生评估注入损坏深度。")
    parser.add_argument("--zero-depth", action="store_true", help="学生评估输入全零深度。")
    parser.add_argument("--heightmap-mask", default=None, help="教师/学生评估时的高程掩码（camera）。")
    args = parser.parse_args()
    source = load_playback_source("SDog-SuperMimic-Robocon2027", args.checkpoint)
    actor, _ = checkpoint_actor(source.checkpoint)
    actor = actor.to(args.device)
    cfg = source.cfg
    cfg.env.num_envs = args.num_envs
    cfg.terrain.curriculum = False
    cfg.reset.base_offset = {"pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0.0, 0.02),
                                            "yaw": (0.0, 0.0)}, "velocity_range": {}}
    if args.heightmap_mask is not None:
        cfg.terrain.heightmap_mask = args.heightmap_mask
    student = None
    action_student = None
    if args.action_student is not None:
        from agents.proof_student.model import ActionStudent

        checkpoint = torch.load(args.action_student, map_location="cpu", weights_only=True)
        if "depth_interval" not in checkpoint:
            raise ValueError("Action student checkpoint lacks depth/camera metadata; retrain with the current pipeline")
        cfg.student.enabled = True
        cfg.student.pos = tuple(checkpoint["camera_pos"])
        cfg.student.pitch_down_deg = float(checkpoint["camera_pitch"])
        depth_interval = int(checkpoint["depth_interval"])
        action_student = ActionStudent(actor, latent_dim=64, history=2).to(args.device)
        action_student.load_state_dict(checkpoint["student"], strict=True)
        action_student.eval()
    if args.student is not None:
        from agents.proof_student.model import DepthStudent

        cfg.student.enabled = True
        checkpoint = torch.load(args.student, map_location="cpu", weights_only=True)
        if "depth_interval" not in checkpoint:
            raise ValueError("Student checkpoint lacks depth_interval/camera metadata; retrain with the current pipeline")
        # 学生按采集时的相机位姿评估，保证深度分布一致。
        cfg.student.pos = tuple(checkpoint["camera_pos"])
        cfg.student.pitch_down_deg = float(checkpoint["camera_pitch"])
        depth_interval = int(checkpoint["depth_interval"])
        student = DepthStudent(actor, latent_dim=64, history=2).to(args.device)
        student.load_state_dict(checkpoint["student"], strict=True)
        student.eval()
    rows = int(np.load(Path(__file__).resolve().parents[1] / cfg.terrain.asset_path)["num_rows"])
    levels = args.levels if args.levels is not None else (rows - 1,)
    if any(level < 0 or level >= rows for level in levels):
        raise ValueError(f"--levels {levels} out of range for asset with {rows} rows; "
                         f"rule-size row is {rows - 1}")
    env = SdogTransitionAdapter(cfg, device=args.device, play=True)
    task = env.task
    robot = env.raw_env.scene["robot"]
    foot_ids = torch.tensor(robot.find_sites(FOOT_NAMES, preserve_order=True)[0], device=env.device)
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
            state = env.reset()
            origins = env.raw_env.scene.env_origins + env.spawn_offset
            judge = course_judge(family, task.rules, level, args.num_envs, env.device)
            judge.reset(origins)
            env.set_play_commands((speed, 0.0, 0.0))
            terminated = torch.zeros((args.num_envs,), dtype=torch.bool, device=env.device)
            history = task.observe(state)[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
            gate_sum, action_mse = 0.0, 0.0
            if student is not None or action_student is not None:
                camera = env.raw_env.scene["depth_camera"]
                depth = preprocess_depth(camera.data.depth, cfg)
                depth_history = depth[:, None].expand(-1, cfg.student.history, -1, -1).contiguous()
                if student is not None:
                    student.reset_gate(None)
            for step in range(args.steps):
                env.set_play_commands(_heading_command(speed, 0.0, robot.data.heading_w))
                with torch.no_grad():
                    if action_student is not None:
                        action = action_student(history, depth_history)
                    elif student is None:
                        action = actor(history, task.actor_heightmap(state), task.actor_mask(state))
                    else:
                        if args.zero_depth:
                            depth_sample = torch.zeros_like(depth_history)
                        else:
                            depth_sample = corrupt_depth(depth_history, 1.0)[0] if args.corrupt else depth_history
                        action, _, _, _, gate = student(history, depth_sample, use_hysteresis=True)
                        gate_sum += float(gate.mean())
                        action_mse += float((action - actor(history, task.actor_heightmap(state),
                                                            task.actor_mask(state))).square().mean())
                result = env.step(action)
                state = result.next_state
                terminated |= result.terminated
                base = robot.data.root_link_pos_w
                feet = robot.data.site_pos_w[:, foot_ids]
                judge.update(base[:, :2], base[:, 2], feet, terminated)
                history = torch.cat((history[:, 1:], task.observe(state)[:, None]), 1)
                if student is not None or action_student is not None:
                    done = result.terminated | result.truncated
                    if student is not None:
                        student.reset_gate(done)
                    if (step + 1) % depth_interval == 0:
                        depth = preprocess_depth(camera.data.depth, cfg)
                        depth_history = torch.cat((depth_history[:, 1:], depth[:, None]), 1)
                    depth_history[done] = 0.0
            outcome = judge.result()
            passed = outcome["pass"] & ~terminated
            row = {"family": family, "level": level, "command_vx": speed,
                   "pass_rate": float(passed.float().mean()),
                   "terminated_rate": float(terminated.float().mean()),
                   "crossed_rate": float(outcome["crossed"].float().mean()),
                   "ground_violation_rate": float(outcome["ground_violation"].float().mean()),
                   "lateral_violation_rate": float(outcome["lateral_violation"].float().mean()),
                   "height_violation_rate": float(outcome["height_violation"].float().mean()),
                   "missed_rate": float(outcome["missed"].float().mean()),
                   "mean_max_lateral_m": float(outcome["max_lateral"].mean()),
                   "mean_approach_m": float(env.approach.mean()),
                   "proxy": bool(outcome["proxy"])}
            if student is not None:
                row["mean_gate"] = gate_sum / args.steps
                row["action_mse"] = action_mse / args.steps
            rows_out.append(row)
            print(f"{family:9s} L{level} pass={row['pass_rate']:.3f} term={row['terminated_rate']:.3f} "
                  f"cross={row['crossed_rate']:.3f} ground={row['ground_violation_rate']:.3f} "
                  f"lat={row['lateral_violation_rate']:.3f} missed={row['missed_rate']:.3f} "
                  f"max_y={row['mean_max_lateral_m']:.2f} approach={row['mean_approach_m']:.2f} "
                  f"proxy={row['proxy']}", flush=True)
    env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "steps": args.steps,
                                       "num_envs": args.num_envs, "seconds": time.perf_counter() - started,
                                       "rows": rows_out}, indent=2), encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
