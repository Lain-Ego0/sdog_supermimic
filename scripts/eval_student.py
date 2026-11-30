# Copyright (c) 2026-2027 zh
"""
内容：
    闭环评估 PROOF depth student：固定地形/等级，可选损坏深度，统计失败、动作误差与 gate。

用法：
    python scripts/eval_student.py --student logs/student/student.pt \
        --teacher <teacher>/model_10000.pt --family gap --level 5 --steps 500
    python scripts/eval_student.py ... --corrupt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.proof_student.data import append_history, corrupt_depth, preprocess_depth
from agents.proof_student.model import DepthStudent
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, load_playback_source
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop PROOF depth student evaluation.")
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--family", default="gap")
    parser.add_argument("--level", type=int, default=5)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--corrupt", action="store_true")
    parser.add_argument("--zero-depth", action="store_true")
    parser.add_argument("--camera-pos", type=float, nargs=3)
    parser.add_argument("--camera-pitch", type=float)
    args = parser.parse_args()
    teacher, _ = checkpoint_actor(torch.load(args.teacher, map_location="cpu", weights_only=False))
    teacher = teacher.to(args.device)
    checkpoint = torch.load(args.student, map_location="cpu", weights_only=True)
    student = DepthStudent(teacher, latent_dim=64, history=2).to(args.device)
    student.load_state_dict(checkpoint["student"], strict=True)
    student.eval()
    source = load_playback_source("SDog-SuperMimic-Parkour", args.teacher)
    cfg = source.cfg
    cfg.env.num_envs = args.num_envs
    cfg.student.enabled = True
    cfg.terrain.curriculum = False
    if args.camera_pos is not None:
        cfg.student.pos = tuple(args.camera_pos)
    if args.camera_pitch is not None:
        cfg.student.pitch_down_deg = float(args.camera_pitch)
    env = SdogTransitionAdapter(cfg, device=args.device, play=True)
    task = env.task
    family_id = env.map.family_names.index(args.family)
    def fixed(ids):
        curriculum = env.terrain_curriculum
        curriculum.family_ids[ids] = family_id
        curriculum.levels[ids] = args.level
        terrain = env.raw_env.scene.terrain
        terrain.env_origins[ids] = curriculum.origins(ids)
        terrain.terrain_levels[ids] = args.level
        terrain.terrain_types[ids] = family_id
    env._set_origins = fixed
    env.set_play_commands((0.7, 0.0, 0.0))
    state = env.reset()
    camera = env.raw_env.scene["depth_camera"]
    frame = task.observe(state)
    history = frame[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
    depth = preprocess_depth(camera.data.depth, cfg)
    depth_history = depth[:, None].expand(-1, cfg.student.history, -1, -1).contiguous()
    start = env.raw_env.scene.env_origins[:, :2].clone()
    max_distance = torch.zeros(args.num_envs, device=env.device)
    fails, action_error, gates = 0, 0.0, []
    for _ in range(args.steps):
        if args.zero_depth:
            depth_sample = torch.zeros_like(depth_history)
        else:
            depth_sample = corrupt_depth(depth_history, 1.0)[0] if args.corrupt else depth_history
        heightmap, mask = task.actor_heightmap(state), task.actor_mask(state)
        with torch.no_grad():
            teacher_action = teacher(history, heightmap, mask)
            action, _, _, _, gate = student(history, depth_sample, use_hysteresis=True)
        action_error += float((action - teacher_action).square().mean())
        gates.append(float(gate.mean()))
        result = env.step(action)
        done = result.terminated | result.truncated
        fails += int(result.terminated.sum())
        state = result.next_state
        world = task.world_position(state)[:, :2]
        max_distance = torch.maximum(max_distance, torch.linalg.norm(world - start, dim=-1))
        history = append_history(history, task.observe(state), done)
        student.reset_gate(done)
        depth = preprocess_depth(camera.data.depth, cfg)
        depth_history = torch.cat((depth_history[:, 1:], depth[:, None]), 1)
        depth_history[done] = 0.0
    print(f"family={args.family} level={args.level} corrupt={args.corrupt} fails={fails} "
          f"action_mse={action_error / args.steps:.6f} mean_max_distance={float(max_distance.mean()):.3f} "
          f"gate={sum(gates) / len(gates):.3f}")
    env.close()


if __name__ == "__main__":
    main()
