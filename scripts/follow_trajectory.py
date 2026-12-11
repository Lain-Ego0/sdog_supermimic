# Copyright (c) 2026-2027 zh
"""
内容：
    按外部轨迹运行策略，两种情况：
    - segments（默认）：每段从自己的出生位姿出发（独立跑单个障碍）；
    - route：整场连续路线，一次出生后按腿依次跑点，腿间不重置、可切换技能检查点。
    跟踪使用仿真真值位姿（root_link_pos_w + heading_w），输出机体坐标 (vx, vy, wz)。

用法：
    python scripts/follow_trajectory.py --checkpoint <teacher>/model_5000.pt \
        --trajectory tools/trajectories/robocon2027_field.json --output logs/videos/demo.mp4
    python scripts/follow_trajectory.py --checkpoint <teacher>/model_5000.pt \
        --mode route --trajectory tools/trajectories/robocon2027_route.json --output logs/videos/route.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from record_common import concat, overlay
from trajectory import (TrajectorySegment, WaypointController, auto_route, load_route, load_skills,
                        load_trajectory)
from src.tasks.locomotion.sdog_supermimic.mdp.course_rules import GROUND_CLEARANCE_M
from src.tasks.locomotion.sdog_supermimic.mdp.state_spec import FOOT_NAMES
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, load_playback_source
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter

FIELD_ASSET = "src/assets/terrains/robocon2027_field.npz"


def _make_env(source, args, start, yaw):
    """按给定出生位姿装配单环境；播放模式关闭终止外的课程扰动。"""
    cfg = source.cfg
    cfg.env.num_envs = args.num_envs
    cfg.terrain.asset_path = str(Path(__file__).resolve().parents[1] / FIELD_ASSET)
    # 轨迹播放按外部规则判定，关闭课程判据终止与出口成功。
    cfg.terrain.arrive_exit = False
    cfg.terrain.curriculum = False
    cfg.terrain.max_init_level = 0
    cfg.student.enabled = False
    cfg.reset.base_offset = {"pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.02),
                                            "yaw": (yaw, yaw)}, "velocity_range": {}}
    env = SdogTransitionAdapter(cfg, device=args.device, play=True, num_envs=args.num_envs,
                                render_mode="rgb_array" if args.output is not None else None,
                                video_height=args.height, video_width=args.width)
    if args.output is not None:
        camera = env.raw_env._offline_renderer._cam
        camera.distance = args.camera_distance
        camera.elevation = args.camera_elevation
    spawn = torch.tensor((*start[:2], start[2] if len(start) > 2 else 0.0), device=env.device)
    # 出生高度取"给定高度"与"出生点地表高度"的较大值，避免起点在平台上时穿模。
    surface = env.task.surface_height(spawn[None, :2])[0]
    spawn[2] = torch.maximum(spawn[2], surface)
    def fixed(ids, spawn=spawn):
        env.raw_env.scene.env_origins[ids] = spawn

    env._set_origins = fixed
    return env


class RuleJudge:
    """按规则判据统计单段是否真正越过障碍：越线 + 不横向越界 + 带内不出现 ≥2 足触地 + 必达点。"""

    def __init__(self, rule: dict, device):
        self.rule = rule
        self.device = device
        self.crossed = torch.zeros(1, dtype=torch.bool, device=device)
        self.lateral = torch.zeros(1, dtype=torch.bool, device=device)
        self.ground = torch.zeros(1, dtype=torch.bool, device=device)
        self.discs = torch.zeros((1, len(rule["discs"]) if "discs" in rule else 0), device=device,
                                 dtype=torch.bool)

    def update(self, base_xy, foot_xyz):
        rule = self.rule
        axis = rule["axis"]
        low, high = sorted(rule["band"])
        along = base_xy[:, axis]
        across = base_xy[:, 1 - axis]
        inside = (along >= low) & (along <= high)
        finish = high if rule["direction"] > 0 else low
        self.crossed |= (along - finish) * rule["direction"] > 0
        self.lateral |= inside & ((across - rule["center"]).abs() > rule["half"])
        if rule["ground"]:
            feet_along = foot_xyz[..., axis]
            feet_in_band = (feet_along >= low) & (feet_along <= high)
            self.ground |= inside & ((foot_xyz[..., 2] < GROUND_CLEARANCE_M) & feet_in_band).sum(-1).ge(2)
        for index, disc in enumerate(rule["discs"] if "discs" in rule else ()):
            point = torch.tensor(disc, device=self.device)
            self.discs[:, index] |= (base_xy - point).norm(dim=-1) < 0.35

    def passed(self) -> bool:
        ok = bool(self.crossed[0]) and not bool(self.lateral[0]) and not bool(self.ground[0])
        if self.discs.numel() > 0:
            ok = ok and bool(self.discs[0].all())
        return ok

    def summary(self) -> str:
        parts = [f"crossed={bool(self.crossed[0])}", f"lateral={bool(self.lateral[0])}",
                 f"ground={bool(self.ground[0])}"]
        if self.discs.numel() > 0:
            parts.append(f"discs={self.discs[0].tolist()}")
        return " ".join(parts)


def _follow_leg(env, actor, segment, state, history, args, writer, label_prefix):
    """用一条航点序列驱动当前状态，返回 (到达, 终止, 用时秒, state, history, 最大位移)。"""
    task = env.task
    robot = env.raw_env.scene["robot"]
    controller = (WaypointController(segment.waypoints, env.device).expand(args.num_envs)
                  if segment.align_yaw is None else None)
    terminated = torch.zeros((args.num_envs,), dtype=torch.bool, device=env.device)
    judge = RuleJudge(segment.rule, env.device) if segment.rule is not None else None
    foot_ids = (torch.tensor(robot.find_sites(FOOT_NAMES, preserve_order=True)[0], device=env.device)
                if judge is not None else None)
    start = robot.data.root_link_pos_w[:, :2].clone()
    maximum, steps = 0.0, 0
    height_entry = float(state.physical[:, 0].mean())
    if segment.align_yaw is not None:
        error = torch.atan2(torch.sin(segment.align_yaw - robot.data.heading_w),
                            torch.cos(segment.align_yaw - robot.data.heading_w))
        if bool((error.abs() < 0.15).all()):
            print(f"[INFO] {segment.name}: already aligned (err={float(error.abs().max()):.2f} rad)", flush=True)
            return True, False, 0.0, state, history, 0.0
    for steps in range(args.max_steps):
        if steps < segment.hold_steps:
            command = torch.zeros((args.num_envs, 3), device=env.device)
            env.set_play_commands(command)
            with torch.no_grad():
                action = actor(history, task.actor_heightmap(state), task.actor_mask(state))
            result = env.step(action)
            state = result.next_state
            history = torch.cat((history[:, 1:], task.observe(state)[:, None]), 1)
            terminated |= result.terminated
            if bool(terminated[0]):
                break
            continue
        if segment.align_yaw is None:
            if segment.strafe:
                command = controller.command(robot.data.root_link_pos_w, robot.data.heading_w,
                                             segment.speed, segment.wz_cap, segment.tolerance, segment.min_speed)
            else:
                command = controller.forward_command(robot.data.root_link_pos_w, robot.data.heading_w,
                                                     segment.speed, segment.wz_cap, segment.tolerance,
                                                     segment.min_speed)
        else:
            error = torch.atan2(torch.sin(segment.align_yaw - robot.data.heading_w),
                                torch.cos(segment.align_yaw - robot.data.heading_w))
            command = torch.stack((torch.full_like(error, segment.align_speed), torch.zeros_like(error),
                                   (0.8 * error).clamp(-segment.wz_cap, segment.wz_cap)), -1)
        env.set_play_commands(command)
        with torch.no_grad():
            action = actor(history, task.actor_heightmap(state), task.actor_mask(state))
        result = env.step(action)
        state = result.next_state
        terminated |= result.terminated
        history = torch.cat((history[:, 1:], task.observe(state)[:, None]), 1)
        maximum = max(maximum, float((robot.data.root_link_pos_w[0, :2] - start[0]).norm()))
        if judge is not None:
            judge.update(robot.data.root_link_pos_w[:, :2], robot.data.site_pos_w[:, foot_ids])
        if writer is not None:
            progress = (f"wp {int(controller.index[0])}/{len(segment.waypoints) - 1}"
                        if controller is not None else "align")
            writer.append_data(overlay(env.raw_env.render(), f"{label_prefix}  {segment.name}",
                                       f"{progress}  {maximum:.2f} m", bool(terminated[0])))
        finished = (controller.finished if controller is not None
                    else bool((error.abs() < 0.15).all()))
        if bool(terminated[0]) or finished:
            break
    height_exit = float(state.physical[:, 0].mean())
    verdict = "" if judge is None else f" rule_pass={judge.passed()} ({judge.summary()})"
    print(f"[INFO] {segment.name}: height entry={height_entry:.3f} exit={height_exit:.3f} m{verdict}", flush=True)
    return finished, bool(terminated[0]), (steps + 1) / 50.0, state, history, maximum


def main() -> None:
    parser = argparse.ArgumentParser(description="Follow an external trajectory or route with a trained policy.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="默认技能检查点；段内可用 checkpoint 覆盖。")
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--mode", choices=("segments", "route"), default="segments")
    parser.add_argument("--auto-skills", action="store_true",
                        help="轨迹 JSON 只给 start/yaw/polyline，按区域自动切技能并插入朝向对齐。")
    parser.add_argument("--skills", type=Path, default=Path("tools/trajectories/robocon2027_skills.json"),
                        help="技能表（默认通行技能 + 各障碍区域技能）。")
    parser.add_argument("--output", type=Path, default=None, help="录像输出路径。")
    parser.add_argument("--result", type=Path, default=Path("logs/videos/trajectory_result.json"))
    parser.add_argument("--segments", nargs="+", default=None, help="只跑指定段名（segments 模式）。")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=2000, help="每段/每腿最大控制步数。")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--camera-distance", type=float, default=2.6)
    parser.add_argument("--camera-elevation", type=float, default=-25.0)
    args = parser.parse_args()

    sources, actors = {}, {}

    def skill(checkpoint: Path):
        path = checkpoint.resolve()
        if path not in actors:
            source = load_playback_source("SDog-SuperMimic-Robocon2027", path)
            policy, _ = checkpoint_actor(source.checkpoint)
            sources[path] = source
            actors[path] = policy.to(args.device)
        return sources[path], actors[path]

    work = Path("logs/videos/_trajectory")
    work.mkdir(parents=True, exist_ok=True)
    rows, clips = [], []
    if args.mode == "route":
        if args.auto_skills:
            payload = json.loads(args.trajectory.read_text(encoding="utf-8"))
            route = auto_route(payload["start"], float(payload["yaw"]), payload["polyline"], load_skills(args.skills))
        else:
            route = load_route(args.trajectory)
        first = route.legs[0]
        source, actor = skill(Path(first.checkpoint) if first.checkpoint is not None else args.checkpoint)
        env = _make_env(source, args, route.start, route.yaw)
        writer = None
        if args.output is not None:
            writer = imageio.get_writer(work / "route.mp4", fps=args.fps, codec="libx264", macro_block_size=None)
        state = env.reset()
        history = env.task.observe(state)[:, None].expand(-1, env.cfg.env.num_obs_history, -1).contiguous()
        total = 0.0
        for leg in route.legs:
            source, actor = skill(Path(leg.checkpoint) if leg.checkpoint is not None else args.checkpoint)
            arrived, terminated, seconds, state, history, maximum = _follow_leg(
                env, actor, leg, state, history, args, writer, f"ROBOCON2027 ROUTE  {route.name}")
            total += seconds
            rows.append({"leg": leg.name, "arrived": arrived, "terminated": terminated,
                         "seconds": round(seconds, 2), "distance": round(maximum, 2)})
            print(f"[INFO] leg {leg.name}: arrived={arrived} terminated={terminated} {seconds:.1f}s", flush=True)
            if terminated:
                break
        if writer is not None:
            writer.close()
            clips.append(work / "route.mp4")
        print(f"[INFO] route total {total:.1f}s", flush=True)
        env.close()
    else:
        segments = load_trajectory(args.trajectory)
        if args.segments is not None:
            segments = tuple(segment for segment in segments if segment.name in args.segments)
            if not segments:
                raise ValueError(f"No trajectory segment matches {args.segments}")
        for segment in segments:
            source, actor = skill(Path(segment.checkpoint) if segment.checkpoint is not None else args.checkpoint)
            env = _make_env(source, args, segment.start, segment.yaw)
            writer = None
            if args.output is not None:
                writer = imageio.get_writer(work / f"{segment.name}.mp4", fps=args.fps, codec="libx264",
                                            macro_block_size=None)
            state = env.reset()
            history = env.task.observe(state)[:, None].expand(-1, env.cfg.env.num_obs_history, -1).contiguous()
            arrived, terminated, seconds, state, history, maximum = _follow_leg(
                env, actor, segment, state, history, args, writer, "ROBOCON2027 TRAJECTORY")
            if writer is not None:
                writer.close()
                clips.append(work / f"{segment.name}.mp4")
            rows.append({"segment": segment.name, "arrived": arrived, "terminated": terminated,
                         "seconds": round(seconds, 2), "max_distance": round(maximum, 2)})
            print(f"[INFO] {segment.name}: arrived={arrived} terminated={terminated} {seconds:.1f}s", flush=True)
            env.close()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        concat(clips, args.output)
        print(f"[INFO] WROTE {args.output}", flush=True)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps({"checkpoint": str(args.checkpoint), "trajectory": str(args.trajectory),
                                       "mode": args.mode, "rows": rows}, indent=2), encoding="utf-8")
    print(f"[INFO] WROTE {args.result}", flush=True)


if __name__ == "__main__":
    main()
