# Copyright (c) 2026-2027 zh
"""内容：用教师策略在带深度相机的S-Dog环境中采集学生蒸馏数据。"""

from __future__ import annotations

from pathlib import Path
import time

import torch

from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, load_playback_source
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter


def preprocess_depth(depth: torch.Tensor, cfg) -> torch.Tensor:
    """[N,H,W,1] 米制深度 -> [N,23,44] 归一化裁剪图像。"""
    image = depth[..., 0].clamp(cfg.student.depth_min, cfg.student.depth_max)
    # MuJoCo/mjwarp 的深度 buffer 与常规图像行序相反；统一翻转为上方远、下方近。
    image = torch.flip(image, dims=[1])
    crop = cfg.student.crop
    image = image[:, crop:image.shape[1] - crop, crop:image.shape[2] - crop]
    return ((image - cfg.student.depth_min) / (cfg.student.depth_max - cfg.student.depth_min)).clamp(0.0, 1.0)


def corrupt_depth(depth: torch.Tensor, probability: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """随机遮挡/噪声/极值注入，返回损坏深度与 valid mask（1 clean, 0 corrupt）。"""
    batch, frames, height, width = depth.shape
    corrupt = torch.rand(batch, device=depth.device) < probability
    result = depth.clone()
    if not bool(corrupt.any()):
        return result, torch.ones(batch, 1, device=depth.device)
    for index in corrupt.nonzero().flatten().tolist():
        kind = int(torch.randint(0, 3, (), device=depth.device))
        if kind == 0:
            y0 = int(torch.randint(0, height - 6, (), device=depth.device))
            x0 = int(torch.randint(0, width - 8, (), device=depth.device))
            result[index, :, y0:y0 + 6, x0:x0 + 8] = 0.0
        elif kind == 1:
            result[index] = (result[index] + 0.1 * torch.randn_like(result[index])).clamp(0.0, 1.0)
        else:
            result[index] = torch.where(torch.rand_like(result[index]) < 0.2, 1.0, result[index])
    return result, (~corrupt).float()[:, None]


def append_history(history: torch.Tensor, frame: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
    history = torch.cat((history[:, 1:], frame[:, None]), 1)
    history[done] = frame[done, None].expand(-1, history.shape[1], -1)
    return history


@torch.no_grad()
def collect(checkpoint: str | Path, output: str | Path, *, num_envs: int = 32, steps: int = 500,
            device: str = "cuda:0", task_id: str = "SDog-SuperMimic-Parkour",
            corrupt_prob: float | None = None, camera_pos=None, camera_pitch=None,
            min_level: int = 0, depth_interval: int = 1, heightmap_mask: str | None = None) -> Path:
    """采集教师动作、真实高程 latent 与相机深度历史。"""
    source = load_playback_source(task_id, checkpoint)
    cfg = source.cfg
    cfg.env.num_envs = num_envs
    cfg.student.enabled = True
    cfg.terrain.curriculum = False  # 采集覆盖全部难度行，避免课程把数据压在低等级。
    cfg.terrain.max_init_level = min_level
    cfg.terrain.heightmap_mask = heightmap_mask if heightmap_mask is not None else "none"
    cfg.noise.add_noise = True
    cfg.teacher.exteroceptive_dropout = 0.0
    if corrupt_prob is not None:
        cfg.student.corrupt_prob = corrupt_prob
    if camera_pos is not None:
        cfg.student.pos = tuple(camera_pos)
    if camera_pitch is not None:
        cfg.student.pitch_down_deg = float(camera_pitch)
    env = SdogTransitionAdapter(cfg, device=device, play=False)
    actor, _ = checkpoint_actor(source.checkpoint)
    actor = actor.to(device)
    task = env.task
    state = env.reset()
    camera = env.raw_env.scene["depth_camera"]
    frame = task.observe(state)
    history = frame[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
    depth = preprocess_depth(camera.data.depth, cfg)
    depth_history = depth[:, None].expand(-1, cfg.student.history, -1, -1).contiguous()
    samples = []
    started = time.perf_counter()
    for step in range(steps):
        heightmap = task.actor_heightmap(state)
        valid = task.actor_mask(state)
        depth_sample, depth_mask = corrupt_depth(depth_history, cfg.student.corrupt_prob)
        mask = valid * depth_mask
        action = actor(history, heightmap, mask)
        latent = actor.height_encoder(heightmap).tanh() * mask
        samples.append((history.cpu(), depth_sample.cpu(), action.cpu(), latent.cpu(), mask.cpu()))
        result = env.step(action)
        done = result.terminated | result.truncated
        state = result.next_state
        frame = task.observe(state)
        history = append_history(history, frame, done)
        if (step + 1) % depth_interval == 0:
            depth = preprocess_depth(camera.data.depth, cfg)
            depth_history = torch.cat((depth_history[:, 1:], depth[:, None]), 1)
        depth_history[done] = 0.0
        if step % 50 == 0:
            print(f"[INFO] collect {step}/{steps} elapsed={time.perf_counter() - started:.1f}s", flush=True)
    history, depth, action, latent, mask = zip(*samples)
    payload = {
        "history": torch.cat(history), "depth": torch.cat(depth),
        "action": torch.cat(action), "height_latent": torch.cat(latent), "mask": torch.cat(mask),
        "task_id": task_id, "num_envs": num_envs, "steps": steps,
        "camera_pos": list(cfg.student.pos), "camera_pitch": cfg.student.pitch_down_deg,
        "depth_interval": depth_interval, "min_level": min_level, "heightmap_mask": cfg.terrain.heightmap_mask,
    }
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)
    env.close()
    print(f"[INFO] saved {target} samples={payload['history'].shape[0]}", flush=True)
    return target


@torch.no_grad()
def collect_dagger(teacher_checkpoint: str | Path, student_checkpoint: str | Path, output: str | Path, *,
                   num_envs: int = 32, steps: int = 500, device: str = "cuda:0",
                   task_id: str = "SDog-SuperMimic-Parkour",
                   corrupt_prob: float | None = None, camera_pos=None, camera_pitch=None,
                   min_level: int = 0, depth_interval: int = 1, heightmap_mask: str | None = None) -> Path:
    """用当前学生行动、教师在同一状态给标签，采集 DAgger 数据。"""
    from agents.proof_student.model import DepthStudent

    source = load_playback_source(task_id, teacher_checkpoint)
    cfg = source.cfg
    cfg.env.num_envs = num_envs
    cfg.student.enabled = True
    cfg.terrain.curriculum = False  # 采集覆盖全部难度行，避免课程把数据压在低等级。
    cfg.terrain.max_init_level = min_level
    cfg.terrain.heightmap_mask = heightmap_mask if heightmap_mask is not None else "none"
    cfg.noise.add_noise = True
    cfg.teacher.exteroceptive_dropout = 0.0
    if corrupt_prob is not None:
        cfg.student.corrupt_prob = corrupt_prob
    if camera_pos is not None:
        cfg.student.pos = tuple(camera_pos)
    if camera_pitch is not None:
        cfg.student.pitch_down_deg = float(camera_pitch)
    env = SdogTransitionAdapter(cfg, device=device, play=True)
    teacher, _ = checkpoint_actor(source.checkpoint)
    teacher = teacher.to(device)
    student_payload = torch.load(student_checkpoint, map_location="cpu", weights_only=True)
    student = DepthStudent(teacher, latent_dim=64, history=cfg.student.history).to(device)
    if "student" in student_payload:
        student.load_state_dict(student_payload["student"], strict=True)
    else:
        student.depth_encoder.load_state_dict(student_payload["depth_encoder"], strict=True)
    student.eval()
    task = env.task
    state = env.reset()
    camera = env.raw_env.scene["depth_camera"]
    frame = task.observe(state)
    history = frame[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
    depth = preprocess_depth(camera.data.depth, cfg)
    depth_history = depth[:, None].expand(-1, cfg.student.history, -1, -1).contiguous()
    samples = []
    for step in range(steps):
        heightmap = task.actor_heightmap(state)
        valid = task.actor_mask(state)
        depth_sample, depth_mask = corrupt_depth(depth_history, cfg.student.corrupt_prob)
        mask = valid * depth_mask
        teacher_action = teacher(history, heightmap, mask)
        teacher_latent = teacher.height_encoder(heightmap).tanh() * mask
        student_action, _, _, _, _ = student(history, depth_sample)
        samples.append((history.cpu(), depth_sample.cpu(), teacher_action.cpu(), teacher_latent.cpu(), mask.cpu()))
        result = env.step(student_action)
        done = result.terminated | result.truncated
        state = result.next_state
        frame = task.observe(state)
        history = append_history(history, frame, done)
        if (step + 1) % depth_interval == 0:
            depth = preprocess_depth(camera.data.depth, cfg)
            depth_history = torch.cat((depth_history[:, 1:], depth[:, None]), 1)
        depth_history[done] = 0.0
        if step % 100 == 0:
            print(f"[INFO] dagger {step}/{steps}", flush=True)
    history, depth, action, latent, mask = zip(*samples)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"history": torch.cat(history), "depth": torch.cat(depth), "action": torch.cat(action),
                "height_latent": torch.cat(latent), "mask": torch.cat(mask), "task_id": task_id, "num_envs": num_envs,
                "steps": steps, "camera_pos": list(cfg.student.pos),
                "camera_pitch": cfg.student.pitch_down_deg, "depth_interval": depth_interval,
                "min_level": min_level, "heightmap_mask": cfg.terrain.heightmap_mask}, target)
    env.close()
    print(f"[INFO] saved {target}", flush=True)
    return target
