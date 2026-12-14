# Copyright (c) 2026-2027 zh
"""
内容：
    装配S-Dog SuperMimic训练、参数续训、独立产物目录和周期检查点保存。
"""

from __future__ import annotations

from dataclasses import asdict, fields
from datetime import datetime
import json
from pathlib import Path
import time

import torch
from mjlab.utils.torch import configure_torch_backends

from agents.supermimic.config import ExecutionConfig, RUNNER_RUNTIME_FIELDS
from src.config.sdog.sdog_supermimic_config import SdogCfg
from src.config.sdog.sdog_parkour_config import parkour_config, parkour_scale_config
from src.config.sdog.sdog_omni_parkour_config import omni_robocon2027_config
from src.config.sdog.sdog_robocon2027_config import robocon2027_config
from src.runtime import configure_cuda_libdevice

from ..config.loading import load_task_config
from ..config.train_cfg import OMNI_TASK_ID, SuperMimicTrainConfig, TASK_MODES
from .runner import make_sdog_supermimic_runner


# ---------- 参数与任务配置 ----------

def _resolve_task_config(task_id: str, args: SuperMimicTrainConfig):
    resume = Path(args.resume).expanduser().resolve() if args.resume is not None else None
    source = Path(args.task_config).expanduser().resolve() if args.task_config is not None else None
    if source is None and resume is not None:
        source = resume.parent / "task_config.json"
    cfg = load_task_config(source)[0] if source is not None else SdogCfg()
    mode = TASK_MODES[task_id]
    obstacle_course = mode in ("parkour", "robocon")
    if mode == "parkour" and cfg.terrain.mode != "parkour":
        cfg = parkour_config(cfg)
    if mode == "robocon" and cfg.terrain.mode != "robocon":
        cfg = robocon2027_config(cfg)
    if task_id == OMNI_TASK_ID:
        cfg = omni_robocon2027_config(cfg)
    if args.parkour_scale is not None:
        if mode != "parkour":
            raise ValueError("--parkour-scale is only valid for Parkour tasks")
        cfg = parkour_scale_config(cfg, args.parkour_scale)
    if args.terrain_asset is not None:
        if not obstacle_course:
            raise ValueError("--terrain-asset is only valid for obstacle-course tasks")
        cfg.terrain.asset_path = str(Path(args.terrain_asset).expanduser().resolve())
    if args.terrain_meta is not None:
        if not obstacle_course or not cfg.terrain.arrive_exit:
            raise ValueError("--terrain-meta is only valid for course tasks with arrive-exit criteria")
        cfg.terrain.course_meta_path = str(Path(args.terrain_meta).expanduser().resolve())
    if args.max_init_level is not None:
        if not obstacle_course:
            raise ValueError("--max-init-level is only valid for obstacle-course tasks")
        cfg.terrain.max_init_level = args.max_init_level
    if args.curriculum:
        if not obstacle_course:
            raise ValueError("--curriculum is only valid for obstacle-course tasks")
        cfg.terrain.curriculum = True
    if args.forward_speed_scale is not None:
        if not obstacle_course:
            raise ValueError("--forward-speed-scale is only valid for obstacle-course tasks")
        if args.forward_speed_scale <= 0.0:
            raise ValueError(f"--forward-speed-scale must be positive, got {args.forward_speed_scale}")
        scale = args.forward_speed_scale
        low, high = cfg.commands.forward_ranges[0]
        cfg.commands.forward_ranges = ((low * scale, high * scale), *cfg.commands.forward_ranges[1:])
        cfg.commands.family_forward_speed = tuple(
            (name, (lo * scale, hi * scale)) for name, (lo, hi) in cfg.commands.family_forward_speed)
    if args.base_height_weight is not None:
        cfg.reward.scales.base_height_l2 = args.base_height_weight
    if args.heightmap_mask is not None:
        if not obstacle_course:
            raise ValueError("--heightmap-mask is only valid for obstacle-course tasks")
        cfg.terrain.heightmap_mask = args.heightmap_mask
    if args.command_mode is not None:
        if not obstacle_course:
            raise ValueError("--command-mode is only valid for obstacle-course tasks")
        if args.command_mode == "navigation":
            cfg.commands.forward_ranges = ((0.30, 0.80), (-0.5, 0.5), (-1.5, 1.5))
            cfg.commands.forward_heading_range = (-3.14, 3.14)
            cfg.commands.heading_control_stiffness = 1.0
            cfg.commands.rel_forward_envs = 0.2
            cfg.commands.family_forward_speed = tuple(
                (name, (0.30, 0.80)) for name, _ in cfg.commands.family_forward_speed)
        elif args.command_mode != "course":
            raise ValueError(f"Unknown command mode: {args.command_mode}")
    cfg.terrain.mode = mode
    cfg.env.use_feet_height = not args.no_feet_height
    cfg.terrain.use_pit_termination = not args.no_pit
    for field, value in (("num_envs", args.num_envs), ("seed", args.seed)):
        if value is not None:
            setattr(cfg.env, field, value)
    if args.model_only is not None or resume is None:
        enabled = not bool(args.model_only)
        cfg.runner.enable_control_updates = enabled
    for name in RUNNER_RUNTIME_FIELDS:
        value = getattr(args, name)
        if value is not None:
            setattr(cfg.runner, name, value)
    return cfg, resume, source


# ---------- 运行快照与训练装配 ----------

def _run_origin(task_id: str, args: SuperMimicTrainConfig, device: str, resume: Path | None, source: Path | None) -> dict:
    """记录运行入口参数和源路径，任务配置统一保存于 task_config.json。"""
    arguments = asdict(args)
    for name in ("resume", "task_config", "terrain_asset", "terrain_meta"):
        value = arguments[name]
        arguments[name] = str(value) if value is not None else None
    return {"task_id": task_id, "started_at": datetime.now().astimezone().isoformat(),
            "arguments": arguments, "device": device, "resume_from": str(resume) if resume is not None else None,
            "task_config_source": str(source) if source is not None else None}


def launch_training(task_id: str, args: SuperMimicTrainConfig) -> Path:
    """调用既有runner训练至目标轮次，周期保存检查点并返回独立产物目录。"""
    entry_started = time.perf_counter()
    cfg, resume, source = _resolve_task_config(task_id, args)
    runtime = cfg.runner
    device = args.device
    if torch.device(device).type == "cuda":
        configure_cuda_libdevice()
    log_root = (Path(args.log_root).expanduser() / args.experiment_name).resolve()
    if cfg.terrain.mode in ("parkour", "robocon"):
        log_root = log_root / cfg.terrain.mode
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    if args.run_name:
        name += f"_{args.run_name}"
    log_dir = log_root / name
    log_dir.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    print(f"[INFO] Logging experiment in directory: {log_dir}", flush=True)
    print(f"[INFO] Training with: task={task_id}, device={device}, seed={cfg.env.seed}", flush=True)
    print(f"[INFO] Control updates enabled: {cfg.runner.enable_control_updates}", flush=True)
    execution = ExecutionConfig(**{field.name: getattr(runtime, field.name) for field in fields(ExecutionConfig)})
    runner = make_sdog_supermimic_runner(cfg, device=device, log_dir=log_dir, execution=execution)
    try:
        timing, execution = runner.timing, runner.execution
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        timing.record_wall("initialization", time.perf_counter() - entry_started)
        print(f"[INFO] SuperMimic {cfg.algorithm} training: envs={cfg.env.num_envs}, "
              f"collect_avg={cfg.algo.collect_steps:g}, utd={1.0 / cfg.algo.collect_steps:g}, "
              f"wm_batch={cfg.algo.wm_batch}, imag_batch={cfg.algo.imag_batch}, "
              f"replay={cfg.algo.replay_capacity}, compile={cfg.algo.compile_imagination}, "
              f"imag_microbatch={execution.imag_microbatch}, critic_microbatch={execution.critic_microbatch}, "
              f"wm_compile={execution.wm_compile}, fused_adam={execution.fused_adam}, "
              f"cuda_graph={execution.cuda_graph}, detailed_timing={execution.detailed_timing}, "
              f"wm_bf16={execution.wm_bf16}, actor_bf16={execution.actor_bf16}, critic_bf16={execution.critic_bf16}, "
              f"timing_interval={execution.timing_interval}, metric_interval={execution.metric_interval}", flush=True)
        # 任务配置由runner保存，入口仅记录本次运行来源。
        origin = _run_origin(task_id, args, device, resume, source)
        origin.update(seed=cfg.env.seed, num_envs=cfg.env.num_envs)
        runner.logger.add_text("run/origin", "```json\n" + json.dumps(
            origin, indent=2) + "\n```")
        if resume is not None:
            print(f"[INFO] Loading model checkpoint from: {resume}", flush=True)
            restore_started = time.perf_counter()
            runner.load(resume, continue_run=args.continue_run, reset_critic=args.reset_critic)
            timing.record_wall("restore", time.perf_counter() - restore_started)
        starting_steps, starting_iteration = runner.real_steps, runner.iteration
        starting_prefill_steps = runner.prefill_real_steps
        target_iteration = runtime.max_iterations
        runner.configure_logging(target_iteration=target_iteration, log_interval=runtime.log_interval)
        while runner.iteration < target_iteration:
            remaining = target_iteration - runner.iteration
            until_checkpoint = runtime.save_interval - runner.iteration % runtime.save_interval
            learn_started = time.perf_counter()
            runner.learn(min(remaining, until_checkpoint))
            timing.record_wall("learn_blocks", time.perf_counter() - learn_started)
            checkpoint = log_dir / f"model_{runner.iteration}.pt"
            runner.save(checkpoint)
            print(f"[INFO] Saved checkpoint: {checkpoint}", flush=True)
    finally:
        runner.close()
        runner.env.close()
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    entry_seconds = time.perf_counter() - entry_started
    timing.record_wall("entry_total", entry_seconds)
    summary = timing.summary()
    added_steps = runner.real_steps - starting_steps
    prefill_steps = runner.prefill_real_steps - starting_prefill_steps
    training_steps = added_steps - prefill_steps
    summary["run"] = {
        "task_id": task_id, "seed": cfg.env.seed, "num_envs": cfg.env.num_envs,
        "initialized": True, "training_completed": True, "success": True, "error": None,
        "start_iteration": starting_iteration, "target_iteration": runtime.max_iterations,
        "final_iteration": runner.iteration,
        "new_real_steps_including_prefill": added_steps,
        "new_prefill_real_steps": prefill_steps, "new_training_real_steps": training_steps,
        "entry_real_transitions_per_second": added_steps / entry_seconds,
        "entry_training_transitions_per_second": training_steps / entry_seconds,
        "runner_internal_seconds": runner.elapsed,
    }
    (log_dir / "timing_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return log_dir
