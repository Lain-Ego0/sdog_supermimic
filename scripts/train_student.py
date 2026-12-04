# Copyright (c) 2026-2027 zh
"""
内容：
    训练 PROOF depth student：动作模仿、高度 latent MSE、方差 NLL 与门控 BCE。

用法：
    python scripts/train_student.py --data logs/student/teacher.pt \
        --checkpoint <teacher>/model_10000.pt --output logs/student/student.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.proof_student.model import DepthStudent
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PROOF depth student.")
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-actor", action="store_true")
    parser.add_argument("--corrupt-weight", type=float, default=2.0)
    parser.add_argument("--init-student", type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    payloads = [torch.load(path, map_location="cpu", weights_only=True) for path in args.data]
    keys = ("depth_interval", "camera_pos", "camera_pitch", "heightmap_mask")
    first = tuple(payloads[0][key] for key in keys)
    for path, payload in zip(args.data, payloads, strict=True):
        values = tuple(payload[key] for key in keys)
        if values != first:
            raise ValueError(f"Student data {path} disagrees on {keys}: {values} != {first}")
    data = {name: torch.cat([payload[name] for payload in payloads]).to(device)
            for name in ("history", "depth", "action", "height_latent", "mask")}
    teacher, _ = checkpoint_actor(torch.load(args.checkpoint, map_location="cpu", weights_only=False))
    student = DepthStudent(teacher.to(device), latent_dim=data["height_latent"].shape[-1],
                           history=data["depth"].shape[1]).to(device)
    if args.init_student is not None:
        initial = torch.load(args.init_student, map_location="cpu", weights_only=True)
        if "student" in initial:
            student.load_state_dict(initial["student"], strict=True)
        else:
            student.depth_encoder.load_state_dict(initial["depth_encoder"], strict=True)
            if args.train_actor or "teacher_actor" in initial:
                student.teacher.load_state_dict(initial["teacher_actor"], strict=True)
    if args.train_actor:
        student.unfreeze_actor()
    optimizer = torch.optim.AdamW(student.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    total = data["history"].shape[0]
    generator = torch.Generator(device=device).manual_seed(0)
    for epoch in range(args.epochs):
        warmup = epoch < args.warmup_epochs
        for parameter in student.teacher.actor.parameters():
            parameter.requires_grad_(not warmup and args.train_actor)
        student.depth_encoder.train()
        permutation = torch.randperm(total, device=device, generator=generator)
        metrics = {name: 0.0 for name in ("behavior", "latent", "nll", "gate")}
        for start in range(0, total, args.batch):
            index = permutation[start:start + args.batch]
            action, mu, log_var, raw_gate, _ = student(data["history"][index], data["depth"][index])
            target_action, target_latent, target_mask = (data["action"][index], data["height_latent"][index],
                                                         data["mask"][index])
            behavior = F.mse_loss(action, target_action)
            latent = F.mse_loss(mu, target_latent)
            nll = (0.5 * (target_latent - mu.detach()).square() * torch.exp(-log_var) + 0.5 * log_var).mean()
            gate_weight = torch.where(target_mask < 0.5, args.corrupt_weight, 1.0)
            gate = F.binary_cross_entropy(raw_gate.clamp(1e-6, 1 - 1e-6), target_mask, weight=gate_weight)
            if warmup:
                loss = 2.0 * latent + nll + gate
            else:
                loss = 2.0 * behavior + 2.0 * latent + nll + gate
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            for name, value in (("behavior", behavior), ("latent", latent), ("nll", nll), ("gate", gate)):
                metrics[name] += value.item() * index.numel()
        print(f"[INFO] epoch {epoch + 1}/{args.epochs} "
              + " ".join(f"{name}={value / total:.6f}" for name, value in metrics.items()), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "supermimic_proof_student_v2",
        "teacher_checkpoint": str(args.checkpoint),
        "student": student.state_dict(),
        "data": [str(path) for path in args.data],
        "camera_pos": payloads[0].get("camera_pos"), "camera_pitch": payloads[0].get("camera_pitch"),
        "depth_interval": payloads[0]["depth_interval"], "min_level": payloads[0]["min_level"],
        "heightmap_mask": payloads[0]["heightmap_mask"],
    }, args.output)
    print(f"[INFO] saved {args.output}")


if __name__ == "__main__":
    main()
