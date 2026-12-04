# Copyright (c) 2026-2027 zh
"""
内容：
    训练动作级 depth 学生：深度编码器与动作头直接回归教师动作，不使用高度 latent 瓶颈。

用法：
    python scripts/train_action_student.py --data logs/student/rc2027_10hz_128k.pt \
        --checkpoint <teacher>/model_5000.pt --output logs/student/action_student.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.proof_student.model import ActionStudent
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the action-level PROOF depth student.")
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-student", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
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
            for name in ("history", "depth", "action")}
    teacher, _ = checkpoint_actor(torch.load(args.checkpoint, map_location="cpu", weights_only=False))
    student = ActionStudent(teacher.to(device), latent_dim=64, history=data["depth"].shape[1]).to(device)
    if args.init_student is not None:
        student.load_state_dict(torch.load(args.init_student, map_location="cpu", weights_only=True)["student"],
                                strict=True)
    optimizer = torch.optim.AdamW(student.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    total = data["history"].shape[0]
    generator = torch.Generator(device=device).manual_seed(0)
    for epoch in range(args.epochs):
        student.depth_encoder.train()
        student.head.train()
        permutation = torch.randperm(total, device=device, generator=generator)
        loss_sum = 0.0
        for start in range(0, total, args.batch):
            index = permutation[start:start + args.batch]
            prediction = student(data["history"][index], data["depth"][index])
            loss = F.mse_loss(prediction, data["action"][index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * index.numel()
        print(f"[INFO] epoch {epoch + 1}/{args.epochs} behavior={loss_sum / total:.6f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "supermimic_proof_action_student_v1",
                "teacher_checkpoint": str(args.checkpoint), "student": student.state_dict(),
                "data": [str(path) for path in args.data],
                "camera_pos": payloads[0]["camera_pos"], "camera_pitch": payloads[0]["camera_pitch"],
                "depth_interval": payloads[0]["depth_interval"]}, args.output)
    print(f"[INFO] saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
