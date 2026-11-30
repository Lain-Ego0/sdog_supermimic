# Copyright (c) 2026-2027 zh
"""
内容：
    采集 PROOF depth student 数据：教师 rollout 或 DAgger 学生 rollout。

用法：
    python scripts/collect_student.py --mode teacher \
        --checkpoint <teacher>/model_10000.pt --output logs/student/teacher.pt \
        --num-envs 32 --steps 2000 --device cuda:0
    python scripts/collect_student.py --mode dagger \
        --checkpoint <teacher>/model_10000.pt \
        --student logs/student/student.pt --output logs/student/dagger.pt \
        --num-envs 32 --steps 500 --device cuda:0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.proof_student.data import collect, collect_dagger


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect PROOF depth student data.")
    parser.add_argument("--mode", choices=("teacher", "dagger"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--corrupt-prob", type=float)
    parser.add_argument("--camera-pos", type=float, nargs=3)
    parser.add_argument("--camera-pitch", type=float)
    args = parser.parse_args()
    if args.mode == "teacher":
        collect(args.checkpoint, args.output, num_envs=args.num_envs, steps=args.steps, device=args.device,
                corrupt_prob=args.corrupt_prob, camera_pos=args.camera_pos, camera_pitch=args.camera_pitch)
    else:
        if args.student is None:
            raise ValueError("--student is required for DAgger collection")
        collect_dagger(args.checkpoint, args.student, args.output, num_envs=args.num_envs,
                       steps=args.steps, device=args.device, corrupt_prob=args.corrupt_prob,
                       camera_pos=args.camera_pos, camera_pitch=args.camera_pitch)


if __name__ == "__main__":
    main()
