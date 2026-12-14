# Copyright (c) 2026-2027 zh
"""
内容：
    在 ROBOCON2027 完整地图资产上按障碍分段评估 PROOF 深度学生，复用 field 分段与判据。

用法：
    python -B scripts/eval_distill_field.py --checkpoint logs/proof_distill/实验目录/student_10000.pt \
        --output logs/experiments/robocon2027_distill_field.json --num-envs 20
    python -B scripts/eval_distill_field.py --checkpoint <student> --segments wall frame --corrupt --output /tmp/corrupt.json
"""

from __future__ import annotations

from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from scripts.eval_field2027 import evaluate_field, field_parser
from src.tasks.locomotion.sdog_supermimic.config.loading import load_task_config
from src.tasks.locomotion.sdog_supermimic.mdp.depth_noise import CORRUPTION_MODES
from src.tasks.locomotion.sdog_supermimic.rl.distill_adapter import SdogDistillAdapter
from src.tasks.locomotion.sdog_supermimic.rl.distill_playback import checkpoint_student


def main() -> None:
    parser = field_parser("ROBOCON2027 full-field PROOF depth student evaluation.")
    parser.add_argument("--corruption-mode", choices=CORRUPTION_MODES, default="full_frame_mask")
    args = parser.parse_args()
    if args.corrupt and args.zero_depth:
        raise ValueError("--corrupt and --zero-depth are mutually exclusive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    student = checkpoint_student(checkpoint).to(args.device)
    cfg, _ = load_task_config(args.checkpoint.parent / "task_config.json")

    def make_policy(env):
        student.reset()
        if args.corrupt:
            env.depth_camera.noise_pipeline.override_corruption_mode = CORRUPTION_MODES.index(args.corruption_mode)

        def policy(state, history, step):
            depth, _ = env.get_depth_observation()
            return student(history.flatten(1), torch.zeros_like(depth) if args.zero_depth else depth)

        return policy

    metadata = {"corrupt": args.corrupt, "corruption_mode": args.corruption_mode if args.corrupt else None,
                "zero_depth": args.zero_depth}
    evaluate_field(args, cfg, SdogDistillAdapter, make_policy, "finished_rate", metadata)


if __name__ == "__main__":
    main()
