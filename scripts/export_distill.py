# Copyright (c) 2026-2027 zh
"""
内容：
    从 PROOF 深度学生检查点离线导出 depth_encoder／actor／policy ONNX 与 policy.json。

用法：
    python -B scripts/export_distill.py logs/proof_distill/sdog_robocon2027_rssm/实验目录/student_10000.pt exports/sdog_student
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime import configure_dependency_warnings

configure_dependency_warnings()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a PROOF depth student checkpoint for deployment.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--iteration", type=int)
    args = parser.parse_args()
    from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import export_checkpoint

    paths = export_checkpoint(args.checkpoint, args.directory, iteration=args.iteration)
    for name, path in paths.items():
        print(f"[INFO] Exported {name}: {path}", flush=True)


if __name__ == "__main__":
    main()
