# Copyright (c) 2026-2027 zh
"""
内容：
    ROBOCON2027 课程与单障碍技能训练的可重复验证入口：固定配置、预算与验收标准，训练须显式启动。

用法：
    python -B tests/robocon2027_training.py --dry-run
    python -B tests/robocon2027_training.py --launch            # 10 行课程教师 20000 轮
    python -B tests/robocon2027_training.py --launch-finetune   # frontier 热启动（continue-run）到 11000 轮
    python -B tests/robocon2027_training.py --launch-knee       # 全向教师 25k 按 V2.0 续训到 27k，验收见下
    python -B tests/robocon2027_training.py --launch-wall       # 限高高墙单障碍技能 8000 轮
    python -B tests/robocon2027_training.py --launch-gully-rev  # 沟壑反向技能 8000 轮
    python -B tests/robocon2027_training.py --launch-stepping   # 梅花桩双向技能 12000 轮
    python -B tests/robocon2027_training.py --launch-nav        # flat+绕桩导航技能 6000 轮

配置：
    主课程 4096 环境、10 行（0–8 程序化、第 9 行 XML）、9 列，步态权重 -10；
    热启动使用 frontier/model_5000.pt，`--continue-run` 保留 LR 排期；
    单障碍技能使用各自的课程资产与快照（logs/terrain/*_task.json）。

膝行专项验收：
    权重 -5 且奖励非零，桥、桩闭环连续低膝步数下降并通过，L9 和 field 均值不低于 25k。

原课程验收：
    1. 训练正常结束并落盘 model_*.pt 与 task_config.json；
    2. `task/base_height` ≤0.30 m（目标 0.2634 m）；
    3. eval_field2027 逐障碍规则判定 ≥0.80，连续路线 3 次至少 2 次全通；
    4. wall / stepping 双向 / gully 反向 / slalom 各自 ≥0.80（不达标项继续单独训练）。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = str(ROOT / ".venv/bin/python")
BASE = (PYTHON, "-B", "scripts/train.py", "SDog-SuperMimic-Robocon2027")
FRONTIER = "logs/supermimic/sdog_supermimic/robocon/2026-12-03_22-59-09_586302_robocon2027_frontier/model_5000.pt"

MAIN_COMMAND = BASE + (
    "--device", "cuda:0", "--num-envs", "4096", "--max-iterations", "20000",
    "--save-interval", "2500", "--run-name", "robocon2027_course10_teacher3",
    "--task-config", "logs/terrain/robocon2027_course10_task.json",
)
FINETUNE_COMMAND = BASE + (
    "--device", "cuda:1", "--num-envs", "4096", "--max-iterations", "11000",
    "--save-interval", "2500", "--run-name", "robocon2027_course10_ft",
    "--task-config", "logs/terrain/robocon2027_course10_task.json",
    "--resume", FRONTIER, "--continue-run", "True",
)
WALL_COMMAND = BASE + (
    "--device", "cuda:1", "--num-envs", "4096", "--max-iterations", "8000",
    "--save-interval", "2000", "--run-name", "robocon2027_wall_cur2",
    "--task-config", "logs/terrain/robocon2027_wall_task.json",
)
GULLY_REV_COMMAND = BASE + (
    "--device", "cuda:1", "--num-envs", "4096", "--max-iterations", "8000",
    "--save-interval", "2000", "--run-name", "robocon2027_gully_rev_cur",
    "--task-config", "logs/terrain/robocon2027_gully_rev_task.json",
)
STEPPING_COMMAND = BASE + (
    "--device", "cuda:1", "--num-envs", "4096", "--max-iterations", "12000",
    "--save-interval", "3000", "--run-name", "robocon2027_stepping_bi_cur4",
    "--task-config", "logs/terrain/robocon2027_stepping_task.json",
)
NAV_COMMAND = BASE + (
    "--device", "cuda:1", "--num-envs", "4096", "--max-iterations", "6000",
    "--save-interval", "2000", "--run-name", "robocon2027_nav_cur",
    "--task-config", "logs/terrain/robocon2027_nav_curriculum_task.json",
)
CONTINUE_COMMAND = BASE + (
    "--device", "cuda:0", "--num-envs", "4096", "--max-iterations", "30000",
    "--save-interval", "2500", "--run-name", "robocon2027_course10_teacher3_cont",
    "--task-config", "logs/terrain/robocon2027_course10_task.json",
    "--resume", "logs/supermimic/sdog_supermimic/robocon/2026-12-05_13-23-44_153922_robocon2027_course10_teacher3/model_20000.pt",
    "--continue-run", "True",
)
EVAL_FIELD = (
    PYTHON, "-B", "scripts/eval_field2027.py", "--checkpoint", "<run>/model_20000.pt",
    "--output", "logs/experiments/robocon2027_course10_field.json", "--num-envs", "30",
)
KNEE_COMMAND = (
    PYTHON, "-B", "scripts/train.py", "SDog-SuperMimic-Robocon2027-Omni",
    "--device", "cuda:1", "--seed", "0", "--num-envs", "4096", "--max-iterations", "27000",
    "--save-interval", "500", "--run-name", "omni_rules_v2",
    "--resume", "logs/supermimic/sdog_supermimic/robocon/2026-12-14_12-43-36_320641_omni_knee_pen5k/model_25000.pt",
    "--continue-run", "True",
)
LAUNCHERS = {
    "launch_knee": ("全向教师膝行专项", KNEE_COMMAND),
    "launch_continue": ("主课程续训", CONTINUE_COMMAND),
    "launch": ("主课程教师", MAIN_COMMAND),
    "launch_finetune": ("frontier 热启动", FINETUNE_COMMAND),
    "launch_wall": ("限高高墙技能", WALL_COMMAND),
    "launch_gully_rev": ("沟壑反向技能", GULLY_REV_COMMAND),
    "launch_stepping": ("梅花桩双向技能", STEPPING_COMMAND),
    "launch_nav": ("导航/绕桩技能", NAV_COMMAND),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="ROBOCON2027 curriculum and skill training launcher")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="打印全部训练命令、预算与验收标准")
    for name, (label, _) in LAUNCHERS.items():
        group.add_argument(f"--{name.replace('_', '-')}", action="store_true", help=f"启动{label}")
    args = parser.parse_args()
    for name, (_, command) in LAUNCHERS.items():
        if args.dry_run or vars(args)[name]:
            print(f"[INFO] {name}: {' '.join(command)}", flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=ROOT, check=True)
    if args.dry_run:
        print("[INFO] Course evaluation:", " ".join(EVAL_FIELD))
        print("[INFO] Knee run: nonzero penalty, fewer low-knee steps, no loss in L9 or field pass rate vs 25k.")


if __name__ == "__main__":
    main()
