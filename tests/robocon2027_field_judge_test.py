# Copyright (c) 2026-2027 zh
"""
内容：
    完整地图分段判据（scripts/eval_field2027.py）的合成轨迹单元测试，覆盖出口平面、
    横向判据带、框架净高、沟壑逐级台阶与砖木坑外地面。纯 CPU，不启动仿真。

用法：
    .venv/bin/python -B tests/robocon2027_field_judge_test.py
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from eval_field2027 import SEGMENTS, SegmentJudge  # noqa: E402

SEGMENT = {segment.name: segment for segment in SEGMENTS}


def judge_of(name):
    return SegmentJudge(SEGMENT[name], 1, "cpu")


def step(judge, base, base_z, feet, terminated=False):
    judge.update(torch.tensor([base], dtype=torch.float32), torch.tensor([base_z]),
                 torch.tensor([feet], dtype=torch.float32), torch.tensor([terminated]))


def feet_near(x, y, z, dx=0.2):
    return [[x - dx, y - 0.1, z], [x - dx, y + 0.1, z], [x + dx, y - 0.1, z], [x + dx, y + 0.1, z]]


def main():
    # 高墙：越过出口平面才算通过；横向判据带从入口前 1 m 开始。
    judge = judge_of("wall")
    step(judge, [1.50, 2.0], 0.35, feet_near(1.50, 2.0, 0.35))
    assert not bool(judge.result()["crossed"][0]), "1.50 must not cross 1.76"
    step(judge, [1.80, 2.0], 0.35, feet_near(1.80, 2.0, 0.35))
    assert bool(judge.result()["pass"][0]), judge.result()
    judge = judge_of("wall")
    step(judge, [1.50, 2.60], 0.35, feet_near(1.50, 2.60, 0.35))
    assert bool(judge.result()["lateral_violation"][0])

    # 单木桥：-x 走到 -3.95 越过 -3.90 出口。
    judge = judge_of("plank")
    step(judge, [-3.95, 2.0], 0.30, feet_near(-3.95, 2.0, 0.10))
    assert bool(judge.result()["pass"][0]), judge.result()

    # 限高框架：机身顶面 0.40 + 0.044 > 0.29 在梁下判违规；0.20 不违规。
    judge = judge_of("frame_w")
    step(judge, [1.00, -2.02], 0.40, feet_near(1.00, -2.02, 0.02))
    assert bool(judge.result()["height_violation"][0])
    judge = judge_of("frame_w")
    step(judge, [1.00, -2.02], 0.20, feet_near(1.00, -2.02, 0.02))
    assert not bool(judge.result()["height_violation"][0])

    # 沟壑：不踩两级台阶 → missed_step；踩到后越过 -6.30 → 通过。
    judge = judge_of("gully")
    step(judge, [-4.50, -2.0], 0.40, feet_near(-4.50, -2.0, 0.40))
    step(judge, [-6.35, -2.0], 0.40, feet_near(-6.35, -2.0, 0.40))
    assert bool(judge.result()["missed_step"][0]), judge.result()
    judge = judge_of("gully")
    for x, top in ((-4.16, 0.12), (-4.48, 0.24)):
        step(judge, [x, -2.0], 0.40, feet_near(x, -2.0, top + 0.02, dx=0.10))
    step(judge, [-6.35, -2.0], 0.40, feet_near(-6.35, -2.0, 0.40))
    assert bool(judge.result()["pass"][0]), judge.result()

    # 砖木坑：进入后坑外地面 ≥2 足触地判违规；坑内允许。
    judge = judge_of("pit")
    step(judge, [-6.20, 0.90], 0.20, feet_near(-6.20, 0.90, 0.02))
    step(judge, [-5.10, 0.90], 0.20, feet_near(-5.10, 0.90, 0.02))
    assert bool(judge.result()["pit_ground"][0])
    judge = judge_of("pit")
    step(judge, [-6.20, 0.90], 0.20, feet_near(-6.20, 0.90, 0.02))
    step(judge, [-6.20, 1.20], 0.20, feet_near(-6.20, 1.20, 0.02))
    assert not bool(judge.result()["pit_ground"][0]), judge.result()
    print("[OK] robocon2027 field judge")


if __name__ == "__main__":
    main()
