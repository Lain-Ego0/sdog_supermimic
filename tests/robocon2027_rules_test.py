# Copyright (c) 2026-2027 zh
"""
内容：
    ROBOCON2027 统一规则表的 CPU 回归：逐行参数、代理标记与 CourseJudge 通过/失败口径。

用法：
    .venv/bin/python -B tests/robocon2027_rules_test.py
"""

import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.sdog_supermimic.mdp.course_rules import CourseJudge, CourseRuleTable
from src.tasks.locomotion.sdog_supermimic.mdp.families import terrain_families

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "src/assets/terrains/robocon2027_course10_meta.json"
ENTRY = (3.0, 4.0, 0.0)


def judge_of(table, family, row=9):
    judge = CourseJudge(table, row, table.family_names.index(family), 1, "cpu")
    judge.reset(torch.tensor([ENTRY]))
    return judge


def frames(judge, base_xs, base_y=4.0, foot_z=0.02, base_z=0.3):
    for base_x in base_xs:
        feet = torch.tensor([[[base_x - 0.1, base_y - 0.1, foot_z], [base_x - 0.1, base_y + 0.1, foot_z],
                              [base_x + 0.3, base_y - 0.1, foot_z], [base_x + 0.3, base_y + 0.1, foot_z]]])
        judge.update(torch.tensor([[base_x, base_y]]), torch.tensor([base_z]), feet, torch.tensor([False]))
    return judge.result()


def main() -> None:
    payload = json.loads(META.read_text(encoding="utf-8"))
    names = terrain_families("robocon").names
    table = CourseRuleTable(payload, names, device="cpu")
    assert table.rows == 10 and tuple(table.columns) == tuple(payload["columns"])
    # 代理口径必须显式标出，不能把课程通过率当规则通过率。
    assert bool(table.proxy[9, names.index("gully")])
    assert bool(table.proxy[9, names.index("pit")])
    assert not bool(table.proxy[9, names.index("wall")])

    judge = judge_of(table, "wall")
    assert bool(frames(judge, [3.0, 3.4, 4.0], foot_z=0.3)["pass"][0])
    judge = judge_of(table, "wall")
    assert not bool(frames(judge, [3.0, 3.4], foot_z=0.3)["pass"][0])

    judge = judge_of(table, "gully")
    assert bool(frames(judge, [3.0, 5.0, 5.4], foot_z=0.4)["pass"][0])
    judge = judge_of(table, "gully")
    assert bool(frames(judge, [3.0, 4.2, 4.6], foot_z=0.02)["ground_violation"][0])

    judge = judge_of(table, "plank")
    assert bool(frames(judge, [3.0, 5.0, 6.5], foot_z=0.1)["pass"][0])
    judge = judge_of(table, "plank")
    assert bool(frames(judge, [3.0, 5.0], base_y=4.5, foot_z=0.02)["lateral_violation"][0])

    judge = judge_of(table, "tires")
    assert bool(frames(judge, [3.0, 5.0, 5.8], foot_z=0.165)["pass"][0])

    # 第 0 行与第 9 行必须使用不同块尺寸，不能用规则行 meta 判简单行。
    easy = judge_of(table, "stepping", 0)
    block = payload["families_by_row"][0]["stepping"]["blocks"][0]
    center = (ENTRY[0] + block[0], ENTRY[1] + block[1])
    feet = torch.tensor([[[*center, block[2]]] * 4])
    easy.update(torch.tensor([[center[0], 4.0]]), torch.tensor([0.2]), feet, torch.tensor([False]))
    assert bool(easy.block_seen[0, 0])
    assert not bool(easy.block_seen[0, 1]), "row-0 block size/top must not be confused with row 9"
    print("[OK] robocon2027 unified rule table")


if __name__ == "__main__":
    main()
