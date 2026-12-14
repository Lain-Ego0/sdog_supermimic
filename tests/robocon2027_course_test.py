# Copyright (c) 2026-2027 zh
"""
内容：
    ROBOCON2027 逐行课程资产、meta 与统一规则判据的 CPU 单元测试。

用法：
    .venv/bin/python -B tests/robocon2027_course_test.py
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.sdog_supermimic.mdp.course_rules import CourseRuleTable
from src.tasks.locomotion.sdog_supermimic.mdp.families import terrain_families
from src.tasks.locomotion.sdog_supermimic.mdp.robocon2027_rules import course_judge

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "src/assets/terrains/robocon2027_course10_meta.json"
ASSET_PATH = ROOT / "src/assets/terrains/robocon2027_course10.npz"
FAMILIES = terrain_families("robocon").names
ENTRY = (3.0, 4.0, 0.0)


def judge_of(table, family, row=9):
    judge = course_judge(family, table, row, 1, "cpu")
    judge.reset(torch.tensor([ENTRY]))
    return judge


def frames(judge, base_xs, base_y=4.0, foot_z=0.018, base_z=0.3, *, terminated=False, contact=True):
    for base_x in base_xs:
        feet = torch.tensor([[[base_x + dx, base_y + dy, foot_z] for dx in (-0.1, 0.3) for dy in (-0.1, 0.1)]])
        judge.update(torch.tensor([[base_x, base_y]]), torch.tensor([base_z]), feet, torch.tensor([terminated]),
                     torch.full((1, 4), contact))
    return judge.result()


def touch(judge, x, y, z, *, contact=True, terminated=False):
    """仅第一足到达指定位置，其余三足悬空。"""
    feet = torch.tensor([[[x, y, z]] + [[3.0, 4.0, 0.2]] * 3])
    judge.update(torch.tensor([[x, 4.0]]), torch.tensor([0.3]), feet, torch.tensor([terminated]),
                 torch.tensor([[contact, False, False, False]]))


def main() -> None:
    payload = json.loads(META_PATH.read_text(encoding="utf-8"))
    columns = tuple(payload["columns"])
    rows_meta = payload["families_by_row"]
    assert payload["rows"] == 10 and len(rows_meta) == 10
    assert payload["families"] == rows_meta[-1]
    for row, entries in enumerate(rows_meta):
        assert tuple(entries) == columns, (row, entries.keys())
        for name, meta in entries.items():
            for key in ("entry", "span", "approach", "spawn_z", "ground_z", "lane_half", "lateral_band",
                        "ground_band", "allow_rects", "goal", "goal_forward", "blocks", "beams",
                        "clearance", "proxy"):
                assert key in meta, (row, name, key)

    # 逐行差异：同一族的净高/桩块尺寸必须随难度变化。
    assert abs(rows_meta[0]["frame"]["clearance"] - 0.55) < 1e-9
    assert abs(rows_meta[8]["frame"]["clearance"] - 0.29) < 1e-9
    assert abs(rows_meta[0]["stepping"]["blocks"][0][3] - 0.30) < 1e-9
    assert abs(rows_meta[8]["stepping"]["blocks"][0][3] - 0.20) < 1e-9
    assert abs(rows_meta[0]["stepping"]["blocks"][0][2] - 0.05) < 1e-9
    assert abs(rows_meta[8]["stepping"]["blocks"][0][2] - 0.10) < 1e-9

    with np.load(ASSET_PATH) as asset:
        assert int(asset["num_rows"]) == 10 and int(asset["num_cols"]) == len(columns)
        assert tuple(asset["columns"].tolist()) == columns
        # 第 9 行关键几何与地图 XML 对齐。
        frame = asset["r9c1"][:, :6]
        beams = sorted({round((box[0] + box[2]) / 2, 3) for box in frame if box[5] > 0.28})
        assert beams == [3.02, 3.44, 3.86], beams
        wall = asset["r9c2"][:, :6]
        assert [(round((box[0] + box[2]) / 2, 3), round(box[5], 3)) for box in wall if box[5] > 0.01] == [(3.04, 0.3)]
        stepping = asset["r9c7"][:, :6]
        blocks = sorted((round((box[0] + box[2]) / 2 - 3.0, 3), round((box[1] + box[3]) / 2 - 4.0, 3))
                        for box in stepping if 0.0 < box[5] <= 0.11 and (box[2] - box[0]) < 0.5)
        assert blocks == [(1.0, 0.2), (1.3, -0.2), (1.6, 0.2), (1.9, -0.2), (2.2, 0.2), (2.5, -0.2)], blocks
        assert abs(asset["r9c4t"][:, :, 2].max() - 0.36) < 1e-9
        assert len(asset["r9c6t"]) == 256 and len(asset["r9c5"]) > 800

    table = CourseRuleTable(payload, FAMILIES, device="cpu")
    assert table.rows == 10 and table.columns == columns
    for skill in ("wall_curriculum", "gully_rev_curriculum", "stepping_curriculum"):
        path = ROOT / f"src/assets/terrains/robocon2027_{skill}_meta.json"
        skill_payload = json.loads(path.read_text(encoding="utf-8"))
        skill_table = CourseRuleTable(skill_payload, FAMILIES, device="cpu")
        assert skill_table.rows == skill_payload["rows"], skill

    assert table.proxy[9, FAMILIES.index("gully")] and table.proxy[9, FAMILIES.index("pit")]
    assert not table.proxy[9, FAMILIES.index("wall")]
    check_route(table)
    check_stepping(table, rows_meta)
    check_gully(table)
    print("[OK] robocon2027 course asset, per-row meta and unified judge")


def check_route(table):
    # 高墙允许跳越。过线后冻结结果，失败当步或失败后越线均不得补记通过。
    judge = judge_of(table, "wall")
    assert not frames(judge, [3.0, 3.4], foot_z=0.3)["pass"][0]
    assert frames(judge, [4.0], foot_z=0.3)["pass"][0]
    assert frames(judge, [3.02], base_y=4.6, terminated=True)["pass"][0]
    judge = judge_of(table, "wall")
    assert not frames(judge, [4.0], terminated=True)["pass"][0]
    assert not frames(judge, [4.1])["crossed"][0]
    assert frames(judge_of(table, "wall"), [2.9, 3.02, 3.4], base_y=4.6, foot_z=0.3)["lateral_violation"][0]

    assert frames(judge_of(table, "plank"), [3.0, 5.0, 6.5], foot_z=0.118)["pass"][0]
    assert frames(judge_of(table, "plank"), [3.0, 5.0], base_y=4.5)["lateral_violation"][0]
    assert frames(judge_of(table, "tires"), [3.0, 5.0, 5.8], foot_z=0.183)["pass"][0]

    # 净高超限仅记录，不能将几何超高当作撞移框架。
    for row, expected in ((0, False), (9, True)):
        result = frames(judge_of(table, "frame", row), [3.02, 4.5], base_z=0.40)
        assert result["pass"][0]
        assert bool(result["height_violation"][0]) is expected

    # 砖木坑内允许踏地，坑外两足落地违规。
    assert not frames(judge_of(table, "pit"), [3.5])["ground_violation"][0]
    assert frames(judge_of(table, "pit"), [3.5], base_y=1.0)["ground_violation"][0]


def check_stepping(table, rows_meta):
    easy = judge_of(table, "stepping", 0)
    x, y, top, size = rows_meta[0]["stepping"]["blocks"][0]
    touch(easy, ENTRY[0] + x + size / 2, ENTRY[1] + y, top + 0.018)
    assert easy.block_seen[0, 0] and not easy.block_seen[0, 1]

    # 规则行的桩边缘接触有效，悬空擦过和侧碰无效。
    blocks = rows_meta[-1]["stepping"]["blocks"]
    x, y, top, size = blocks[0]
    edge_x, center_y = ENTRY[0] + x + size / 2, ENTRY[1] + y
    judge = judge_of(table, "stepping")
    touch(judge, edge_x, center_y, top + 0.018, contact=False)
    touch(judge, edge_x, center_y, top - 0.01)
    touch(judge, edge_x + 0.01, center_y, top + 0.018)
    assert not judge.block_seen.any()
    touch(judge, edge_x, center_y, top + 0.018)
    assert judge.block_seen[0, 0]
    for x, y, top, _ in blocks[1:]:
        touch(judge, ENTRY[0] + x, ENTRY[1] + y, top + 0.018)
    assert frames(judge, [7.0, 7.1], foot_z=0.118)["pass"][0]

    judge = judge_of(table, "stepping")
    result = frames(judge, [3.0, 4.0, 7.0], foot_z=0.118)
    assert result["missed"][0] and not result["pass"][0]
    judge = judge_of(table, "stepping")
    touch(judge, edge_x, center_y, 0.118, terminated=True)
    for x, y, top, _ in blocks[1:]:
        touch(judge, ENTRY[0] + x, ENTRY[1] + y, top + 0.018)
    assert judge.block_seen[0, 0] and judge.block_seen.sum() == 1


def check_gully(table):
    # 同一足端高度，悬空不算踏地，终止当步的违规仍需记录。
    judge = judge_of(table, "gully")
    assert not frames(judge, [4.2], contact=False)["ground_violation"][0]
    touch(judge, 4.2, 4.0, 0.018)
    assert not judge.result()["ground_violation"][0]
    assert frames(judge, [4.2], terminated=True)["ground_violation"][0]
    judge = judge_of(table, "gully")
    result = frames(judge, [3.0, 5.0, 5.4], foot_z=0.4)
    assert result["missed_step"][0] and not result["pass"][0]
    judge = judge_of(table, "gully")
    touch(judge, 3.16, 4.0, 0.138)
    touch(judge, 3.48, 4.0, 0.258)
    assert frames(judge, [5.0, 5.4], foot_z=0.4)["pass"][0]


if __name__ == "__main__":
    main()
