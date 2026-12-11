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


def frames(judge, base_xs, base_y=4.0, foot_z=0.02, base_z=0.3):
    for base_x in base_xs:
        feet = torch.tensor([[[base_x - 0.1, base_y - 0.1, foot_z], [base_x - 0.1, base_y + 0.1, foot_z],
                              [base_x + 0.3, base_y - 0.1, foot_z], [base_x + 0.3, base_y + 0.1, foot_z]]])
        judge.update(torch.tensor([[base_x, base_y]]), torch.tensor([base_z]), feet, torch.tensor([False]))
    return judge.result()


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

    # 高墙：越过出口即通过；横向绕行在带内计违规。
    judge = course_judge("wall", table, 9, 1, "cpu")
    judge.reset(torch.tensor([ENTRY]))
    assert bool(frames(judge, [3.0, 3.4, 4.0], foot_z=0.3)["pass"][0])
    judge = course_judge("wall", table, 9, 1, "cpu")
    judge.reset(torch.tensor([ENTRY]))
    assert bool(frames(judge, [2.9, 3.02, 3.4], base_y=4.6, foot_z=0.3)["lateral_violation"][0])

    # 梅花桩：逐块接触且越过出口；块边缘（中心 +0.1 m）必须算接触。
    judge = course_judge("stepping", table, 9, 1, "cpu")
    judge.reset(torch.tensor([ENTRY]))
    for forward, lateral, top, size in rows_meta[-1]["stepping"]["blocks"]:
        center = (ENTRY[0] + forward, ENTRY[1] + lateral)
        feet = torch.tensor([[[*center, top], [*center, top], [*center, top], [*center, top]]])
        judge.update(torch.tensor([[center[0], 4.0]]), torch.tensor([0.2]), feet, torch.tensor([False]))
    assert bool(frames(judge, [7.0, 7.1], foot_z=0.1)["pass"][0])
    judge = course_judge("stepping", table, 9, 1, "cpu")
    judge.reset(torch.tensor([ENTRY]))
    block = rows_meta[-1]["stepping"]["blocks"][0]
    edge = (ENTRY[0] + block[0] + block[3] / 2, ENTRY[1] + block[1], block[2])
    feet = torch.tensor([[list(edge), [3.0, 4.0, 0.2], [3.0, 4.0, 0.2], [3.0, 4.0, 0.2]]])
    judge.update(torch.tensor([[edge[0], 4.0]]), torch.tensor([0.2]), feet, torch.tensor([False]))
    assert bool(judge.block_seen[0, 0]), "foot on block edge must count"
    judge = course_judge("stepping", table, 9, 1, "cpu")
    judge.reset(torch.tensor([ENTRY]))
    assert bool(frames(judge, [3.0, 4.0, 7.0], foot_z=0.1)["missed"][0])

    # 限高框架：同一机身高度在第 0 行（净高 0.55）不违规，第 9 行（0.29）违规。
    for row, expected in ((0, False), (9, True)):
        judge = course_judge("frame", table, row, 1, "cpu")
        judge.reset(torch.tensor([ENTRY]))
        judge.update(torch.tensor([[3.02, 4.0]]), torch.tensor([0.40]),
                     torch.tensor([[[3.02, 3.9, 0.3]] * 4]), torch.tensor([False]))
        assert bool(judge.result()["height_violation"][0]) is expected, (row, judge.result())

    # 沟壑：沟底两足触地违规。
    judge = course_judge("gully", table, 9, 1, "cpu")
    judge.reset(torch.tensor([ENTRY]))
    assert bool(frames(judge, [3.0, 4.2, 4.6], foot_z=0.02)["ground_violation"][0])

    # 砖木坑：坑内允许矩形地面豁免，坑外地面违规。
    judge = course_judge("pit", table, 9, 1, "cpu")
    judge.reset(torch.tensor([ENTRY]))
    inside = torch.tensor([[[3.4, 4.0, 0.02], [3.4, 4.0, 0.02], [3.6, 4.0, 0.02], [3.6, 4.0, 0.02]]])
    judge.update(torch.tensor([[3.5, 4.0]]), torch.tensor([0.2]), inside, torch.tensor([False]))
    assert not bool(judge.result()["ground_violation"][0]), "pit floor must be allowed"
    judge = course_judge("pit", table, 9, 1, "cpu")
    judge.reset(torch.tensor([ENTRY]))
    outside = torch.tensor([[[3.4, 1.0, 0.02], [3.4, 1.0, 0.02], [3.6, 1.0, 0.02], [3.6, 1.0, 0.02]]])
    judge.update(torch.tensor([[3.5, 1.0]]), torch.tensor([0.2]), outside, torch.tensor([False]))
    assert bool(judge.result()["ground_violation"][0]), "ground outside pit must fail"
    print("[OK] robocon2027 course asset, per-row meta and unified judge")


if __name__ == "__main__":
    main()
