# Copyright (c) 2026-2027 zh
"""
内容：
    完整地图分段判据（mdp/field_rules.py）的合成轨迹单元测试，覆盖出口平面、
    横向判据带、框架净高、沟壑逐级台阶、梅花桩、绕桩及回合隔离。纯 CPU，不启动仿真。

用法：
    .venv/bin/python -B tests/robocon2027_field_judge_test.py
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.trajectory import WaypointController, load_route  # noqa: E402
from src.tasks.locomotion.sdog_supermimic.mdp.field_rules import ROUTE_RULES, SegmentJudge  # noqa: E402



def judge_of(name):
    return SegmentJudge(ROUTE_RULES[name], 1, "cpu")


def step(judge, base, base_z, feet, contact=(True,) * 4, terminated=False, truncated=False):
    judge.update(torch.tensor([base], dtype=torch.float32), torch.tensor([base_z]),
                 torch.tensor([feet], dtype=torch.float32), torch.tensor([contact]),
                 torch.tensor([terminated]), torch.tensor([truncated]))


def feet_near(x, y, z, dx=0.2):
    return [[x - dx, y - 0.1, z], [x - dx, y + 0.1, z], [x + dx, y - 0.1, z], [x + dx, y + 0.1, z]]


def check_route():
    # 录像中机器人越过桥头首点但偏离约 20 cm 时，旧前视会回跳并令前进速度归零。
    ctrl = WaypointController([(-3.8, 2), (-2.6, 2), (0.2, 2)], "cpu").expand(2)
    for x in (-3.1, -3.03, -2.5):
        command = ctrl.forward_command(torch.tensor([[x, 2.2], [-4.3, 2.0]]), torch.zeros(2), 0.5, 0.4, 0.14, 0.5)
        assert command[0, 0] > 0.45 and command[0, 2] < 0 and command[0, 1] == 0
    assert ctrl.index.tolist() == [2, 0]
    # 出口有横偏时不能只凭纵向越线到达，回正后也不必掉头。
    for y in (2.2, 2.05):
        ctrl.forward_command(torch.tensor([[0.4, y], [-4.2, 2.0]]), torch.zeros(2), 0.5, 0.4, 0.14)
        assert ctrl.done.tolist() == [y < 2.14, False]
    west = WaypointController([(1, 0), (-1, 0)], "cpu")
    cmd = west.forward_command(torch.tensor([[0.0, 0.1]]), torch.tensor([torch.pi]), 0.5, 0.4)
    assert cmd[0, 0] > 0 and cmd[0, 2] > 0

    # 新路线按实际行进方向逐桩过圆，不能只靠收尾点命中。
    route = load_route(ROOT / "tools/trajectories/omni_loop.json")
    assert [leg.rule for leg in route.legs if leg.rule] == [
        "gully_ramp", "pit", "plank_east", "wall", "stepping", "slalom_reverse", "frame",
        "tires_west", "gully", "gully_ramp"]
    # 轮胎末端虽有横偏，也应在第一阶之前交接，避免下一段漏记实踩。
    tires = next(leg for leg in route.legs if leg.rule == "tires_west")
    exit_ctrl = WaypointController(tires.waypoints, "cpu")
    for x in (-3.59, -3.63):
        exit_ctrl.forward_command(torch.tensor([[x, -2.21]]), torch.tensor([torch.pi]), tires.speed,
                                  tires.wz_cap, tires.tolerance, tires.min_speed)
        assert exit_ctrl.done.item() == (x < ROUTE_RULES["tires_west"].cross)
    assert tires.tolerance < ROUTE_RULES["gully"].half
    slalom = next(leg for leg in route.legs if leg.rule == "slalom_reverse")
    judge = judge_of(slalom.rule)
    assert slalom.tolerance <= judge.segment.target_radius
    for x, y in slalom.waypoints:
        step(judge, [x, y], 0.28, feet_near(x, y, 0.018))
    assert judge.result()["pass"].item()


def main():
    check_route()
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

    # 限高框架：机身几何高度仅作诊断，不据此推断撞移。
    judge = judge_of("frame_w")
    step(judge, [1.00, -2.02], 0.40, feet_near(1.00, -2.02, 0.02))
    assert bool(judge.result()["height_violation"][0])
    step(judge, [1.85, -2.02], 0.25, feet_near(1.85, -2.02, 0.02))
    assert judge.result()["pass"].item()
    judge = judge_of("frame_w")
    step(judge, [1.00, -2.02], 0.20, feet_near(1.00, -2.02, 0.02))
    assert not bool(judge.result()["height_violation"][0])

    # 沟壑：漏任意一级都失败。越线前足端掠过或只碰到立面都不能得分。
    judge = judge_of("gully")
    step(judge, [-4.50, -2.0], 0.40, feet_near(-4.50, -2.0, 0.40))
    step(judge, [-6.35, -2.0], 0.40, feet_near(-6.35, -2.0, 0.40))
    assert judge.result()["missed_step"].item() and not judge.result()["pass"].item()
    judge = judge_of("gully")
    step(judge, [-4.16, -2], 0.4, feet_near(-4.16, -2, 0.138, dx=0.1), contact=(False,) * 4)
    step(judge, [-4.16, -2], 0.4, feet_near(-4.16, -2, 0.21, dx=0.1))
    step(judge, [-4.48, -2], 0.4, feet_near(-4.48, -2, 0.258, dx=0.1))
    step(judge, [-6.0, -2], 0.4, feet_near(-6, -2, 0.38))
    assert judge.steps.tolist() == [[False, True]] and not judge.result()["pass"].item()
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
    # 到达航点半径内但尚未越过东侧短边不能通过。
    step(judge, [-6.2, 1.8], 0.40, feet_near(-6.2, 1.8, 0.12))
    step(judge, [-4.8, 1.95], 0.40, feet_near(-4.8, 1.95, 0.12))
    assert not judge.crossed.item()
    step(judge, [-4.69, 1.95], 0.40, feet_near(-4.69, 1.95, 0.12))
    assert judge.result()["pass"].item()

    # 轮胎孔内允许触地，矩形外两足实际触地才失败。
    judge = judge_of("tires")
    step(judge, [-2, -2], 0.35, feet_near(-2, -2, 0.018))
    feet = feet_near(-2, -1.5, 0.018)
    step(judge, [-2, -1.5], 0.35, feet, contact=(True, False, True, True))
    assert not judge.finished.item()
    step(judge, [-2, -1.5], 0.35, feet)
    assert judge.ground.item() and judge.finished.item()

    # 六块梅花桩必须逐一有足底接触，越线后的下一回合不允许补分。
    for touches in (True, False):
        judge = judge_of("stepping")
        for i, (x, y) in enumerate(judge.segment.blocks):
            step(judge, [x, 2], 0.4, [[x, y, 0.118]] * 4, contact=(touches or i != 0,) * 4)
        step(judge, [6.8, 2], 0.35, feet_near(6.8, 2, 0.02))
        step(judge, [3.825, 2], 0.4, [[3.825, 2.2, 0.118]] * 4)
        assert judge.result()["pass"].item() == touches

    # 分批越线、摔倒、截断。失败同帧越线不算成功，完成后不再采集新的横向偏移。
    judge = SegmentJudge(ROUTE_RULES["wall"], 4, "cpu")
    for x, y, ended, timeout in [
        ([1.8, 1.8, 1, 1], [2] * 4, [False, True, False, False], [False, False, True, False]),
        ([1, 1.8, 1.8, 1.8], [3, 2, 2, 2], [True, False, False, False], [False] * 4),
    ]:
        judge.update(torch.tensor([x, y]).T, torch.full((4,), 0.35), torch.zeros(4, 4, 3),
                     torch.zeros(4, 4, dtype=torch.bool), torch.tensor(ended), torch.tensor(timeout))
    assert judge.result()["pass"].tolist() == [True, False, False, True]
    assert judge.finished.all() and not judge.max_lateral.any()

    # 绕桩须交替绕行，触及三个圆形区仍不足以证明通过；投影跨桩无需足端接触。
    for route, bad_turn in (("slalom", False), ("slalom", True), ("slalom_reverse", False)):
        judge = judge_of(route)
        for i, (x, y) in enumerate(judge.segment.waypoints):
            if bad_turn and i == 2:
                y = -1.35
            step(judge, [x, y], 0.3, feet_near(x, y, 0.018))
        assert judge.result()["pass"].item() == (not bad_turn), judge.result()
    judge = judge_of("slalom")
    step(judge, [3.3, -1.7], 0.3, [[3.3, -2.0, 0.18]] * 4, contact=(False,) * 4)
    assert judge.stepped_post.item()
    print("[OK] robocon2027 field judge")


if __name__ == "__main__":
    main()
