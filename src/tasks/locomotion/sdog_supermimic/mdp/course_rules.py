# Copyright (c) 2026-2027 zh
"""
内容：
    逐难度行课程判据的唯一实现：从 course meta 装配 (row, family) 张量，
    训练、单障碍评测与测试共用出口、横向、触地、限高和顶面接触判据。

用法：
    由 SdogReferenceTaskModel 与 scripts/eval_robocon2027.py 构造；
    代码只接受 families_by_row schema，缺失字段直接报错。
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .parkour_terrains import terrain_asset
from .reference_state import CONTACT_FOUND


MAX_BLOCKS = 6
MAX_BEAMS = 3
FRAME_BASE_HALF_HEIGHT = 0.044
GROUND_CLEARANCE_M = 0.03
STAIR_FAMILIES = ("gully", "gully_rev")


def top_contact(foot_z, top_z, contact):
    """足端 site 位于半径 18 mm 的碰撞球心，足底与顶面高度允许 1 cm 误差。"""
    return contact & ((foot_z - top_z - 0.018).abs() <= 0.01)


class CourseRuleTable:
    """按 (row, family) 索引的规则参数；family 使用全局族号，未配置列保持禁用。"""

    def __init__(self, payload: dict, family_names: tuple[str, ...], *, device="cpu"):
        self.device = torch.device(device)
        self.columns = tuple(payload["columns"])
        rows_meta = payload["families_by_row"]
        self.rows = int(payload["rows"])
        if len(rows_meta) != self.rows:
            raise ValueError(f"families_by_row has {len(rows_meta)} rows, expected {self.rows}")
        missing = [name for name in self.columns if name not in family_names]
        if missing:
            raise ValueError(f"Course meta columns are not registered terrain families: {missing}")
        self.family_names = family_names
        shape = (self.rows, len(family_names))
        tensor = lambda value, dtype=torch.float32: torch.full(value, 0, dtype=dtype, device=self.device)
        self.approach_low = tensor(shape)
        self.approach_high = tensor(shape)
        self.span = tensor(shape)
        self.lane_half = tensor(shape)
        self.lateral_check = tensor(shape, torch.bool)
        self.lateral_low = tensor(shape)
        self.lateral_high = tensor(shape)
        self.ground_check = tensor(shape, torch.bool)
        self.ground_low = tensor(shape)
        self.ground_high = tensor(shape)
        self.ground_z = tensor(shape)
        self.allow_rects = tensor((*shape, 2, 4))
        self.allow_mask = tensor((*shape, 2), torch.bool)
        self.goal_enabled = tensor(shape, torch.bool)
        self.goal_forward = tensor(shape)
        self.proxy = tensor(shape, torch.bool)
        # 台阶和桩块共用六位接触记忆，每个目标记录中心、顶高和两个方向的尺寸。
        self.blocks = tensor((*shape, MAX_BLOCKS, 5))
        self.block_mask = tensor((*shape, MAX_BLOCKS), torch.bool)
        self.beams = tensor((*shape, MAX_BEAMS))
        self.beam_mask = tensor((*shape, MAX_BEAMS), torch.bool)
        self.clearance = tensor(shape)
        self.clearance_check = tensor(shape, torch.bool)
        for row, entries in enumerate(rows_meta):
            for name, meta in entries.items():
                family = family_names.index(name)
                self.approach_low[row, family] = meta["approach"][0]
                self.approach_high[row, family] = meta["approach"][1]
                self.span[row, family] = meta["span"]
                self.lane_half[row, family] = meta["lane_half"]
                lateral = meta["lateral_band"]
                self.lateral_check[row, family] = lateral is not None
                if lateral is not None:
                    self.lateral_low[row, family], self.lateral_high[row, family] = lateral
                ground = meta["ground_band"]
                self.ground_check[row, family] = ground is not None
                if ground is not None:
                    self.ground_low[row, family], self.ground_high[row, family] = ground
                self.ground_z[row, family] = meta["ground_z"]
                rects = list(meta["allow_rects"])
                if len(rects) > 2:
                    raise ValueError(f"Family {name} row {row} has more than two allowed ground rectangles")
                for index, rect in enumerate(rects):
                    self.allow_rects[row, family, index] = torch.tensor(rect, device=self.device)
                self.allow_mask[row, family, :len(rects)] = True
                self.goal_enabled[row, family] = meta["goal"] is not None
                self.goal_forward[row, family] = meta["goal_forward"]
                self.proxy[row, family] = meta["proxy"]
                blocks = [(x, y, z, size, size) for x, y, z, size in meta["blocks"]]
                if name in STAIR_FAMILIES:
                    # 反向课程各行的沟宽不同，按碰撞盒确定两级台阶，排除地面和等高平台。
                    boxes = terrain_asset(payload["asset"])[f"r{row}c{self.columns.index(name)}"]
                    steps = boxes[(boxes[:, 5] > meta["ground_z"]) & (boxes[:, 5] < boxes[:, 5].max())]
                    if len(steps) != 2:
                        raise ValueError(f"Expected two stair treads in {name} row {row}, got {len(steps)}")
                    ex, ey, _ = meta["entry"]
                    blocks = [((x0 + x1) / 2 - ex, (y0 + y1) / 2 - ey, top, x1 - x0, y1 - y0)
                              for x0, y0, x1, y1, _, top, _ in steps[steps[:, 0].argsort()]]
                if len(blocks) > MAX_BLOCKS:
                    raise ValueError(f"Family {name} row {row} has {len(blocks)} blocks > {MAX_BLOCKS}")
                for index, block in enumerate(blocks):
                    self.blocks[row, family, index] = torch.tensor(block, device=self.device)
                self.block_mask[row, family, :len(blocks)] = True
                beams = meta["beams"]
                if len(beams) > MAX_BEAMS:
                    raise ValueError(f"Family {name} row {row} has {len(beams)} beams > {MAX_BEAMS}")
                for index, beam in enumerate(beams):
                    self.beams[row, family, index] = beam
                self.beam_mask[row, family, :len(beams)] = True
                self.clearance_check[row, family] = meta["clearance"] is not None
                if meta["clearance"] is not None:
                    self.clearance[row, family] = meta["clearance"]

    @classmethod
    def from_file(cls, path: str | Path, family_names: tuple[str, ...], *, device="cpu"):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload, family_names, device=device)

    def _origin_xy(self, origin: torch.Tensor) -> torch.Tensor:
        return origin[..., :2]

    def _local(self, base_xy: torch.Tensor, origin: torch.Tensor) -> torch.Tensor:
        return base_xy - self._origin_xy(origin)

    def success(self, base_xy, origin, row, family, *, block_seen=None) -> torch.Tensor:
        local = self._local(base_xy, origin)
        passed = (self.goal_enabled[row, family] & (local[:, 0] >= self.goal_forward[row, family])
                  & (local[:, 1].abs() <= self.lane_half[row, family]))
        if block_seen is not None:
            required = self.block_mask[row, family]
            passed = passed & (~required.any(-1) | (block_seen | ~required).all(-1))
        return passed

    def lateral_excursion(self, base_xy, origin, row, family) -> torch.Tensor:
        local = self._local(base_xy, origin)
        inside = ((local[:, 0] >= self.lateral_low[row, family])
                  & (local[:, 0] <= self.lateral_high[row, family]))
        return self.lateral_check[row, family] & inside & (local[:, 1].abs() > self.lane_half[row, family])

    def _terrace_geometry(self, feet_world, origin, row, family):
        """真实与想象判据共用足端相对位置和允许落地区域。"""
        x, y = (feet_world[..., :2] - origin[:, None, :2]).unbind(-1)
        x0, x1, y0, y1 = self.allow_rects[row, family][:, None].unbind(-1)
        inside = ((x[..., None] >= x0) & (x[..., None] <= x1)
                  & (y[..., None] >= y0) & (y[..., None] <= y1))
        return x, (inside & self.allow_mask[row, family][:, None]).any(-1)

    def terrace_contact(self, feet_world, origin, row, family, clearance_m, contact) -> tuple[torch.Tensor, torch.Tensor]:
        feet_forward, allowed = self._terrace_geometry(feet_world, origin, row, family)
        in_band = ((feet_forward >= self.ground_low[row, family][:, None])
                   & (feet_forward <= self.ground_high[row, family][:, None]))
        on_ground = ((feet_world[..., 2] < self.ground_z[row, family][:, None] + clearance_m)
                     & in_band & ~allowed & contact)
        return self.ground_check[row, family] & (on_ground.sum(-1) >= 2), on_ground

    def soft_terrace(self, feet_world, origin, row, family, clearance_m, contact, *, softness=0.01) -> torch.Tensor:
        feet_forward, allowed = self._terrace_geometry(feet_world, origin, row, family)
        on_ground = torch.sigmoid((self.ground_z[row, family][:, None] + clearance_m - feet_world[..., 2])
                                  / softness)
        in_band = (torch.sigmoid((feet_forward - self.ground_low[row, family][:, None]) / 0.02)
                   * torch.sigmoid((self.ground_high[row, family][:, None] - feet_forward) / 0.02))
        violating = contact * on_ground * in_band * (~allowed).float()
        return self.ground_check[row, family] * torch.sigmoid((violating.sum(-1) - 1.5) / 0.25)

    def frame_violation(self, base_xy, base_z, origin, row, family) -> torch.Tensor:
        local = self._local(base_xy, origin)
        inside = ((local[:, 0] >= self.lateral_low[row, family])
                  & (local[:, 0] <= self.lateral_high[row, family]))
        top = base_z + FRAME_BASE_HALF_HEIGHT
        near = ((local[:, None, 0] - self.beams[row, family]).abs() < 0.06)
        violation = (near & (top[:, None] > self.clearance[row, family][:, None] + 0.005)
                     & self.beam_mask[row, family] & inside[:, None])
        return self.clearance_check[row, family] & violation.any(-1)

    def block_contacts(self, feet_world, origin, row, family, contact) -> torch.Tensor:
        blocks = self.blocks[row, family]
        feet_xy = feet_world[..., :2] - origin[:, None, :2]
        distance = (feet_xy[:, :, None, :] - blocks[:, None, :, :2]).abs()
        # 仅补偿世界坐标转局部坐标的浮点误差，不能把桩侧的触碰算作顶面接触。
        inside = (distance <= blocks[:, None, :, 3:] / 2 + 1e-6).all(-1)
        on_top = top_contact(feet_world[..., 2, None], blocks[:, None, :, 2], contact[..., None])
        return (inside & on_top).any(1) & self.block_mask[row, family]


class CourseJudge:
    """按单个 (row, family) 累积一个回合的规则判据，供单障碍评测与测试使用。"""

    def __init__(self, table: CourseRuleTable, row: int, family: int, num_envs: int, device="cpu"):
        self.table = table
        self.row = torch.full((num_envs,), int(row), dtype=torch.long, device=device)
        self.family = torch.full((num_envs,), int(family), dtype=torch.long, device=device)
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.origin = torch.zeros((num_envs, 3), device=device)
        self.stairs = table.family_names[family] in STAIR_FAMILIES
        self.finished = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.crossed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.ground = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.lateral = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.height = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.block_seen = torch.zeros((num_envs, MAX_BLOCKS), dtype=torch.bool, device=device)
        self.max_lateral = torch.zeros(num_envs, device=device)
        self.proxy = bool(table.proxy[row, family].item())

    def reset(self, origin: torch.Tensor) -> None:
        self.origin = origin.to(self.device).clone()
        if self.origin.dim() == 1:
            self.origin = self.origin.expand(self.num_envs, -1).clone()
        self.finished.zero_()
        self.crossed.zero_()
        self.ground.zero_()
        self.lateral.zero_()
        self.height.zero_()
        self.block_seen.zero_()
        self.max_lateral.zero_()

    def update_transition(self, task, result) -> None:
        """只读取复位前的终态。成功越线本身也可能触发环境终止，需与摔倒分开。"""
        final = result.final_state
        base = task.world_position(final)
        failed = (result.terminated & task.hard_termination(final)) | result.truncated
        self.update(base[:, :2], base[:, 2], task._feet_world(final.physical), failed,
                    final.physical[:, CONTACT_FOUND].bool())
        self.finished |= result.terminated

    def update(self, base_xy, base_z, feet_world, terminated, contact) -> None:
        """terminated 为当前步失败或截断，仍结算本步足端接触和违规。"""
        active = ~self.finished
        local = base_xy - self.origin[:, :2]
        self.crossed |= active & ~terminated & (local[:, 0] >= self.table.goal_forward[self.row, self.family])
        self.lateral |= active & self.table.lateral_excursion(base_xy, self.origin, self.row, self.family)
        terrace, _ = self.table.terrace_contact(feet_world, self.origin, self.row, self.family,
                                                GROUND_CLEARANCE_M, contact)
        self.ground |= active & terrace
        # 表 2 允许轻触限高框架，几何超高仅作为诊断，不能据此判定框架被撞移。
        self.height |= active & self.table.frame_violation(base_xy, base_z, self.origin, self.row, self.family)
        contacts = self.table.block_contacts(feet_world, self.origin, self.row, self.family, contact)
        self.block_seen |= active[:, None] & contacts
        self.max_lateral = torch.where(active, torch.maximum(self.max_lateral, local[:, 1].abs()), self.max_lateral)
        self.finished |= terminated | self.crossed | self.ground | self.lateral

    def result(self) -> dict[str, torch.Tensor | bool]:
        required = self.table.block_mask[self.row, self.family]
        missing = (required & ~self.block_seen).any(-1)
        passed = self.crossed & ~self.ground & ~self.lateral & ~missing
        return {"pass": passed, "crossed": self.crossed, "ground_violation": self.ground,
                "lateral_violation": self.lateral, "height_violation": self.height,
                "missed": missing & (not self.stairs), "missed_step": missing & self.stairs,
                "max_lateral": self.max_lateral, "proxy": self.proxy}
