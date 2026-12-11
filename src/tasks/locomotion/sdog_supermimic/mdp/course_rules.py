# Copyright (c) 2026-2027 zh
"""
内容：
    逐难度行课程判据的唯一实现：从 course meta 装配 (row, family) 张量，
    训练、单障碍评测与测试共用同一套出口/横向/触地/限高/梅花桩判据。

用法：
    由 SdogReferenceTaskModel 与 scripts/eval_robocon2027.py 构造；
    代码只接受 families_by_row schema，缺失字段直接报错。
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


MAX_BLOCKS = 6
MAX_BEAMS = 3
FRAME_BASE_HALF_HEIGHT = 0.044
GROUND_CLEARANCE_M = 0.03
BLOCK_XY_TOLERANCE = 0.03
BLOCK_Z_LOW = 0.03
BLOCK_Z_HIGH = 0.06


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
        self.allow_count = tensor(shape, torch.long)
        self.goal_enabled = tensor(shape, torch.bool)
        self.goal_forward = tensor(shape)
        self.proxy = tensor(shape, torch.bool)
        self.blocks = tensor((*shape, MAX_BLOCKS, 4))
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
                self.allow_count[row, family] = len(rects)
                self.goal_enabled[row, family] = meta["goal"] is not None
                self.goal_forward[row, family] = meta["goal_forward"]
                self.proxy[row, family] = meta["proxy"]
                blocks = meta["blocks"]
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

    def terrace_contact(self, feet_world, origin, row, family, clearance_m) -> tuple[torch.Tensor, torch.Tensor]:
        feet_forward = feet_world[..., 0] - self._origin_xy(origin)[:, None, 0]
        feet_lateral = feet_world[..., 1] - self._origin_xy(origin)[:, None, 1]
        rect = self.allow_rects[row, family]
        inside_a = ((feet_forward >= rect[:, None, 0, 0]) & (feet_forward <= rect[:, None, 0, 1])
                    & (feet_lateral >= rect[:, None, 0, 2]) & (feet_lateral <= rect[:, None, 0, 3]))
        inside_b = ((feet_forward >= rect[:, None, 1, 0]) & (feet_forward <= rect[:, None, 1, 1])
                    & (feet_lateral >= rect[:, None, 1, 2]) & (feet_lateral <= rect[:, None, 1, 3]))
        allowed = ((inside_a & (self.allow_count[row, family] >= 1)[:, None])
                   | (inside_b & (self.allow_count[row, family] >= 2)[:, None]))
        in_band = ((feet_forward >= self.ground_low[row, family][:, None])
                   & (feet_forward <= self.ground_high[row, family][:, None]))
        on_ground = ((feet_world[..., 2] < self.ground_z[row, family][:, None] + clearance_m)
                     & in_band & ~allowed)
        return self.ground_check[row, family] & (on_ground.sum(-1) >= 2), on_ground

    def soft_terrace(self, feet_world, origin, row, family, clearance_m, *, softness=0.01) -> torch.Tensor:
        feet_forward = feet_world[..., 0] - self._origin_xy(origin)[:, None, 0]
        feet_lateral = feet_world[..., 1] - self._origin_xy(origin)[:, None, 1]
        rect = self.allow_rects[row, family]
        inside_a = ((feet_forward >= rect[:, None, 0, 0]) & (feet_forward <= rect[:, None, 0, 1])
                    & (feet_lateral >= rect[:, None, 0, 2]) & (feet_lateral <= rect[:, None, 0, 3]))
        inside_b = ((feet_forward >= rect[:, None, 1, 0]) & (feet_forward <= rect[:, None, 1, 1])
                    & (feet_lateral >= rect[:, None, 1, 2]) & (feet_lateral <= rect[:, None, 1, 3]))
        allowed = ((inside_a & (self.allow_count[row, family] >= 1)[:, None])
                   | (inside_b & (self.allow_count[row, family] >= 2)[:, None]))
        on_ground = torch.sigmoid((self.ground_z[row, family][:, None] + clearance_m - feet_world[..., 2])
                                  / softness)
        in_band = (torch.sigmoid((feet_forward - self.ground_low[row, family][:, None]) / 0.02)
                   * torch.sigmoid((self.ground_high[row, family][:, None] - feet_forward) / 0.02))
        violating = on_ground * in_band * (~allowed).float()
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

    def block_contacts(self, feet_world, origin, row, family) -> torch.Tensor:
        feet_forward = feet_world[..., 0] - self._origin_xy(origin)[:, None, 0]
        feet_lateral = feet_world[..., 1] - self._origin_xy(origin)[:, None, 1]
        blocks = self.blocks[row, family]  # (N, M, 4)
        size = blocks[..., 3][:, None, :]
        dx = (feet_forward[:, :, None] - blocks[..., 0][:, None, :]).abs()
        dy = (feet_lateral[:, :, None] - blocks[..., 1][:, None, :]).abs()
        feet_z = feet_world[..., 2][:, :, None]
        on_block = ((dx <= size / 2 + BLOCK_XY_TOLERANCE)
                    & (dy <= size / 2 + BLOCK_XY_TOLERANCE)
                    & (feet_z >= blocks[..., 2][:, None, :] - BLOCK_Z_LOW)
                    & (feet_z <= blocks[..., 2][:, None, :] + BLOCK_Z_HIGH))
        return (on_block & self.block_mask[row, family][:, None, :]).any(-2)


class CourseJudge:
    """按单个 (row, family) 累积一个回合的规则判据，供单障碍评测与测试使用。"""

    def __init__(self, table: CourseRuleTable, row: int, family: int, num_envs: int, device="cpu"):
        self.table = table
        self.row = torch.full((num_envs,), int(row), dtype=torch.long, device=device)
        self.family = torch.full((num_envs,), int(family), dtype=torch.long, device=device)
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.origin = torch.zeros((num_envs, 3), device=device)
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
        self.crossed.zero_()
        self.ground.zero_()
        self.lateral.zero_()
        self.height.zero_()
        self.block_seen.zero_()
        self.max_lateral.zero_()

    def update(self, base_xy, base_z, feet_world, terminated) -> None:
        local = base_xy - self.origin[:, :2]
        self.crossed |= (local[:, 0] > self.table.goal_forward[self.row, self.family]) & ~terminated
        self.lateral |= self.table.lateral_excursion(base_xy, self.origin, self.row, self.family) & ~terminated
        terrace, _ = self.table.terrace_contact(feet_world, self.origin, self.row, self.family, GROUND_CLEARANCE_M)
        self.ground |= terrace & ~terminated
        self.height |= self.table.frame_violation(base_xy, base_z, self.origin, self.row, self.family) & ~terminated
        self.block_seen |= self.table.block_contacts(feet_world, self.origin, self.row, self.family)
        self.max_lateral = torch.maximum(self.max_lateral, local[:, 1].abs())

    def result(self) -> dict[str, torch.Tensor | bool]:
        required = self.table.block_mask[self.row, self.family]
        missed = (required & ~self.block_seen).any(-1)
        passed = (self.crossed & ~self.ground & ~self.lateral & ~self.height & ~missed)
        return {"pass": passed, "crossed": self.crossed, "ground_violation": self.ground,
                "lateral_violation": self.lateral, "height_violation": self.height,
                "missed": missed, "max_lateral": self.max_lateral, "proxy": self.proxy}
