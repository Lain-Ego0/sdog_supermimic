# Copyright (c) 2026-2027 zh
"""
内容：
    为 ROBOCON2027 逐障碍课程生成 0–8 行的程序化难度几何（第 9 行改用地图 XML 规则几何）。
    几何直接写在课程补丁局部坐标：入口 (3.0, 4.0)，通过方向 +x；难度 0 最易、1 等于规则尺寸。

用法：
    由 tools/build_robocon2027_course.py --rows 10 调用；本模块只生成单块补丁几何。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.random import default_rng

from tools.robocon2027_terrain.course import ENTRY_X, ENTRY_Y, PATCH_SIZE

FLOOR_BOTTOM = -0.4


def _lerp(low, high, difficulty):
    return low + (high - low) * difficulty


@dataclass
class ProceduralPatch:
    """程序化难度补丁：局部盒体/棱柱、出生高度与地板。"""

    boxes: list[tuple[float, float, float, float, float, float]]
    prisms: list[np.ndarray]
    prism_bottoms: list[float]
    spawn_z: float = 0.0

    def box(self, x0, y0, x1, y1, z0, z1):
        self.boxes.append((x0, y0, x1, y1, z0, z1))

    def prism(self, triangle, bottom):
        self.prisms.append(np.asarray(triangle, dtype=np.float64).reshape(3, 3))
        self.prism_bottoms.append(float(bottom))

    def ring(self, cx, cy, outer, inner, z0, z1, segments=16):
        angle = np.linspace(0.0, 2.0 * math.pi, segments + 1)
        cos, sin = np.cos(angle), np.sin(angle)
        for index in range(segments):
            quad = np.array([
                (cx + outer * cos[index], cy + outer * sin[index], z1),
                (cx + outer * cos[index + 1], cy + outer * sin[index + 1], z1),
                (cx + inner * cos[index + 1], cy + inner * sin[index + 1], z1),
                (cx + inner * cos[index], cy + inner * sin[index], z1),
            ])
            self.prism(quad[[0, 1, 2]], z0)
            self.prism(quad[[0, 2, 3]], z0)

    def floor(self):
        self.box(0.0, 0.0, PATCH_SIZE[0], PATCH_SIZE[1], FLOOR_BOTTOM, 0.0)


# ---------- 逐族几何 ----------

def _flat(patch, difficulty):
    del difficulty


def _wall(patch, difficulty):
    height = _lerp(0.10, 0.30, difficulty)
    patch.box(0.0, ENTRY_Y - 0.4, 0.08, ENTRY_Y + 0.4, 0.0, height)


def _frame(patch, difficulty):
    """限高框架：外框 + 中梁（与地图 XML 同布局），课程只缩放净高。"""
    clearance = _lerp(0.55, 0.29, difficulty)
    section, inner, lane = 0.04, 0.8, 0.42
    low, high = ENTRY_Y - lane, ENTRY_Y + lane
    for fx in (0.02, 0.86):
        for ly in (low, high):
            patch.box(fx - 0.02, ly - 0.02, fx + 0.02, ly + 0.02, 0.0, clearance)
    for ly in (low, high):
        patch.box(0.0, ly - 0.02, 0.88, ly + 0.02, clearance, clearance + section)
    for fx in (0.02, 0.86):
        patch.box(fx - 0.02, low - 0.02, fx + 0.02, high + 0.02, clearance, clearance + section)
    patch.box(0.42, low - 0.02, 0.46, high + 0.02, clearance, clearance + section)
    for ly in (low, high):
        patch.box(0.42, ly - 0.02, 0.46, ly + 0.02, 0.0, clearance)


def _gully(patch, difficulty):
    """台阶段：两级台阶→平台→0.36 m 沟→落台，入口在第一级台阶东缘。"""
    step = _lerp(0.06, 0.12, difficulty)
    gap = _lerp(0.18, 0.36, difficulty)
    low, high = ENTRY_Y - 0.4, ENTRY_Y + 0.4
    for index, (start, top) in enumerate(((0.0, step), (0.32, 2 * step))):
        patch.box(start, low, start + 0.32, high, 0.0, top)
    patch.box(0.64, low, 1.44, high, 0.0, 3 * step)
    patch.box(1.44 + gap, low, 2.24 + gap, high, 0.0, 3 * step)


def _gully_rev(patch, difficulty):
    """沟壑反向：启动平台→0.36 m 沟→平台→两级台阶下到地面。"""
    step = _lerp(0.06, 0.12, difficulty)
    gap = _lerp(0.18, 0.36, difficulty)
    height = 3 * step
    low, high = ENTRY_Y - 0.4, ENTRY_Y + 0.4
    patch.box(0.0, low, 0.8, high, 0.0, height)
    patch.box(0.8 + gap, low, 1.6 + gap, high, 0.0, height)
    patch.box(1.6 + gap, low, 1.92 + gap, high, 0.0, 2 * step)
    patch.box(1.92 + gap, low, 2.24 + gap, high, 0.0, step)
    patch.spawn_z = height


def _gully_ramp(patch, difficulty):
    """斜坡段：启动区 2 平台（0.8 m）+ 20° 斜坡，课程缩放平台高度。"""
    height = _lerp(0.18, 0.36, difficulty)
    length = height / math.tan(math.radians(20.0))
    low, high = ENTRY_Y - 0.4, ENTRY_Y + 0.4
    patch.box(-0.8, low, 0.0, high, 0.0, height)
    patch.prism([(0.0, low, height), (length, low, 0.0), (length, high, 0.0)], 0.0)
    patch.prism([(0.0, low, height), (length, high, 0.0), (0.0, high, height)], 0.0)
    patch.spawn_z = height


def _pit(patch, difficulty):
    """砖木坑：1.0×2.0 围栏坑 + 内部隔板 + 碎砖/木屑填充，课程缩放护栏与填充高度。"""
    fence = _lerp(0.08, 0.15, difficulty)
    fill = _lerp(0.03, 0.14, difficulty)
    thickness = 0.025
    low, high = ENTRY_Y - 0.5, ENTRY_Y + 0.5
    patch.box(0.0, low - thickness, thickness, high + thickness, 0.0, fence)
    patch.box(2.0, low - thickness, 2.0 + thickness, high + thickness, 0.0, fence)
    patch.box(0.0, low - thickness, 2.0, low, 0.0, fence)
    patch.box(0.0, high, 2.0, high + thickness, 0.0, fence)
    patch.box(0.0, ENTRY_Y, 2.0, ENTRY_Y + thickness, 0.0, fence)
    rng = default_rng(2027 + round(difficulty * 1000))
    for _ in range(120):
        size = rng.uniform(0.05, 0.12)
        cx = rng.uniform(0.025 + size / 2, 2.0 - size / 2)
        cy = rng.uniform(low + size / 2, high - size / 2)
        top = rng.uniform(0.3, 1.0) * fill
        patch.box(cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2, 0.0, top)


def _tires(patch, difficulty):
    """轮胎阵：2×4 环，外径 0.55、内径 0.33、高 0.08–0.165 m。"""
    height = _lerp(0.08, 0.165, difficulty)
    inner = _lerp(0.22, 0.165, difficulty)
    outer, pitch = 0.275, 0.55
    for index in range(4):
        cx = outer + index * pitch
        for side in (-1, 1):
            patch.ring(cx, ENTRY_Y + side * 0.275, outer, inner, 0.0, height)


def _stepping(patch, difficulty):
    """梅花桩：两侧 0.8 m 平台 + 两排 3 块交错方块；相位与地图 XML 一致（首块在 +y 侧）。"""
    block = _lerp(0.30, 0.20, difficulty)
    column_gap = _lerp(0.25, 0.40, difficulty)
    row_gap = _lerp(0.10, 0.20, difficulty)
    top = _lerp(0.05, 0.10, difficulty)
    lane = (block + row_gap) / 2
    patch.box(0.0, ENTRY_Y - 0.4, 0.8, ENTRY_Y + 0.4, 0.0, 0.1)
    end = 0.8
    for lead, side in ((0.1, 1), (0.4, -1)):
        for index in range(3):
            cx = 0.8 + lead + block / 2 + index * (block + column_gap)
            cy = ENTRY_Y + side * lane
            patch.box(cx - block / 2, cy - block / 2, cx + block / 2, cy + block / 2, 0.0, top)
            end = max(end, cx + block / 2)
    patch.box(end + 0.1, ENTRY_Y - 0.4, end + 0.9, ENTRY_Y + 0.4, 0.0, 0.1)


def _plank(patch, difficulty):
    """单木桥：长 3.0 m，宽 1.0→0.4 m、高 0.05→0.10 m。"""
    width = _lerp(1.0, 0.4, difficulty)
    height = _lerp(0.05, 0.10, difficulty)
    patch.box(0.0, ENTRY_Y - width / 2, 3.0, ENTRY_Y + width / 2, 0.0, height)


_GEOMETRY = {
    "flat": _flat,
    "frame": _frame,
    "wall": _wall,
    "gully": _gully,
    "gully_rev": _gully_rev,
    "gully_ramp": _gully_ramp,
    "pit": _pit,
    "tires": _tires,
    "stepping": _stepping,
    "plank": _plank,
}


def build_procedural(family: str, difficulty: float) -> ProceduralPatch:
    """返回 0–8 行的程序化难度补丁（含地板与出生高度）。"""
    if not 0.0 <= difficulty <= 1.0:
        raise ValueError(f"Difficulty must be in [0, 1], got {difficulty}")
    patch = ProceduralPatch([], [], [])
    _GEOMETRY[family](patch, difficulty)
    # 几何先用"入口相对"的前向/横向坐标书写，这里平移到补丁局部坐标 (3.0, 4.0)。
    patch.boxes = [(x0 + ENTRY_X, y0, x1 + ENTRY_X, y1, z0, z1) for x0, y0, x1, y1, z0, z1 in patch.boxes]
    patch.prisms = [np.column_stack((triangle[:, 0] + ENTRY_X, triangle[:, 1], triangle[:, 2]))
                    for triangle in patch.prisms]
    patch.floor()
    return patch
