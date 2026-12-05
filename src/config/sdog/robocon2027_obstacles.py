# Copyright (c) 2026-2027 zh
"""
内容：
    声明 ROBOCON2027 障碍课程的程序化地块几何、难度课程与规则尺寸。
    尺寸以《2027 年足式机器人挑战赛 V2.0》表 1 为准；主训练地形改由地图 XML 生成
    （tools/build_robocon2027_course.py），本模块保留作规则尺寸断言与历史资产构建。

用法：
    地形资产由 tools/build_robocon2027_terrain.py 构建；评估侧读取 build_obstacle 的元数据判定通过。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from numpy.random import default_rng

PATCH_SIZE = (8.0, 8.0)
SPAWN = (1.6, 4.0, 0.0)  # 地块角系，沿 +x 前进。
FLOOR_BOTTOM = -0.4

# 训练资产的地形族顺序；列号即族号，评估与课程表都按该顺序。
FAMILIES = ("flat", "frame", "wall", "gully", "pit", "tires", "stepping", "plank")

# 逐族前向速度命令（m/s）；越障族按难度给定保守区间。
FORWARD_RANGES = {
    "flat": (0.5, 1.0),
    "frame": (0.30, 0.50),
    "wall": (0.50, 0.90),
    "gully": (0.40, 0.80),
    "pit": (0.30, 0.60),
    "tires": (0.30, 0.60),
    "stepping": (0.30, 0.55),
    "stepping_w": (0.30, 0.55),
    "plank": (0.35, 0.65),
    "gully_ramp": (0.30, 0.50),
    "gully_rev": (0.30, 0.50),
    "slalom": (0.30, 0.55),
}

# 需要掉坑终止的族：沟壑组合的 0.36 m 沟。
PIT_FAMILIES = ("gully",)

LABELS = {
    "flat": "平地",
    "frame": "限高框架",
    "wall": "高墙",
    "gully": "沟壑组合",
    "pit": "砖木坑",
    "tires": "轮胎阵",
    "stepping": "梅花桩",
    "stepping_w": "梅花桩(反向)",
    "plank": "单木桥",
    "gully_ramp": "沟壑斜坡",
    "gully_rev": "沟壑反向",
    "slalom": "绕桩",
}

@dataclass
class Patch:
    """单块地块的碰撞几何：轴对齐盒体与三角棱柱，外加规则判据元数据。"""

    boxes: list[tuple[float, float, float, float, float, float]] = field(default_factory=list)
    prisms: list[np.ndarray] = field(default_factory=list)
    prism_bottoms: list[float] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def box(self, x0, y0, x1, y1, z0, z1):
        self.boxes.append((x0, y0, x1, y1, z0, z1))

    def prism(self, triangle, bottom):
        self.prisms.append(np.asarray(triangle, dtype=np.float64).reshape(3, 3))
        self.prism_bottoms.append(float(bottom))

    def cylinder(self, cx, cy, radius, z0, z1, segments):
        """实心圆柱：顶面按圆心扇形拆三角，避免内径为 0 的环形产生退化三角。"""
        angle = np.linspace(0.0, 2.0 * math.pi, segments + 1)
        for index in range(segments):
            triangle = np.array([
                (cx, cy, z1),
                (cx + radius * math.cos(angle[index]), cy + radius * math.sin(angle[index]), z1),
                (cx + radius * math.cos(angle[index + 1]), cy + radius * math.sin(angle[index + 1]), z1),
            ])
            self.prism(triangle, z0)

    def ring(self, cx, cy, outer, inner, z0, z1, segments):
        """环形棱柱：Top 环按扇区拆成四边形，每四边形再拆两个三角棱柱。"""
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

    def mirror_x(self):
        """沿障碍自身跨度中心镜像，保持出生点到障碍的距离不变。

        用于双向技能：同一障碍族的镜像地块等价于原几何的反向通过，交错相位随之翻转。
        """
        center = 0.5 * (self.meta["span"][0] + self.meta["span"][1])
        self.boxes = [(2.0 * center - x1, y0, 2.0 * center - x0, y1, z0, z1)
                      for x0, y0, x1, y1, z0, z1 in self.boxes]
        self.prisms = [np.stack((2.0 * center - prism[:, 0], prism[:, 1], prism[:, 2]), -1)
                       for prism in self.prisms]
        self.meta = {**self.meta, "mirrored": True}


def _lerp(low, high, difficulty):
    return low + (high - low) * difficulty


def _cross_section(half):
    """返回覆盖 [4-half, 4+half] 的横向边界。"""
    return 4.0 - half, 4.0 + half


# ---------- 各族几何 ----------

def _flat(patch, difficulty):
    patch.meta = {"family": "flat", "difficulty": difficulty, "span": (SPAWN[0], SPAWN[0]), "top": 0.0,
                  "lane_y": (3.0, 5.0)}


def _frame(patch, difficulty):
    """限高框架：内高 0.29 m 起，列课程从 0.55 m 净高降到规则值。"""
    clearance = _lerp(0.55, 0.29, difficulty)
    section, inner = 0.04, 0.8  # 立柱中心线围出的净尺寸为规则 0.8 m。
    center = (4.4, 4.0)
    x0, x1 = center[0] - inner / 2 - section / 2, center[0] + inner / 2 + section / 2
    y0, y1 = center[1] - inner / 2 - section / 2, center[1] + inner / 2 + section / 2
    for x in (x0, x1):
        for y in (y0, y1):
            patch.box(x - section / 2, y - section / 2, x + section / 2, y + section / 2, 0.0, clearance)
    for y in (y0, y1):
        patch.box(x0 - section / 2, y - section / 2, x1 + section / 2, y + section / 2, clearance, clearance + section)
    for x in (x0, x1):
        patch.box(x - section / 2, y0 - section / 2, x + section / 2, y1 + section / 2, clearance, clearance + section)
    patch.meta = {"family": "frame", "difficulty": difficulty, "span": (x0 - section / 2, x1 + section / 2),
                  "clearance": clearance, "beam_top": clearance + section,
                  "inner": (x1 - x0 - section, y1 - y0 - section), "beams": (x0, x1),
                  "lane_y": (center[1] - inner / 2, center[1] + inner / 2)}


def _wall(patch, difficulty):
    """高墙：高 0.10→0.30 m，厚 0.08 m、宽 0.8 m 固定。"""
    height = _lerp(0.10, 0.30, difficulty)
    y0, y1 = _cross_section(0.4)
    x0, x1 = 4.5, 4.58
    patch.box(x0, y0, x1, y1, 0.0, height)
    patch.meta = {"family": "wall", "difficulty": difficulty, "span": (x0, x1), "top": height,
                  "lane_y": (y0, y1)}


def _gully(patch, difficulty):
    """沟壑组合：3 级台阶上 0.36 m 平台，跨 0.36 m 沟，再下 20° 斜坡。"""
    step_height = _lerp(0.06, 0.12, difficulty)
    gap = _lerp(0.15, 0.36, difficulty)
    ramp_deg = _lerp(12.0, 20.0, difficulty)
    platform = 3.0 * step_height
    y0, y1 = _cross_section(0.4)
    x = 3.2
    steps = []
    for index in range(3):
        top = step_height * (index + 1)
        patch.box(x, y0, x + 0.32, y1, 0.0, top)
        steps.append((x, x + 0.32, top))
        x += 0.32
    platform_a = (x, x + 0.8)
    patch.box(platform_a[0], y0, platform_a[1], y1, 0.0, platform)
    x += 0.8
    gap_span = (x, x + gap)
    x += gap
    platform_b = (x, x + 0.8)
    patch.box(platform_b[0], y0, platform_b[1], y1, 0.0, platform)
    x += 0.8
    ramp_length = platform / math.tan(math.radians(ramp_deg))
    ramp_span = (x, x + ramp_length)
    patch.prism([(x, y0, platform), (x + ramp_length, y0, 0.0), (x + ramp_length, y1, 0.0)], 0.0)
    patch.prism([(x, y0, platform), (x + ramp_length, y1, 0.0), (x, y1, platform)], 0.0)
    patch.meta = {"family": "gully", "difficulty": difficulty, "span": (3.2, ramp_span[1]),
                  "steps": steps, "platform_a": platform_a, "gap": gap_span,
                  "platform_b": platform_b, "ramp": ramp_span, "top": platform,
                  "ramp_deg": ramp_deg, "lane_y": (y0, y1)}


def _pit(patch, difficulty):
    """砖木坑：1.0×2.0 m 围栏坑，填充用刚性小块近似碎砖与树皮。"""
    fence = _lerp(0.05, 0.15, difficulty)
    width = _lerp(0.6, 1.0, difficulty)  # 规则短边 1.0 m，沿通行方向长度固定 2.0 m。
    fill = _lerp(0.02, 0.06, difficulty)
    thickness = 0.025
    y0, y1 = 4.0 - width / 2, 4.0 + width / 2
    x_enter = 3.4
    x_exit = x_enter + 2.0
    # 四条护栏与 L 形内隔板。
    patch.box(x_enter - thickness, y0, x_enter, y1, 0.0, fence)
    patch.box(x_exit, y0, x_exit + thickness, y1, 0.0, fence)
    patch.box(x_enter, y0 - thickness, x_exit, y0, 0.0, fence)
    patch.box(x_enter, y1, x_exit, y1 + thickness, 0.0, fence)
    # 内隔板沿通行方向布置，把坑分成上下两个填充区；跨越短边时不必翻越隔板。
    middle = 0.5 * (y0 + y1)
    patch.box(x_enter, middle, x_exit, middle + thickness, 0.0, fence)
    # 两个分区分别铺碎砖与树皮：块体尺寸与高度按分区区分。
    rng = default_rng(2027 + round(difficulty * 1000))
    for index in range(64):
        size = rng.uniform(0.05, 0.12)
        cx = rng.uniform(x_enter + size / 2, x_exit - size / 2)
        cy = rng.uniform(y0 + size / 2, y1 - size / 2)
        coarse = cy < middle
        height = rng.uniform(0.5, 1.0) * fill if coarse else rng.uniform(0.2, 0.6) * fill
        patch.box(cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2, 0.0, height)
    patch.meta = {"family": "pit", "difficulty": difficulty, "span": (x_enter - thickness, x_exit + thickness),
                  "pit": (x_enter, x_exit), "fill_top": fill, "lane_y": (y0, y1), "fence": fence}


def _tires(patch, difficulty):
    """轮胎阵：2×4 环，外径 0.55、内径 0.33、高 0.165 m；列课程降低胎高与内径。"""
    height = _lerp(0.08, 0.165, difficulty)
    inner = _lerp(0.22, 0.165, difficulty)
    outer, pitch = 0.275, 0.55
    # 4 胎一排沿 x（长边 2.2 m），2 胎一侧沿 y（短边 1.1 m）；规则要求从短边进出，故沿 +x 穿越。
    xs = tuple(4.0 + (index - 1.5) * pitch for index in range(4))
    ys = (4.0 - 0.5 * pitch, 4.0 + 0.5 * pitch)
    for x in xs:
        for y in ys:
            patch.ring(x, y, outer, inner, 0.0, height, segments=8)
    patch.meta = {"family": "tires", "difficulty": difficulty,
                  "span": (xs[0] - outer, xs[-1] + outer),
                  "rect": (xs[0] - outer, ys[0] - outer, xs[-1] + outer, ys[-1] + outer),
                  "top": height, "inner": inner, "lane_y": (ys[0] - outer, ys[-1] + outer)}


def _stepping(patch, difficulty):
    """梅花桩：两侧 0.8×0.8 m 平台，两排 3 块 0.2 m 方块交错，首块距平台 0.1/0.4 m。"""
    block = _lerp(0.30, 0.20, difficulty)
    column_gap = _lerp(0.25, 0.40, difficulty)
    row_gap = _lerp(0.10, 0.20, difficulty)
    top = _lerp(0.05, 0.10, difficulty)
    platform_a = (2.8, 3.6)
    patch.box(platform_a[0], 3.6, platform_a[1], 4.4, 0.0, top)
    blocks = []
    for row, lead in ((-1, 0.10), (1, 0.40)):
        cy = 4.0 + row * (block + row_gap) / 2
        for index in range(3):
            cx = platform_a[1] + lead + block / 2 + index * (block + column_gap)
            patch.box(cx - block / 2, cy - block / 2, cx + block / 2, cy + block / 2, 0.0, top)
            blocks.append((cx, cy, top))
    end = max(cx + block / 2 for cx, _, _ in blocks)
    platform_b = (end + 0.10, end + 0.10 + 0.8)
    patch.box(platform_b[0], 3.6, platform_b[1], 4.4, 0.0, top)
    patch.meta = {"family": "stepping", "difficulty": difficulty,
                  "span": (platform_a[0], platform_b[1]), "blocks": blocks, "top": top,
                  "platform_a": platform_a, "platform_b": platform_b, "lane_y": (3.6, 4.4)}


def _plank(patch, difficulty):
    """单木桥：长 3.0 m 固定，宽 1.0→0.4 m、高 0.05→0.10 m。"""
    width = _lerp(1.0, 0.4, difficulty)
    height = _lerp(0.05, 0.10, difficulty)
    x0, x1 = 3.2, 6.2
    y0, y1 = _cross_section(width / 2)
    patch.box(x0, y0, x1, y1, 0.0, height)
    patch.meta = {"family": "plank", "difficulty": difficulty, "span": (x0, x1), "top": height,
                  "half_width": width / 2, "lane_y": (y0, y1)}


def _slalom(patch, difficulty):
    """绕桩：φ100×100 竖桩按 L 形布置，中心距 0.9 m；纯导航，几何不随难度变化。"""
    posts = ((2.6, 3.0), (3.5, 3.0), (4.4, 3.0), (5.3, 3.0), (5.3, 3.9), (5.3, 4.8))
    for cx, cy in posts:
        patch.cylinder(cx, cy, 0.05, 0.0, 0.1, segments=16)
    patch.meta = {"family": "slalom", "difficulty": difficulty, "span": (2.6, 5.3),
                  "lane_y": (3.0, 4.8), "top": 0.1, "posts": posts}


_GEOMETRY = {
    "flat": _flat,
    "frame": _frame,
    "wall": _wall,
    "gully": _gully,
    "pit": _pit,
    "tires": _tires,
    "stepping": _stepping,
    "plank": _plank,
    "slalom": _slalom,
}


def build_obstacle(name: str, difficulty: float, mirror: bool = False) -> Patch:
    """返回单块地块几何；难度 0..1，1 为规则尺寸。

    mirror 为真时把障碍沿自身跨度中心镜像（地板保持整块），用于双向技能资产。
    """
    if not 0.0 <= difficulty <= 1.0:
        raise ValueError(f"Difficulty must be in [0, 1], got {difficulty}")
    patch = Patch()
    _GEOMETRY[name](patch, difficulty)
    if mirror:
        patch.mirror_x()
    patch.box(0.0, 0.0, PATCH_SIZE[0], PATCH_SIZE[1], FLOOR_BOTTOM, 0.0)
    return patch


def verify_rules() -> None:
    """断言第 9 行（d=1）几何等于规则尺寸，防止课程终点偏离规则书。"""
    tolerance = 1e-9

    def close(value, expected, name):
        if abs(value - expected) > tolerance:
            raise AssertionError(f"{name}: {value:.6f} != {expected:.6f}")

    frame = build_obstacle("frame", 1.0).meta
    close(frame["clearance"], 0.29, "frame clearance")
    close(frame["inner"][0], 0.8, "frame inner width")
    close(frame["inner"][1], 0.8, "frame inner length")
    close(frame["beam_top"], 0.33, "frame beam top")
    wall = build_obstacle("wall", 1.0).meta
    close(wall["top"], 0.30, "wall height")
    gully = build_obstacle("gully", 1.0).meta
    close(gully["top"], 0.36, "gully platform")
    close(gully["gap"][1] - gully["gap"][0], 0.36, "gully gap")
    close(gully["steps"][0][2], 0.12, "gully step")
    close(gully["steps"][0][1] - gully["steps"][0][0], 0.32, "gully tread")
    close(gully["ramp_deg"], 20.0, "gully ramp degrees")
    pit = build_obstacle("pit", 1.0).meta
    close(pit["fence"], 0.15, "pit fence")
    close(pit["lane_y"][1] - pit["lane_y"][0], 1.0, "pit short side")
    close(pit["pit"][1] - pit["pit"][0], 2.0, "pit long side")
    tires = build_obstacle("tires", 1.0).meta
    close(tires["top"], 0.165, "tire height")
    close(tires["inner"], 0.165, "tire inner radius")
    close(tires["rect"][2] - tires["rect"][0], 2.2, "tire four-tire span")
    close(tires["rect"][3] - tires["rect"][1], 1.1, "tire two-row span")
    stepping = build_obstacle("stepping", 1.0).meta
    close(stepping["blocks"][0][2], 0.10, "stepping block height")
    close(stepping["top"], 0.10, "stepping platform height")
    close(stepping["platform_a"][1], 3.6, "stepping entry platform edge")
    close(stepping["blocks"][0][0] - 0.1 - stepping["platform_a"][1], 0.1, "stepping first block gap (row A)")
    row_b_first = next(cx for cx, cy, _ in stepping["blocks"] if cy > 4.0)
    close(row_b_first - 0.1 - stepping["platform_a"][1], 0.4, "stepping first block gap (row B)")
    close(stepping["platform_b"][0] - max(cx + 0.1 for cx, _, _ in stepping["blocks"]), 0.1,
          "stepping exit gap")
    plank = build_obstacle("plank", 1.0).meta
    close(plank["span"][1] - plank["span"][0], 3.0, "plank length")
    close(2.0 * plank["half_width"], 0.4, "plank width")
    close(plank["top"], 0.10, "plank height")
