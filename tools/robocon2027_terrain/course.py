# Copyright (c) 2026-2027 zh
"""
内容：
    从 ROBOCON2027 地图 XML 切出逐障碍训练补丁：几何、进入方向、判据带与出口目标
    全部取自地图，训练与评测共用同一张 meta 表。补丁局部坐标固定为 +x 通过方向，
    入口位于 (ENTRY_X, ENTRY_Y)，进入前留出可随机化的助跑区。

用法：
    由 tools/build_robocon2027_course.py 调用；本模块只负责切补丁与生成 meta。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from src.config.sdog.robocon2027_obstacles import COURSE_FAMILIES

from .field import LOCAL_OFFSET, build_field

PATCH_SIZE = (8.0, 8.0)
ENTRY_X, ENTRY_Y = 3.0, 4.0
FLOOR_BOTTOM = -0.4
ENTRY = (ENTRY_X, ENTRY_Y, 0.0)


@dataclass(frozen=True)
class CourseSpec:
    """单个障碍补丁的切取方式与训练判据（坐标均为地图世界坐标）。"""

    name: str
    prefixes: tuple[str, ...]
    entry: tuple[float, float]  # 障碍首个几何前缘、车道中线的世界坐标
    yaw: float  # 通过方向（补丁 +x）在地图世界中的朝向
    approach: tuple[float, float] = (0.3, 3.0)
    lane_half: float = 0.45
    lateral_band: tuple[float, float] | None = None  # 入口前向距离区间
    ground_band: tuple[float, float] | None = None
    allow_rects: tuple[tuple[float, float, float, float], ...] = ()  # 允许触地的地面矩形（世界坐标）
    spawn_z: float = 0.0
    goal_forward: float = 0.0  # 出口前向距离（相对入口），0 表示取几何末端
    extras: dict = field(default_factory=dict)


SPECS = (
    CourseSpec("flat", (), (0.0, 0.0), 0.0, approach=(0.3, 3.0), lateral_band=None, ground_band=None,
               goal_forward=0.0),
    # 限高框架：西侧进、+x 穿过三根梁；规则允许触碰。
    CourseSpec("frame", ("limit_frame",), (0.56, -2.02), 0.0, lane_half=0.45, lateral_band=(-1.0, 1.3)),
    # 高墙：西侧 2 m 平地助跑后跃过/攀爬；表 2 允许任意姿态。
    CourseSpec("wall", ("high_wall",), (1.16, 2.0), 0.0, lane_half=0.45, lateral_band=(-1.0, 0.6),
               goal_forward=0.6),
    # 沟壑台阶段：东侧进、-x 上三级台阶、跨 0.36 m 沟、落到启动区 2 平台。
    CourseSpec("gully", ("stairs", "platform_08", "platform_09"), (-4.00, -2.0), math.pi,
               lane_half=0.45, lateral_band=(-1.0, 2.6), ground_band=(0.1, 1.8),
               goal_forward=2.3,
               extras={"top": 0.36}),
    # 沟壑反向：从启动区 2 平台（z=0.36）沿 +x 跨 0.36 m 沟、下两级台阶到地面。
    CourseSpec("gully_rev", ("stairs", "platform_08", "platform_09"), (-6.60, -2.0), 0.0,
               approach=(0.3, 0.7), lane_half=0.45, lateral_band=(-1.0, 3.1),
               ground_band=(0.0, 1.96), spawn_z=0.36, goal_forward=3.1),
    # 斜坡段：启动区 2 平台顶（z=0.36）沿 +y 方向下 20° 斜坡。
    CourseSpec("gully_ramp", ("platform_09", "ramp_10"), (-6.20, -1.60), math.pi / 2,
               approach=(0.3, 0.55), lane_half=0.45, lateral_band=(-0.8, 1.2), spawn_z=0.36,
               goal_forward=1.4),
    # 砖木坑：从南侧短边进入，沿 +y 穿过 L 形坑，跨内部隔板后从北侧离开。
    # 砖木坑内部还铺有 gravel_*/wood_* 填充块，必须与完整地图保持同一几何。
    CourseSpec("pit", ("pit_", "gravel_", "wood_"), (-6.20, 0.45), math.pi / 2, lane_half=0.5,
               ground_band=(0.1, 2.0),
               # L 形坑内部两块地面：下段 1.0 m 宽，上段 2.0 m 宽；坑外地面触地仍判失败。
               allow_rects=((-6.675, -5.725, 0.475, 1.45), (-6.675, -4.7125, 1.45, 2.425)),
               goal_forward=2.5),
    # 轮胎阵：西侧短边进、+x 跨 4 胎、东侧短边出；轮胎矩形内触地允许。
    CourseSpec("tires", ("tire_ring",), (-3.10, -2.0), 0.0, lane_half=0.55,
               ground_band=(0.05, 2.2), allow_rects=((-3.10, -0.90, -2.55, -1.45),),
               goal_forward=2.7),
    # 梅花桩：西侧平台进、+x 踏 6 块桩、东侧平台出；桩顶面才算接触。
    # 触地惩罚只覆盖桩区内部（桩在 1.0–2.5），入口/出口平台与地面不判失败。
    CourseSpec("stepping", ("platform_03", "stepping_stones", "platform_02"), (2.825, 2.0), 0.0,
               lane_half=0.45, lateral_band=(-1.0, 3.9), ground_band=(0.9, 2.6),
               goal_forward=3.9),
    # 单木桥：东端进、-x 走 3.0 m，桥宽仅 0.4 m。
    # 触地惩罚只覆盖桥两侧（去掉两端 0.35 m），下桥/上桥用足端落地不再判失败。
    CourseSpec("plank", ("platform_04",), (-0.50, 2.0), math.pi, lane_half=0.2,
               lateral_band=(-1.0, 3.4), ground_band=(0.35, 2.65),
               goal_forward=3.4),
    # 反向梅花桩：东侧平台进、-x 踏桩，用于双向技能资产。
    CourseSpec("stepping_w", ("platform_02", "stepping_stones", "platform_03"), (6.325, 2.0), math.pi,
               lane_half=0.45, lateral_band=(-1.0, 3.9), ground_band=(0.9, 2.6),
               goal_forward=3.9),
)
SPEC_BY_NAME = {spec.name: spec for spec in SPECS}


def _rotate(points, yaw):
    cos, sin = math.cos(yaw), math.sin(yaw)
    return np.stack((points[..., 0] * cos - points[..., 1] * sin,
                     points[..., 0] * sin + points[..., 1] * cos), -1)


class CoursePatch:
    """单个障碍的补丁几何（补丁局部坐标）与规则判据。"""

    def __init__(self, spec: CourseSpec):
        self.spec = spec
        self.spawn_z = spec.spawn_z
        self.boxes: list[tuple[float, float, float, float, float, float]] = []
        self.prisms: list[np.ndarray] = []
        self.prism_bottoms: list[float] = []
        self.meta: dict = {}

    def _local(self, xy):
        """地图世界坐标 → 补丁局部坐标；入口映射到 (ENTRY_X, ENTRY_Y)。"""
        spec = self.spec
        entry = np.asarray(spec.entry)
        cos, sin = math.cos(spec.yaw), math.sin(spec.yaw)
        rel = xy - entry
        forward = rel[..., 0] * cos + rel[..., 1] * sin
        lateral = -rel[..., 0] * sin + rel[..., 1] * cos
        return np.stack((ENTRY_X + forward, ENTRY_Y + lateral), -1)

    def add_boxes(self, values):
        for x0, y0, x1, y1, bottom, top in values:
            corners = self._local(np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
            self.boxes.append((corners[:, 0].min(), corners[:, 1].min(),
                               corners[:, 0].max(), corners[:, 1].max(), bottom, top))

    def add_prisms(self, values):
        for triangle, bottom in values:
            local = self._local(triangle[:, :2])
            self.prisms.append(np.column_stack((local, triangle[:, 2])))
            self.prism_bottoms.append(bottom)

    def add_floor(self):
        self.boxes.append((0.0, 0.0, PATCH_SIZE[0], PATCH_SIZE[1], FLOOR_BOTTOM, 0.0))

    def _ranges(self):
        xs = [value for box in self.boxes for value in (box[0], box[2])]
        ys = [value for box in self.boxes for value in (box[1], box[3])]
        xs += [value for prism in self.prisms for value in (prism[:, 0].min(), prism[:, 0].max())]
        ys += [value for prism in self.prisms for value in (prism[:, 1].min(), prism[:, 1].max())]
        return min(xs), max(xs), min(ys), max(ys)

    def span(self):
        """沿 +x 的前向长度（相对入口），只统计障碍几何，不含地板。"""
        return self._ranges()[1] - ENTRY_X

    def extents(self):
        return self._ranges()


def _collect(patch, prefixes):
    boxes, prisms = [], []
    for name, values in patch.named_boxes.items():
        if name.startswith(prefixes):
            boxes.extend(values)
    for name, values in patch.named_prisms.items():
        if name.startswith(prefixes):
            prisms.extend(values)
    if not boxes and not prisms:
        raise AssertionError(f"No geometry matches prefixes {prefixes}")
    return boxes, prisms


def _world_box(value):
    """场地图层局部坐标（含 LOCAL_OFFSET）→ 地图世界坐标。"""
    x0, y0, x1, y1, bottom, top = value
    return (x0 - LOCAL_OFFSET[0], y0 - LOCAL_OFFSET[1], x1 - LOCAL_OFFSET[0], y1 - LOCAL_OFFSET[1], bottom, top)


def build_course_patch(spec: CourseSpec, field_patch) -> CoursePatch:
    patch = CoursePatch(spec)
    if spec.prefixes:
        boxes, prisms = _collect(field_patch, spec.prefixes)
        patch.add_boxes(_world_box(value) for value in boxes)
        # 棱柱同样从场地图层局部坐标还原到世界坐标：只在平面平移。
        patch.add_prisms(((triangle - np.asarray([LOCAL_OFFSET[0], LOCAL_OFFSET[1], 0.0]), bottom)
                          for triangle, bottom in prisms))
    span = patch.span() if (patch.boxes or patch.prisms) else 0.0
    patch.add_floor()
    goal_forward = spec.goal_forward if spec.goal_forward > 0.0 else span + 0.4
    goal = None if spec.name == "flat" else [ENTRY_X + goal_forward, ENTRY_Y]
    meta = {
        "family": spec.name,
        "entry": [ENTRY_X, ENTRY_Y, spec.spawn_z],
        "span": float(span),
        "approach": list(spec.approach),
        "spawn_z": float(spec.spawn_z),
        "lane_half": float(spec.lane_half),
        "lateral_band": list(spec.lateral_band) if spec.lateral_band is not None else None,
        "ground_band": list(spec.ground_band) if spec.ground_band is not None else None,
        "goal": goal,
        "goal_forward": float(goal_forward),
        "ground_z": 0.0,
        "proxy": spec.name in ("gully", "pit"),
        "top": float(max([box[5] for box in patch.boxes] + [float(prism[:, 2].max()) for prism in patch.prisms])),
        "allow_rects": [],
        "blocks": [],
        "beams": [],
        "clearance": None,
    }
    for x0, x1, y0, y1 in spec.allow_rects:
        corners = patch._local(np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
        meta["allow_rects"].append([float(corners[:, 0].min() - ENTRY_X), float(corners[:, 0].max() - ENTRY_X),
                                    float(corners[:, 1].min() - ENTRY_Y), float(corners[:, 1].max() - ENTRY_Y)])
    if spec.name in ("stepping", "stepping_w"):
        # 桩顶面中心（相对入口的前向/横向坐标）供规则判定逐块接触。
        boxes, _ = _collect(field_patch, ("stepping_stones",))
        blocks = []
        for value in boxes:
            x0, y0, x1, y1, _, top = _world_box(value)
            center = patch._local(np.asarray([[(x0 + x1) / 2, (y0 + y1) / 2]]))[0]
            blocks.append([float(center[0] - ENTRY_X), float(center[1] - ENTRY_Y), float(top),
                           float(x1 - x0)])
        meta["blocks"] = blocks
    if spec.name == "frame":
        boxes, _ = _collect(field_patch, ("limit_frame",))
        beams = sorted({round((_world_box(value)[0] + _world_box(value)[2]) / 2 - spec.entry[0] + ENTRY_X, 6)
                        for value in boxes if value[5] > 0.28})
        meta["beams"] = [float(beam - ENTRY_X) for beam in beams]
        meta["clearance"] = 0.29
    for key, value in spec.extras.items():
        meta[key] = value
    patch.meta = meta
    return patch


def build_course(xml_path, families=COURSE_FAMILIES):
    """返回 (columns, patches, meta)；列顺序与 families 一致。"""
    field_patch = build_field(xml_path)
    patches = []
    for name in families:
        spec = SPEC_BY_NAME[name]
        patches.append(build_course_patch(spec, field_patch))
    return tuple(families), patches, {patch.meta["family"]: patch.meta for patch in patches}
