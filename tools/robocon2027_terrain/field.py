# Copyright (c) 2026-2027 zh
"""
内容：
    解析 ROBOCON2027 完整地图 Robocon2027v4.xml，把障碍赛场地的物理 geom 转换成 MjLab
    预打包地形资产所需的轴对齐盒体与三角棱柱（绕 z 旋转盒体、圆柱扇区、轮胎环、斜坡网格）。
    场地为 14 m×6 m，世界坐标 x∈[-7,7]、y∈[-3,3]；地块局部坐标 = 世界坐标 + (7,3)。

用法：
    转换由 tools/build_robocon2027_field.py 调用；本模块只负责 XML 解析与几何生成。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ASSET_FORMAT_VERSION = "robocon2027_field_v1"
ASSET_SEED = 2027
PATCH_SIZE = (14.0, 6.0)
BORDER_WIDTH = 2.0
EDGE_RADIUS = 0.05
LOCAL_OFFSET = (7.0, 3.0)  # 局部坐标 = 世界坐标 + LOCAL_OFFSET
SPAWN = (7.0, 3.0, 0.0)  # 启动区 1 中心（世界原点）在地块局部坐标
FIELD_MAX_X = 6.5  # 障碍赛场地只取世界 x < 6.5 的物理 geom
SKIP_PREFIXES = ("meic_", "extra_", "start_zone_", "L_reach_")  # 视觉与任务赛元素
TIRE_PREFIX = "tire_ring"
TIRE_PROXY_CLASS = "tire_col"  # 地图用每胎 12 个圆柱做碰撞代理，改由轮胎环表示
TIRE_OUTER_RADIUS = 0.275
TIRE_INNER_RADIUS = 0.165
TIRE_HEIGHT = 0.165
TIRE_SEGMENTS = 16
CYLINDER_SEGMENTS = 16
RAMP_BOTTOM = 0.0
YAW_TOLERANCE = 1e-3
XY_AREA_EPS = 1e-12
FLAT_HEIGHT_EPS = 1e-9

# 评估用障碍分组：按名称前缀归属，包围盒取世界坐标。
GROUP_PREFIXES = (
    ("high_wall", ("high_wall",)),
    ("limit_frame", ("limit_frame",)),
    ("slalom", ("L_pile",)),
    ("gully", ("stairs", "platform_08", "platform_09", "ramp")),
    ("pit", ("pit_",)),
    ("tires", (TIRE_PREFIX,)),
    ("stepping", ("stepping_stones",)),
    ("plank", ("platform_04",)),  # 单木桥 3000×400×100，地图中即 platform_04。
)
GROUP_KEYS = tuple(key for key, _ in GROUP_PREFIXES)


@dataclass
class FieldPatch:
    """完整地图障碍赛场地的碰撞几何与评估用障碍包围盒。"""

    boxes: list[tuple[float, float, float, float, float, float]] = field(default_factory=list)
    prisms: list[np.ndarray] = field(default_factory=list)
    prism_bottoms: list[float] = field(default_factory=list)
    groups: dict[str, list[float]] = field(default_factory=dict)
    dropped_faces: dict[str, dict[str, int]] = field(default_factory=dict)
    # 按 geom 名称保留几何，供逐障碍切补丁时按前缀精确选材。
    named_boxes: dict[str, list[tuple[float, float, float, float, float, float]]] = field(default_factory=dict)
    named_prisms: dict[str, list[tuple[np.ndarray, float]]] = field(default_factory=dict)

    def box(self, x0, y0, x1, y1, bottom, top, name=None):
        value = (x0, y0, x1, y1, bottom, top)
        self.boxes.append(value)
        if name is not None:
            self.named_boxes.setdefault(name, []).append(value)

    def prism(self, triangle, bottom, name=None):
        value = np.asarray(triangle, dtype=np.float64).reshape(3, 3)
        self.prisms.append(value)
        self.prism_bottoms.append(float(bottom))
        if name is not None:
            self.named_prisms.setdefault(name, []).append((value.copy(), float(bottom)))

    def group(self, name, bounds):
        """bounds 为世界坐标 (x0, x1, y0, y1, z0, z1)；未登记名称不产生元数据。"""
        for key, prefixes in GROUP_PREFIXES:
            if name.startswith(prefixes):
                box = self.groups.setdefault(key, [math.inf, -math.inf, math.inf, -math.inf, math.inf, -math.inf])
                box[0], box[1] = min(box[0], bounds[0]), max(box[1], bounds[1])
                box[2], box[3] = min(box[2], bounds[2]), max(box[3], bounds[3])
                box[4], box[5] = min(box[4], bounds[4]), max(box[5], bounds[5])
                return


def _vector(text):
    return np.array([float(value) for value in text.split()], dtype=np.float64)


def _required(geom, key, name):
    value = geom.get(key)
    if value is None:
        raise ValueError(f"Geom {name!r} is missing required attribute {key!r}")
    return value


def _yaw(name, euler_text):
    """只支持绕 z 的 yaw；出现 x/y 旋转时直接失败。"""
    if euler_text is None:
        return 0.0
    euler = _vector(euler_text)
    if abs(euler[0]) > YAW_TOLERANCE or abs(euler[1]) > YAW_TOLERANCE:
        raise ValueError(f"Geom {name!r} euler={euler.tolist()} rotates about x/y; only yaw is supported")
    return float(euler[2])


# ---------- 几何转换 ----------

def _add_aabb(patch, name, position, half, bottom, top):
    lower = position[:2] - half
    upper = position[:2] + half
    patch.box(lower[0] + LOCAL_OFFSET[0], lower[1] + LOCAL_OFFSET[1],
              upper[0] + LOCAL_OFFSET[0], upper[1] + LOCAL_OFFSET[1], bottom, top, name=name)
    patch.group(name, (lower[0], upper[0], lower[1], upper[1], bottom, top))


def _add_box(patch, name, position, size, yaw):
    half_x, half_y, half_z = size
    bottom, top = position[2] - half_z, position[2] + half_z
    if abs(yaw) <= YAW_TOLERANCE or abs(abs(yaw) - math.pi) <= YAW_TOLERANCE:
        _add_aabb(patch, name, position, np.array([half_x, half_y]), bottom, top)
    elif abs(abs(yaw) - math.pi / 2.0) <= YAW_TOLERANCE:
        _add_aabb(patch, name, position, np.array([half_y, half_x]), bottom, top)
    else:
        # 任意 yaw：旋转后四角拆成两个顶面三角棱柱。
        cos, sin = math.cos(yaw), math.sin(yaw)
        corners = np.array([(-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y)])
        world = corners @ np.array([[cos, sin], [-sin, cos]]) + position[:2]
        top_face = np.column_stack((world + LOCAL_OFFSET, np.full(4, top)))
        patch.prism(top_face[[0, 1, 2]], bottom, name=name)
        patch.prism(top_face[[0, 2, 3]], bottom, name=name)
        patch.group(name, (world[:, 0].min(), world[:, 0].max(), world[:, 1].min(), world[:, 1].max(), bottom, top))


def _add_cylinder(patch, name, position, size, yaw):
    radius, half_height = size[0], size[1]
    bottom, top = position[2] - half_height, position[2] + half_height
    center = position[:2] + LOCAL_OFFSET
    step = 2.0 * math.pi / CYLINDER_SEGMENTS
    for index in range(CYLINDER_SEGMENTS):
        start = yaw + index * step
        mid = start + step / 2.0
        end = start + step
        # 每段扇区用弧中点拆成两个顶面三角，覆盖整个圆面且不留中心孔。
        for first, second in ((start, mid), (mid, end)):
            triangle = np.array([
                (center[0], center[1], top),
                (center[0] + radius * math.cos(first), center[1] + radius * math.sin(first), top),
                (center[0] + radius * math.cos(second), center[1] + radius * math.sin(second), top),
            ])
            patch.prism(triangle, bottom, name=name)
    patch.group(name, (position[0] - radius, position[0] + radius,
                       position[1] - radius, position[1] + radius, bottom, top))


def _add_tire(patch, name, position):
    """轮胎环：与训练资产一致的外半径 0.275、内半径 0.165、高 0.165、16 段。"""
    center_x, center_y = position[0], position[1]
    angle = np.linspace(0.0, 2.0 * math.pi, TIRE_SEGMENTS + 1)
    cos, sin = np.cos(angle), np.sin(angle)
    for index in range(TIRE_SEGMENTS):
        quad = np.array([
            (center_x + TIRE_OUTER_RADIUS * cos[index], center_y + TIRE_OUTER_RADIUS * sin[index], TIRE_HEIGHT),
            (center_x + TIRE_OUTER_RADIUS * cos[index + 1], center_y + TIRE_OUTER_RADIUS * sin[index + 1], TIRE_HEIGHT),
            (center_x + TIRE_INNER_RADIUS * cos[index + 1], center_y + TIRE_INNER_RADIUS * sin[index + 1], TIRE_HEIGHT),
            (center_x + TIRE_INNER_RADIUS * cos[index], center_y + TIRE_INNER_RADIUS * sin[index], TIRE_HEIGHT),
        ])
        quad[:, :2] += LOCAL_OFFSET
        patch.prism(quad[[0, 1, 2]], 0.0, name=name)
        patch.prism(quad[[0, 2, 3]], 0.0, name=name)
    patch.group(name, (center_x - TIRE_OUTER_RADIUS, center_x + TIRE_OUTER_RADIUS,
                       center_y - TIRE_OUTER_RADIUS, center_y + TIRE_OUTER_RADIUS, 0.0, TIRE_HEIGHT))


def _add_mesh(patch, name, position, yaw, mesh):
    """网格：顶点/面按 scale 与 yaw 变换到世界坐标，每个顶面三角生成底面为 0 的棱柱。"""
    vertices = _vector(mesh.get("vertex")).reshape(-1, 3)
    faces = _vector(mesh.get("face")).astype(np.int64).reshape(-1, 3)
    scale_text = mesh.get("scale")
    scale = np.ones(3) if scale_text is None else _vector(scale_text)
    cos, sin = math.cos(yaw), math.sin(yaw)
    scaled = vertices * scale
    rotated = np.column_stack((scaled[:, 0] * cos - scaled[:, 1] * sin,
                               scaled[:, 0] * sin + scaled[:, 1] * cos, scaled[:, 2]))
    world = rotated + position
    patch.group(name, (world[:, 0].min(), world[:, 0].max(), world[:, 1].min(), world[:, 1].max(),
                       world[:, 2].min(), world[:, 2].max()))
    dropped = {"triangles": len(faces), "vertical": 0, "flat": 0}
    for face in faces:
        triangle = world[face]
        edges = triangle[[1, 2, 0]] - triangle
        area = 0.5 * abs(edges[0, 0] * edges[1, 1] - edges[0, 1] * edges[1, 0])
        if area <= XY_AREA_EPS:
            # 竖直侧面在 XY 投影为零面积，会破坏 ProofColumnCfg 的顶面梯度求解。
            dropped["vertical"] += 1
            continue
        if triangle[:, 2].max() <= RAMP_BOTTOM + FLAT_HEIGHT_EPS:
            # 底面位于棱柱底部，没有顶面与竖直侧壁，无需生成零高度棱柱。
            dropped["flat"] += 1
            continue
        top_face = triangle + np.array([LOCAL_OFFSET[0], LOCAL_OFFSET[1], 0.0])
        patch.prism(top_face, RAMP_BOTTOM, name=name)
    patch.dropped_faces[name] = dropped


# ---------- 地图解析 ----------

def build_field(xml_path: str | Path) -> FieldPatch:
    """解析地图，只保留障碍赛场地内需要碰撞的几何。"""
    root = ET.parse(xml_path).getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"{xml_path} has no <worldbody>")
    mesh_assets = {mesh.get("name"): mesh for mesh in root.find("asset").findall("mesh")}
    patch = FieldPatch()
    for geom in worldbody.findall("geom"):
        if geom.get("class") == TIRE_PROXY_CLASS:
            continue
        name = geom.get("name")
        if name is None:
            raise ValueError("Unnamed geom outside the tire collision proxies")
        if name.startswith(SKIP_PREFIXES) or name == "ground":
            continue
        position = _vector(_required(geom, "pos", name))
        if position[0] >= FIELD_MAX_X:
            continue
        if name.startswith(TIRE_PREFIX):
            _add_tire(patch, name, position)
            continue
        if geom.get("contype") == "0" or geom.get("conaffinity") == "0":
            continue
        kind = _required(geom, "type", name)
        if kind == "box":
            _add_box(patch, name, position, _vector(_required(geom, "size", name)), _yaw(name, geom.get("euler")))
        elif kind == "cylinder":
            _add_cylinder(patch, name, position, _vector(_required(geom, "size", name)),
                          _yaw(name, geom.get("euler")))
        elif kind == "mesh":
            _add_mesh(patch, name, position, _yaw(name, geom.get("euler")),
                      mesh_assets[_required(geom, "mesh", name)])
        else:
            raise ValueError(f"Geom {name!r} has unsupported type {kind!r}")
    return patch


def pack_asset(patch: FieldPatch) -> dict:
    """打包成 ProofColumnCfg 读取的资产字典：单行单列、1 种 flat 布局、单块 14 m×6 m。"""
    boxes = np.asarray(patch.boxes, dtype=np.float64).reshape(-1, 6)
    boxes = np.column_stack((boxes, np.full(len(boxes), -1.0)))
    return {
        "format_version": np.array(ASSET_FORMAT_VERSION),
        "seed": np.array(ASSET_SEED),
        "num_rows": np.array(1),
        "num_cols": np.array(1),
        "patch_size": np.asarray(PATCH_SIZE, dtype=np.float64),
        "border_width": np.array(BORDER_WIDTH, dtype=np.float64),
        "edge_radius": np.array(EDGE_RADIUS, dtype=np.float64),
        "columns": np.asarray(["flat"]),
        "column_variants": np.zeros(1, dtype=np.int64),
        "edges": np.empty((0, 2, 3), dtype=np.float32),
        "probe_xy": np.empty((0, 2)),
        "reference_z": np.empty((1, 1, 0)),
        "origins": np.asarray([[[*SPAWN]]], dtype=np.float64),
        "difficulties": np.asarray([[1.0]]),
        "r0c0": boxes,
        "r0c0s": np.empty((0, 7), dtype=np.float64),
        "r0c0t": np.asarray(patch.prisms, dtype=np.float64).reshape(-1, 3, 3),
        "r0c0b": np.asarray(patch.prism_bottoms, dtype=np.float64),
    }


def group_meta(patch: FieldPatch) -> dict:
    """按障碍分组输出世界坐标包围盒。"""
    missing = [key for key in GROUP_KEYS if key not in patch.groups]
    if missing:
        raise AssertionError(f"Missing obstacle groups in map: {missing}")
    return {
        key: {"x": [float(patch.groups[key][0]), float(patch.groups[key][1])],
              "y": [float(patch.groups[key][2]), float(patch.groups[key][3])],
              "z": [float(patch.groups[key][4]), float(patch.groups[key][5])]}
        for key in GROUP_KEYS
    }
