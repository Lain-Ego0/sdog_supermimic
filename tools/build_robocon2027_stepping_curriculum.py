# Copyright (c) 2026-2027 zh
"""
内容：
    构建梅花桩双向技能的难度课程资产：10 行程序化难度（第 9 行=规则尺寸），
    左列 +x、右列 -x，判据带沿用地图 XML 课程的 meta。用于规则尺寸直接起步失败的场景。

用法：
    .venv/bin/python tools/build_robocon2027_stepping_curriculum.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.sdog.robocon2027_obstacles import build_obstacle
from tools.robocon2027_terrain.course import ENTRY_X, ENTRY_Y, PATCH_SIZE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COURSE_META = PROJECT_ROOT / "src/assets/terrains/robocon2027_course10_meta.json"
OUTPUT = PROJECT_ROOT / "src/assets/terrains/robocon2027_stepping_curriculum.npz"
META_OUTPUT = OUTPUT.with_name(OUTPUT.stem + "_meta.json")
ROWS = 10
COLUMNS = ("flat", "stepping", "stepping_w")
ASSET_FORMAT_VERSION = "robocon2027_stepping_curriculum_v1"
ASSET_SEED = 2027
BORDER_WIDTH = 20.0
EDGE_RADIUS = 0.05


def _to_frame(boxes, reverse):
    """程序化梅花桩局部坐标 → 课程补丁坐标；reverse 时入口改到东侧平台、沿 -x 通过。"""
    rule = build_obstacle("stepping", 1.0).meta
    start, end = rule["platform_a"][0], rule["platform_b"][1]
    result = []
    for x0, y0, x1, y1, bottom, top in boxes:
        if (x1 - x0) > 7.9:  # 跳过程序化补丁自带地板
            continue
        if reverse:
            # 入口改到东侧平台东缘，沿 -x 通过；横向保持地图 y 方向。
            x0, x1 = ENTRY_X + end - x1, ENTRY_X + end - x0
        else:
            # 前向列把程序化模板的错排相位镜像到地图 XML 的相位（首块在 +y 侧）。
            x0, x1 = ENTRY_X + x0 - start, ENTRY_X + x1 - start
            y0, y1 = 2.0 * ENTRY_Y - y1, 2.0 * ENTRY_Y - y0
        result.append((x0, y0, x1, y1, bottom, top))
    return result


def build():
    data = {
        "format_version": np.array(ASSET_FORMAT_VERSION),
        "seed": np.array(ASSET_SEED),
        "num_rows": np.array(ROWS),
        "num_cols": np.array(len(COLUMNS)),
        "patch_size": np.asarray(PATCH_SIZE, dtype=np.float64),
        "border_width": np.array(BORDER_WIDTH, dtype=np.float64),
        "edge_radius": np.array(EDGE_RADIUS, dtype=np.float64),
        "columns": np.asarray(COLUMNS),
        "column_variants": np.zeros(len(COLUMNS), dtype=np.int64),
        "edges": np.empty((0, 2, 3), dtype=np.float32),
        "probe_xy": np.empty((0, 2)),
        "reference_z": np.empty((1, 1, 0)),
        "origins": np.tile(np.asarray([ENTRY_X, ENTRY_Y, 0.0]), (ROWS, len(COLUMNS), 1)),
        "difficulties": np.tile(np.linspace(0.0, 1.0, ROWS)[:, None], (1, len(COLUMNS))),
    }
    for row in range(ROWS):
        difficulty = row / (ROWS - 1)
        for column, name in enumerate(COLUMNS):
            key = f"r{row}c{column}"
            if name == "flat":
                boxes = []
            else:
                boxes = _to_frame(build_obstacle("stepping", difficulty).boxes, reverse=name == "stepping_w")
            boxes.append((0.0, 0.0, PATCH_SIZE[0], PATCH_SIZE[1], -0.4, 0.0))
            boxes = np.asarray(boxes, dtype=np.float64)
            data[key] = np.column_stack((boxes, np.full(len(boxes), -1.0)))
            data[key + "s"] = np.empty((0, 7), dtype=np.float64)
            data[key + "t"] = np.empty((0, 3, 3), dtype=np.float64)
            data[key + "b"] = np.empty((0,), dtype=np.float64)
    return data


def main() -> None:
    course = json.loads(COURSE_META.read_text(encoding="utf-8"))["families"]
    meta = {"asset": str(OUTPUT.relative_to(PROJECT_ROOT)), "xml": "procedural:robocon2027_obstacles",
            "columns": list(COLUMNS), "patch_size": list(PATCH_SIZE), "entry": [ENTRY_X, ENTRY_Y],
            "families": {}}
    stepping = course["stepping"]
    for name in COLUMNS:
        if name == "flat":
            meta["families"][name] = {**course["flat"], "family": name}
        elif name == "stepping":
            meta["families"][name] = {**stepping, "family": name}
        else:
            # 反向列：入口相对block坐标按 180° 旋转镜像（前向距离取 span 余量、横向取反）。
            span = stepping["span"]
            meta["families"][name] = {**stepping, "family": name,
                                      "blocks": [[span - forward, -lateral, top, size]
                                                 for forward, lateral, top, size in stepping["blocks"]]}
    data = build()
    # 逐行 meta：块尺寸/顶面必须随难度变化，不能把第 9 行规则值复制到所有行。
    rows_meta = []
    for row in range(ROWS):
        current = {}
        for column, name in enumerate(COLUMNS):
            item = {**meta["families"][name], "entry": [ENTRY_X, ENTRY_Y, 0.0], "spawn_z": 0.0,
                    "ground_z": 0.0, "proxy": False, "beams": [], "clearance": None}
            boxes = data[f"r{row}c{column}"][:, :6]
            item["top"] = float(max((box[5] for box in boxes), default=0.0))
            if name in ("stepping", "stepping_w"):
                blocks = []
                for x0, y0, x1, y1, bottom, top in boxes:
                    if top <= 0.001 or (x1 - x0) >= 0.5:
                        continue
                    blocks.append([(x0 + x1) / 2 - ENTRY_X, (y0 + y1) / 2 - ENTRY_Y, top, x1 - x0])
                item["blocks"] = sorted(blocks, key=lambda block: (round(block[0], 6), round(block[1], 6)))
            current[name] = item
        rows_meta.append(current)
    meta["rows"] = ROWS
    meta["families_by_row"] = rows_meta
    meta["families"] = rows_meta[-1]
    np.savez_compressed(OUTPUT, **data)
    META_OUTPUT.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT} and {META_OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
