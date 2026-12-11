# Copyright (c) 2026-2027 zh
"""
内容：
    从 ROBOCON2027 地图 XML 构建逐障碍训练课程资产（+x 通过方向），并写出逐难度行、
    训练/评测共用的判据 meta。默认单行规则尺寸；--rows N 时 0..N-2 行为程序化难度、
    第 N-1 行为 XML 规则几何。可选家族用于单障碍与双向技能资产。

用法：
    .venv/bin/python tools/build_robocon2027_course.py --rows 10 \\
        --output src/assets/terrains/robocon2027_course10.npz
    .venv/bin/python tools/build_robocon2027_course.py --families flat stepping stepping_w \\
        --output src/assets/terrains/robocon2027_stepping_bi.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.robocon2027_terrain.curriculum import build_procedural
from tools.robocon2027_terrain.course import COURSE_FAMILIES, ENTRY_X, ENTRY_Y, PATCH_SIZE, build_course

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAP_XML = Path(__file__).resolve().parents[1].parent / "ROBOCON-Legged-Map/Robocon2027v4.xml"
DEFAULT_OUTPUT = "src/assets/terrains/robocon2027_course10.npz"
ASSET_FORMAT_VERSION = "robocon2027_course_v3"
ASSET_SEED = 2027
BORDER_WIDTH = 20.0
EDGE_RADIUS = 0.05


def _close(value, expected, name, tolerance=1e-6):
    if abs(float(value) - float(expected)) > tolerance:
        raise AssertionError(f"{name}: {value:.6f} != {expected:.6f}")


def verify_rule_meta(meta: dict) -> None:
    """断言 XML 规则行的关键尺寸；防止地图/切补丁漂移。"""
    frame = meta["frame"]
    _close(frame["clearance"], 0.29, "frame clearance")
    _close(frame["top"], 0.33, "frame beam top")
    if len(frame["beams"]) != 3:
        raise AssertionError(f"frame beams: {frame['beams']} != 3")
    wall = meta["wall"]
    _close(wall["top"], 0.30, "wall height")
    _close(wall["span"], 0.08, "wall thickness")
    gully = meta["gully"]
    _close(gully["top"], 0.36, "gully platform")
    _close(gully["goal_forward"], 2.3, "gully goal")
    pit = meta["pit"]
    _close(pit["top"], 0.15, "pit fence")
    _close(pit["goal_forward"], 2.5, "pit goal")
    tires = meta["tires"]
    _close(tires["top"], 0.165, "tire height")
    _close(tires["span"], 2.2, "tire span")
    stepping = meta["stepping"]
    _close(stepping["top"], 0.10, "stepping top")
    if len(stepping["blocks"]) != 6:
        raise AssertionError(f"stepping blocks: {len(stepping['blocks'])} != 6")
    for block in stepping["blocks"]:
        _close(block[3], 0.20, "stepping block size")
        _close(block[2], 0.10, "stepping block top")
    plank = meta["plank"]
    _close(plank["top"], 0.10, "plank height")
    _close(plank["lane_half"], 0.20, "plank half width")
    _close(plank["span"], 3.0, "plank length")
    _close(meta["gully_ramp"]["top"], 0.36, "gully ramp top")


def pack(columns, patches, rows_meta, rows):
    """patches[row][column]；按 ProofColumnCfg 约定打包，并写逐行 meta。"""
    data = {
        "format_version": np.array(ASSET_FORMAT_VERSION),
        "seed": np.array(ASSET_SEED),
        "num_rows": np.array(rows),
        "num_cols": np.array(len(columns)),
        "patch_size": np.asarray(PATCH_SIZE, dtype=np.float64),
        "border_width": np.array(BORDER_WIDTH, dtype=np.float64),
        "edge_radius": np.array(EDGE_RADIUS, dtype=np.float64),
        "columns": np.asarray(columns),
        "column_variants": np.zeros(len(columns), dtype=np.int64),
        "edges": np.empty((0, 2, 3), dtype=np.float32),
        "probe_xy": np.empty((0, 2)),
        "reference_z": np.empty((1, 1, 0)),
        "origins": np.zeros((rows, len(columns), 3)),
        "difficulties": np.zeros((rows, len(columns))),
    }
    for row in range(rows):
        for column, patch in enumerate(patches[row]):
            key = f"r{row}c{column}"
            boxes = np.asarray(patch.boxes, dtype=np.float64).reshape(-1, 6)
            data[key] = np.column_stack((boxes, np.full(len(boxes), -1.0)))
            data[key + "s"] = np.empty((0, 7), dtype=np.float64)
            data[key + "t"] = np.asarray(patch.prisms, dtype=np.float64).reshape(-1, 3, 3)
            data[key + "b"] = np.asarray(patch.prism_bottoms, dtype=np.float64)
            data["origins"][row, column] = (ENTRY_X, ENTRY_Y, patch.spawn_z)
            data["difficulties"][row, column] = row / max(rows - 1, 1)
    json.dumps(rows_meta)  # 提前暴露不可序列化字段
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ROBOCON2027 per-obstacle course asset from map XML.")
    parser.add_argument("--xml", type=Path, default=MAP_XML)
    parser.add_argument("--families", nargs="+", default=list(COURSE_FAMILIES),
                        help="列顺序；默认 9 列主课程（含 flat、gully_ramp）。")
    parser.add_argument("--rows", type=int, default=10,
                        help="行数；默认 10（0..8 程序化、第 9 行 XML 规则几何）。")
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--meta", type=Path, default=None)
    args = parser.parse_args()
    if args.rows < 1:
        raise ValueError(f"--rows must be positive, got {args.rows}")
    columns, rule_patches, rule_meta = build_course(args.xml, tuple(args.families))
    if args.rows > 1 and set(columns) == set(COURSE_FAMILIES):
        verify_rule_meta(rule_meta)
    rule = dict(zip(columns, rule_patches))
    patches, rows_meta = [], []
    for row in range(args.rows):
        if row == args.rows - 1:
            patches.append([rule[name] for name in columns])
            rows_meta.append({name: rule_meta[name] for name in columns})
            continue
        difficulty = row / max(args.rows - 2, 1)
        built = [build_procedural(name, difficulty) for name in columns]
        patches.append([patch for patch, _ in built])
        rows_meta.append({name: meta for name, (_, meta) in zip(columns, built)})
    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    meta_path = args.meta if args.meta is not None else output.with_name(output.stem + "_meta.json")
    meta_path = meta_path if meta_path.is_absolute() else PROJECT_ROOT / meta_path
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **pack(columns, patches, rows_meta, args.rows))
    payload = {"asset": str(output.relative_to(PROJECT_ROOT)), "xml": args.xml.name, "columns": list(columns),
               "rows": args.rows, "patch_size": list(PATCH_SIZE), "entry": [ENTRY_X, ENTRY_Y],
               "families_by_row": rows_meta,
               # 第 9 行（规则行）的快捷视图；运行时只读 families_by_row。
               "families": rows_meta[-1]}
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {output} and {meta_path}: rows={args.rows} cols={len(columns)}", flush=True)
    for name in columns:
        patch = rule[name]
        print(f"{name:11s} span={patch.meta['span']:.3f} goal={patch.meta['goal_forward']:.2f} "
              f"lateral={patch.meta['lateral_band']} ground={patch.meta['ground_band']}", flush=True)


if __name__ == "__main__":
    main()
