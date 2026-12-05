# Copyright (c) 2026-2027 zh
"""
内容：
    从 ROBOCON2027 地图 XML 构建逐障碍训练课程资产（+x 通过方向），并写出训练/评测共用的判据 meta。
    默认单行规则尺寸；--rows N 时 0..N-2 行为程序化难度、第 N-1 行为 XML 规则几何。
    可选家族用于单障碍与双向技能资产。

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
DEFAULT_OUTPUT = "src/assets/terrains/robocon2027_course.npz"
ASSET_FORMAT_VERSION = "robocon2027_course_v2"
ASSET_SEED = 2027
BORDER_WIDTH = 20.0
EDGE_RADIUS = 0.05


def pack(columns, patches, rows):
    """patches[row][column]；按 ProofColumnCfg 约定打包。"""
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
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ROBOCON2027 per-obstacle course asset from map XML.")
    parser.add_argument("--xml", type=Path, default=MAP_XML)
    parser.add_argument("--families", nargs="+", default=list(COURSE_FAMILIES),
                        help="列顺序；默认 9 列主课程（含 flat、gully_ramp）。")
    parser.add_argument("--rows", type=int, default=1,
                        help="行数；>1 时 0..rows-2 程序化难度，最后一行 XML 规则几何。")
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--meta", type=Path, default=None)
    args = parser.parse_args()
    if args.rows < 1:
        raise ValueError(f"--rows must be positive, got {args.rows}")
    columns, rule_patches, meta = build_course(args.xml, tuple(args.families))
    rule = dict(zip(columns, rule_patches))
    patches = []
    for row in range(args.rows):
        if row == args.rows - 1:
            patches.append([rule[name] for name in columns])
            continue
        difficulty = row / max(args.rows - 2, 1)
        patches.append([build_procedural(name, difficulty) for name in columns])
    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    meta_path = args.meta if args.meta is not None else output.with_name(output.stem + "_meta.json")
    meta_path = meta_path if meta_path.is_absolute() else PROJECT_ROOT / meta_path
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **pack(columns, patches, args.rows))
    payload = {"asset": str(output.relative_to(PROJECT_ROOT)), "xml": args.xml.name, "columns": list(columns),
               "rows": args.rows, "patch_size": list(PATCH_SIZE), "entry": [ENTRY_X, ENTRY_Y],
               "families": meta}
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {output} and {meta_path}: rows={args.rows} cols={len(columns)}", flush=True)
    for name in columns:
        patch = rule[name]
        print(f"{name:11s} span={patch.meta['span']:.3f} goal={patch.meta['goal_forward']:.2f} "
              f"lateral={patch.meta['lateral_band']} ground={patch.meta['ground_band']}", flush=True)


if __name__ == "__main__":
    main()
