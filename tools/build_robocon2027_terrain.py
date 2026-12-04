# Copyright (c) 2026-2027 zh
"""
内容：
    把 ROBOCON2027 障碍几何打包成 MjLab 地块资产（盒体 + 三角棱柱 + 出生点）。

用法：
    .venv/bin/python tools/build_robocon2027_terrain.py
    .venv/bin/python tools/build_robocon2027_terrain.py --rows 6 --output logs/terrain/rc6.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.sdog.robocon2027_obstacles import (  # noqa: E402
    FAMILIES, PATCH_SIZE, SPAWN, build_obstacle, verify_rules,
)

DEFAULT_OUTPUT = "src/assets/terrains/robocon2027.npz"


def pack(rows: int = 10, border_width: float = 20.0, families=FAMILIES) -> dict:
    """按 行=难度、列=地形族 打包资产，键布局与 PROOF 预打包地形一致。"""
    verify_rules()
    columns = len(families)
    data = {
        "format_version": np.array("robocon2027_terrain_v1"),
        "seed": np.array(2027),
        "num_rows": np.array(rows),
        "num_cols": np.array(columns),
        "patch_size": np.array(PATCH_SIZE, dtype=np.float64),
        "border_width": np.array(border_width, dtype=np.float64),
        "edge_radius": np.array(0.05, dtype=np.float64),
        "columns": np.asarray(families),
        "column_variants": np.zeros(columns, dtype=np.int64),
        "edges": np.empty((0, 2, 3), dtype=np.float32),
        "probe_xy": np.empty((0, 2), dtype=np.float64),
        "reference_z": np.empty((rows, columns, 0), dtype=np.float64),
    }
    origins = np.empty((rows, columns, 3), dtype=np.float64)
    difficulties = np.empty((rows, columns), dtype=np.float64)
    for row in range(rows):
        difficulty = row / max(rows - 1, 1)
        for col, family in enumerate(families):
            patch = build_obstacle(family, difficulty)
            key = f"r{row}c{col}"
            boxes = np.asarray(patch.boxes, dtype=np.float64).reshape(-1, 6)
            boxes = np.column_stack((boxes, np.full(len(boxes), -1.0)))
            data[key] = boxes
            data[key + "s"] = np.empty((0, 7), dtype=np.float64)
            data[key + "t"] = np.asarray(patch.prisms, dtype=np.float64).reshape(-1, 3, 3)
            data[key + "b"] = np.asarray(patch.prism_bottoms, dtype=np.float64)
            origins[row, col] = SPAWN
            difficulties[row, col] = difficulty
    data.update(origins=origins, difficulties=difficulties)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the ROBOCON2027 obstacle terrain asset")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--families", nargs="+", default=None,
                        help="只打包指定地形族（用于单族技能课程）；默认全部 8 族。")
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    args = parser.parse_args()
    if args.rows < 2:
        raise ValueError(f"--rows must be at least 2, got {args.rows}")
    families = FAMILIES if args.families is None else tuple(args.families)
    data = pack(args.rows, families=families)
    output = args.output if args.output.is_absolute() else Path(__file__).resolve().parents[1] / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    geoms = sum(len(data[f"r{row}c{col}"]) + len(data[f"r{row}c{col}t"])
                for row in range(args.rows) for col in range(len(families)))
    print(f"Built ROBOCON2027 terrain: {output} rows={args.rows} cols={len(families)} "
          f"families={families} geoms={geoms}", flush=True)


if __name__ == "__main__":
    main()
