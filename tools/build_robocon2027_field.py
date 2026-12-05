# Copyright (c) 2026-2027 zh
"""
内容：
    把 ROBOCON2027 完整地图的障碍赛场地构建为 MjLab 预打包地形资产，并输出评估用障碍包围盒 JSON。

用法：
    .venv/bin/python tools/build_robocon2027_field.py
    .venv/bin/python tools/build_robocon2027_field.py --xml /path/to/Robocon2027v4.xml \
        --output src/assets/terrains/robocon2027_field.npz --meta src/assets/terrains/robocon2027_field_meta.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.robocon2027_terrain.field import build_field, group_meta, pack_asset  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XML = Path(__file__).resolve().parents[1].parent / "ROBOCON-Legged-Map/Robocon2027v4.xml"
DEFAULT_OUTPUT = "src/assets/terrains/robocon2027_field.npz"
DEFAULT_META = "src/assets/terrains/robocon2027_field_meta.json"


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the ROBOCON2027 full-field terrain asset")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--meta", type=Path, default=Path(DEFAULT_META))
    args = parser.parse_args()
    xml_path = _resolve(args.xml)
    patch = build_field(xml_path)
    data = pack_asset(patch)
    output = _resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    meta_path = _resolve(args.meta)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta = group_meta(patch)
    # 每个障碍一行，便于人工核对与评估脚本读取。
    meta_text = "{\n" + ",\n".join(f'  "{key}": {json.dumps(bounds)}' for key, bounds in meta.items()) + "\n}\n"
    meta_path.write_text(meta_text, encoding="utf-8")
    print(f"Built ROBOCON2027 field asset: {output} boxes={len(patch.boxes)} "
          f"prisms={len(patch.prisms)} meta={meta_path}", flush=True)
    for name, dropped in patch.dropped_faces.items():
        print(f"  mesh {name}: triangles={dropped['triangles']} vertical_dropped={dropped['vertical']} "
              f"flat_dropped={dropped['flat']}", flush=True)
    for key, bounds in meta.items():
        print(f"  {key}: x={bounds['x']} y={bounds['y']} z={bounds['z']}", flush=True)


if __name__ == "__main__":
    main()
