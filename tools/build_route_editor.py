# Copyright (c) 2026-2027 zh
"""
内容：
    生成独立的轨迹绘制页面 tools/route_editor.html：内嵌完整地图几何，可在浏览器里
    点击绘制航点、拖动/删除、设置起点朝向，并导出 scripts/follow_trajectory.py 使用的 JSON。

用法：
    .venv/bin/python tools/build_route_editor.py
    然后用浏览器打开 tools/route_editor.html，画好后点“导出 JSON”，
    把文件保存为 tools/trajectories/my_route.json，再执行：
    python scripts/follow_trajectory.py --mode route --auto-skills \
        --trajectory tools/trajectories/my_route.json --output logs/videos/my_route.mp4
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "src/assets/terrains/robocon2027_field.npz"
OUTPUT = ROOT / "tools/route_editor.html"
LABELS = (("高墙", 1.2, 2.45), ("限高框架", 1.0, -1.5), ("梅花桩", 4.6, 2.45), ("轮胎阵", -2.0, -2.62),
          ("绕桩 L", 4.65, -1.2), ("砖木坑 L", -5.7, 1.5), ("沟壑组合", -5.2, -2.6), ("斜坡", -6.2, -0.3))


def geometry() -> dict:
    """把地形资产转换为画布用的盒体与三角面（世界坐标）。"""
    asset = np.load(ASSET)
    boxes = [[float(x0) - 7.0, float(y0) - 3.0, float(x1) - 7.0, float(y1) - 3.0, float(z1)]
             for x0, y0, x1, y1, _, z1, _ in asset["r0c0"] if z1 > 0.02]
    triangles = [[[float(t[0][0]) - 7.0, float(t[0][1]) - 3.0],
                  [float(t[1][0]) - 7.0, float(t[1][1]) - 3.0],
                  [float(t[2][0]) - 7.0, float(t[2][1]) - 3.0], float(t[:, 2].mean())]
                 for t in asset["r0c0t"]]
    return {"boxes": boxes, "triangles": triangles, "labels": LABELS}


def main() -> None:
    payload = json.dumps(geometry(), ensure_ascii=False)
    template = (ROOT / "tools/route_editor_template.html").read_text(encoding="utf-8")
    OUTPUT.write_text(template.replace("__GEOMETRY__", payload), encoding="utf-8")
    print(f"[INFO] WROTE {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
