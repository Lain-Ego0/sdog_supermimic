# Copyright (c) 2026-2027 zh
"""
内容：
    按地形模式声明地形族、特殊族、前进族、锐边族与掉坑族；
    教师、命令、课程、奖励与上下文共用同一份定义。

用法：
    由任务模型与适配器按 cfg.terrain.mode 调用 terrain_families(mode)。
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config.sdog.robocon2027_obstacles import FAMILIES as ROBOCON2027_FAMILIES
from src.config.sdog.robocon2027_obstacles import PIT_FAMILIES as ROBOCON2027_PIT_FAMILIES


@dataclass(frozen=True)
class TerrainFamilies:
    """一族集合的完整语义；names 的全局序号即上下文中的地形族号。"""

    names: tuple[str, ...]
    special: tuple[str, ...]
    forward: tuple[str, ...]
    edge: tuple[str, ...]
    pit: tuple[str, ...]


PROOF_PARKOUR = TerrainFamilies(
    names=(
        "stairs_30", "stairs_30_inv", "stairs_30_straight", "stairs_30_inv_straight",
        "hurdle", "gap", "climb", "stairs_inv_high_straight", "stepping_stones",
    ),
    special=("gap", "climb", "hurdle", "stairs_inv_high_straight", "stepping_stones"),
    forward=("gap", "climb", "hurdle", "stairs_inv_high_straight", "stepping_stones",
             "stairs_30_straight", "stairs_30_inv_straight"),
    edge=("gap", "climb", "stairs_inv_high_straight"),
    pit=("gap", "stepping_stones"),
)

# 导航技能（绕桩）与越障族共享族号空间，训练资产可以只取其中若干列。
# 额外技能族（反向梅花桩、沟壑斜坡、绕桩）排在地图主族之后，只占用上下文族号。
ROBOCON2027 = TerrainFamilies(
    names=(*ROBOCON2027_FAMILIES, "slalom", "gully_ramp", "stepping_w", "gully_rev"),
    special=tuple(name for name in (*ROBOCON2027_FAMILIES, "slalom", "gully_ramp", "stepping_w", "gully_rev")
                  if name != "flat"),
    forward=(*ROBOCON2027_FAMILIES, "slalom", "gully_ramp", "stepping_w", "gully_rev"),
    edge=("gully", "pit", "tires", "stepping", "plank", "gully_ramp", "stepping_w", "gully_rev"),
    pit=ROBOCON2027_PIT_FAMILIES,
)

_EMPTY = TerrainFamilies(names=(), special=(), forward=(), edge=(), pit=())

_TABLES = {"parkour": PROOF_PARKOUR, "robocon": ROBOCON2027, "flat": _EMPTY, "rough": _EMPTY}


def terrain_families(mode: str) -> TerrainFamilies:
    """返回该地形模式的地形族语义；平地与粗糙地形没有障碍族表。"""
    return _TABLES[mode]
