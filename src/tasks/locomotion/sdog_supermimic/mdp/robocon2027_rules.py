# Copyright (c) 2026-2027 zh
"""
内容：
    按规则书表 2 判定 ROBOCON2027 各障碍的通过/失败，不使用位移阈值。
    判据只读取机身与足端世界坐标、终止标志，与地形课程解耦，可用于单障碍评估与完整地图测试。

用法：
    由 scripts/eval_robocon2027.py 构造并按控制步 update。
"""

from __future__ import annotations

import torch

from src.config.sdog.robocon2027_obstacles import build_obstacle


GROUND_FOOT_Z = 0.045  # 足端 site 触地高度阈值（足端碰撞球半径 0.018 m）。
GROUND_CHECK_FAMILIES = ("gully", "gully_rev", "stepping", "stepping_w", "plank", "pit", "tires")  # 规则含"≥1/2 足触地即失败"的族。
LATERAL_FAMILIES = ("frame", "wall", "gully", "gully_ramp", "gully_rev", "plank", "stepping",
                    "stepping_w", "tires")  # 必须沿障碍区域通过的族。


class Robocon2027Judge:
    """累积单回合轨迹并给出规则判定；meta 使用地块局部坐标，corner 由 reset 传入。"""

    def __init__(self, meta: dict, num_envs: int, device="cpu"):
        self.family = meta["family"]
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.corner = torch.zeros((num_envs, 2), device=self.device)
        self.span = torch.tensor(meta["span"], device=self.device)
        # 出口平面与判据带：课程 meta 用 goal / lateral_band；旧程序化 meta 退回几何 span。
        self.cross = float(meta["cross"]) if "cross" in meta else float(self.span[1])
        self.band = torch.tensor(meta["band"], device=self.device) if "band" in meta else self.span
        self.ground_band = (torch.tensor(meta["ground_band"], device=self.device)
                            if "ground_band" in meta else self.span)
        lane = meta["lane_y"]
        self.lane = torch.tensor(lane, device=self.device)
        self.top = torch.tensor(meta["top"], device=self.device) if "top" in meta else None
        # 累积量
        self.crossed = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self.ground_violation = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self.height_violation = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self.stepped_post = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self.lateral_violation = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self.missed = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self.max_lateral = torch.zeros((num_envs,), device=self.device)
        self.blocks = []
        self.allow_rects = ([torch.tensor(rect, device=self.device) for rect in meta["allow_rects"]]
                           if "allow_rects" in meta else [])
        if "blocks" in meta:
            centers = torch.tensor([(x, y) for x, y, _ in meta["blocks"]], device=self.device)
            self.blocks = (centers, meta["blocks"][0][2], torch.zeros((num_envs, len(centers)), dtype=torch.bool,
                                                                     device=self.device))
        if "rect" in meta:
            self.rect = torch.tensor(meta["rect"], device=self.device)
        if "posts" in meta:
            self.posts = torch.tensor(meta["posts"], device=self.device)
        if "beams" in meta:
            self.family_beams = torch.tensor(meta["beams"], device=self.device)
            self.clearance = torch.tensor(meta["clearance"], device=self.device)
        if "pit" in meta:
            self.rect = torch.tensor(meta["pit"], device=self.device)

    def reset(self, corner: torch.Tensor) -> None:
        """corner 为地块角点世界坐标；可传 (2,) 或 (N,2)，完整地图直接传零（meta 已是世界坐标）。"""
        corner = corner.to(self.device)
        self.corner = corner.expand(self.num_envs, 2).clone() if corner.dim() == 1 else corner.clone()
        self.crossed.zero_()
        self.ground_violation.zero_()
        self.height_violation.zero_()
        self.stepped_post.zero_()
        self.lateral_violation.zero_()
        self.missed.zero_()
        self.max_lateral.zero_()
        if self.blocks:
            self.blocks[2].zero_()

    def _local(self, xy: torch.Tensor) -> torch.Tensor:
        return xy - self.corner[:, None, :] if xy.dim() == 3 else xy - self.corner

    def update(self, base_xy: torch.Tensor, base_z: torch.Tensor, foot_xyz: torch.Tensor,
               terminated: torch.Tensor) -> None:
        """按控制步累积：越线、横向越界、坑带内多足触地、梅花桩逐块接触。"""
        feet_local = self._local(foot_xyz[..., :2])
        base_local = self._local(base_xy)
        inside = (base_local[:, 0] >= self.band[0]) & (base_local[:, 0] <= self.band[1])
        self.crossed |= base_local[:, 0] > self.cross
        self.max_lateral = torch.maximum(self.max_lateral, (base_local[:, 1] - 4.0).abs())
        in_band = inside & ~terminated
        ground = foot_xyz[..., 2] < GROUND_FOOT_Z
        # 规则允许贴地的障碍内部区域：轮胎阵矩形内与砖木坑坑内；其余族整个带内均不允许地面支撑。
        if self.allow_rects:
            inside_area = torch.zeros_like(ground)
            for rect in self.allow_rects:
                inside_area |= ((feet_local[..., 0] >= rect[0]) & (feet_local[..., 0] <= rect[1])
                                & (feet_local[..., 1] >= rect[2]) & (feet_local[..., 1] <= rect[3]))
        elif self.family == "tires":
            inside_area = ((feet_local[..., 0] >= self.rect[0]) & (feet_local[..., 0] <= self.rect[2])
                           & (feet_local[..., 1] >= self.rect[1]) & (feet_local[..., 1] <= self.rect[3]))
        elif self.family == "pit":
            inside_area = ((feet_local[..., 0] >= self.rect[0]) & (feet_local[..., 0] <= self.rect[1])
                           & (feet_local[..., 1] >= self.lane[0]) & (feet_local[..., 1] <= self.lane[1]))
        else:
            inside_area = torch.zeros_like(ground)
        feet_in_band = ((feet_local[..., 0] >= self.ground_band[0])
                        & (feet_local[..., 0] <= self.ground_band[1]))
        if self.family in GROUND_CHECK_FAMILIES:
            self.ground_violation |= ((ground & feet_in_band & ~inside_area).sum(-1) >= 2) & in_band
        if self.family in LATERAL_FAMILIES:
            center = 0.5 * (self.lane[0] + self.lane[1])
            self.lateral_violation |= (((base_local[:, 1] - center).abs() > self.lane[1] - center) & in_band)
        if self.family == "slalom":
            for post_x, post_y in self.posts:
                near = ((foot_xyz[..., 0] - post_x).abs() <= 0.06) & ((foot_xyz[..., 1] - post_y).abs() <= 0.06)
                self.stepped_post |= (near & (foot_xyz[..., 2] > 0.08)).any(-1)
        if self.family == "frame":
            top = base_z + 0.044  # 机身半高（base_link.obj z 半高 0.044）。
            for beam in self.family_beams:
                near = (base_local[:, 0] - beam).abs() < 0.06
                self.height_violation |= near & (top > self.clearance + 0.005) & ~terminated
        if self.blocks:
            centers, size, seen = self.blocks
            dx = (feet_local[..., 0:1] - centers[None, :, 0]).abs()
            dy = (feet_local[..., 1:2] - centers[None, :, 1]).abs()
            on_block = (dx <= size / 2 + 0.03) & (dy <= size / 2 + 0.03) & (
                foot_xyz[..., 2:3] >= self.top - 0.03) & (foot_xyz[..., 2:3] <= self.top + 0.06)
            seen |= on_block.any(1)
            self.blocks = (centers, size, seen)

    def result(self) -> dict[str, torch.Tensor]:
        """返回逐环境的通过标志与失败原因分解。"""
        if self.blocks:
            self.missed = ~self.blocks[2].all(-1)
        passed = (self.crossed & ~self.ground_violation & ~self.lateral_violation & ~self.missed
                  & ~self.height_violation & ~self.stepped_post)
        return {"pass": passed, "crossed": self.crossed, "ground_violation": self.ground_violation,
                "lateral_violation": self.lateral_violation, "missed": self.missed,
                "height_violation": self.height_violation, "stepped_post": self.stepped_post,
                "max_lateral": self.max_lateral}


def asset_judge(family: str, difficulty: float, num_envs: int, device="cpu"):
    """按资产几何构造判定器（训练地形族）。"""
    return Robocon2027Judge(build_obstacle(family, difficulty).meta, num_envs, device)


def course_judge(family: str, meta: dict, num_envs: int, device="cpu", entry=(3.0, 4.0)):
    """按逐障碍课程 meta（补丁局部坐标）构造判定器。"""
    family_meta = meta[family]
    low, high = entry
    half = family_meta["lane_half"]
    lateral = family_meta["lateral_band"]
    ground = family_meta["ground_band"]
    judge_meta = {
        "family": family,
        "span": (low, low + family_meta["span"]),
        "cross": low + family_meta["goal_forward"],
        "band": (low + lateral[0], low + lateral[1]) if lateral else (low, low + family_meta["span"]),
        "ground_band": (low + ground[0], low + ground[1]) if ground else (low, low + family_meta["span"]),
        "lane_y": (high - half, high + half),
        "allow_rects": [(low + a, low + b, high + c, high + d)
                        for a, b, c, d in family_meta["allow_rects"]],
    }
    if family_meta["blocks"]:
        judge_meta["blocks"] = [(low + forward, high + lateral, top)
                                for forward, lateral, top in family_meta["blocks"]]
        judge_meta["top"] = family_meta["blocks"][0][2]
    if "beams" in family_meta:
        judge_meta["beams"] = [low + beam for beam in family_meta["beams"]]
        judge_meta["clearance"] = family_meta["clearance"]
    return Robocon2027Judge(judge_meta, num_envs, device)
