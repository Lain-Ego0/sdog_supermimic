# Copyright (c) 2026-2027 zh
"""
内容：
    轨迹/航点定义与纯追踪控制器：从 JSON 读取若干段轨迹，用仿真真值（机身世界位姿）跟踪航点，
    输出机体坐标 (vx, vy, wz) 速度指令，供轨迹回放与完整地图演示共用。

用法：
    轨迹 JSON 形如
    {"segments": [{"name": "wall", "start": [-1.2, 2.0, 0.1], "yaw": 0.0,
                   "waypoints": [[0.0, 2.0], [1.2, 2.0], [2.4, 2.0]],
                   "speed": 0.6, "wz_cap": 1.2, "tolerance": 0.25}]}
    speed / wz_cap / tolerance / min_speed 可省略，默认 0.45 / 0.8 / 0.25 / 0.15；
    可选 rule 为 mdp/field_rules.py 中的 ROUTE_RULES 赛段名，例如 "plank_east"。
    可选 checkpoint 指定该段使用的技能检查点（缺省用 --checkpoint）。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch


def heading_command(speed: float, target_yaw: float, yaw: torch.Tensor) -> torch.Tensor:
    """速度命令 + 航向保持：模拟比赛高层规划器给出的 vx/vy/vw。"""
    error = torch.atan2(torch.sin(target_yaw - yaw), torch.cos(target_yaw - yaw))
    return torch.stack((torch.full_like(yaw, speed), torch.zeros_like(yaw), (0.8 * error).clamp(-0.3, 0.3)), -1)


@dataclass(frozen=True)
class TrajectorySegment:
    """一段轨迹：出生位姿 + 航点序列 + 跟踪参数（全部世界坐标）。"""

    name: str
    start: tuple[float, float, float]
    yaw: float
    waypoints: tuple[tuple[float, float], ...]
    speed: float = 0.45
    wz_cap: float = 0.8
    tolerance: float = 0.25
    min_speed: float = 0.15
    checkpoint: str | None = None  # 该段使用的技能检查点；缺省用命令行 --checkpoint
    align_yaw: float | None = None  # 若给出，则以小速度转向到该世界偏航（waypoints 可为空）
    align_speed: float = 0.3  # 转向时的前向速度；纯原地转不在技能训练分布内
    hold_steps: int = 0  # 段首静止保持的控制步数：让进入障碍前先落回站姿
    strafe: bool = True  # 是否允许侧移指令；越障技能训练时 vy≡0，必须置 False
    rule: str | None = None  # 规则判定参数；None 表示该段不做规则判定（通行段）


@dataclass(frozen=True)
class Route:
    """连续路线：一次出生，按顺序跑若干段（不重置），段间可切换技能。"""

    name: str
    start: tuple[float, float, float]
    yaw: float
    legs: tuple[TrajectorySegment, ...]


def load_route(path: Path) -> Route:
    """读取连续路线 JSON。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    legs = []
    for entry in payload["legs"]:
        if "align_yaw" in entry:
            legs.append(TrajectorySegment(
                name=entry["name"], start=(0.0, 0.0, 0.0), yaw=float(payload["yaw"]), waypoints=(),
                speed=0.0, wz_cap=float(entry["wz_cap"]) if "wz_cap" in entry else 1.0,
                align_yaw=float(entry["align_yaw"]),
                align_speed=float(entry["align_speed"]) if "align_speed" in entry else 0.3,
                checkpoint=entry["checkpoint"] if "checkpoint" in entry else None))
            continue
        points = tuple(tuple(float(value) for value in point) for point in entry["waypoints"])
        legs.append(TrajectorySegment(
            name=entry["name"], start=(0.0, 0.0, 0.0), yaw=float(payload["yaw"]),
            waypoints=points,
            speed=float(entry["speed"]) if "speed" in entry else 0.45,
            wz_cap=float(entry["wz_cap"]) if "wz_cap" in entry else 0.8,
            tolerance=float(entry["tolerance"]) if "tolerance" in entry else 0.25,
            min_speed=float(entry["min_speed"]) if "min_speed" in entry else 0.15,
            strafe=bool(entry["strafe"]) if "strafe" in entry else True,
            rule=entry["rule"] if "rule" in entry else None,
            checkpoint=entry["checkpoint"] if "checkpoint" in entry else None))
    return Route(name=payload["name"], start=tuple(payload["start"]), yaw=float(payload["yaw"]), legs=tuple(legs))


def load_trajectory(path: Path) -> tuple[TrajectorySegment, ...]:
    """读取并校验轨迹 JSON；缺字段或空航点直接报错。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    segments = []
    for entry in payload["segments"]:
        if "align_yaw" in entry:
            segments.append(TrajectorySegment(
                name=entry["name"], start=(0.0, 0.0, 0.0), yaw=float(entry["yaw"]),
                waypoints=(), speed=0.0, wz_cap=float(entry["wz_cap"]) if "wz_cap" in entry else 1.0,
                align_yaw=float(entry["align_yaw"]),
                align_speed=float(entry["align_speed"]) if "align_speed" in entry else 0.3,
                checkpoint=entry["checkpoint"] if "checkpoint" in entry else None))
            continue
        segments.append(TrajectorySegment(
            name=entry["name"], start=tuple(entry["start"]), yaw=float(entry["yaw"]),
            waypoints=tuple(tuple(point) for point in entry["waypoints"]),
            speed=float(entry["speed"]) if "speed" in entry else 0.45,
            wz_cap=float(entry["wz_cap"]) if "wz_cap" in entry else 0.8,
            tolerance=float(entry["tolerance"]) if "tolerance" in entry else 0.25,
            min_speed=float(entry["min_speed"]) if "min_speed" in entry else 0.15,
            strafe=bool(entry["strafe"]) if "strafe" in entry else False,
            rule=entry["rule"] if "rule" in entry else None,
            checkpoint=entry["checkpoint"] if "checkpoint" in entry else None))
    return tuple(segments)


class WaypointController:
    """单调推进的纯追踪控制器：只前进到下一个航点，输出机体坐标 (vx, vy, wz)。"""

    def __init__(self, waypoints, device):
        if len(waypoints) < 2 or any(a == b for a, b in zip(waypoints, waypoints[1:])):
            raise ValueError("Tracking requires at least two waypoints with nonzero edges")
        self.points = torch.tensor(waypoints, dtype=torch.float32, device=device)
        self.edges = self.points[1:] - self.points[:-1]
        self.index = torch.zeros(1, dtype=torch.long, device=device)
        self.done = torch.zeros(1, dtype=torch.bool, device=device)

    def expand(self, num_envs):
        self.index = self.index.expand(num_envs).clone()
        self.done = self.done.expand(num_envs).clone()
        return self

    def forward_command(self, base_pos: torch.Tensor, yaw: torch.Tensor, speed_cap: float, wz_cap: float,
                        tolerance: float = 0.25, min_speed: float = 0.15) -> torch.Tensor:
        """沿折线单调推进。跨过中间点的法平面后，不再回头追点。"""
        xy = base_pos[:, :2]
        edges = self.edges
        # 首点用出边，后续点用入边；前视目标不能反过来决定是否经过航点。
        for order in range(len(edges)):
            offset = xy - self.points[order]
            passed = (offset * edges[max(0, order - 1)]).sum(-1) >= 0
            reached = passed | (offset.norm(dim=-1) < tolerance)
            self.index += (self.index == order) & reached
        edge = edges[(self.index - 1).clamp_min(0)]
        tangent = edge / edge.norm(dim=-1, keepdim=True)
        error = self.points[self.index] - xy
        remaining = (error * tangent).sum(-1)
        lateral = error - remaining[:, None] * tangent
        # 视线始终指向前方中心线，末点附近不因微小横偏急转。
        look = tangent * 0.65 + lateral
        heading = torch.atan2(look[:, 1], look[:, 0])
        delta = torch.atan2(torch.sin(heading - yaw), torch.cos(heading - yaw))
        self.done |= (self.index == len(edges)) & (remaining < tolerance) & (lateral.norm(dim=-1) < tolerance)
        speed = (0.6 * error.norm(dim=-1)).clamp(min_speed, speed_cap) * torch.cos(delta).clamp_min(0)
        return torch.stack((speed, torch.zeros_like(speed), (1.8 * delta).clamp(-wz_cap, wz_cap)), -1)

    def command(self, base_pos: torch.Tensor, yaw: torch.Tensor, speed_cap: float, wz_cap: float,
                tolerance: float = 0.25, min_speed: float = 0.15) -> torch.Tensor:
        for order in range(len(self.points) - 1):
            reached = (base_pos[:, :2] - self.points[order]).norm(dim=-1) < tolerance
            self.index = torch.where(reached & (self.index == order), order + 1, self.index)
        error = self.points[self.index] - base_pos[:, :2]
        heading = torch.atan2(error[:, 1], error[:, 0])
        delta = torch.atan2(torch.sin(heading - yaw), torch.cos(heading - yaw))
        distance = error.norm(dim=-1)
        self.done |= (self.index == len(self.points) - 1) & (distance < tolerance)
        speed = (0.6 * distance).clamp(min(min_speed, speed_cap), speed_cap)
        return torch.stack((speed * torch.cos(delta), speed * torch.sin(delta),
                            (1.6 * delta).clamp(-wz_cap, wz_cap)), -1)


@dataclass(frozen=True)
class SkillSpec:
    """一个技能：检查点与默认跟踪参数。"""

    name: str
    checkpoint: str
    speed: float = 0.45
    min_speed: float = 0.45
    wz_cap: float = 0.3
    strafe: bool = False  # 该技能是否吃侧移指令；越障技能训练时 vy≡0
    waypoints: tuple | None = None  # 该区域固定航点（世界坐标）；None 表示按折线自动切分
    rule: str | None = None  # 完整地图上的赛段名


@dataclass(frozen=True)
class SkillTable:
    """默认（通行）技能与按区域的技能映射；区域为世界坐标 [x0, x1, y0, y1]。"""

    default: SkillSpec
    regions: tuple[tuple[tuple[float, float, float, float], SkillSpec], ...]

    def spec_of(self, name: str) -> SkillSpec:
        if name == self.default.name:
            return self.default
        for _, skill in self.regions:
            if skill.name == name:
                return skill
        raise KeyError(f"Unknown skill: {name}")

    def lookup(self, x: float, y: float) -> SkillSpec | None:
        for (x0, x1, y0, y1), skill in self.regions:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return skill
        return None


def load_skills(path: Path) -> SkillTable:
    """读取技能表 JSON。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))

    def spec(entry, strafe=False):
        return SkillSpec(name=entry["name"], checkpoint=entry["checkpoint"],
                         speed=float(entry["speed"]) if "speed" in entry else 0.45,
                         min_speed=float(entry["min_speed"]) if "min_speed" in entry else 0.45,
                         wz_cap=float(entry["wz_cap"]) if "wz_cap" in entry else 0.3,
                         strafe=strafe or bool(entry["strafe"]) if "strafe" in entry else strafe,
                         waypoints=(tuple(tuple(float(value) for value in point) for point in entry["waypoints"])
                                    if "waypoints" in entry else None),
                         rule=entry["rule"] if "rule" in entry else None)

    regions = tuple((tuple(float(value) for value in entry["area"]), spec(entry)) for entry in payload["regions"])
    return SkillTable(default=spec(payload["default"], strafe=True), regions=regions)


def _resample(points, step: float = 0.25):
    """按固定步长重采样折线，保证穿过区域的线段也能被识别。"""
    out = [points[0]]
    for start, end in zip(points[:-1], points[1:], strict=True):
        distance = math.hypot(end[0] - start[0], end[1] - start[1])
        count = max(1, int(distance / step))
        for index in range(1, count + 1):
            ratio = index / count
            out.append((start[0] + (end[0] - start[0]) * ratio, start[1] + (end[1] - start[1]) * ratio))
    return out


def _simplify(points, epsilon: float):
    """Ramer–Douglas–Peucker 折线抽稀：直线段只保留端点，转弯处保留原航点。"""
    if len(points) <= 2:
        return list(points)
    start, end = points[0], points[-1]
    chord = (end[0] - start[0], end[1] - start[1])
    length = math.hypot(*chord)
    worst, index = 0.0, 0
    for order in range(1, len(points) - 1):
        if length == 0.0:
            offset = math.hypot(points[order][0] - start[0], points[order][1] - start[1])
        else:
            offset = abs(chord[1] * (points[order][0] - start[0])
                         - chord[0] * (points[order][1] - start[1])) / length
        if offset > worst:
            worst, index = offset, order
    if worst <= epsilon:
        return [start, end]
    head = _simplify(points[:index + 1], epsilon)
    tail = _simplify(points[index:], epsilon)
    return head[:-1] + tail


def auto_route(start, yaw: float, polyline, table: SkillTable, *, align_speed: float = 0.3) -> Route:
    """把一条折线按障碍区域自动切分成带技能的腿：区域段用该障碍技能，其余用通行技能，
    并在每次进入障碍前插入一次朝向对齐。"""
    points = _resample([tuple(float(value) for value in point) for point in polyline])
    if len(points) < 2:
        raise ValueError("Polyline needs at least two points")
    names = [(table.lookup(*point).name if table.lookup(*point) is not None else table.default.name)
             for point in points]
    groups = []
    first = 0
    for index in range(1, len(names) + 1):
        if index == len(names) or names[index] != names[first]:
            groups.append((names[first], points[first:index]))
            first = index
    legs = []
    for order, (name, group) in enumerate(groups):
        # 直线段抽稀到折线拐点：0.25 m 间距会让纯追踪的偏航指令频繁饱和、并把指令速度
        # 压到下限，与各障碍分段评测时的指令序列差距很大；转弯段仍保留原密度。
        fixed = table.spec_of(name).waypoints
        group = list(fixed) if fixed is not None else _simplify(group, 0.12)
        moving = group if len(group) >= 2 else [group[0], points[min(points.index(group[0]) + 1, len(points) - 1)]]
        if moving[0] == moving[-1]:
            continue
        heading = math.atan2(moving[1][1] - moving[0][1], moving[1][0] - moving[0][0])
        if name != table.default.name:
            legs.append(TrajectorySegment(name=f"align_{name}", start=(0.0, 0.0, 0.0), yaw=yaw, waypoints=(),
                                          speed=0.0, wz_cap=1.2, align_yaw=heading, align_speed=align_speed,
                                          checkpoint=table.default.checkpoint))
        skill = table.spec_of(name)
        # 障碍段收严到点半径：入口横向误差直接决定窄障碍（单木桥 0.4 m）能否上桥。
        # 越障技能训练命令是纯前进（vy≡0、|wz|≤0.3）；折线重采样后航点仅 0.25 m 间距，
        # 纯追踪会因横向偏差下发 0.2 m/s 级侧移，越障段必须禁用侧移，只保留偏航修正。
        strafe = skill.strafe
        hold_steps = 0 if strafe else 30  # 越障段先站定 0.6 s，复现分段评测的静止起步相位
        legs.append(TrajectorySegment(name=name, start=(0.0, 0.0, 0.0), yaw=yaw, waypoints=tuple(moving),
                                      speed=skill.speed, min_speed=skill.min_speed, wz_cap=skill.wz_cap,
                                      tolerance=0.14 if skill.rule else 0.25, strafe=strafe,
                                      hold_steps=hold_steps, rule=skill.rule,
                                      checkpoint=skill.checkpoint))
    if not legs:
        raise ValueError("Auto route produced no legs")
    start = tuple(float(value) for value in start)
    return Route(name="auto", start=start if len(start) == 3 else (*start, 0.0), yaw=yaw, legs=tuple(legs))
