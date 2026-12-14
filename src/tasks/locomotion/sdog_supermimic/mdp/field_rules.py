# Copyright (c) 2026-2027 zh
"""内容：依据 V2.0 表 2，在完整比赛地图上定义分段、接触目标与单次尝试判据。"""

from dataclasses import dataclass, replace
import math

import torch

from .course_rules import FRAME_BASE_HALF_HEIGHT, GROUND_CLEARANCE_M, top_contact
from .reference_state import CONTACT_FOUND


FIELD_ASSET = "src/assets/terrains/robocon2027_field.npz"


@dataclass
class Segment:
    """单个障碍的出生位姿、阶段速度指令与判据区域（世界坐标）。"""

    name: str
    spawn: tuple[float, float]
    yaw: float
    phases: tuple[tuple[float, float, float, float], ...] = ()
    scope: str = "obstacle"
    axis: int = 0
    direction: int = 1
    band: tuple[float, float] = (0.0, 0.0)
    cross: float | None = None  # 出口平面（沿通行轴的世界坐标）；None 时用 band 远端。
    lateral_band: tuple[float, float] | None = None  # 横向判据的沿轴区间；None 时用 band。
    center: float = 0.0
    half: float = 0.5
    ground_check: bool = True
    spawn_z: float = 0.0
    rect: tuple[float, float, float, float] | None = None
    blocks: tuple[tuple[float, float], ...] = ()
    block_size: float = 0.2
    block_top: float = 0.1
    beams: tuple[float, ...] = ()  # 限高框架梁的世界 x，进入判定带时必须从梁下通过。
    clearance: float = 0.29
    steps: tuple[tuple[float, float, float, float, float], ...] = ()  # 沟壑逐级台阶 (x0,x1,y0,y1,top)。
    pit_rects: tuple[tuple[float, float, float, float], ...] = ()  # 砖木坑内部允许触地的两块区域。
    speed_cap: float = 0.25
    wz_cap: float = 0.3
    waypoints: tuple[tuple[float, float], ...] = ()
    target_radius: float = 0.35
    posts: tuple[tuple[float, float], ...] = ()
    discs: tuple[tuple[float, float], ...] = ()


_STEPPING_BLOCKS = ((3.825, 2.2), (4.425, 2.2), (5.025, 2.2), (4.125, 1.8), (4.725, 1.8), (5.325, 1.8))

SEGMENTS = (
    # 高墙：表 2 只要求跃过或攀爬通过，允许跳越不接触墙顶。出生在单木桥桥面东段，
    # 下桥后沿平地助跑至墙约 2.36 m。
    Segment("wall", (-1.20, 2.0), 0.0, ((6.0, 0.8, 0.0, 0.0),), band=(1.16, 1.24), cross=1.76,
            lateral_band=(0.16, 1.76), center=2.0, half=0.45, ground_check=False, spawn_z=0.10),
    # 单木桥即地图 platform_04：3000×400×100，西端 x=-3.5、东端 x=-0.5、桥面 y∈[1.8,2.2]。
    # 按路线走向从东端进、-x 穿过；桥面仅 0.4 m 宽，越过桥侧缘即判失败。
    Segment("plank", (0.55, 2.00), math.pi, ((14.0, 0.40, 0.0, 0.0),), band=(-3.50, -0.50), cross=-3.90,
            lateral_band=(-3.90, 0.50), center=2.0, half=0.20, direction=-1),
    # 地图框架西侧紧邻轮胎阵（助跑仅 1.26 m），东侧有 2.6 m 净空；评估用东侧进、-x 方向通过。
    Segment("frame", (2.60, -2.02), math.pi, ((7.0, 0.35, 0.0, 0.0),), band=(0.54, 1.46), cross=0.18,
            lateral_band=(0.16, 2.46), center=-2.02, half=0.45, ground_check=False, direction=-1,
            beams=(0.58, 1.00, 1.42), clearance=0.29),
    # 路线实际方向：从西侧进入（西侧紧邻轮胎阵，仅 1.06 m 助跑），+x 穿过两道梁。
    Segment("frame_w", (-0.60, -2.02), 0.0, ((7.0, 0.35, 0.0, 0.0),), band=(0.54, 1.46), cross=1.84,
            lateral_band=(-0.44, 1.86), center=-2.02, half=0.45, ground_check=False,
            beams=(0.58, 1.00, 1.42), clearance=0.29),
    Segment("tires", (-3.60, -2.0), 0.0, ((7.0, 0.50, 0.0, 0.0),), band=(-3.10, -0.90), cross=-0.40,
            lateral_band=(-4.10, -0.90), center=-2.0, half=0.55, rect=(-3.10, -2.55, -0.90, -1.45)),
    # 梅花桩：6 块 0.2 m 方块两排交错，西端第一块在 y=2.2，东端末块在 y=1.8。
    # 两个方向各一段：规则上从一侧平台进、另一侧出，路线返程是 -x 方向。
    Segment("stepping", (2.50, 2.0), 0.0, ((9.0, 0.45, 0.0, 0.0),), band=(2.90, 6.30), cross=6.725,
            lateral_band=(1.825, 6.725), center=2.0, half=0.45, blocks=_STEPPING_BLOCKS),
    Segment("stepping_w", (6.65, 2.0), math.pi, ((9.0, 0.45, 0.0, 0.0),), band=(2.90, 6.30), cross=2.425,
            lateral_band=(2.425, 7.325), center=2.0, half=0.45, blocks=_STEPPING_BLOCKS, direction=-1),
    Segment("gully", (-3.60, -2.0), math.pi, ((3.5, 0.50, 0.0, 0.0), (2.5, 0.50, 0.0, 0.0)),
            scope="partial", band=(-5.80, -4.00), cross=-6.00, lateral_band=(-6.60, -3.00),
            center=-2.0, half=0.45, direction=-1,
            steps=((-4.32, -4.00, -2.40, -1.60, 0.12), (-4.64, -4.32, -2.40, -1.60, 0.24))),
    Segment("gully_ramp", (-6.20, -1.90), math.pi / 2, ((4.5, 0.40, 0.0, 0.0),), scope="partial", axis=1, band=(-1.60, -0.55),
            cross=-0.20, lateral_band=(-2.40, -0.40), center=-6.20, half=0.42, ground_check=False, spawn_z=0.36),
    # 砖木坑 L 形：从南侧短边进入，沿 +y 到北端后向 +x 从东侧短边离开。
    Segment("pit", (-6.20, 0.20), math.pi / 2, cross=-4.70, center=1.95, half=0.50,
            waypoints=((-6.20, 0.20), (-6.20, 1.85), (-4.55, 1.95)),
            discs=((-6.20, 0.60), (-6.20, 1.80)),
            pit_rects=((-6.675, -5.725, 0.475, 1.45), (-6.675, -4.7125, 1.45, 2.425))),
    # 训练分布：短边进、直线跨过内隔板从北侧离开（不要求 L 形转向）。
    Segment("pit_straight", (-6.20, 0.20), math.pi / 2, scope="diagnostic",
            waypoints=((-6.20, 0.20), (-6.20, 1.20), (-6.20, 2.20), (-6.20, 2.90)),
            discs=((-6.20, 0.60), (-6.20, 2.20)),
            pit_rects=((-6.675, -5.725, 0.475, 1.45), (-6.675, -4.7125, 1.45, 2.425))),
    # Robocon2027v4.xml 的 L_reach_A/C/B 三圆心，表 1 规定直径 300 mm。
    # 先沿 +x 绕四桩，再从拐角外侧转向 +y 绕余下两桩。
    Segment("slalom", (2.85, -2.0), 0.0, waypoints=(
        (2.85, -2.00), (3.30, -1.35), (4.20, -2.65), (5.10, -1.35), (6.0, -2.65),
        (6.3182, -2.3182), (6.40, -1.60), (5.45, -1.10), (6.55, -0.20), (6.00, 0.25),
    ), speed_cap=0.35, wz_cap=1.2, posts=((3.3, -2.0), (4.2, -2.0), (5.1, -2.0), (6.0, -2.0), (6.0, -1.1), (6.0, -0.2)),
        discs=((2.85, -2.00), (6.3182, -2.3182), (6.00, 0.25)), target_radius=0.15),
)


# 路线可与分段评估方向相反，入口、出口和必达区按路线方向排列。
ROUTE_RULES = {segment.name: segment for segment in SEGMENTS}
ROUTE_RULES["plank_east"] = replace(ROUTE_RULES["plank"], direction=1, cross=-0.10, lateral_band=(-4.5, -0.1))
ROUTE_RULES["tires_west"] = replace(ROUTE_RULES["tires"], direction=-1, cross=-3.60, lateral_band=(-3.1, 0.1))
_slalom = ROUTE_RULES["slalom"]
ROUTE_RULES["slalom_reverse"] = replace(_slalom, direction=-1, waypoints=_slalom.waypoints[::-1],
                                        discs=_slalom.discs[::-1])


class SegmentJudge:
    """按环境冻结首次越线或结束时的状态，避免并行环境相互影响。"""

    def __init__(self, segment: Segment, num_envs: int, device):
        self.segment = segment
        self.crossed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.terminated = torch.zeros_like(self.crossed)
        self.truncated = torch.zeros_like(self.crossed)
        self.lateral = torch.zeros_like(self.crossed)
        self.ground = torch.zeros_like(self.crossed)
        self.stepped_post = torch.zeros_like(self.crossed)
        self.height_violation = torch.zeros_like(self.crossed)
        self.pit_ground = torch.zeros_like(self.crossed)
        self.steps = torch.zeros((num_envs, len(segment.steps)), dtype=torch.bool, device=device)
        self.max_lateral = torch.zeros(num_envs, device=device)
        self.blocks = torch.zeros((num_envs, len(segment.blocks)), dtype=torch.bool, device=device)
        self.discs = torch.zeros((num_envs, len(segment.discs)), dtype=torch.bool, device=device)
        self.centers = torch.tensor(segment.blocks, device=device)
        self.targets = torch.tensor(segment.discs, device=device)
        self.waypoints = torch.tensor(segment.waypoints, device=device)
        self.posts = torch.tensor(segment.posts, device=device)
        self.sides = torch.zeros((num_envs, len(segment.posts)), device=device)

    @property
    def finished(self):
        return (self.crossed | self.terminated | self.truncated | self.lateral | self.ground
                | self.stepped_post | self.pit_ground)

    def _slalom(self, base_xy, foot_xyz, active):
        # 表 2 要求绕过竖桩，跨桩无需接触。以机身中心和四足中心近似投影，无法覆盖全部连杆。
        projected = torch.cat((base_xy[:, None], foot_xyz[..., :2]), dim=1)
        overlap = (projected[:, :, None] - self.posts).square().sum(-1) <= 0.05 ** 2
        self.stepped_post |= active & overlap.any(dim=(1, 2))
        # 沿路线首次经过各桩中心截面时，记录机身在行进方向的左侧或右侧。
        dx, dy = (base_xy[:, None] - self.posts).unbind(-1)
        along = torch.cat((dx[:, :4], dy[:, 4:]), dim=1)
        across = torch.cat((dy[:, :4], -dx[:, 4:]), dim=1)
        reached = active[:, None] & (along * self.segment.direction >= 0) & (self.sides == 0)
        if self.segment.direction > 0:
            reached[:, 4:] &= self.discs[:, 1:2]
        else:
            reached[:, :4] &= self.discs[:, 1:2]
        self.sides = torch.where(reached, across.sign(), self.sides)

    def update_transition(self, task, result):
        """只对复位前的同一帧结算落脚与越线。"""
        final = result.final_state
        position = task.world_position(final)
        self.update(position[:, :2], position[:, 2], task._feet_world(final.physical),
                    final.physical[:, CONTACT_FOUND].bool(), result.terminated, result.truncated)

    def update(self, base_xy, base_z, foot_xyz, contact, terminated, truncated):
        segment = self.segment
        active = ~self.finished
        self.terminated |= active & terminated
        self.truncated |= active & truncated
        # 终止帧仍可报告违规，但不能在同一步越线成功。
        can_cross = active & ~terminated & ~truncated
        feet_ground = contact & (foot_xyz[..., 2] < GROUND_CLEARANCE_M)
        if segment.beams:
            # 框架是固定几何，允许轻触；机身估计高度只作诊断，不能据此推断撞移。
            inside = (base_xy[:, 0] >= min(segment.band)) & (base_xy[:, 0] <= max(segment.band))
            for beam in segment.beams:
                near = (base_xy[:, 0] - beam).abs() < 0.06
                self.height_violation |= active & inside & near & (base_z + FRAME_BASE_HALF_HEIGHT > segment.clearance + 0.005)
        if segment.pit_rects:
            inside_pit = ((base_xy[:, 0] >= segment.pit_rects[1][0]) & (base_xy[:, 0] <= segment.pit_rects[1][2])
                          & (base_xy[:, 1] > 0.65) & (base_xy[:, 1] <= segment.pit_rects[1][3]))
            allowed = torch.zeros_like(feet_ground)
            for x0, x1, y0, y1 in segment.pit_rects:
                allowed |= ((foot_xyz[..., 0] >= x0) & (foot_xyz[..., 0] <= x1)
                            & (foot_xyz[..., 1] >= y0) & (foot_xyz[..., 1] <= y1))
            self.pit_ground |= active & inside_pit & ((feet_ground & ~allowed).sum(-1) >= 2)
        for index, (x0, x1, y0, y1, top) in enumerate(segment.steps):
            on_step = ((foot_xyz[..., 0] >= x0) & (foot_xyz[..., 0] <= x1)
                       & (foot_xyz[..., 1] >= y0) & (foot_xyz[..., 1] <= y1)
                       & top_contact(foot_xyz[..., 2], top, contact))
            self.steps[:, index] |= active & on_step.any(-1)
        if segment.blocks:
            inside = ((foot_xyz[:, :, None, :2] - self.centers).abs() <= segment.block_size / 2 + 1e-6).all(-1)
            on_top = top_contact(foot_xyz[..., 2], segment.block_top, contact)
            self.blocks |= active[:, None] & (inside & on_top[..., None]).any(1)
        if segment.waypoints:
            reached = (base_xy[:, None] - self.targets).norm(dim=-1) <= segment.target_radius
            reached[:, 1:] &= self.discs[:, :-1]
            self.discs |= active[:, None] & reached
            if segment.posts:
                self._slalom(base_xy, foot_xyz, active)
            if segment.name == "pit":
                # 末航点的到达半径会覆盖坑内，机身必须沿东侧短边越过外沿。
                at_exit = (base_xy[:, 1] - segment.center).abs() <= segment.half
                self.crossed |= can_cross & at_exit & (base_xy[:, 0] >= segment.cross)
            else:
                self.crossed |= can_cross & ((base_xy - self.waypoints[-1]).norm(dim=-1) <= segment.target_radius)
            return
        along = base_xy[:, segment.axis]
        across = (base_xy[:, 1 - segment.axis] - segment.center).abs()
        low, high = sorted(segment.band)
        inside = (along >= low) & (along <= high)
        finish = segment.cross if segment.cross is not None else (high if segment.direction > 0 else low)
        self.crossed |= can_cross & ((along - finish) * segment.direction >= 0)
        lateral_low, lateral_high = (low, high) if segment.lateral_band is None else sorted(segment.lateral_band)
        lateral_inside = (along >= lateral_low) & (along <= lateral_high)
        self.max_lateral = torch.where(active, torch.maximum(self.max_lateral, across), self.max_lateral)
        self.lateral |= active & lateral_inside & (across > segment.half)
        feet_along = foot_xyz[..., segment.axis]
        feet_in_band = (feet_along >= low) & (feet_along <= high)
        if segment.rect is not None:
            x0, y0, x1, y1 = segment.rect
            inside_rect = ((foot_xyz[..., 0] >= x0) & (foot_xyz[..., 0] <= x1)
                           & (foot_xyz[..., 1] >= y0) & (foot_xyz[..., 1] <= y1))
            feet_ground &= ~inside_rect
        if segment.ground_check:
            self.ground |= active & inside & ((feet_ground & feet_in_band).sum(-1) >= 2)

    def result(self) -> dict:
        missed = ~self.blocks.all(-1)
        missed_disc = ~self.discs.all(-1)
        missed_step = ~self.steps.all(-1)
        missed_turn = ~(self.sides[:, 1:] * self.sides[:, :-1] < 0).all(-1)
        passed = (self.crossed & ~self.lateral & ~self.ground & ~self.stepped_post & ~self.pit_ground
                  & ~missed & ~missed_disc & ~missed_step & ~missed_turn)
        return {"pass": passed, "crossed": self.crossed, "stepped_post": self.stepped_post,
                "lateral_violation": self.lateral, "ground_violation": self.ground,
                "height_violation": self.height_violation, "pit_ground": self.pit_ground,
                "missed": missed, "missed_disc": missed_disc, "missed_step": missed_step,
                "missed_turn": missed_turn, "max_lateral": self.max_lateral}
