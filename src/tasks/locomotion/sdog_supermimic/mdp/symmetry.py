# Copyright (c) 2026-2027 zh
"""内容：定义S-Dog教师本体帧、高程、动作与机身线速度的左右反射表示。

仅描述Actor输入输出的反射，不证明原机器人动力学严格等变。
S-Dog左右腿的thigh/calf关节轴方向相反，关节角镜像必须同时取负。
"""

from agents.supermimic.interfaces import ActorSymmetry


_LEG_SWAP = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
_JOINT_SIGNS = (-1., -1., -1.) * 4

SDOG_ACTOR_SYMMETRY = ActorSymmetry(
    observation_permutation=tuple(range(9)) + tuple(
        offset + index for offset in (9, 21, 33) for index in _LEG_SWAP),
    observation_signs=(-1., 1., -1., 1., -1., 1., 1., -1., -1.) + _JOINT_SIGNS * 3,
    # 扫描按y行、x列展开，9×18仅翻转y轴。
    heightmap_permutation=tuple((8 - row) * 18 + column for row in range(9) for column in range(18)),
    action_permutation=_LEG_SWAP,
    action_signs=_JOINT_SIGNS,
    velocity_signs=(1., -1., 1.),
)
