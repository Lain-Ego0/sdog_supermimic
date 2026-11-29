# Copyright (c) 2026-2027 zh
"""内容：依据真实 S-Dog MJCF，以同一广义状态计算髋、膝、足位置、足速与小腿体积点。

父子树递推移植自 BlinkMimic d264658 的 src/blinkmimic/kinematics.py，
并按本项目足端 site 增加刚体偏置的位置及速度运输。许可见 LICENSE_blinkmimic。
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import nn

from src.assets.robots.sdog.sdog_reference import SDOG_XML

from .reference_rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat
from .state_spec import FOOT_NAMES, JOINT_NAMES


class SdogKinematics(nn.Module):
    """当前 S-Dog 的可微正运动学；几何常量从资产读取并注册为 buffer。

    S-Dog 每个足端是独立的焊接刚体，因此按完整刚体树递推，不假设 Go2 的
    13 刚体／每腿三刚体结构；`forward` 仍按参考任务的髋、膝、足分组输出。
    """

    def __init__(self, device="cpu"):
        super().__init__()
        model = mujoco.MjModel.from_xml_path(str(SDOG_XML))
        joint_indices = {name: index for index, name in enumerate(JOINT_NAMES)}
        bodies, parents, joints, axes, offsets, rotations = [], [], [], [], [], []
        mj_to_local = {}
        for body in range(1, model.nbody):
            name = model.body(body).name
            parent = int(model.body_parentid[body])
            if parent != 0 and parent not in mj_to_local:
                raise ValueError(f"S-Dog FK requires a preceding moving parent: {name}")
            joint_count = int(model.body_jntnum[body])
            if joint_count == 0:
                # 足端等焊接刚体随父刚体运动；相对位姿由body_pos/body_quat给出。
                if parent == 0:
                    raise ValueError(f"S-Dog FK requires a moving parent for the welded body: {name}")
                parents.append(mj_to_local[parent])
                joints.append(-1)
                axes.append(np.zeros(3))
            else:
                if joint_count != 1:
                    raise ValueError(f"S-Dog FK requires at most one joint per body: {name}")
                joint = int(model.body_jntadr[body])
                if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                    if name != "base" or parent != 0 or bodies:
                        raise ValueError("S-Dog FK requires a single free base before the leg joints")
                    parents.append(-1)
                    joints.append(-1)
                else:
                    joint_name = model.joint(joint).name
                    if (model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE or joint_name not in joint_indices
                            or np.any(model.jnt_pos[joint] != 0) or model.qpos0[model.jnt_qposadr[joint]] != 0):
                        raise ValueError(f"S-Dog FK requires the named zero-anchor, zero-reference hinge: {joint_name}")
                    parents.append(mj_to_local[parent])
                    joints.append(joint_indices[joint_name])
                axes.append(model.jnt_axis[joint].copy())
            mj_to_local[body] = len(bodies)
            bodies.append(name)
            offsets.append(model.body_pos[body].copy())
            rotations.append(model.body_quat[body].copy())
        if sorted(joint for joint in joints if joint >= 0) != list(range(len(JOINT_NAMES))):
            raise ValueError("S-Dog FK joint set differs from the task joint order")
        self.parents, self.joints = tuple(parents), tuple(joints)
        self.num_bodies = len(bodies)
        self.thigh_indices = tuple(bodies.index(f"{leg}_thigh") for leg in FOOT_NAMES)
        self.calf_indices = tuple(bodies.index(f"{leg}_calf") for leg in FOOT_NAMES)
        self.limb_indices = self.thigh_indices + self.calf_indices
        sites = [model.site(name).id for name in FOOT_NAMES]
        self.site_parents = tuple(mj_to_local[int(model.site_bodyid[site])] for site in sites)
        self.register_buffer("axes", torch.tensor(np.array(axes), dtype=torch.float32, device=device))
        self.register_buffer("offsets", torch.tensor(np.array(offsets), dtype=torch.float32, device=device))
        self.register_buffer("rotations", quat_to_mat(torch.tensor(np.array(rotations), dtype=torch.float32, device=device)))
        self.register_buffer("site_offsets", torch.tensor(model.site_pos[sites].copy(), dtype=torch.float32, device=device))

    def _tree(self, p, R, v, w, q, qd):
        """完整刚体树前向递推；焊接刚体继承父刚体角速度且无相对转动。"""
        positions, rotations, velocities, angular = ([None] * self.num_bodies for _ in range(4))
        for index in range(self.num_bodies):
            parent = self.parents[index]
            if parent < 0:
                positions[index], rotations[index], velocities[index], angular[index] = p, R, v, w
                continue
            joint = self.joints[index]
            displacement = mv3(rotations[parent], self.offsets[index])
            position = positions[parent] + displacement
            rotation_offset = mm3(rotations[parent], self.rotations[index])
            velocity = velocities[parent] + torch.cross(angular[parent], displacement, dim=-1)
            if joint < 0:
                positions[index], rotations[index] = position, rotation_offset
                velocities[index], angular[index] = velocity, angular[parent]
                continue
            rotation = mm3(rotation_offset, axis_angle_to_mat(self.axes[index], q[..., joint]))
            omega = angular[parent] + mv3(rotation_offset, self.axes[index]) * qd[..., joint:joint + 1]
            positions[index], rotations[index], velocities[index], angular[index] = position, rotation, velocity, omega
        return positions, rotations, velocities, angular

    def _site_states(self, positions, rotations, velocities, angular):
        feet, foot_velocities = [], []
        for index, parent in enumerate(self.site_parents):
            displacement = mv3(rotations[parent], self.site_offsets[index])
            feet.append(positions[parent] + displacement)
            foot_velocities.append(velocities[parent] + torch.cross(angular[parent], displacement, dim=-1))
        return torch.stack(feet, -2), torch.stack(foot_velocities, -2)

    def forward(self, p, R, v, w, q, qd):
        """返回髋4／膝4／足4位置和足4线速度，保留任意前置批次维度。

        p/R/v/w 是根部世界位置、旋转、线速度与角速度；q/qd 为 JOINT_NAMES
        顺序的真实关节角和速度。几何 buffer 与输入应在同一设备和精度。
        """
        positions, rotations, velocities, angular = self._tree(p, R, v, w, q, qd)
        feet, foot_velocities = self._site_states(positions, rotations, velocities, angular)
        limbs = torch.stack([positions[index] for index in self.limb_indices], -2)
        return torch.cat((limbs, feet), -2), foot_velocities

    def foot_yaw(self, rotation, joints):
        """四腿按各自刚体树恢复小腿航向；输入为根部旋转和绝对关节角。"""
        zeros = torch.zeros_like(joints)
        positions, rotations, _, _ = self._tree(
            torch.zeros_like(rotation[..., 0]), rotation, torch.zeros_like(rotation[..., 0]),
            torch.zeros_like(rotation[..., 0]), joints, zeros)
        del positions
        return torch.stack([torch.atan2(rotations[index][..., 1, 0], rotations[index][..., 0, 0])
                            for index in self.calf_indices], -1)

    def foot_volume_points(self, p, R, v, w, q, qd, volume_offsets):
        """每足四点在足端 site 父刚体系相对偏移，刚体运输得到世界位置与速度。"""
        positions, rotations, velocities, angular = self._tree(p, R, v, w, q, qd)
        # S-Dog 足端 site 位于独立焊接足刚体，而不是小腿刚体；体积点必须从
        # site 父刚体出发，否则会丢掉足刚体相对小腿的约 0.199 m 偏移。
        foot_position = torch.stack([positions[index] for index in self.site_parents], 1)
        foot_rotation = torch.stack([rotations[index] for index in self.site_parents], 1)
        foot_velocity = torch.stack([velocities[index] for index in self.site_parents], 1)
        foot_angular = torch.stack([angular[index] for index in self.site_parents], 1)
        displacement = mv3(foot_rotation.unsqueeze(-3), self.site_offsets[:, None] + volume_offsets)
        points = foot_position.unsqueeze(-2) + displacement
        point_velocities = foot_velocity.unsqueeze(-2) + torch.cross(foot_angular.unsqueeze(-2), displacement, dim=-1)
        return points.flatten(-3, -2), point_velocities.flatten(-3, -2)
