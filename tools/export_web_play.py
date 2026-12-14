# Copyright (c) 2026-2027 zh
"""
内容：
    为浏览器端 web play 生成比赛地图场景、教师 ONNX 与观测/动作契约：
    1. 读取 ROBOCON2027 完整场地资产，把盒体/三棱柱转成 MJCF 地形，并复制 S-Dog 机器人模型；
    2. 从全向教师检查点导出 policy.onnx / policy.json（含归一化统计与左右对称投影）；
    3. 写出 contract.json 与 2 cm 高程栅格（与训练用 ParkourSurface 同一算法/分辨率）。

用法：
    python -B tools/export_web_play.py \
        --checkpoint logs/supermimic/sdog_supermimic/robocon/2026-12-12_22-17-37_259216_omni20k_from_probe/model_20000.pt \
        --fixture
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "tools" / "web_play"
SOURCE_XML = ROOT / "src/assets/robots/sdog/xmls/sdog.xml"
FIELD_ASSET = ROOT / "src/assets/terrains/robocon2027_field.npz"
FIELD_META = ROOT / "src/assets/terrains/robocon2027_field_meta.json"
JOINTS = tuple(f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf"))
# 训练侧执行器按关节类型分组注册（hip → thigh → calf），动作向量顺序与观测关节顺序不同。
ACTUATORS = tuple(f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR"))

# 与 mjlab BuiltinPositionActuatorCfg 一致：位置执行器 PD、力矩限幅与关节加法惯性。
STIFFNESS, DAMPING, EFFORT_LIMIT, ARMATURE = 25.0, 0.5, 17.0, 0.01
ACTION_SCALES = {"hip": 0.25, "thigh": 0.5, "calf": 0.5}
SIM_TIMESTEP, DECIMATION = 0.005, 4
# 与 SdogCfg.init_state / terrain.field_resolution_m 一致。
RESET_HEIGHT = 0.27
HEIGHT_RESOLUTION = 0.02
TRIANGLE_COLOR = "0.55 0.57 0.62 1"
# 与训练装配一致的三棱柱 XY 微扩展（parkour_terrains.py）。
PRISM_MAX_XY_EXPANSION_M = 1e-6
PRISM_COMPILE_ROUNDING_M = 2e-8
DEFAULT_JOINT_POS = {
    **{f"{leg}_hip_joint": 0.1 if leg in ("FR", "RL") else -0.1 for leg in ("FL", "FR", "RL", "RR")},
    **{f"{leg}_thigh_joint": -0.9 if leg in ("FL", "RL") else 0.9 for leg in ("FL", "FR", "RL", "RR")},
    **{f"{leg}_calf_joint": 1.8 if leg in ("FL", "RL") else -1.8 for leg in ("FL", "FR", "RL", "RR")},
}
COMMANDS = {"vx": 0.6, "vy": 0.4, "wz": 0.6}


def _load_field(asset_path: Path):
    """读取比赛地图资产并返回单块布局参数（当前场地为 1×1 的 14×6 m 地块）。"""
    import numpy as np

    with np.load(asset_path) as archive:
        data = {name: archive[name] for name in archive.files}
    rows, cols = int(data["num_rows"]), int(data["num_cols"])
    if (rows, cols) != (1, 1):
        raise ValueError(f"Field export expects a single 1x1 patch asset, got {rows}x{cols}: {asset_path}")
    size = np.asarray(data["patch_size"], dtype=np.float64)
    offset = -size / 2.0
    return data, size, offset


def _expanded_prisms(triangles, bottoms):
    """复现训练装配时的三棱柱 XY 微扩展，保证碰撞几何与训练资产一致。"""
    import numpy as np

    prisms = []
    for triangle, bottom in zip(triangles, bottoms, strict=True):
        xy = triangle[:, :2]
        lengths = np.linalg.norm(xy[[1, 2, 0]] - xy[[2, 0, 1]], axis=-1)
        incenter = (xy * lengths[:, None]).sum(axis=0) / lengths.sum()
        offsets = xy - incenter
        displacement = offsets * ((PRISM_MAX_XY_EXPANSION_M - PRISM_COMPILE_ROUNDING_M)
                                  / np.linalg.norm(offsets, axis=-1).max())
        gradient = np.linalg.solve(xy[1:] - xy[0], triangle[1:, 2] - triangle[0, 2])
        expanded = np.column_stack((xy + displacement, triangle[:, 2] + displacement @ gradient))
        prisms.append((expanded, float(bottom)))
    return prisms


def _field_parts(data, size, offset):
    """把地图资产转成 MJCF 网格/几何 XML 与 2 cm 高程栅格。"""
    import numpy as np

    key = "r0c0"
    boxes = data[key]
    if (boxes[:, 6] >= 0).any():
        raise ValueError("Heightfield terrain patches are not supported by the browser export")
    prisms = _expanded_prisms(data[key + "t"], data[key + "b"])
    meshes, geoms = [], [f'    <geom name="field_border" type="plane" size="20 20 0.1" pos="0 0 -0.001" '
                         f'contype="2" conaffinity="1" rgba="0.60 0.62 0.64 1"/>\n']
    for index, (x0, y0, x1, y1, bottom, top, _) in enumerate(boxes):
        center = ((x0 + x1) / 2 + offset[0], (y0 + y1) / 2 + offset[1], (bottom + top) / 2)
        half = ((x1 - x0) / 2, (y1 - y0) / 2, (top - bottom) / 2)
        geoms.append(
            f'    <geom name="field_box_{index}" type="box" pos="{center[0]:.6f} {center[1]:.6f} {center[2]:.6f}" '
            f'size="{half[0]:.6f} {half[1]:.6f} {half[2]:.6f}" contype="2" conaffinity="1" rgba="{TRIANGLE_COLOR}"/>\n')
    for index, (triangle, bottom) in enumerate(prisms):
        vertices = np.vstack((triangle, np.column_stack((triangle[:, :2], np.full(3, bottom)))))
        local = (vertices - triangle[0]).ravel()
        position = (triangle[0, 0] + offset[0], triangle[0, 1] + offset[1], triangle[0, 2])
        meshes.append(f'    <mesh name="field_mesh_{index}" vertex="{" ".join(f"{value:.7f}" for value in local)}"/>\n')
        geoms.append(
            f'    <geom name="field_tri_{index}" type="mesh" mesh="field_mesh_{index}" '
            f'pos="{position[0]:.6f} {position[1]:.6f} {position[2]:.6f}" '
            f'contype="2" conaffinity="1" rgba="{TRIANGLE_COLOR}"/>\n')

    half = np.asarray((size[0] / 2, size[1] / 2))
    resolution = HEIGHT_RESOLUTION
    origin = np.asarray((-half[0] - 2 * resolution, -half[1] - 2 * resolution))
    xs = np.arange(round(2 * half[0] / resolution) + 5) * resolution + origin[0]
    ys = np.arange(round(2 * half[1] / resolution) + 5) * resolution + origin[1]
    raster = np.full((len(ys), len(xs)), -np.inf)
    for x0, y0, x1, y1, _, top, _ in boxes:
        x0i, x1i = np.searchsorted(xs, [x0 + offset[0] - 1e-10, x1 + offset[0] + 1e-10])
        y0i, y1i = np.searchsorted(ys, [y0 + offset[1] - 1e-10, y1 + offset[1] + 1e-10])
        region = raster[y0i:y1i, x0i:x1i]
        np.maximum(region, top, out=region)
    for triangle, _ in prisms:
        lower, upper = triangle[:, :2].min(axis=0) + offset, triangle[:, :2].max(axis=0) + offset
        x0i, x1i = np.searchsorted(xs, lower[0]), np.searchsorted(xs, upper[0], side="right")
        y0i, y1i = np.searchsorted(ys, lower[1]), np.searchsorted(ys, upper[1], side="right")
        x, y = np.meshgrid(xs[x0i:x1i], ys[y0i:y1i])
        a, b, c = triangle
        denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        w0 = ((b[1] - c[1]) * (x - offset[0] - c[0]) + (c[0] - b[0]) * (y - offset[1] - c[1])) / denominator
        w1 = ((c[1] - a[1]) * (x - offset[0] - c[0]) + (a[0] - c[0]) * (y - offset[1] - c[1])) / denominator
        inside = (w0 >= 0) & (w1 >= 0) & (1 - w0 - w1 >= 0)
        height = w0 * a[2] + w1 * b[2] + (1 - w0 - w1) * c[2]
        region = raster[y0i:y1i, x0i:x1i]
        np.maximum(region, np.where(inside, height, -np.inf), out=region)
    outside = (np.abs(ys)[:, None] > half[1]) | (np.abs(xs)[None, :] > half[0])
    raster[outside] = 0
    if not np.isfinite(raster).all():
        raise ValueError("Terrain heightmap has uncovered cells inside the field core")
    heightmap = {"file": "heightmap.bin", "origin": [float(origin[0]), float(origin[1])],
                 "resolution": resolution, "shape": [int(len(xs)), int(len(ys))]}
    return "".join(meshes), "".join(geoms), heightmap, raster.astype("<f4").tobytes()


def _scene_xml(source: str, meshes: str, geoms: str) -> str:
    """在源 MJCF 上补齐选项、执行器与本场地图几何。

    求解器、接触与碰撞参数全部取自训练配置（`SdogCfg.sim` / `MujocoCfg` / `SdogCfg.collision`），
    否则同一策略在页面里会走出与训练不同的步态。
    """
    from mjlab.sim import MujocoCfg

    from src.config.sdog.sdog_supermimic_config import SdogCfg

    cfg, mujoco = SdogCfg(), MujocoCfg()
    solver = {"cg": "CG", "newton": "Newton", "pgs": "PGS"}[cfg.sim.solver]
    source = source.replace(
        'contype="1" conaffinity="1"',
        f'contype="1" conaffinity="2" condim="{cfg.collision.body_condim}" priority="0" '
        f'solref="{cfg.collision.solref[0]} {cfg.collision.solref[1]}"', 1)
    foot = (f' condim="{cfg.collision.foot_condim}" priority="{cfg.collision.foot_priority}" '
            f'friction="{cfg.collision.foot_friction[0]} {cfg.collision.foot_friction[1]} '
            f'{cfg.collision.foot_friction[2]}"')
    source = re.sub(r'(<geom name="[FR][LR]_foot_collision" class="collision")', r"\1" + foot, source)
    options = (
        f'  <option timestep="{cfg.sim.timestep}" integrator="{mujoco.integrator}" solver="{solver}" '
        f'cone="{mujoco.cone}" jacobian="{mujoco.jacobian}" iterations="{cfg.sim.iterations}" '
        f'tolerance="{mujoco.tolerance}" ls_iterations="{cfg.sim.ls_iterations}" '
        f'ls_tolerance="{mujoco.ls_tolerance}" ccd_iterations="{cfg.sim.ccd_iterations}" impratio="1"/>\n'
    )
    actuators = "".join(
        f'    <position name="{name}" joint="{name}" kp="{STIFFNESS}" kv="{DAMPING}" forcelimited="true" '
        f'forcerange="{-EFFORT_LIMIT} {EFFORT_LIMIT}" ctrllimited="false" inheritrange="0" armature="{ARMATURE}"/>\n'
        for name in JOINTS)
    source = source.replace('<mujoco model="sdog">\n', '<mujoco model="sdog">\n' + options, 1)
    source = source.replace('    <mesh name="FL_foot" file="FL_foot.obj"/>\n',
                            '    <mesh name="FL_foot" file="FL_foot.obj"/>\n' + meshes, 1)
    source = source.replace('<worldbody>\n', '<worldbody>\n' + geoms, 1)
    source = source.replace("</mujoco>", "  <actuator>\n" + actuators + "  </actuator>\n</mujoco>")
    if not re.search(r'<position name="FL_hip_joint"', source):
        raise ValueError("Failed to inject position actuators into scene XML")
    if not re.search(r'<mesh name="field_mesh_0"', source):
        raise ValueError("Failed to inject field meshes into scene XML")
    return source


def _failure_bands(meta_path: Path) -> dict[str, dict[str, list[float]]]:
    """取“必须从上方通过”的障碍带：带内落到地面即视为未通过（与训练规则同义）。

    绕桩是地面绕行、限高框架是低姿通过，不参与“踩到地面”判定。
    """
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    names = ("stepping", "plank", "tires", "gully", "pit")
    return {name: meta[name] for name in names}


def _field_config(cfg) -> None:
    """把任务配置切到完整比赛场地：无到达出口判据，只保留地形与观测。"""
    cfg.terrain.asset_path = str(FIELD_ASSET)
    cfg.terrain.arrive_exit = False
    cfg.terrain.use_terrace_termination = False
    cfg.terrain.use_pit_termination = False
    cfg.terrain.curriculum = False


def _write_fixture(checkpoint: Path, assets: Path) -> None:
    """在比赛地图出生点记录 Python 教师观测、动作与仿真状态，供浏览器端逐项对齐。

    关闭外感受丢弃、编码器偏置与执行器延迟，保证与页面逐位可比。
    """
    import torch

    from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, load_playback_source
    from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter

    source = load_playback_source("SDog-SuperMimic-Robocon2027", checkpoint)
    actor, _ = checkpoint_actor(source.checkpoint)
    actor = actor.to("cuda:1")
    cfg = source.cfg
    cfg.env.num_envs = 1
    cfg.teacher.exteroceptive_dropout = 0.0
    cfg.domain_randomization.encoder_bias_range = (0.0, 0.0)
    cfg.control.delay_min_lag = cfg.control.delay_max_lag = 0
    _field_config(cfg)
    env = SdogTransitionAdapter(cfg, device="cuda:1", play=True)
    model = env.raw_env.sim.mj_model
    order = tuple(model.joint(int(model.actuator_trnid[index, 0])).name.removeprefix("robot/") for index in range(model.nu))
    if order != ACTUATORS:
        raise ValueError(f"Training actuator order {order} does not match exported order {ACTUATORS}")
    robot = env.raw_env.scene["robot"]
    original_set_origins = env._set_origins

    def fixed(ids, base=original_set_origins):
        env.terrain_curriculum.family_ids[ids] = 0
        env.terrain_curriculum.levels[ids] = 0
        base(ids)

    env._set_origins = fixed
    torch.manual_seed(0)
    state = env.reset()
    env.set_play_commands((0.0, 0.0, 0.0))
    # reset 返回的是状态克隆，需同步覆盖首帧命令后再构造历史。
    state.command.copy_(torch.zeros_like(state.command))
    task = env.task
    history = task.observe(state)[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
    steps = []
    for _ in range(3):
        with torch.no_grad():
            action = actor(history, task.actor_heightmap(state), task.actor_mask(state))
        qpos, qvel = env.raw_env.sim.data.qpos[0], env.raw_env.sim.data.qvel[0]
        steps.append({
            "qpos": qpos.tolist(), "qvel": qvel.tolist(),
            "base_pos": robot.data.root_link_pos_w[0].tolist(),
            "base_quat_wxyz": robot.data.root_link_quat_w[0].tolist(),
            "lin_vel_w": robot.data.root_link_lin_vel_w[0].tolist(),
            "ang_vel_b": robot.data.root_link_ang_vel_b[0].tolist(),
            "joint_pos": robot.data.joint_pos[0].tolist(),
            "joint_vel": robot.data.joint_vel[0].tolist(),
            "command": state.command[0].tolist(),
            "prev_action": state.memory[0, :12].tolist(),
            "obs": task.observe(state)[0].tolist(),
            "heightmap": task.actor_heightmap(state)[0].tolist(),
            "mask": task.actor_mask(state)[0].tolist(),
            "history": history[0].flatten().tolist(),
            "action": action[0].tolist(),
        })
        result = env.step(action)
        # 动作在 step 内写入执行器；step 之后再读 ctrl 才能拿到本步实际目标。
        steps[-1]["ctrl"] = env.raw_env.sim.data.ctrl[0].tolist()
        state = result.next_state
        history = torch.cat((history[:, 1:], task.observe(state)[:, None]), 1)
    env.close()
    assets.joinpath("fixture.json").write_text(
        json.dumps({"steps": steps}, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[INFO] fixture: {assets / 'fixture.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export browser web-play assets for the omni teacher.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=WEB / "assets")
    parser.add_argument("--fixture", action="store_true", help="额外生成 Python 教师对齐样本（需要 cuda:1）")
    args = parser.parse_args()
    assets = args.output.resolve()
    assets.mkdir(parents=True, exist_ok=True)
    data, size, offset = _load_field(FIELD_ASSET)
    meshes, geoms, heightmap, heightmap_bytes = _field_parts(data, size, offset)
    assets.joinpath("scene.xml").write_text(_scene_xml(SOURCE_XML.read_text(encoding="utf-8"), meshes, geoms), encoding="utf-8")
    assets.joinpath("heightmap.bin").write_bytes(heightmap_bytes)

    from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import export_checkpoint

    paths = export_checkpoint(args.checkpoint, assets, iteration=None)
    contract = {
        "format": "sdog_web_play_contract_v1",
        "checkpoint": str(args.checkpoint),
        "joints": list(JOINTS),
        "default_joint_pos": [DEFAULT_JOINT_POS[name] for name in JOINTS],
        "action_scales": [ACTION_SCALES[name.rsplit("_", 2)[1]] for name in JOINTS],
        # 训练侧动作按关节点序、ctrl 按执行器序（hip→thigh→calf）；该表用于逐位核对。
        "actuator_joints": list(ACTUATORS),
        "reset_height": RESET_HEIGHT,
        "sim": {"timestep": SIM_TIMESTEP, "decimation": DECIMATION, "control_dt": SIM_TIMESTEP * DECIMATION},
        "history_length": 10,
        "observation_dim": 45,
        "scan": {"size": [1.7, 0.8], "resolution": 0.1, "forward_offset": 0.6, "height_offset": 0.25},
        "commands": COMMANDS,
        "field": {"asset": str(FIELD_ASSET.relative_to(ROOT)), "size": [float(size[0]), float(size[1])],
                  "origin": [float(-size[0] / 2), float(-size[1] / 2)],
                  "failure_bands": _failure_bands(FIELD_META)},
        "heightmap": heightmap,
        "policy": {"onnx": "policy.onnx", "metadata": "policy.json",
                   "inputs": ["obs_history", "heightmap", "exteroceptive_mask"]},
        "source_model": str(SOURCE_XML.relative_to(ROOT)),
        "mesh_dir": str(SOURCE_XML.parent.relative_to(ROOT) / "meshes"),
        "mesh_files": sorted(item.name for item in (SOURCE_XML.parent / "meshes").glob("*.obj")),
    }
    assets.joinpath("contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] scene: {assets / 'scene.xml'}")
    print(f"[INFO] heightmap: {assets / 'heightmap.bin'} {heightmap['shape']}")
    print(f"[INFO] policy: {paths['onnx']}")
    print(f"[INFO] contract: {assets / 'contract.json'}")
    if args.fixture:
        _write_fixture(args.checkpoint, assets)


if __name__ == "__main__":
    main()
