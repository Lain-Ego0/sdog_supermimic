# Copyright (c) 2026-2027 zh
"""
内容：
    PROOF 深度蒸馏移植的 CPU 单测、深度相机一致性、2 环境集成与 1 轮 smoke。

用法：
    python -B tests/sdog_distill_smoke.py --device cpu
    python -B tests/sdog_distill_smoke.py --device cuda:1

预算与验收：
    单元与相机检查不启动训练；集成使用 2 环境 5 步；smoke 使用 2 环境、2 步/环境、
    1 个 epoch、2 步 BPTT 保存 student_1.pt，并完成一次学生播放。前一步失败不进入下一步。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import tempfile

import mujoco
import numpy as np
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.proof_distill import (
    DistillRolloutStorage,
    ProofDistillAlgoCfg,
    ProofDistiller,
    ProofEquivariantRssmStudent,
    ProofStudentModelCfg,
    hysteresis_gate,
    teacher_targets,
)
from agents.supermimic.policy import make_actor
from src.config.sdog.sdog_distill_config import SdogProofDistillCfg
from src.config.sdog.sdog_supermimic_config import SdogCfg
from src.tasks.locomotion.sdog_supermimic.mdp.depth_camera import (
    DepthRayCasterCamera,
    _euler_xyz_to_mat,
    _pinhole_ray_directions,
    build_static_terrain_mesh,
)
from src.tasks.locomotion.sdog_supermimic.mdp.reference_task import SdogReferenceTaskModel
from src.tasks.locomotion.sdog_supermimic.mdp.state_spec import JOINT_NAMES
from src.tasks.locomotion.sdog_supermimic.mdp.terrains import PlaneSurface
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, export_checkpoint
from src.tasks.locomotion.sdog_supermimic.rl.distill_adapter import SdogDistillAdapter
from src.tasks.locomotion.sdog_supermimic.rl.distill_playback import checkpoint_student, make_distill_playback_env
from src.tasks.locomotion.sdog_supermimic.rl.distill_training import DistillTrainConfig, launch_distillation


# ---------- 测试装配 ----------

def build_test_task(cfg: SdogCfg) -> SdogReferenceTaskModel:
    joints = torch.tensor([cfg.init_state.default_joint[name] for name in JOINT_NAMES], dtype=torch.float32)
    limits = torch.stack((joints - 0.5, joints + 0.5), -1)
    return SdogReferenceTaskModel(cfg, joints, limits, PlaneSurface(device="cpu"))


def build_test_teacher(task: SdogReferenceTaskModel, cfg: SdogCfg) -> dict:
    actor = make_actor(task.spec, cfg.algo, task.observation_term_dims, task.actor_symmetry)
    return {
        "format": "supermimic_proof_teacher_v5",
        "spec": asdict(task.spec),
        "config": asdict(cfg.algo),
        "actor": actor.state_dict(),
        "iteration": 0,
    }


# ---------- 1. 教师接口与成对目标 ----------

def test_teacher(task: SdogReferenceTaskModel, cfg: SdogCfg) -> None:
    teacher, algorithm = checkpoint_actor(build_test_teacher(task, cfg))
    history = torch.randn(4, task.spec.history_length, task.spec.observation_dim)
    heightmap = torch.randn(4, task.spec.heightmap_dim)
    mask = torch.ones(4, 1)
    action, velocity = teacher.action_and_velocity(history, heightmap, mask)
    assert action.shape == (4, 12) and velocity.shape == (4, 3), (action.shape, velocity.shape)
    assert torch.allclose(action, teacher(history, heightmap, mask), atol=1e-6)
    assert algorithm.prop_latent_dim == teacher.prop_latent_dim
    latent = teacher.prop_encoder(teacher.normalizer(teacher.flatten_history(teacher.paired_history(history))))
    original, mirrored = latent.chunk(2, dim=0)
    expected_velocity = .5 * (original[:, :3] + mirrored[:, :3] * teacher.velocity_signs)
    assert torch.allclose(velocity, expected_velocity, atol=1e-6)
    target_action, target_latent = teacher_targets(teacher, history, heightmap, mask)
    assert target_action.shape == (4, 12) and target_latent.shape == (4, 2, teacher.height_latent_dim)
    assert torch.isfinite(target_action).all() and torch.isfinite(target_latent).all()
    print("[OK] teacher action_and_velocity / teacher_targets", flush=True)


# ---------- 2. 学生网络、RSSM 与迟滞门 ----------

def test_student(task: SdogReferenceTaskModel, cfg: SdogCfg) -> None:
    teacher, algorithm = checkpoint_actor(build_test_teacher(task, cfg))
    student_cfg = ProofStudentModelCfg()
    student = ProofEquivariantRssmStudent(task.spec, algorithm, task.observation_term_dims,
                                         task.actor_symmetry, student_cfg)
    student.load_from_teacher(teacher)
    history = torch.randn(3, task.spec.history_length, task.spec.observation_dim)
    depth = torch.rand(3, 2, 23, 44)
    action, context = student.forward_with_context(history, depth)
    assert action.shape == (3, 12), action.shape
    assert context["mu"].shape == (6, teacher.height_latent_dim), context["mu"].shape
    assert student.memory.hidden_state[0].shape == (6, student.memory.deter_dim)
    assert context["gate"].shape == (6, 1)
    student.reset()
    assert student.memory.hidden_state is None
    student(history, depth)
    student.reset(torch.tensor([True, False, False]))
    assert torch.all(student.memory.hidden_state[0][[0, 3]] == 0)
    gate = hysteresis_gate(torch.tensor([[0.6], [0.9], [0.4], [0.55]]),
                           torch.tensor([[False], [True], [True], [False]]), 0.5, 0.8)
    assert gate.tolist() == [[False], [True], [False], [False]], gate
    print("[OK] student RSSM / gate", flush=True)


# ---------- 3. 深度相机与 MuJoCo 原生射线一致性 ----------

def _synthetic_terrain_model() -> mujoco.MjModel:
    xml = """
    <mujoco>
      <worldbody>
        <body name="terrain">
          <geom name="floor" type="plane" size="5 5 0.1"/>
          <geom name="step" type="box" pos="0.7 0 0.1" size="0.2 0.4 0.1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def test_camera() -> None:
    cfg = SdogProofDistillCfg()
    model = _synthetic_terrain_model()
    vertices, faces = build_static_terrain_mesh(model)
    assert vertices.shape[0] > 0 and faces.shape[0] > 0
    camera = DepthRayCasterCamera(model, cfg.depth_camera, cfg.depth_noise, cfg.depth_corruption, 1,
                                 torch.device("cpu"), play=True)
    base_pos = torch.tensor([[0.0, 0.0, 0.27]], dtype=torch.float32)
    base_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    raw = camera._raycast_subset(torch.tensor([0]), base_pos, base_quat)[0]

    cam_pos = (base_pos[0] + torch.tensor(cfg.depth_camera.pos)).numpy().astype(np.float64)
    base_from_cam0 = torch.tensor([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    cam_rot = (_euler_xyz_to_mat(torch.zeros(1), torch.full((1,), math.radians(cfg.depth_camera.pitch_deg)),
                                 torch.zeros(1))[0] @ base_from_cam0).numpy().astype(np.float64)
    rays = _pinhole_ray_directions(cfg.depth_camera.width, cfg.depth_camera.height,
                                   cfg.depth_camera.hfov_deg, cfg.depth_camera.vfov_deg, torch.device("cpu"))
    world_rays = rays.numpy().astype(np.float64) @ cam_rot.T
    cos_z = (-rays[:, 2]).reshape(cfg.depth_camera.height, cfg.depth_camera.width)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    errors = []
    for row in range(cfg.depth_camera.height):
        for col in range(cfg.depth_camera.width):
            geom = np.array([-1], dtype=np.int32)
            distance = mujoco.mj_ray(model, data, cam_pos, world_rays[row * cfg.depth_camera.width + col],
                                     None, True, -1, geom)
            expected = min(distance * cos_z[row, col], cfg.depth_camera.max_distance) if geom[0] >= 0 \
                else cfg.depth_camera.max_distance
            errors.append(abs(expected - raw[row, col].item()))
    assert max(errors) < 1e-5, max(errors)

    camera.reset(torch.tensor([0]), base_pos, base_quat, torch.tensor([1.0]))
    depth, valid = camera.get_observation()
    assert depth.shape == (1, 2, 23, 44) and valid.shape == (1, 1)
    assert torch.isfinite(depth).all()
    camera.noise_pipeline.override_corruption_mode = 0
    camera.update(cfg.depth_camera.update_period, base_pos, base_quat)
    depth, valid = camera.get_observation()
    assert float(valid[0, 0]) == 0.0, valid
    camera._depth_history[0] = torch.arange(4, dtype=torch.float32)[:, None, None].expand(4, 23, 44)
    camera._delay_frames[0] = 0
    depth, _ = camera.get_observation()
    assert depth[0, 0, 0, 0].item() == 1.0 and depth[0, 1, 0, 0].item() == 3.0, depth[0, :, 0, 0]
    camera._delay_frames[0] = 1
    depth, _ = camera.get_observation()
    assert depth[0, 0, 0, 0].item() == 0.0 and depth[0, 1, 0, 0].item() == 2.0, depth[0, :, 0, 0]
    print("[OK] depth camera mesh / MuJoCo ray consistency / delay / OOD mask", flush=True)


# ---------- 4. BPTT 边界契约 ----------

def test_bptt_contract(task: SdogReferenceTaskModel, cfg: SdogCfg) -> None:
    teacher, algorithm = checkpoint_actor(build_test_teacher(task, cfg))
    student = ProofEquivariantRssmStudent(task.spec, algorithm, task.observation_term_dims,
                                         task.actor_symmetry, ProofStudentModelCfg())
    algo = ProofDistillAlgoCfg(num_steps_per_env=1, num_learning_epochs=1, gradient_length=2,
                               latent_warmup_iterations=0, use_muon=False, use_bf16=False)
    storage = DistillRolloutStorage(1, 1, task.spec.observation_dim * task.spec.history_length,
                                    (2, 23, 44), task.spec.action_dim, teacher.height_latent_dim,
                                    torch.device("cpu"), depth_fp16=False)
    distiller = ProofDistiller(student, teacher, storage, algo)
    storage.step = 1
    try:
        distiller.update()
    except ValueError as error:
        assert "gradient_length" in str(error)
    else:
        raise AssertionError("non-divisible gradient_length must fail fast")
    print("[OK] BPTT gradient_length contract", flush=True)


# ---------- 5. 2 环境集成与 5 步反传 ----------

def test_integration(task: SdogReferenceTaskModel, cfg: SdogCfg, device: str) -> None:
    distill_cfg = SdogProofDistillCfg()
    distill_cfg.env.num_envs = 2
    distill_cfg.terrain.curriculum = False
    env = SdogDistillAdapter(distill_cfg, device=device, num_envs=2)
    teacher_ckpt = build_test_teacher(task, cfg)
    teacher, algorithm = checkpoint_actor(teacher_ckpt)
    teacher = teacher.to(device)
    student = ProofEquivariantRssmStudent(task.spec, algorithm, task.observation_term_dims,
                                         task.actor_symmetry, ProofStudentModelCfg()).to(device)
    student.load_from_teacher(teacher)
    state = env.reset()
    frame = env.task.observe(state, noisy=True)
    history = frame.unsqueeze(1).repeat(1, env.task.spec.history_length, 1)
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-4)
    try:
        for _ in range(5):
            depth, valid = env.get_depth_observation()
            assert depth.shape == (2, 2, 23, 44) and valid.shape == (2, 1)
            actions, context = student.forward_with_context(history.flatten(1), depth)
            t_actions, t_latent = teacher_targets(teacher, history.flatten(1), env.task.actor_heightmap(state), valid)
            loss = torch.nn.functional.mse_loss(actions, t_actions) + torch.nn.functional.mse_loss(
                context["mu"], torch.cat((t_latent[:, 0], t_latent[:, 1]), dim=0))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            result = env.step(actions.detach())
            done = result.terminated | result.truncated
            student.reset(done)
            student.detach_recurrent_state()
            state = result.next_state
            frame = env.task.observe(state, noisy=True)
            history = torch.cat((history[:, 1:], frame[:, None]), 1)
            if done.any():
                history[done] = frame[done].unsqueeze(1).expand(-1, history.shape[1], -1)
        assert torch.isfinite(loss), loss
        storage = DistillRolloutStorage(2, 2, task.spec.observation_dim * task.spec.history_length,
                                        (2, 23, 44), 12, teacher.height_latent_dim, torch.device(device), depth_fp16=False)
        storage.add(history.flatten(1), depth, valid, t_actions, t_latent, torch.zeros(2, dtype=torch.bool))
        assert storage.step == 1 and storage.teacher_latent_2b.shape == (2, 2, 2, teacher.height_latent_dim)
    finally:
        env.close()
    print("[OK] 2-env integration / student loss backward", flush=True)


# ---------- 5. 1 轮 smoke 与播放 ----------

def test_smoke(task: SdogReferenceTaskModel, cfg: SdogCfg, device: str) -> None:
    distill_cfg = SdogProofDistillCfg()
    distill_cfg.env.num_envs = 2
    distill_cfg.terrain.curriculum = False
    distill_cfg.distill.num_steps_per_env = 2
    distill_cfg.distill.num_learning_epochs = 1
    distill_cfg.distill.gradient_length = 2
    distill_cfg.distill.max_iterations = 1
    distill_cfg.distill.save_interval = 1
    distill_cfg.distill.log_interval = 1
    distill_cfg.distill.latent_warmup_iterations = 0
    distill_cfg.distill.use_bf16 = False
    distill_cfg.distill.use_muon = False
    with tempfile.TemporaryDirectory(prefix="sdog_distill_smoke_") as temporary:
        root = Path(temporary)
        teacher_path = root / "teacher.pt"
        torch.save(build_test_teacher(task, cfg), teacher_path)
        config_path = root / "smoke_config.json"
        config_path.write_text(json.dumps({"config": distill_cfg.to_dict()}, indent=2) + "\n", encoding="utf-8")
        log_dir = launch_distillation("SDog-Proof-Distill-Robocon2027", DistillTrainConfig(
            teacher_checkpoint=teacher_path, device=device, num_envs=2, max_iterations=1, save_interval=1,
            log_interval=1, warmup_iterations=0, use_bf16=False, use_muon=False, task_config=config_path,
            log_root=str(root / "logs"), experiment_name="smoke", run_name="cpu",
        ))
        checkpoint_path = log_dir / "student_1.pt"
        assert checkpoint_path.is_file(), checkpoint_path
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert ckpt["format"] == "sdog_proof_depth_student_v1"
        assert "task" in ckpt and "curriculum" in ckpt["task"]
        student = checkpoint_student(ckpt)
        depth = torch.rand(1, 2, 23, 44)
        history = torch.randn(1, task.spec.history_length, task.spec.observation_dim)
        assert torch.isfinite(student(history, depth)).all()

        exported = export_checkpoint(checkpoint_path, root / "export")
        assert all(path.is_file() for path in exported.values()), exported
        import onnx

        metadata = json.loads(exported["metadata"].read_text(encoding="utf-8"))
        assert metadata["exports"]["actor"]["inputs"]["obs"][1] == task.spec.observation_dim * task.spec.history_length + 128
        expected_inputs = {
            "depth_encoder": ["depth_image"],
            "actor": ["obs", "deter_in", "stoch_in", "gate_open_in"],
            "policy": ["obs_history", "depth_image", "deter_in", "stoch_in", "gate_open_in"],
        }
        for name, inputs in expected_inputs.items():
            model = onnx.load(str(exported[name]))
            assert [item.name for item in model.graph.input] == inputs, (name, model.graph.input)

        env, policy = make_distill_playback_env(checkpoint_file=checkpoint_path, agent="trained",
                                                num_envs=1, device=device)
        try:
            observations = env.reset()
            action = policy(observations)
            assert action.shape == (1, 12) and torch.isfinite(action).all()
            observations, reward, terminated, truncated, _ = env.step(action)
            assert torch.isfinite(reward).all() and observations["depth_image"].shape == (1, 2, 23, 44)
        finally:
            env.close()
        print("[OK] 1-iteration smoke / checkpoint / playback", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="PROOF depth distillation smoke checks.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = SdogCfg()
    task = build_test_task(cfg)
    test_teacher(task, cfg)
    test_student(task, cfg)
    test_camera()
    test_bptt_contract(task, cfg)
    test_integration(task, cfg, args.device)
    test_smoke(task, cfg, args.device)
    print(f"[OK] all PROOF depth distillation checks passed on {args.device}", flush=True)


if __name__ == "__main__":
    main()
