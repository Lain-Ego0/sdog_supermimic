// Copyright (c) 2026-2027 zh
/**
 * 内容：浏览器 web play 的无头核心测试：用 Python 教师样本逐项核对观测、高程与 ONNX 动作，
 *       再跑闭环指令与障碍复位测试，检查合法过渡、真实违规及回合隔离。
 *
 * 用法：
 *     node test_core.mjs            # 读取 assets/fixture.json（由 export_web_play.py --fixture 生成）
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import loadMujoco from "@mujoco/mujoco";
import * as ort from "onnxruntime-web";

import {
  OBS_DIM, PolicyRunner, appendHistory, applyAction, heightmap, isFallen, observe, resetHistory, resetState,
} from "./src/core.js";
import { createFailureCheck, createFootReader } from "./src/failure.js";
import { createTerrain } from "./src/terrain.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../..");
const read = (file) => fs.readFileSync(path.join(HERE, file));
const contract = JSON.parse(read("assets/contract.json"));
const fixturePath = path.join(HERE, "assets/fixture.json");
if (!fs.existsSync(fixturePath)) throw new Error("Missing assets/fixture.json; rerun export_web_play.py --fixture");
const fixture = JSON.parse(fs.readFileSync(fixturePath, "utf8")).steps;

const mj = await loadMujoco();
const vfs = new mj.MjVFS();
for (const file of contract.mesh_files) {
  vfs.addBuffer(`meshes/${file}`, new Uint8Array(fs.readFileSync(path.join(ROOT, contract.mesh_dir, file))));
}
const model = mj.MjModel.from_xml_string(read("assets/scene.xml").toString("utf8"), vfs);
const data = new mj.MjData(model);
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(new Uint8Array(read("assets/policy.onnx")), {
  executionProviders: ["wasm"],
});
const policy = new PolicyRunner(session, ort);
const heightmapBytes = read("assets/heightmap.bin");
const terrain = createTerrain(contract, heightmapBytes.buffer.slice(heightmapBytes.byteOffset,
  heightmapBytes.byteOffset + heightmapBytes.byteLength));

let failures = 0;
const check = (name, ok, detail = "") => {
  if (!ok) failures += 1;
  console.log(`${ok ? "[OK]" : "[FAIL]"} ${name}${detail ? " " + detail : ""}`);
};
const maxDiff = (left, right) => {
  let diff = 0;
  for (let index = 0; index < left.length; index++) diff = Math.max(diff, Math.abs(left[index] - right[index]));
  return diff;
};

check("model dims", model.nq === 19 && model.nu === 12 && model.nv === 18,
  `nq=${model.nq} nv=${model.nv} nu=${model.nu}`);

for (const [index, step] of fixture.entries()) {
  data.qpos.set(step.qpos);
  data.qvel.set(step.qvel);
  mj.mj_forward(model, data);
  const observation = observe(data, contract, step.command, step.prev_action);
  const scan = heightmap(data, contract, terrain);
  const action = await policy.run(Float32Array.from(step.history), Float32Array.from(step.heightmap));
  check(`fixture ${index} obs`, maxDiff(observation, step.obs) < 1e-5, `max|d|=${maxDiff(observation, step.obs).toExponential(2)}`);
  check(`fixture ${index} heightmap`, maxDiff(scan, step.heightmap) < 1e-5, `max|d|=${maxDiff(scan, step.heightmap).toExponential(2)}`);
  check(`fixture ${index} action`, maxDiff(action, step.action) < 1e-4, `max|d|=${maxDiff(action, step.action).toExponential(2)}`);
  const ctrl = contract.actuator_joints.map((name) => {
    const joint = contract.joints.indexOf(name);
    return contract.default_joint_pos[joint] + action[joint] * contract.action_scales[joint];
  });
  check(`fixture ${index} ctrl`, maxDiff(ctrl, step.ctrl) < 1e-5, `max|d|=${maxDiff(ctrl, step.ctrl).toExponential(2)}`);
}

const runCommand = async (command, steps) => {
  resetState(mj, model, data, contract, terrain.height(0, 0));
  let { history, previousAction } = resetHistory(data, contract, command);
  const start = [data.qpos[0], data.qpos[1], data.qpos[2]];
  let lowest = start[2];
  let fell = false;
  for (let step = 0; step < steps; step++) {
    appendHistory(history, observe(data, contract, command, previousAction));
    const action = await policy.run(history, heightmap(data, contract, terrain));
    applyAction(mj, model, data, contract, action);
    previousAction = action;
    lowest = Math.min(lowest, data.qpos[2]);
    fell ||= isFallen(data, contract);
  }
  const yaw = Math.atan2(2 * (data.qpos[3] * data.qpos[6] + data.qpos[4] * data.qpos[5]),
    1 - 2 * (data.qpos[5] * data.qpos[5] + data.qpos[6] * data.qpos[6]));
  return {
    dx: data.qpos[0] - start[0], dy: data.qpos[1] - start[1], dz: data.qpos[2] - start[2],
    yaw, height: data.qpos[2], lowest, fell,
  };
};

const forward = await runCommand([contract.commands.vx, 0, 0], 300);
check("forward walks", forward.dx > 0.8 && !forward.fell && forward.lowest > 0.15,
  `dx=${forward.dx.toFixed(2)}m z=${forward.height.toFixed(3)} min_z=${forward.lowest.toFixed(3)} fell=${forward.fell}`);
const lateral = await runCommand([0, contract.commands.vy, 0], 250);
check("lateral walks", lateral.dy > 0.5 && !lateral.fell && lateral.lowest > 0.15,
  `dy=${lateral.dy.toFixed(2)}m z=${lateral.height.toFixed(3)} min_z=${lateral.lowest.toFixed(3)} fell=${lateral.fell}`);
const yaw = await runCommand([0, 0, contract.commands.wz], 150);
check("yaw turns", yaw.yaw > 0.6 && !yaw.fell,
  `yaw=${yaw.yaw.toFixed(2)}rad z=${yaw.height.toFixed(3)} fell=${yaw.fell}`);

// ---------- 违规提示与手动复位 ----------
const stop = [0, 0, 0];
const walk = [contract.commands.vx, 0, 0];
resetState(mj, model, data, contract, terrain.height(0, 0));
const fresh = resetHistory(data, contract, stop);
check("reset physics and action history", data.time === 0 && data.qvel.every((v) => v === 0)
  && fresh.previousAction.every((v) => v === 0)
  && fresh.history.every((v, i) => i % OBS_DIM < 33 || v === 0));

// 在原外接框内的两处合法平地出生，旧逻辑第 3 步会误判。
const readFeet = createFootReader(model);
// 按手操首帧零历史起步，独立检查膝行、越线和真实踩桩，不能用触发复位来遮蔽跪地。
const kneeIds = ["FL", "FR", "RL", "RR"].map((leg) => model.body(leg + "_calf").id);
for (const [name, x, y, heading, speed, budget, distance, required] of [
  ["pit corner", -5.2, 1, Math.PI / 2, 0.6, 140, 0.5, 0],
  ["gully turn", -5, -1, -Math.PI / 2, 0.6, 140, 0.5, 0],
  ["frame east", -0.6, -2.02, 0, 0.35, 380, 2.44, 0],
  ["frame west", 2.6, -2.02, Math.PI, 0.35, 380, 2.42, 0],
  ["plank", 0.55, 2, Math.PI, 0.6, 435, 4.45, 0],
  ["plank slow", 0.55, 2, Math.PI, 0.4, 620, 4.45, 0],
  ["stepping", 2.5, 2, 0, 0.6, 390, 4.225, 6],
  ["stepping slow", 2.5, 2, 0, 0.45, 500, 4.225, 6],
  ["stepping reverse", 6.65, 2, Math.PI, 0.6, 390, 4.225, 6],
]) {
  resetState(mj, model, data, contract, terrain.height(x, y));
  data.qpos[0] = x;
  data.qpos[1] = y;
  data.qpos[3] = Math.cos(heading / 2);
  data.qpos[6] = Math.sin(heading / 2);
  mj.mj_forward(model, data);
  let { history, previousAction } = resetHistory(data, contract, stop);
  const update = createFailureCheck(contract);
  const visited = new Set();
  const command = [speed, 0, 0];
  let lowSteps = 0;
  let warned = false;
  for (let step = 0; step < budget; step++) {
    appendHistory(history, observe(data, contract, command, previousAction));
    previousAction = await policy.run(history, heightmap(data, contract, terrain));
    applyAction(mj, model, data, contract, previousAction);
    const feet = readFeet(data);
    if (update(data, feet, command)) warned = true;
    const positions = data.xpos;
    if (kneeIds.some((id) => positions[3 * id + 2] < 0.04)) lowSteps++;
    for (const [px, py, pz] of feet) {
      for (let i = 0; i < required; i++) {
        if (Math.abs(px - (3.825 + 0.3 * i)) <= 0.1 && Math.abs(py - (i % 2 ? 1.8 : 2.2)) <= 0.1
            && Math.abs(pz - 0.118) <= 0.01) visited.add(i);
      }
    }
  }
  const crossed = (data.qpos[0] - x) * Math.cos(heading) + (data.qpos[1] - y) * Math.sin(heading) >= distance;
  check(name, !warned && crossed && lowSteps === 0 && visited.size === required,
    `x=${data.qpos[0].toFixed(2)} low=${lowSteps} stones=${visited.size} warning=${warned}`);
}

// 独立构造脚点，避免把某一版教师的落脚偏好当成判据。
const pose = (x, y, z = 0.27) => ({ qpos: [x, y, z, 1, 0, 0, 0] });
const feetAt = (x, y, z = 0.018) => [[x, y - 0.05, z], [x, y + 0.05, z], [x, y, 0.12], [x, y, 0.12]];
const stones = pose(4.4, 2);
const gap = feetAt(4.4, 2);
const sideEntry = feetAt(4.4, 1.7);
const single = feetAt(4.4, 2);
single[1][2] = 0.03;
for (const [name, body, feet, expected] of [
  ["single foot below threshold", stones, single, ""],
  ["on stepping blocks", stones, feetAt(4.4, 2, 0.118), ""],
  ["stepping approach", pose(3.6, 2), feetAt(3.8, 2), ""],
  ["stepping side approach", pose(4.4, 1.85), sideEntry, ""],
  ["stepping gap", stones, gap, "stepping 未通过"],
  ["plank exit", pose(-3.15, 2), feetAt(-3.35, 2), ""],
  ["plank sides", pose(-2, 2.15), feetAt(-2, 2.3), "plank 未通过"],
  ["tire holes", pose(-2, -2), feetAt(-2, -2), ""],
  ["outside tires", pose(-2, -1.55), feetAt(-2, -1.38), "tires 未通过"],
  ["pit interior", pose(-6.2, 1), feetAt(-6.2, 1), ""],
  ["pit concave corner", pose(-5.35, 1), feetAt(-5.35, 1), ""],
  ["pit exterior", pose(-5.8, 1), feetAt(-5.6, 1), "pit 未通过"],
  ["gully turn", pose(-5, -1.3), feetAt(-5, -1.3), ""],
  ["gully floor", pose(-5, -2), feetAt(-5, -2), "gully 未通过"],
  ["fallen", pose(0, 0, 0.1), gap, "摔倒"],
  ["out of bounds", pose(9, 0), gap, "出界"],
]) {
  const step = createFailureCheck(contract);
  check(name, step(body, feet, stop) === "" && step(body, feet, stop) === "" && step(body, feet, stop) === expected);
}
const sequence = createFailureCheck(contract);
check("distinct reasons cannot accumulate",
  [stones, stones, pose(9, 0), stones, stones].every((body) => sequence(body, gap, stop) === ""));
const blocked = createFailureCheck(contract);
const steps = Math.round(2 / contract.sim.control_dt);
const idle = (x) => Array.from({ length: steps - 1 }, () => blocked(pose(x, 0), gap, walk)).every((r) => !r);
check("release and progress restart stuck timer", idle(0) && !blocked(pose(0, 0), gap, stop)
  && idle(0) && idle(0.1) && blocked(pose(0.1, 0), gap, walk) === "卡住");

console.log(failures === 0 ? "[OK] all web-play core checks passed" : `[FAIL] ${failures} check(s) failed`);
process.exit(failures === 0 ? 0 : 1);
