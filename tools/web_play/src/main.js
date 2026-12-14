// Copyright (c) 2026-2027 zh
/**
 * 内容：浏览器 web play 入口：加载 MuJoCo WASM 场景与 ONNX 教师，跑 50 Hz 控制循环，
 *       处理键盘遥操作、违规提示与 HUD/高程扫描显示。物理与推理都在页面内完成。
 */

import loadMujoco from "@mujoco/mujoco";
import * as ort from "onnxruntime-web";

import {
  PolicyRunner, appendHistory, applyAction, commandFromKeys, heightmap, observe, resetHistory, resetState,
} from "./core.js";
import { createFailureCheck, createFootReader } from "./failure.js";
import { createTerrain } from "./terrain.js";
import { createViewer } from "./render.js";

const dom = {
  canvas: document.querySelector("#view"),
  loading: document.querySelector("#loading"),
  error: document.querySelector("#error"),
  status: document.querySelector("#status"),
  command: document.querySelector("#command"),
  pose: document.querySelector("#pose"),
  counters: document.querySelector("#counters"),
  scan: document.querySelector("#scan"),
  pause: document.querySelector("#pause"),
};

const state = {
  keys: new Set(),
  running: true,
  steps: 0,
  warning: "",
  latencyMs: 0,
  fps: 0,
};

const KEYS = new Set(["w", "a", "s", "d", "q", "e", " "]);

/** 出生点：默认场地中心；调试可用 ?x=..&y=..&yaw=..（弧度）指定场地任意位置。 */
function spawnFromUrl() {
  const params = new URLSearchParams(window.location.search);
  return {
    x: Number(params.get("x") ?? 0),
    y: Number(params.get("y") ?? 0),
    yaw: Number(params.get("yaw") ?? 0),
  };
}

function setError(message) {
  dom.loading.hidden = true;
  dom.error.hidden = false;
  dom.error.textContent = message;
}

async function loadAssets() {
  const contract = await (await fetch("/assets/contract.json")).json();
  const xml = await (await fetch("/assets/scene.xml")).text();
  const meshes = {};
  for (const file of contract.mesh_files) {
    const response = await fetch(`/meshes/${file}`);
    meshes[`meshes/${file}`] = new Uint8Array(await response.arrayBuffer());
  }
  const policy = new Uint8Array(await (await fetch("/assets/policy.onnx")).arrayBuffer());
  const heightmap = await (await fetch("/assets/heightmap.bin")).arrayBuffer();
  return { contract, xml, meshes, policy, heightmap };
}

function drawScan(canvas, scan, countX, countY) {
  const context = canvas.getContext("2d");
  const cell = canvas.width / countX;
  const height = canvas.height / countY;
  for (let iy = 0; iy < countY; iy++) {
    for (let ix = 0; ix < countX; ix++) {
      const value = scan[(countY - 1 - iy) * countX + ix];
      // 0.25 m 基准下方为负（障碍/台阶），用暖色强调。
      const level = Math.min(1, Math.max(0, (value + 0.3) / 0.6));
      context.fillStyle = `hsl(${200 - 200 * level} 80% ${28 + 42 * level}%)`;
      context.fillRect(ix * cell, iy * height, cell + 0.5, height + 0.5);
    }
  }
}

function setupInput(resetEpisode) {
  window.addEventListener("keydown", (event) => {
    const key = event.key.toLowerCase();
    if (KEYS.has(key)) {
      event.preventDefault();
      if (key === " ") state.keys.clear();
      state.keys.add(key);
    }
    if (key === "r" && !event.repeat) resetEpisode();
    if (key === "p") togglePause();
  });
  window.addEventListener("keyup", (event) => {
    const key = event.key.toLowerCase();
    if (KEYS.has(key)) state.keys.delete(key);
  });
  window.addEventListener("blur", () => state.keys.clear());
  dom.pause.addEventListener("click", togglePause);
}

function togglePause() {
  state.running = !state.running;
  dom.pause.textContent = state.running ? "暂停 (P)" : "继续 (P)";
}

async function main() {
  const assets = await loadAssets();
  const { contract } = assets;
  ort.env.wasm.wasmPaths = "/vendor/onnxruntime-web/dist/";
  ort.env.wasm.numThreads = 1;
  const mj = await loadMujoco({ locateFile: () => "/vendor/@mujoco/mujoco/mujoco.wasm" });
  const vfs = new mj.MjVFS();
  for (const [name, bytes] of Object.entries(assets.meshes)) vfs.addBuffer(name, bytes);
  const model = mj.MjModel.from_xml_string(assets.xml, vfs);
  const data = new mj.MjData(model);
  const session = await ort.InferenceSession.create(assets.policy, { executionProviders: ["wasm"] });
  const policy = new PolicyRunner(session, ort);
  const terrain = createTerrain(contract, assets.heightmap);
  const viewer = createViewer({ canvas: dom.canvas, model, data });
  const countX = Math.round(contract.scan.size[0] / contract.scan.resolution) + 1;
  const countY = Math.round(contract.scan.size[1] / contract.scan.resolution) + 1;

  const spawn = spawnFromUrl();
  const readFeet = createFootReader(model);
  let history, previousAction, checkFailure;
  const resetEpisode = () => {
    resetState(mj, model, data, contract, terrain.height(spawn.x, spawn.y));
    data.qpos[0] = spawn.x;
    data.qpos[1] = spawn.y;
    data.qpos[3] = Math.cos(spawn.yaw / 2);
    data.qpos[6] = Math.sin(spawn.yaw / 2);
    mj.mj_forward(model, data);
    ({ history, previousAction } = resetHistory(data, contract, [0, 0, 0]));
    checkFailure = createFailureCheck(contract);
    state.warning = "";
  };
  resetEpisode();

  const controlStep = async () => {
    const command = commandFromKeys(state.keys, contract);
    appendHistory(history, observe(data, contract, command, previousAction));
    const scan = heightmap(data, contract, terrain);
    const started = performance.now();
    const currentHistory = history;
    const action = await policy.run(currentHistory, scan);
    // 推理期间按下 R，旧回合动作不能写到新回合。
    if (history !== currentHistory) return;
    state.latencyMs = performance.now() - started;
    applyAction(mj, model, data, contract, action);
    previousAction = action;
    state.steps += 1;
    // 规则要求重新越障时保留现场，操作者可驶回入口或按 R 复位。
    const reason = checkFailure(data, readFeet(data), command);
    if (reason) state.warning = reason;
    drawScan(dom.scan, scan, countX, countY);
    const displayed = commandFromKeys(state.keys, contract);
    dom.command.textContent = `vx ${displayed[0].toFixed(2)}  vy ${displayed[1].toFixed(2)}  wz ${displayed[2].toFixed(2)}`;
  };

  setupInput(resetEpisode);
  dom.loading.hidden = true;
  let last = performance.now();
  let accumulator = 0;
  let fpsWindow = last;
  let fpsFrames = 0;
  const loop = async (now) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    fpsFrames += 1;
    if (now - fpsWindow > 500) {
      state.fps = fpsFrames / ((now - fpsWindow) / 1000);
      fpsFrames = 0;
      fpsWindow = now;
    }
    if (state.running) {
      accumulator += dt;
      let steps = 0;
      while (accumulator >= contract.sim.control_dt && steps < 5) {
        await controlStep();
        accumulator -= contract.sim.control_dt;
        steps += 1;
      }
    }
    viewer.update();
    const yaw = Math.atan2(2 * (data.qpos[3] * data.qpos[6] + data.qpos[4] * data.qpos[5]),
      1 - 2 * (data.qpos[5] * data.qpos[5] + data.qpos[6] * data.qpos[6]));
    dom.status.textContent = state.running ? "运行中" : "已暂停";
    dom.pose.textContent = `x ${data.qpos[0].toFixed(2)}  y ${data.qpos[1].toFixed(2)}  z ${data.qpos[2].toFixed(3)}  yaw ${yaw.toFixed(2)}`;
    dom.counters.textContent = `策略 ${state.latencyMs.toFixed(1)} ms · 渲染 ${state.fps.toFixed(0)} FPS · 控制步 ${state.steps}`
      + (state.warning ? ` · 最近提示：${state.warning}` : "");
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

main().catch((error) => {
  console.error(error);
  setError(`初始化失败：${error.message}`);
});
