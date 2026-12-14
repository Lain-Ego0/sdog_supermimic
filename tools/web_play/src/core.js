// Copyright (c) 2026-2027 zh
/**
 * 内容：浏览器端策略核心：MuJoCo 状态复位、教师观测/高程扫描构造、ONNX 推理与动作下发。
 *       本文件不依赖 DOM，可在 Node 中直接做契约对齐与步进测试。
 */

export const OBS_DIM = 45;
export const HISTORY_LENGTH = 10;
export const JOINTS = 12;
const MASK_ON = 1.0;
const GRAVITY_W = [0.0, 0.0, -1.0];

/** 四元数逆旋转：返回 R(q)^T v，q 为 [w, x, y, z]。 */
export function quatRotateInverse(q, v) {
  const [w, x, y, z] = q;
  const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - w * z), r02 = 2 * (x * z + w * y);
  const r10 = 2 * (x * y + w * z), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - w * x);
  const r20 = 2 * (x * z - w * y), r21 = 2 * (y * z + w * x), r22 = 1 - 2 * (x * x + y * y);
  return [
    r00 * v[0] + r10 * v[1] + r20 * v[2],
    r01 * v[0] + r11 * v[1] + r21 * v[2],
    r02 * v[0] + r12 * v[1] + r22 * v[2],
  ];
}

/** 机体 x 轴在世界系中的偏航角，与 mjlab heading_w 同义。 */
export function yawFromQuat(q) {
  const [w, x, y, z] = q;
  return Math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

/** 把仿真状态复位到训练用初始位姿：qpos0=0 + 默认关节角，基座抬到地面上方 0.27 m。 */
export function resetState(mj, model, data, contract, groundHeight) {
  mj.mj_resetData(model, data);
  data.qpos[2] = groundHeight + contract.reset_height;
  data.qpos[3] = 1.0;
  for (let index = 0; index < JOINTS; index++) {
    data.qpos[7 + index] = contract.default_joint_pos[index];
    data.ctrl[index] = contract.default_joint_pos[index];
  }
  mj.mj_forward(model, data);
}

/** 教师观测 45 维：机体角速度、投影重力、指令、关节偏移、关节速度、上一动作。 */
export function observe(data, contract, command, previousAction) {
  const quat = [data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]];
  const gravity = quatRotateInverse(quat, GRAVITY_W);
  const observation = new Float32Array(OBS_DIM);
  observation[0] = data.qvel[3];
  observation[1] = data.qvel[4];
  observation[2] = data.qvel[5];
  observation.set(gravity, 3);
  observation.set(command, 6);
  for (let index = 0; index < JOINTS; index++) {
    observation[9 + index] = data.qpos[7 + index] - contract.default_joint_pos[index];
    observation[21 + index] = data.qvel[6 + index];
    observation[33 + index] = previousAction[index];
  }
  return observation;
}

/** 162 点高程扫描：机体 yaw 对齐网格，前方偏置 0.6 m，相对基座高度减去 0.25 m。 */
export function heightmap(data, contract, terrain) {
  const scan = contract.scan;
  const countX = Math.round(scan.size[0] / scan.resolution) + 1;
  const countY = Math.round(scan.size[1] / scan.resolution) + 1;
  const quat = [data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]];
  const yaw = yawFromQuat(quat);
  const cosine = Math.cos(yaw);
  const sine = Math.sin(yaw);
  const baseX = data.qpos[0];
  const baseY = data.qpos[1];
  const baseZ = data.qpos[2];
  const values = new Float32Array(countX * countY);
  for (let iy = 0; iy < countY; iy++) {
    for (let ix = 0; ix < countX; ix++) {
      const localX = -scan.size[0] / 2 + ix * scan.resolution + scan.forward_offset;
      const localY = -scan.size[1] / 2 + iy * scan.resolution;
      const worldX = cosine * localX - sine * localY + baseX;
      const worldY = sine * localX + cosine * localY + baseY;
      const value = baseZ - terrain.height(worldX, worldY) - scan.height_offset;
      values[iy * countX + ix] = Math.min(10.0, Math.max(-10.0, value));
    }
  }
  return values;
}

/** 新回合首帧只包含当前位姿与零动作，不能回填上回合末动作。 */
export function resetHistory(data, contract, command) {
  const previousAction = new Float32Array(JOINTS);
  const observation = observe(data, contract, command, previousAction);
  const history = new Float32Array(HISTORY_LENGTH * OBS_DIM);
  for (let frame = 0; frame < HISTORY_LENGTH; frame++) history.set(observation, frame * OBS_DIM);
  return { history, previousAction };
}

/** 周期间命令：追加最新帧并丢弃最旧帧。 */
export function appendHistory(history, observation) {
  history.copyWithin(0, OBS_DIM);
  history.set(observation, history.length - OBS_DIM);
}

/** 动作 → 关节位置目标（默认角 + 逐关节缩放），再推进 decimation 个物理子步。 */
export function applyAction(mj, model, data, contract, action) {
  // 页面执行器按关节顺序注册，因此 ctrl[i] 与动作/关节分量一一对应。
  for (let index = 0; index < JOINTS; index++) {
    data.ctrl[index] = contract.default_joint_pos[index] + action[index] * contract.action_scales[index];
  }
  for (let step = 0; step < contract.sim.decimation; step++) {
    mj.mj_step(model, data);
  }
}

/** ONNX 教师策略封装：输入历史/高程/外感受 mask，输出 12 维动作。 */
export class PolicyRunner {
  constructor(session, ort) {
    this.session = session;
    this.ort = ort;
    this.historyInput = session.inputNames[0];
    this.heightmapInput = session.inputNames[1];
    this.maskInput = session.inputNames[2];
    this.output = session.outputNames[0];
  }

  async run(history, scan) {
    const feeds = {
      [this.historyInput]: new this.ort.Tensor("float32", history, [1, history.length]),
      [this.heightmapInput]: new this.ort.Tensor("float32", scan, [1, scan.length]),
      [this.maskInput]: new this.ort.Tensor("float32", new Float32Array([MASK_ON]), [1, 1]),
    };
    const result = await this.session.run(feeds);
    return Float32Array.from(result[this.output].data);
  }
}

/** 基座是否倾倒：高度过低、俯仰/横滚过大或四元数退化。 */
export function isFallen(data, contract) {
  const quat = [data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]];
  const up = quatRotateInverse(quat, [0.0, 0.0, 1.0]);
  return data.qpos[2] < 0.5 * contract.reset_height || up[2] < 0.6;
}

/** 键盘指令：W/S 前后、A/D 横移、Q/E 偏航，空格归零；与 web 遥操作方向一致。 */
export function commandFromKeys(keys, contract) {
  const lateral = (keys.has("a") ? 1 : 0) - (keys.has("d") ? 1 : 0);
  const yaw = (keys.has("q") ? 1 : 0) - (keys.has("e") ? 1 : 0);
  const forward = (keys.has("w") ? 1 : 0) - (keys.has("s") ? 1 : 0);
  return [forward * contract.commands.vx, lateral * contract.commands.vy, yaw * contract.commands.wz];
}
