// Copyright (c) 2026-2027 zh
/**
 * 内容：比赛场地自由遥操作的违规和状态提示，按回合累计同一失败原因和持续卡住时间。
 */

import { isFallen } from "./core.js";

const GROUND_FOOT_Z = 0.03;

/** MuJoCo 可能为同一足端生成多个接触点，按足端去重，只统计实际接触的脚。 */
export function createFootReader(model) {
  const legs = ["FL", "FR", "RL", "RR"];
  const sites = new Map(legs.map((leg) => [model.geom(leg + "_foot_collision").id, model.site(leg).id]));
  return (data) => {
    const touched = new Set();
    const contacts = data.contact;
    for (let i = 0; i < data.ncon; i++) {
      const hit = contacts.get(i);
      if (hit.dist <= 0) {
        if (sites.has(hit.geom1)) touched.add(sites.get(hit.geom1));
        if (sites.has(hit.geom2)) touched.add(sites.get(hit.geom2));
      }
      hit.delete();
    }
    contacts.delete();
    const positions = data.site_xpos;
    return Array.from(touched, (id) => positions.subarray(3 * id, 3 * id + 3));
  };
}

/** 参照 mdp/field_rules.py 的 SegmentJudge。自由遥操作没有预选赛段，用机身所在通道选段。 */
function groundFailure([x, y], feet, bands) {
  const grounded = feet.filter(([, , z]) => z < GROUND_FOOT_Z);
  if (grounded.length < 2) return "";
  const { stepping, plank, tires, gully } = bands;
  // 桥、桩允许两端上下台阶。机身在桥上时，掉在桥侧地面的脚也计入违规。
  for (const [name, band] of [["plank", plank], ["stepping", stepping]]) {
    // 桩区坐标已经剔除两端平台，桥的过渡范围沿用课程配置。
    const margin = name === "plank" ? 0.35 : 0;
    const insideX = (px) => px >= band.x[0] + margin && px <= band.x[1] - margin;
    const insideY = (py) => py >= band.y[0] && py <= band.y[1];
    if (insideX(x) && insideY(y)
        && grounded.filter(([px, py]) => insideX(px) && (name === "plank" || insideY(py))).length >= 2) {
      return `${name} 未通过`;
    }
  }
  // 沟壑只检查直行台阶段。转弯斜坡与旁边平地也在原始外接框内。
  const inGully = (px, py) => px >= -5.8 && px <= gully.x[1] && py >= gully.y[0] && py <= -1.6;
  if (inGully(x, y) && grounded.filter(([px, py]) => inGully(px, py)).length >= 2) {
    return "gully 未通过";
  }
  // 轮胎孔洞内可以落地。只有进入轮胎阵、两足落在通道两侧的地面才失败。
  const inTiresX = (px) => px >= tires.x[0] && px <= tires.x[1];
  const inTiresY = (py) => py >= tires.y[0] && py <= tires.y[1];
  if (inTiresX(x) && inTiresY(y)
      && grounded.filter(([px, py]) => inTiresX(px) && !inTiresY(py)).length >= 2) {
    return "tires 未通过";
  }
  // L 形坑内两臂允许落地，机身经过坑外凹角的平地时不激活判据。
  const inPit = (px, py) => px >= -6.675 && py >= 0.475 && py <= 2.425 && px <= (py < 1.45 ? -5.725 : -4.7125);
  if (inPit(x, y) && y > 0.65 && grounded.filter(([px, py]) => !inPit(px, py)).length >= 2) {
    return "pit 未通过";
  }
  return "";
}

/** 每次复位重新创建，避免跨回合或跨原因累计。 */
export function createFailureCheck(contract) {
  const [fieldX, fieldY] = contract.field.size;
  const stuckSteps = Math.round(2 / contract.sim.control_dt);
  let previous = "";
  let consecutive = 0;
  let stationary = 0;
  let anchorX, anchorY;
  return (data, feet, [vx, vy]) => {
    const [x, y] = data.qpos;
    let reason;
    if (isFallen(data, contract)) reason = "摔倒";
    else if (Math.abs(x) > fieldX / 2 + 1.5 || Math.abs(y) > fieldY / 2 + 1.5) reason = "出界";
    else reason = groundFailure(data.qpos, feet, contract.field.failure_bands);
    consecutive = reason === previous ? consecutive + 1 : 1;
    previous = reason;
    if (reason && consecutive >= 3) return reason;

    // 每个控制步检查实际送入策略的指令。松键或期间移出 8 cm 即重新计时。
    if (stationary === 0 || Math.hypot(x - anchorX, y - anchorY) >= 0.08) {
      anchorX = x;
      anchorY = y;
      stationary = 0;
    }
    stationary = Math.hypot(vx, vy) > 0.2 ? stationary + 1 : 0;
    return stationary >= stuckSteps ? "卡住" : "";
  };
}
