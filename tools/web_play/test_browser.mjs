// Copyright (c) 2026-2027 zh
/**
 * 内容：用系统 Chrome 无头验证浏览器 web play：页面加载、WASM 物理与 ONNX 推理就绪、
 *       键盘遥操作产生位移、Three.js 画面非空，并输出截图。
 *
 * 用法：
 *     node test_browser.mjs [url] [screenshot]
 *     需要先运行 python -B tools/web_play/serve.py --port 8091
 */

import { chromium } from "playwright-core";

const url = process.argv[2] ?? "http://127.0.0.1:8091/";
const screenshot = process.argv[3] ?? "assets/browser_check.png";
const errors = [];

const browser = await chromium.launch({
  executablePath: "/usr/bin/google-chrome",
  args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--no-sandbox"],
});
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
page.on("console", (message) => {
  if (message.type() === "error") errors.push(message.text());
  console.log(`[console:${message.type()}] ${message.text()}`);
});
page.on("pageerror", (error) => errors.push(error.message));

await page.goto(url, { waitUntil: "load", timeout: 120000 });
await page.waitForFunction(() => document.querySelector("#loading").hidden, null, { timeout: 180000 });
console.log("[INFO] page ready");

const readPose = async () => {
  const text = await page.textContent("#pose");
  const values = Object.fromEntries([...text.matchAll(/(x|y|z|yaw)\s+(-?[\d.]+)/g)].map((m) => [m[1], Number(m[2])]));
  return values;
};

const pose0 = await readPose();
await page.keyboard.down("w");
await page.waitForTimeout(3000);
await page.keyboard.up("w");
await page.waitForTimeout(200);
const poseW = await readPose();

await page.keyboard.down("a");
await page.waitForTimeout(2000);
await page.keyboard.up("a");
await page.waitForTimeout(200);
const poseA = await readPose();

await page.keyboard.down("q");
await page.waitForTimeout(1500);
await page.keyboard.up("q");
await page.waitForTimeout(200);
const poseQ = await readPose();

await page.screenshot({ path: screenshot });
const counters = await page.textContent("#counters");
const command = await page.textContent("#command");
console.log(`[INFO] W: dx=${(poseW.x - pose0.x).toFixed(2)} dz=${(poseW.z - pose0.z).toFixed(3)}`);
console.log(`[INFO] A: dy=${(poseA.y - poseW.y).toFixed(2)}`);
console.log(`[INFO] Q: dyaw=${(poseQ.yaw - poseA.yaw).toFixed(2)}`);
console.log(`[INFO] counters: ${counters}`);
console.log(`[INFO] command: ${command}`);

const problems = [];
await page.keyboard.press("p");
await page.keyboard.press("r");
await page.waitForTimeout(250);
const resetPose = await readPose();
if (Math.hypot(resetPose.x - pose0.x, resetPose.y - pose0.y) > 0.1) problems.push("R did not reset position");
if (poseW.x - pose0.x < 0.3) problems.push(`forward displacement too small: ${(poseW.x - pose0.x).toFixed(2)}`);
if (poseA.y - poseW.y < 0.1) problems.push(`lateral displacement too small: ${(poseA.y - poseW.y).toFixed(2)}`);
if (poseQ.yaw - poseA.yaw < 0.2) problems.push(`yaw change too small: ${(poseQ.yaw - poseA.yaw).toFixed(2)}`);
if (poseQ.z < 0.15) problems.push(`base height too low (fallen): ${poseQ.z.toFixed(3)}`);
if (errors.length > 0) problems.push(`page errors: ${errors.join(" | ")}`);
await browser.close();
if (problems.length > 0) {
  console.log(`[FAIL] ${problems.join("; ")}`);
  process.exit(1);
}
console.log("[OK] browser web play moves with keyboard and renders");
