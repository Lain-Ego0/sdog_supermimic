# 浏览器端 web play（MuJoCo WASM + ONNX Runtime Web + Three.js）

在页面里跑**真实 MuJoCo 物理**（WASM）、用 **ONNX Runtime Web** 直接执行训练好的全向教师策略，
用 **Three.js** 渲染机器人；场景直接使用 **ROBOCON2027 完整比赛地图**
（`src/assets/terrains/robocon2027_field.npz`，14×6 m，含高墙/限高框架/轮胎阵/沟壑/坑/
梅花桩/单木桥/绕桩）。服务端只负责静态文件，不参与仿真或推理。

## 快速开始

```bash
# 1. 从教师检查点生成场景 MJCF、教师 ONNX、契约与对齐样本（--fixture 需要 cuda:1）
.venv/bin/python -B tools/export_web_play.py \
  --checkpoint logs/supermimic/sdog_supermimic/robocon/2026-12-14_16-42-48_112321_omni_rules_v2/model_26500.pt \
  --fixture

# 2. 安装依赖并打包
cd tools/web_play && npm install && npm run build && cd ../..

# 3. 起静态服务，浏览器打开 http://localhost:8091
.venv/bin/python -B tools/web_play/serve.py --port 8091
```

操作：`W/S` 前后、`A/D` 横移、`Q/E` 偏航、空格归零、`R` 复位、`P` 暂停；
鼠标拖动/滚轮控制视角。HUD 显示指令、位姿、策略时延、渲染帧率、控制步数、最近一次违规或状态提示，
以及策略实际拿到的 18×9 高程扫描。

## 目录

| 路径 | 职责 |
|---|---|
| `tools/export_web_play.py` | 把比赛地图资产转成 `assets/scene.xml`、`heightmap.bin`，并导出 `policy.onnx`、`contract.json`、可选 `fixture.json` |
| `tools/web_play/src/core.js` | 复位、45 维观测、162 点高程、动作缩放与 4 子步推进、ONNX 封装 |
| `tools/web_play/src/failure.js` | 障碍触地、摔倒、出界与卡住提示 |
| `tools/web_play/src/terrain.js` | 与 `scene.xml` 同源的解析地形高度（平地 + 参考障碍） |
| `tools/web_play/src/render.js` | 直接读 MuJoCo 编译后的网格/几何与逐帧 body 位姿做 Three.js 渲染 |
| `tools/web_play/src/main.js` | 入口：加载资源、50 Hz 控制循环、键盘、HUD、高程小图 |
| `tools/web_play/serve.py` | 只暴露页面/资产/网格/依赖的静态服务，补齐 wasm MIME 与跨源隔离头 |
| `tools/web_play/test_core.mjs` | Node 无头测试：与 Python 教师逐项对齐 + 闭环行走 |
| `tools/web_play/test_browser.mjs` | 系统 Chrome 无头测试：页面就绪、键盘位移、画面非空、截图 |

`assets/`、`dist/`、`node_modules/` 均为生成物，不纳入版本管理。

## 页面内计算链路

1. 加载 `scene.xml`（机器人 MJCF + `<option>` + 12 个 `<position>` 执行器 + 比赛地图的
   909 个盒体与 452 个内联三棱柱网格 + 20 m 边界平面；关节 `armature=0.01`、`kp=25`、
   `kv=0.5`、`forcerange=±17`），机器人网格经 `MjVFS` 注入 `MjModel.from_xml_string`；
2. 每 0.02 s 一个控制步：读 `qpos/qvel` → 45 维观测（机体角速度、投影重力、指令、关节偏移、
   关节速度、上一动作）→ 追加 10 帧历史 → 162 点高程扫描（yaw 对齐、前偏 0.6 m、
   相对基座 -0.25 m，高度取自 2 cm 栅格 `heightmap.bin`，与训练 `ParkourSurface`
   同一算法）→ ONNX 推理 → `ctrl = 默认角 + 动作 × 逐关节缩放` →
   `mj_step` × 4（`timestep=0.005`，即 200 Hz 物理、50 Hz 策略）；
3. 每帧把 `mjData` 的 body 世界位姿写到 Three.js 组上，并按 MuJoCo 材质/网格渲染。

## 验证

```bash
cd tools/web_play
node test_core.mjs                # 需要先生成 assets/fixture.json
node test_browser.mjs http://127.0.0.1:8091/ assets/browser_check.png
```

核心检查包含 Python 与 ONNX 对齐、前进/横移/转向、复位后动作历史、坑和沟壑入口、
双向限高框架、两档速度过桥、梅花桩双向六块实踩和违规边界。浏览器检查包括键盘位移与暂停后 R 复位。
更换策略后重新导出并刷新页面，核对 assets/contract.json 中的 checkpoint。

页面在自由遥操作时按机身位置选取赛段，按足端落点判断违规。参考
`src/tasks/locomotion/sdog_supermimic/mdp/field_rules.py` 的 `SegmentJudge`，同一赛段至少两足实际接触且足心同时低于世界高度 3 cm
且落入禁止触地的区域，连续 3 个控制步才提示。单木桥两端保留 0.35 m 过渡区，桩区只统计两端平台之间的区域。允许在轮胎孔内和 L 形坑内落脚，沟壑只检查直行段。膝点靠近障碍物不触发复位。
页面仅处理上述落脚违规，不评判整段是否完成、是否漏桩等比赛成绩。

摔倒、出界超过 1.5 m 也需各自连续 3 个控制步。持续给出平移指令且连续 2 s 未离开
起点半径 8 cm 时判定卡住，停止平移或移出该范围会重新计时。所有提示均保留现场，不自动重启。按 R 清除仿真状态、动作历史、提示和判定计数。

## 与旧 web play 的区别

`scripts/play_distill_web.py` 是**服务端**仿真 + 推理 + MuJoCo offscreen 渲染，浏览器只收
MJPEG 和发按键；本目录把物理、策略、渲染都放进页面，服务端不再逐帧参与。

## 已知限制

- 浏览器端 MuJoCo 为 4.1.0（npm `@mujoco/mujoco`），训练侧 Python 为 3.11.0；MJCF 与接触
  行为已通过观测/动作逐位对齐检查，但极端接触场景仍需抽查。
- 浏览器端没有域随机化、编码器偏置、执行器延迟与训练课程；地图使用 `robocon2027_field.npz`
  完整场地，高程栅格与训练一致，但传感器按理想值处理。
- 当前只接教师策略（吃本体历史 + 高程）；深度学生需要额外在页面内渲染深度图。
