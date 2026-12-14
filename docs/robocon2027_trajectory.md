# ROBOCON2027 轨迹/航点接口

> 2026-12-10 口径更新：课程元数据改为逐难度行（`families_by_row`）；`eval_robocon2027`
> 与 `record_robocon2027` 默认只使用规则尺寸行（`rows-1`），助跑默认按 meta 采样。
> `gully`（不含斜坡）与 `pit`（直线北出）在 meta 中标记为 `proxy=true`，不能把它们的
> 课程通过率直接当作完整规则通过率。

给策略一条轨迹，让它按点跑完整场地。跟踪使用**仿真真值**（机身世界位姿 `root_link_pos_w`、`heading_w`），
不是机载定位估计；策略只负责把 `(vx, vy, wz)` 跟准。

## 1. 两种模式

| 模式 | 用途 | 出生 | 段间 |
|---|---|---|---|
| `segments` | 单个障碍反复调参 | 每段各自出生位姿 | 重置并瞬移到下一段起点 |
| `route` | 整场连续跑（比赛路线） | 只在 `start` 出生一次 | 不重置，机器人从当前位置继续 |

### 全向高程图教师

先准备训练产生的教师检查点和同一运行目录的配置。训练日志、权重及录像不随仓库分发。
将下方路径替换为实际文件。连续路线从西侧坡道平台出发，按顺时针方向经过八类障碍，回到平台后下坡。

```bash
CK=logs/your_run/model_26500.pt
.venv/bin/python -B scripts/follow_trajectory.py --checkpoint "$CK" --mode route \
    --trajectory tools/trajectories/omni_loop.json --device cuda:0 --seed 1 \
    --result logs/experiments/omni_loop.json

# 单段评估，每段分别出生。先把各段 checkpoint 改为本机路径，或删除该字段以共用 CK。
.venv/bin/python -B scripts/follow_trajectory.py --checkpoint "$CK" \
    --trajectory tools/trajectories/robocon2027_field.json --fps 50 --output logs/videos/demo.mp4
```

`omni_loop.json` 的 `legs` 直接定义各段路线，不加 `--auto-skills`。该选项读取第 6 节的 `polyline` 文件。
`--output` 每个控制步写一帧，50 Hz 策略录制原速视频用 `--fps 50`。

结果写入 `--result`（默认 `logs/videos/trajectory_result.json`）。连续路线中，`all_arrived` 表示所有段都已到达，
`rules_passed` 和 `rules_checked` 统计通过与已评估的段数。验收此路线需全部到达、10 个受评段全部通过，
且 `elapsed_s` 不超过 180 秒。10 段包括起步和末尾两次坡道，不能当成 10 个独立得分障碍。
查看各段的 `rule_pass`、`violations`、`cross_rate` 与 `terminated` 可区分到点、违规、越线和终止。
多环境时 `rule_pass` 要求所有环境通过，`pass_rate` 给出该段通过的环境占比。

## 2. 坐标与字段

- 坐标系：**场地世界坐标（米）**，`x` 向右、`y` 向里，原点 = 启动区 1 中心（0,0），地面 z=0。
  场地范围 x∈[-7,7]、y∈[-3,3]。
- 字段：

| 字段 | 必填 | 说明 |
|---|---|---|
| `name` | 是 | 段/腿名，只用于日志和画面 |
| `start` | segments 必填 | `[x, y, z]` 出生点；`z` 一般 0，站在平台上给台面高度 |
| `yaw` | 是 | 出生朝向（rad，世界系；0 = +x） |
| `waypoints` | 是（align 段除外） | `[[x, y], ...]`，至少两个点，相邻点不能重合，按序推进 |
| `speed` / `min_speed` | 否 | 命令速度上限 / 下限（默认 0.45 / 0.15）。越障段建议 `min_speed = speed` 保持冲量 |
| `wz_cap` | 否 | 偏航率上限（默认 0.8 rad/s），按策略训练范围设置 |
| `tolerance` | 否 | 默认 0.25 m。全向段按目标点半径判断，前进段按出口进度与横向偏差判断 |
| `strafe` | 否 | 允许侧移并逐点跟踪。显式 route 默认开启，segments 默认关闭 |
| `rule` | 否 | 对应 `mdp/field_rules.py` 的 `ROUTE_RULES`，省略时仅检查到达与终止 |
| `checkpoint` | 否 | 该段使用的技能检查点；缺省用命令行 `--checkpoint`。连续路线里就是"换技能"的地方 |
| `align_yaw` | 否 | 只做转向对齐：以小速度（`align_speed`，默认 0.3）转到该世界偏航，`waypoints` 可省略 |

## 3. 场地参考（世界坐标）

| 障碍 | 位置/范围 | 示例行进方向 | 建议 |
|---|---|---|---|
| 限高框架 | 内腔 0.8×0.8 @ (1.0,-2.02)，净高 0.29 | 沿 ±x 穿过 | 速度 0.35、`min_speed=speed` |
| 高墙 | x≈1.2，y∈[1.6,2.4]，高 0.30 | 沿 +x（需 2 m 以上助跑） | 速度 0.7、`wz_cap=0.3` |
| 单木桥 | x∈[-3.5,-0.5]，y=2.0，宽 0.4 | 沿 +x | 沿中心线直行，使用 `plank_east` |
| 梅花桩 | x∈[2.8,6.3]，y≈2.0 | 沿 +x | 逐块实踩并过出口 x=6.725 后再转向 |
| 轮胎阵 | x∈[-3.1,-0.9]，y∈[-2.55,-1.45] | 沿 ±x（4 胎方向） | 速度 0.5 |
| 沟壑组合 | 台阶 x≈-4.2 → 平台 → 沟 0.36 → 斜坡 y 方向下 | 沿 -x 上台阶，再沿 +y 下坡 | 两段：`gully`（-x，proxy，仅台阶+沟）与 `gully_ramp`（+y）；规则通过需两段都过 |
| 砖木坑 | x∈[-6.7,-4.7]，y∈[0.45,2.45]，L 形 | 南短边进（+y），东短边出（+x） | 航点：[(-6.2,0.6),(-6.2,1.2),(-6.2,1.85),(-5.2,1.95),(-4.55,1.95)]；课程 `pit` 为直线北出代理（`proxy=true`），不可当规则通过 |
| 绕桩 | L 形 6 柱，x 3.3–6.0 @ y=-2.0，再沿 +y 到 -0.2 | 任一端进入 | 逐桩交替绕行，依次经过起点、拐角和终点必达圆，容差小于 0.15 m |

## 4. 连续路线交接

- 直段设置 `strafe=false`。机器人通过中间点的垂直截面后，跟踪器沿前方中心线纠偏。避免为追回旧点在窄桥上转向。
- 砖木坑与绕桩使用全向指令。必达点保留逐点命中，不能只看最终位置。
- `align_speed=0` 适用于支持原地转向的全向教师。前进策略需按训练命令范围选择转向方式。
- 轮胎向西出段时，目标 x=-3.98，容差 0.36，交接平面为 x=-3.62。台阶段需在第一级顶面接触前开始判定。

## 5. 评估边界

发生终止或超时未到达时，连续路线停止。仅规则失败时仍可继续走完，不能只看最后一段是否到达。
绕桩投影使用机身和足端中心近似，限高框架是固定几何，沟壑分成台阶与坡道评估。仿真结果不能直接折算裁判得分。

## 6. 可视化绘制页面（俯视图）

```bash
.venv/bin/python tools/build_route_editor.py     # 生成 tools/route_editor.html
```
浏览器打开 `tools/route_editor.html`（本地文件即可，无需服务）：

- 左键在俯视地图上添加航点，拖动可移动，右键删除，`撤销/清空` 重置；
- 输入角度后点“设起点”，起点取第一个航点、朝向按输入角度；
- 点“导出 JSON”会下载 `my_route.json`，内容就是 runner 需要的 `{name, start, yaw, polyline}`。

把导出的文件放到 `tools/trajectories/my_route.json`，然后：

```bash
python scripts/follow_trajectory.py --checkpoint "$CK" --mode route --auto-skills \
    --trajectory tools/trajectories/my_route.json --output logs/videos/my_route.mp4
```

`--auto-skills` 会自动按区域切换技能（见第 7 节），并在每次进入障碍前插入朝向对齐。

## 7. 按区域切换技能

`--auto-skills` 默认读取 `tools/trajectories/robocon2027_skills.json`，也可通过 `--skills` 指定其他技能表。
表中检查点路径需指向本机实际文件。区域按世界坐标 `[x0, x1, y0, y1]` 划分，区域外使用默认导航技能。
配置了固定航点的区域会以这些点覆盖对应折线，因此改变行进方向时必须同步检查航点和判据方向。
单教师显式路线不依赖这张技能表。
