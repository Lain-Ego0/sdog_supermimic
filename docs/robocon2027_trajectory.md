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

```bash
# 单段：逐障碍
python scripts/follow_trajectory.py --checkpoint <默认技能>.pt \
    --trajectory tools/trajectories/robocon2027_field.json --output logs/videos/demo.mp4

# 连续路线
python scripts/follow_trajectory.py --checkpoint <默认技能>.pt --mode route \
    --trajectory tools/trajectories/robocon2027_route.json --output logs/videos/route.mp4
```

结果写在 `--result`（默认 `logs/videos/trajectory_result.json`），逐段给出 `arrived / terminated / seconds / distance`；
`--output` 给 mp4 时会按段录制并拼接，画面叠加段名、航点序号与位移。

## 2. 坐标与字段

- 坐标系：**场地世界坐标（米）**，`x` 向右、`y` 向里，原点 = 启动区 1 中心（0,0），地面 z=0。
  场地范围 x∈[-7,7]、y∈[-3,3]，布局见 `docs/work/analysis/figures/robocon2027_field_map.png`。
- 字段：

| 字段 | 必填 | 说明 |
|---|---|---|
| `name` | 是 | 段/腿名，只用于日志和画面 |
| `start` | segments 必填 | `[x, y, z]` 出生点；`z` 一般 0，站在平台上给台面高度 |
| `yaw` | 是 | 出生朝向（rad，世界系；0 = +x） |
| `waypoints` | 是（align 段除外） | `[[x, y], ...]`，按顺序纯追踪；纯追踪会单调推进，不会回退 |
| `speed` / `min_speed` | 否 | 命令速度上限 / 下限（默认 0.45 / 0.15）。越障段建议 `min_speed = speed` 保持冲量 |
| `wz_cap` | 否 | 偏航率上限（默认 0.8）。越障技能训练在 ±0.3 内，越障段请给 0.3；导航技能可给 1.2 |
| `tolerance` | 否 | 判到点半径（默认 0.25 m） |
| `checkpoint` | 否 | 该段使用的技能检查点；缺省用命令行 `--checkpoint`。连续路线里就是"换技能"的地方 |
| `align_yaw` | 否 | 只做转向对齐：以小速度（`align_speed`，默认 0.3）转到该世界偏航，`waypoints` 可省略 |

## 3. 场地参考（世界坐标）

| 障碍 | 位置/范围 | 合法进入方向 | 建议 |
|---|---|---|---|
| 限高框架 | 内腔 0.8×0.8 @ (1.0,-2.02)，净高 0.29 | 沿 ±x 穿过 | 用 `frame` 技能；速度 0.35、`min_speed=speed` |
| 高墙 | x≈1.2，y∈[1.6,2.4]，高 0.30 | 沿 +x（需 2 m 以上助跑） | 用越障技能；速度 0.7、`wz_cap=0.3` |
| 梅花桩 | x∈[2.8,6.3]，y≈2.0 | 沿 +x | 速度 0.45、`min_speed=speed` |
| 轮胎阵 | x∈[-3.1,-0.9]，y∈[-2.55,-1.45] | 沿 ±x（4 胎方向） | 速度 0.5 |
| 沟壑组合 | 台阶 x≈-4.2 → 平台 → 沟 0.36 → 斜坡 y 方向下 | 沿 -x 上台阶，再沿 +y 下坡 | 两段：`gully`（-x，proxy，仅台阶+沟）与 `gully_ramp`（+y）；规则通过需两段都过 |
| 砖木坑 | x∈[-6.7,-4.7]，y∈[0.45,2.45]，L 形 | 南短边进（+y），东短边出（+x） | 航点：[(-6.2,0.6),(-6.2,1.2),(-6.2,1.85),(-5.2,1.95),(-4.55,1.95)]；课程 `pit` 为直线北出代理（`proxy=true`），不可当规则通过 |
| 绕桩 | L 形 6 柱，x 3.3–6.0 @ y=-2.0，再沿 +y 到 -0.2 | 任一端进入 | 必须用 `nav` 技能，`wz_cap=1.2`，速度 0.35 |

## 4. 交接（连续路线的关键）

越障技能训练时 `|wz| ≤ 0.3`，**不能原地转向**；所以每段越障前用导航技能把机器人带到"入口外侧、朝向正确"的位置，再切越障技能：

```json
{"segments": [...], "start": [0,0,0], "yaw": 0,
 "legs": [
   {"name": "to_wall", "checkpoint": "<nav>", "speed": 0.35, "min_speed": 0.2, "wz_cap": 1.2,
    "waypoints": [[-0.6,1.0], [-1.9,1.7], [-2.2,2.0], [-1.6,2.0], [-1.15,2.0]]},
   {"name": "align_wall", "checkpoint": "<nav>", "align_yaw": 0.0, "wz_cap": 1.2},
   {"name": "wall", "checkpoint": "<越障>", "speed": 0.7, "min_speed": 0.7, "wz_cap": 0.3,
    "waypoints": [[0.2,2.0], [1.0,2.0], [1.9,2.0]]}
 ]}
```

要点：
1. 交接点离障碍入口留 2 m 以上（高墙、沟壑、轮胎阵都需要助跑冲量）；
2. 交接前把朝向对齐到通过方向（`align_yaw`），否则越障技能只会小角度修正；
3. 越障段 `min_speed = speed`，避免纯追踪在到点前减速、冲不上障碍；
4. 一腿失败（超时/摔倒）会让后续腿从坏状态继续，先单腿调通再串。

## 5. 已知限制

- 限高框架当前场评约 0.90（西进）/0.67（东进），东进方向仍偏弱；主策略可直穿。
- 绕桩依赖导航技能，踩桩率约 46–50%，必要时降速到 0.3 并加大绕行幅度。
- 连续路线目前没有恢复机制：某腿失败后建议直接停（看结果 JSON 的 `terminated`）。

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
python scripts/follow_trajectory.py --mode route --auto-skills \
    --trajectory tools/trajectories/my_route.json --output logs/videos/my_route.mp4
```

`--auto-skills` 会自动按区域切换技能（见第 7 节），并在每次进入障碍前插入朝向对齐。

## 7. 自动技能切换（模块分工）

| 模块 | 检查点 | 训练数据/命令空间 | 职责 |
|---|---|---|---|
| 越障主策略 | `robocon2027_course10_teacher3_cont/model_30000.pt` | 10 行课程（0–8 程序化、第 9 行 XML）；`vy=0`、`|wz|≤0.3` | 直行通过 wall/plank/frame/tires/gully/pit |
| 梅花桩双向 | `robocon2027_stepping_bi_cur4/model_12000.pt` | 10 行梅花桩课程；`vy=0`、`|wz|≤0.3` | 桩阵双向（场评 0.99/0.98） |
| 导航/绕桩 | `robocon2027_nav_cur/model_6000.pt` | flat+slalom；`vy ±0.5`、`wz ±1.5` | 场地内转场；绕桩仍待继续训练 |

**导航是独立模块**：越障教师训练时不含侧移/大偏航，不能原地转向；转场与绕桩由导航技能负责。
`tools/trajectories/robocon2027_skills.json` 定义"区域 → 技能"：

```json
{"default": {"name": "navigation", "checkpoint": "...nav_cur...", "speed": 0.35, "wz_cap": 1.2},
 "regions": [{"name": "wall", "area": [-1.2, 2.0, 1.4, 2.6], "checkpoint": "...teacher3_cont...",
              "speed": 0.7, "min_speed": 0.7, "wz_cap": 0.3}, ...]}
```

路由规则：折线落在某区域内 → 该区域技能（进入前插一次朝向对齐）；区域外 → 默认导航技能。
区域是"入口前助跑 + 障碍 + 出口"的矩形，可直接改 `area` 调整切换时机。
