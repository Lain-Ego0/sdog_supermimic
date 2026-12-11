# 地形资产清单

| 资产 | 用途 | 生成入口 |
|---|---|---|
| `robocon2027_course10.npz` + `_meta.json` | 主课程 10 行 ×9 列，第 9 行为地图 XML 规则几何 | `tools/build_robocon2027_course.py` |
| `robocon2027_field.npz` + `_meta.json` | 完整 14×6 m 场地，单列 `flat` | `tools/build_robocon2027_field.py` |
| `robocon2027_wall_curriculum.npz` + `_meta.json` | 高墙单族技能，10 行 | `tools/build_robocon2027_course.py --rows 10 --families flat wall` 的等价旧资产；当前保留用于历史技能 |
| `robocon2027_gully_rev_curriculum.npz` + `_meta.json` | 沟壑反向单族技能，10 行 | 同上 |
| `robocon2027_stepping_curriculum.npz` + `_meta.json` | 梅花桩双向技能，10 行 ×3 列 | `tools/build_robocon2027_stepping_curriculum.py` |
| `proof_parkour_17.npz` | PROOF Parkour 参考资产 | `tools/build_proof_parkour_terrain.py` |

## meta schema（v3）

- `families_by_row`：长度 = `rows`，每行 `family -> meta`；运行时只读该字段。
- `blocks` 元素为 `[forward, lateral, top, size]`；`size` 是方块边长。
- `ground_z` 是地块地板的世界 z（当前为 0）；触地净空相对它计算。
- `proxy=true` 表示该课程单元不是完整规则通过口径（gully 不含斜坡、pit 直线代理）。

旧单行 `robocon2027_course.npz`、旧 8 族 `robocon2027.npz`、单行 `robocon2027_stepping_bi.npz`
已移除；如需复现历史检查点，可从 git 历史恢复对应文件与旧 task_config。
