# Copyright (c) 2026-2027 zh
"""内容：原地应用S-Dog粗糙地形、平地及播放模式配置。"""

from mjlab.envs import ManagerBasedRlEnvCfg

from src.config.sdog.sdog_supermimic_config import SdogCfg
from src.config.sdog.sdog_parkour_config import parkour_config
from src.config.sdog.sdog_robocon2027_config import robocon2027_config

from ..sdog_supermimic_env_cfg import make_sdog_supermimic_env_cfg


def resolve_sdog_supermimic_cfg(
    sdog_cfg: SdogCfg | None = None, *, play: bool = False, terrain_mode: str | None = None,
) -> SdogCfg:
    """原地覆盖任务参数，adapter与纯Tensor任务共享同一配置。"""
    cfg = sdog_cfg if sdog_cfg is not None else SdogCfg()
    if terrain_mode == "parkour" and cfg.terrain.mode != "parkour":
        cfg = parkour_config(cfg)
    if terrain_mode == "robocon" and cfg.terrain.mode != "robocon":
        cfg = robocon2027_config(cfg)
    if terrain_mode is not None:
        cfg.terrain.mode = terrain_mode
    if play:
        cfg.noise.add_noise = False
        cfg.terrain.curriculum = False
        cfg.teacher.exteroceptive_dropout = 0.0
    return cfg


def _make_env_cfg(play, sdog_cfg, terrain_mode, terrain_map):
    cfg = resolve_sdog_supermimic_cfg(sdog_cfg, play=play, terrain_mode=terrain_mode)
    env_cfg = make_sdog_supermimic_env_cfg(cfg, terrain_map=terrain_map)
    if play:
        # 播放持续运行，跌倒重置仍由adapter的任务终止判定负责。
        del env_cfg.terminations["time_out"]
    return env_cfg


def sdog_rough_env_cfg(
    play: bool = False, *, sdog_cfg: SdogCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建保留完整固定连通地图的粗糙地形环境配置。"""
    return _make_env_cfg(play, sdog_cfg, "rough", terrain_map)


def sdog_flat_env_cfg(
    play: bool = False, *, sdog_cfg: SdogCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建平地配置，沿用同一套任务协议与名义控制参数。"""
    return _make_env_cfg(play, sdog_cfg, "flat", terrain_map)


def sdog_parkour_env_cfg(
    play: bool = False, *, sdog_cfg: SdogCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建资产布局驱动的二阶段 Parkour 环境配置。"""
    return _make_env_cfg(play, sdog_cfg, "parkour", terrain_map)


def sdog_robocon_env_cfg(
    play: bool = False, *, sdog_cfg: SdogCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建 ROBOCON2027 障碍课程环境配置。"""
    return _make_env_cfg(play, sdog_cfg, "robocon", terrain_map)
