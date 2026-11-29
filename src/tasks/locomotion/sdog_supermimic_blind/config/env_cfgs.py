# Copyright (c) 2026-2027 zh
"""内容：从集中参数创建独立的S-Dog粗糙地形、平地及播放模式配置。"""

from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg

from src.config.sdog.sdog_blind_config import SdogBlindCfg

from ..sdog_supermimic_env_cfg import make_sdog_supermimic_env_cfg, validate_config


def resolve_sdog_supermimic_cfg(
    sdog_cfg: SdogBlindCfg | None = None, *, play: bool = False, terrain_mode: str | None = None,
) -> SdogBlindCfg:
    """覆盖完整任务参数；返回副本以便adapter与纯Tensor任务使用同一语义。"""
    cfg = deepcopy(sdog_cfg) if sdog_cfg is not None else SdogBlindCfg()
    if terrain_mode is not None:
        cfg.terrain.mode = terrain_mode
    if play:
        cfg.noise.add_noise = False
        cfg.terrain.curriculum = False
    validate_config(cfg)
    return cfg


def _make_env_cfg(play, sdog_cfg, terrain_mode, terrain_map):
    cfg = resolve_sdog_supermimic_cfg(sdog_cfg, play=play, terrain_mode=terrain_mode)
    if terrain_map is not None and terrain_map.plane != (terrain_mode == "flat"):
        raise ValueError("Terrain map and environment configuration modes differ")
    env_cfg = make_sdog_supermimic_env_cfg(cfg, terrain_map=terrain_map)
    if play:
        # 播放持续运行，跌倒重置仍由adapter的任务终止判定负责。
        del env_cfg.terminations["time_out"]
    return env_cfg


def sdog_rough_env_cfg(
    play: bool = False, *, sdog_cfg: SdogBlindCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建保留完整固定连通地图的粗糙地形环境配置。"""
    return _make_env_cfg(play, sdog_cfg, "rough", terrain_map)


def sdog_flat_env_cfg(
    play: bool = False, *, sdog_cfg: SdogBlindCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建平地配置，沿用同一套任务协议与名义控制参数。"""
    return _make_env_cfg(play, sdog_cfg, "flat", terrain_map)
