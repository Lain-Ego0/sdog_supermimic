# Copyright (c) 2026-2027 zh
"""
内容：
    汇总各机器人独立的运动任务包，按任务标识路由训练与播放入口。
"""

from importlib import import_module


TASK_PACKAGES = ("go2_supermimic", "sdog_supermimic", "sdog_supermimic_blind")


def task_modes() -> dict[str, str]:
    """返回全部任务标识到地形模式的映射，顺序固定便于帮助信息稳定。"""
    modes = {}
    for package in TASK_PACKAGES:
        modes.update(import_module(f"{__name__}.{package}.config.train_cfg").TASK_MODES)
    return modes


def task_package(task_id: str) -> str:
    """返回提供该任务标识的任务包名。"""
    for package in TASK_PACKAGES:
        if task_id in import_module(f"{__name__}.{package}.config.train_cfg").TASK_MODES:
            return package
    raise ValueError(f"Unsupported task: {task_id}")


def task_module(task_id: str, module: str):
    """按任务标识导入其任务包内的子模块。"""
    return import_module(f"{__name__}.{task_package(task_id)}.{module}")
