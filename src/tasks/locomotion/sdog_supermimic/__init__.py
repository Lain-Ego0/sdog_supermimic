# Copyright (c) 2026-2027 zh
"""
内容：
    提供独立S-Dog SuperMimic任务工厂，不向PPO专用注册入口伪装算法类型。
"""


def make_sdog_supermimic_env(*args, **kwargs):
    from .rl import make_sdog_supermimic_env as factory
    return factory(*args, **kwargs)


def make_sdog_supermimic_runner(*args, **kwargs):
    from .rl import make_sdog_supermimic_runner as factory
    return factory(*args, **kwargs)


__all__ = ["make_sdog_supermimic_env", "make_sdog_supermimic_runner"]
