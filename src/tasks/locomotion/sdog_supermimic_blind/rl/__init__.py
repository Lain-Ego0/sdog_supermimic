# Copyright (c) 2026-2027 zh
"""内容：导出 S-Dog 混合专家历史策略训练器和真实环境适配器。"""

from .runner import SdogSuperMimicRunner, make_sdog_supermimic_runner
from .transition_adapter import SdogTransitionAdapter, make_sdog_supermimic_env

__all__ = ["SdogSuperMimicRunner", "make_sdog_supermimic_runner", "SdogTransitionAdapter", "make_sdog_supermimic_env"]
