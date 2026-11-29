# Copyright (c) 2026-2027 zh
"""内容：为盲策略播放提供与高程图任务一致的Viser查看器入口。"""

from mjlab.viewer import ViserPlayViewer


class SuperMimicViserPlayViewer(ViserPlayViewer):
    """盲策略沿用MjLab原始Viser查看器，不显示高程点。"""
