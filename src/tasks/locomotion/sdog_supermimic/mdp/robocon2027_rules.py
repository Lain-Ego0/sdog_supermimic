# Copyright (c) 2026-2027 zh
"""
内容：
    ROBOCON2027 单障碍评测入口：按 (row, family) 构造 CourseJudge，
    规则阈值、出口/横向/触地/限高/逐桩判据全部来自 course_rules 的唯一实现。

用法：
    由 scripts/eval_robocon2027.py 与 tests 构造并按控制步 update。
"""

from __future__ import annotations

from .course_rules import CourseJudge, CourseRuleTable


def course_judge(family: str, table: CourseRuleTable, row: int, num_envs: int, device="cpu") -> CourseJudge:
    """按课程表与难度行构造判定器。"""
    return CourseJudge(table, row, table.family_names.index(family), num_envs, device)
