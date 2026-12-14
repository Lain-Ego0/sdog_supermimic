# Copyright (c) 2026-2027 zh
"""
内容：
    复现 2026-11-28 的 S-Dog 与 Go2 四组盲策略基线汇总，按需重绘历史报告配图。
    逐级跟踪误差采用原报告第 6 节的测量值，不在此启动仿真或训练。

用法：
    .venv/bin/python -B tools/analysis/compare_supermimic_runs.py
    .venv/bin/python -B tools/analysis/compare_supermimic_runs.py --plot
"""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import torch

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
RUNS = {
    "sdog": ("S-Dog", "2026-11-28_16-55-23_392609", "2026-11-28_19-10-38_983514"),
    "go2": ("Go2", "2026-11-28_20-38-33_747123", "2026-11-28_21-00-27_219235"),
}
METRICS = ("Mean reward", "Metrics/linear_velocity_rmse", "Metrics/yaw_rate_rmse", "Metrics/failures",
           "Metrics/terrain_level")


def read_run(robot, terrain, stamp):
    name = f"{robot}_{terrain}"
    run = LOGS / "supermimic" / f"{robot}_supermimic" / f"{stamp}_{name}_baseline"
    summary = json.loads((run / "timing_summary.json").read_text(encoding="utf-8"))
    iterations = summary["run"]["final_iteration"]
    minutes = summary["session"]["entry_total"]["total_seconds"] / 60
    series = {key: [] for key in METRICS}
    with (LOGS / f"train_{name}.out").open(encoding="utf-8") as stream:
        for line in stream:
            key, _, value = line.strip().partition(":")
            if key in series:
                series[key].append(float(value))
    checkpoint = torch.load(run / f"model_{iterations}.pt", map_location="cpu", weights_only=False)
    levels = checkpoint[f"{robot}_task"]["curriculum"]["terrain"]["levels"]
    return iterations, minutes, series, torch.bincount(levels, minlength=6)


def plot(series, distribution):
    """重绘归档报告中的训练曲线、课程分布与逐级跟踪误差。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = ROOT / "docs/work/analysis/figures"
    figures.mkdir(parents=True, exist_ok=True)
    for terrain, keys in (("Flat", METRICS[:2]), ("Rough", (*METRICS[:2], METRICS[4]))):
        fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.8))
        for ax, key in zip(axes, keys, strict=True):
            for label, _, _ in RUNS.values():
                name = f"{label} {terrain}"
                values = series[name][key]
                smooth = [median(values[max(0, i - 25):i + 26]) for i in range(len(values))]
                ax.plot(range(0, len(values) * 10, 10), smooth, label=name)
            ax.set(xlabel="iteration", ylabel=key, title=f"{terrain}: {key.removeprefix('Metrics/')}")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(figures / f"{terrain.lower()}_curves.png", dpi=140)
        plt.close(fig)

    # 原始统计来自 docs/work/analysis/go2_vs_sdog_baseline.md 第 6 节。
    tracking = {"S-Dog": [0.0267, 0.0265, 0.0273, 0.0465, 0.0582, 0.0835],
                "Go2": [0.0296, 0.0303, 0.0347, 0.0490, 0.0751, 0.1046]}
    for name, data, ylabel, fmt in (("distribution", distribution, "environments (%)", "%.0f"),
                                    ("tracking", tracking, "planar velocity MSE", "%.3f")):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for offset, (label, values) in zip((-0.19, 0.19), data.items(), strict=True):
            bars = ax.bar([i + offset for i in range(6)], values, 0.38, label=label)
            ax.bar_label(bars, fmt=fmt, fontsize=7)
        ax.set(xlabel="terrain level", ylabel=ylabel, xticks=range(6))
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / f"level_{name}.png", dpi=140)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Summarize the four archived blind-policy baselines.")
    parser.add_argument("--plot", action="store_true", help="Rebuild the baseline report figures.")
    args = parser.parse_args()
    series, distribution, histograms = {}, {}, {}
    print("| run | iters | wall | reward(last100) | linRMSE | yawRMSE | failures/10 iters | terrain level |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for robot, (label, flat, rough) in RUNS.items():
        for terrain, stamp in (("flat", flat), ("rough", rough)):
            name = f"{label} {terrain.title()}"
            iterations, minutes, values, counts = read_run(robot, terrain, stamp)
            series[name] = values
            reward, linear, yaw, failures, levels = (values[key][-100:] for key in METRICS)
            level = f"{median(levels):.2f}" if terrain == "rough" else "—"
            print(f"| {name} | {iterations} | {minutes:.1f} min | {median(reward):.2f} | {median(linear):.4f} | "
                  f"{median(yaw):.4f} | {mean(failures):.2f} | {level} |")
            histograms[name] = counts
            if terrain == "rough":
                distribution[label] = (counts / counts.sum() * 100).tolist()
    for name, counts in histograms.items():
        print(f"{name} level histogram:", " ".join(f"L{i}:{count}" for i, count in enumerate(counts)))
    if args.plot:
        plot(series, distribution)


if __name__ == "__main__":
    main()
