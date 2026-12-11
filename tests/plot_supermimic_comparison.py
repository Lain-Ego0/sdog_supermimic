import glob
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

RUNS = {
    "S-Dog Flat": ("logs/train_sdog_flat.out", "sdog_flat_baseline", "tab:blue"),
    "Go2 Flat": ("logs/train_go2_flat.out", "go2_flat_baseline", "tab:orange"),
    "S-Dog Rough": ("logs/train_sdog_rough.out", "sdog_rough_baseline", "tab:blue"),
    "Go2 Rough": ("logs/train_go2_rough.out", "go2_rough_baseline", "tab:orange"),
}


def series(path, key):
    return [float(line.split(":")[1]) for line in open(path, encoding="utf-8", errors="ignore")
            if line.strip().startswith(key)]


def smooth(values, window=51):
    out = []
    half = window // 2
    for i in range(len(values)):
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        out.append(statistics.median(values[lo:hi]))
    return out


def iterations(count):
    return [i * 10 for i in range(count)]


fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for label in ("S-Dog Flat", "Go2 Flat"):
    log, _, color = RUNS[label]
    reward = series(log, "Mean reward")
    linear = series(log, "Metrics/linear_velocity_rmse")
    axes[0].plot(iterations(len(reward)), smooth(reward), color=color, label=label)
    axes[1].plot(iterations(len(linear)), smooth(linear), color=color, label=label)
axes[0].set(xlabel="iteration", ylabel="mean reward (median-smoothed)", title="Flat: reward")
axes[1].set(xlabel="iteration", ylabel="linear velocity RMSE (median-smoothed)", title="Flat: tracking error")
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig("docs/work/analysis/figures/flat_curves.png", dpi=140)

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for label in ("S-Dog Rough", "Go2 Rough"):
    log, _, color = RUNS[label]
    reward = series(log, "Mean reward")
    linear = series(log, "Metrics/linear_velocity_rmse")
    level = series(log, "Metrics/terrain_level")
    axes[0].plot(iterations(len(reward)), smooth(reward), color=color, label=label)
    axes[1].plot(iterations(len(linear)), smooth(linear), color=color, label=label)
    axes[2].plot(iterations(len(level)), smooth(level), color=color, label=label)
axes[0].set(xlabel="iteration", ylabel="mean reward", title="Rough: reward")
axes[1].set(xlabel="iteration", ylabel="linear velocity RMSE", title="Rough: tracking error")
axes[2].set(xlabel="iteration", ylabel="mean terrain level", title="Rough: curriculum level")
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig("docs/work/analysis/figures/rough_curves.png", dpi=140)

hist = {}
for label in ("S-Dog Rough", "Go2 Rough"):
    ckpt = sorted(glob.glob(f"logs/supermimic/*/*_{RUNS[label][1]}/model_*.pt"))[-1]
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    meta = payload.get("sdog_task") or payload["go2_task"]
    levels = meta["curriculum"]["terrain"]["levels"]
    counts = torch.bincount(levels, minlength=6).float()
    hist[label] = (counts / counts.sum() * 100).tolist()

fig, ax = plt.subplots(figsize=(7, 3.6))
width = 0.38
positions = list(range(6))
for offset, (label, values) in zip((-width / 2, width / 2), hist.items()):
    bars = ax.bar([p + offset for p in positions], values, width, label=label)
    ax.bar_label(bars, fmt="%.0f", fontsize=7)
ax.set(xlabel="terrain level", ylabel="environments (%)", title="Curriculum level distribution at 20k iterations")
ax.set_xticks(positions)
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("docs/work/analysis/figures/level_distribution.png", dpi=140)

eval_mse = {"S-Dog": [0.0267, 0.0265, 0.0273, 0.0465, 0.0582, 0.0835],
            "Go2": [0.0296, 0.0303, 0.0347, 0.0490, 0.0751, 0.1046]}
fig, ax = plt.subplots(figsize=(7, 3.6))
for offset, (label, values) in zip((-width / 2, width / 2), eval_mse.items()):
    bars = ax.bar([p + offset for p in positions], values, width, label=label)
    ax.bar_label(bars, fmt="%.3f", fontsize=6.5)
ax.set(xlabel="terrain level", ylabel="planar velocity MSE", title="Per-level evaluation (64 envs x 1000 steps)")
ax.set_xticks(positions)
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("docs/work/analysis/figures/level_tracking.png", dpi=140)
print("figures written")
