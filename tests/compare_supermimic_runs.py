import glob
import json
import statistics

import torch

RUNS = [
    ("S-Dog Flat", "logs/train_sdog_flat.out", "sdog_flat_baseline"),
    ("Go2 Flat", "logs/train_go2_flat.out", "go2_flat_baseline"),
    ("S-Dog Rough", "logs/train_sdog_rough.out", "sdog_rough_baseline"),
    ("Go2 Rough", "logs/train_go2_rough.out", "go2_rough_baseline"),
]


def series(path, key):
    values = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        text = line.strip()
        if text.startswith(key):
            values.append(float(text.split(":")[1]))
    return values


def median_tail(values, k=100):
    return statistics.median(values[-k:]) if values else float("nan")


print("| run | iters | wall | reward(last100) | linRMSE | yawRMSE | failures/ep | terrain level |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
histograms = {}
for label, log, suffix in RUNS:
    try:
        reward = series(log, "Mean reward")
        linear = series(log, "Metrics/linear_velocity_rmse")
        yaw = series(log, "Metrics/yaw_rate_rmse")
        level = series(log, "Metrics/terrain_level")
        failures = series(log, "Metrics/failures")
    except FileNotFoundError:
        print(f"| {label} | missing | - | - | - | - | - | - |")
        continue
    if not reward:
        print(f"| {label} | waiting | - | - | - | - | - | - |")
        continue
    wall = None
    iters = None
    summaries = sorted(glob.glob(f"logs/supermimic/*/*_{suffix}/timing_summary.json"))
    if summaries:
        with open(summaries[-1], encoding="utf-8") as handle:
            summary = json.load(handle)
        iters = summary["run"]["final_iteration"]
        wall = summary["session"]["entry_total"]["total_seconds"]
    else:
        iters = sum(1 for _ in open(log, encoding="utf-8", errors="ignore") if "Iteration time" in _)
    checkpoints = sorted(glob.glob(f"logs/supermimic/*/*_{suffix}/model_*.pt"))
    if checkpoints:
        payload = torch.load(checkpoints[-1], map_location="cpu", weights_only=False)
        meta = payload.get("sdog_task") or payload["go2_task"]
        levels = meta["curriculum"]["terrain"]["levels"]
        uniq, counts = torch.unique(levels, return_counts=True)
        histograms[label] = " ".join(f"L{int(v)}:{int(c)}" for v, c in zip(uniq, counts))
    wall_text = f"{wall / 60:.1f} min" if wall else "running"
    print(f"| {label} | {iters} | {wall_text} | {median_tail(reward):.2f} | {median_tail(linear):.4f} | "
          f"{median_tail(yaw):.4f} | {statistics.mean(failures[-100:]):.2f} | {median_tail(level):.2f} |")

for label, histogram in histograms.items():
    print(f"{label} level histogram: {histogram}")
