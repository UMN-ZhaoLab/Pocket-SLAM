#!/usr/bin/env python3
"""Collect the results of the authors' pipeline from one work copy of the code (CPU only).

ATE (mean) is the number the authors print; ATE (RMSE), the definition of the paper, is computed
here from the same two trajectories. usage: python3 measure.py <work copy> [baseline|pocket ...]
"""
import json
import pathlib
import re
import sys

import numpy as np


def chain_truth(chunks):
    """Join the ground truth of the chunks as pose_graph_part_optim.py does."""
    poses = []
    for chunk in chunks:
        part = np.load(chunk / "params.npz", allow_pickle=True)["gt_w2c_all_frames"]
        poses += list(part) if not poses else [p @ poses[-1] for p in part[1:]]
    return np.array([np.linalg.inv(p)[:3, 3] for p in poses])


def errors(truth, estimate):
    """Position errors after a rigid alignment (Horn)."""
    a, b = truth - truth.mean(0), estimate - estimate.mean(0)
    u, _, vt = np.linalg.svd(b.T @ a)
    flip = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    return np.linalg.norm(a - b @ (u @ flip @ vt), axis=1)


def measure(root, method):
    """Return the numbers of one method."""
    work = root / f"euroc_lsg_v2_{method}"
    chunks = sorted((p.parent for p in work.glob("*/params.npz")
                     if "loop" not in p.parent.name and p.parent.name != "RenderingResult"),
                    key=lambda p: int(p.name.split("_")[-3]))
    out = {"chunks": len(chunks)}
    counts = [np.load(c / "params.npz", allow_pickle=True)["means3D"].shape[0] for c in chunks]
    out["gaussians_total"], out["gaussians_max_chunk"] = int(sum(counts)), int(max(counts))
    summary = work / "PoseGraphResult/ate_summary.txt"
    if summary.exists():
        values = dict(line.split("=") for line in summary.read_text().split())
        out["ate_mean_cm"] = 100 * float(values["loop_align_ate_m"])
        out["odometry_ate_mean_cm"] = 100 * float(values["odo_align_ate_m"])
        last = max(work.glob("PoseGraphResult/csvs/*unoptimized_*.csv"),
                   key=lambda p: (p.stat().st_mtime, p.name))
        truth = chain_truth(chunks)
        track = np.loadtxt(last, delimiter=",")[:, [3, 7, 11]][:len(truth) - 1]
        error = errors(truth, np.vstack([np.zeros(3), track]))
        out["ate_mean_check_cm"] = round(100 * error.mean(), 3)
        out["ate_rmse_cm"] = round(100 * float(np.sqrt((error ** 2).mean())), 3)
        out["frames"] = len(truth)
        loops = np.load(next(work.glob("*_loops")) / "found_loops.npy")
        out["loops"] = len(loops)
    for key, name in (("psnr", "psnr"), ("ms_ssim", "ms_ssim"), ("lpips", "lpips")):
        path = work / f"RenderingResult/after_opt_{name}.txt"
        if path.exists():
            out[key] = round(float(np.loadtxt(path).mean()), 4)
    lines = [json.loads(t) for t in (root / f"results/memory_{method}.jsonl").read_text().split("\n")
             if t]
    for short in ("splatam", "loop_closure", "pose_graph_part_optim"):
        runs = [r for r in lines if pathlib.Path(r["script"]).stem == short and r["status"] == "ok"]
        if runs:
            out[f"{short}_peak_allocated_gb"] = max(r["peak_allocated_gb"] for r in runs)
            out[f"{short}_peak_reserved_gb"] = max(r["peak_reserved_gb"] for r in runs)
            out[f"{short}_seconds"] = round(sum(r["seconds"] for r in runs))
    times = []
    for log in (root / "results/logs").glob(f"{method}_splatam_*.log"):
        text = log.read_text(encoding="utf-8", errors="replace")
        found = re.findall(r"Average (?:Tracking|Mapping)/Frame Time: ([\d.]+) s", text)
        if len(found) == 2:
            times.append(sum(map(float, found)))
    if times:
        out["fps"] = round(1 / float(np.mean(times)), 3)
    return out


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    print(json.dumps({m: measure(folder, m) for m in sys.argv[2:] or ("baseline", "pocket")},
                     indent=1))
