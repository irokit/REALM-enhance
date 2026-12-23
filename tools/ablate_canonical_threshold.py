"""Ablate the IoU threshold used by 2D mask canonicalisation.

For each threshold this script writes masks to a temporary directory, computes
cross-frame ID stability, and evaluates multi-view vote quality against the
same 3D Gaussian model.  It avoids retraining: vote confidence/coverage are the
cheap proxy for how much ID drift was removed.

Usage::

    CUDA_VISIBLE_DEVICES=1 /data/conda_envs/gaussian_grouping/bin/python -u \
        tools/ablate_canonical_threshold.py \
        --model output/lerf/figurines_voteonly \
        --thresholds 0.1 0.2 0.3 0.4 \
        --out logs/3scene/canonical_threshold_ablation.json
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scene import GaussianModel, Scene  # noqa: E402
from utils.vote_labels import compute_vote_labels  # noqa: E402

PY = sys.executable


def adjacent_agreement(folder):
    fs = sorted(f for f in os.listdir(folder) if f.lower().endswith(".png"))
    prev = None
    vals = []
    for f in fs:
        m = np.array(Image.open(os.path.join(folder, f)))
        if m.ndim == 3:
            m = m[..., 0]
        if prev is not None:
            both = (m > 0) & (prev > 0)
            vals.append(float((m[both] == prev[both]).mean()) if both.any() else np.nan)
        prev = m
    vals = np.array(vals)
    return {"median": float(np.nanmedian(vals)), "mean": float(np.nanmean(vals)),
            "frames_below_0.9": int((vals < 0.9).sum()), "frames": len(vals)}


def vote_quality(model, cfg, object_path, iteration):
    ds = SimpleNamespace(
        sh_degree=0, source_path=cfg.source_path, model_path=model,
        images=getattr(cfg, "images", "images"), resolution=-1,
        white_background=getattr(cfg, "white_background", False),
        data_device="cuda", eval=True, n_views=getattr(cfg, "n_views", 100),
        random_init=False, train_split=True, object_path=object_path,
        num_classes=getattr(cfg, "num_classes", 256))
    g = GaussianModel(ds.sh_degree)
    scene = Scene(ds, g, load_iteration=iteration, shuffle=False)
    lab, conf, tot = compute_vote_labels(
        g.get_xyz.detach(), scene.getTrainCameras(), ds.num_classes,
        vote_threshold=0.5, min_votes=3, device="cuda")
    return {
        "coverage": float((lab >= 0).float().mean()),
        "confidence_mean": float(conf.mean()),
        "confidence_median": float(torch.median(conf)),
        "share_above_0.8": float((conf >= 0.8).float().mean()),
        "share_below_0.5": float(((conf > 0) & (conf < 0.5)).float().mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="output/lerf/figurines_voteonly")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--input", default="data/lerf/figurines/object_mask")
    ap.add_argument("--workspace", default="data/lerf/figurines/_canon_ablation")
    ap.add_argument("--thresholds", nargs="+", type=float,
                    default=[0.1, 0.2, 0.3, 0.4])
    ap.add_argument("--out", default="logs/3scene/canonical_threshold_ablation.json")
    args = ap.parse_args()

    with open(os.path.join(args.model, "cfg_args")) as f:
        cfg = eval(f.read(), {"Namespace": Namespace})
    os.makedirs(args.workspace, exist_ok=True)
    results = {}

    # raw baseline
    raw_vote = vote_quality(args.model, cfg, "object_mask", args.iteration)
    results["raw"] = {"agreement": adjacent_agreement(args.input), "vote": raw_vote}
    print("raw", json.dumps(results["raw"]), flush=True)

    for tau in args.thresholds:
        out = os.path.join(args.workspace, f"tau_{tau:g}")
        if not os.path.isdir(out):
            subprocess.run([
                PY, os.path.join(REPO, "tools", "reassociate_2d_masks.py"),
                "--input", args.input, "--output", out,
                "--iou-threshold", str(tau)], check=True,
                stdout=subprocess.DEVNULL)
        # `object_path` is resolved relative to cfg.source_path when relative.
        rel = os.path.relpath(out, cfg.source_path)
        v = vote_quality(args.model, cfg, rel, args.iteration)
        results[f"tau_{tau:g}"] = {"agreement": adjacent_agreement(out), "vote": v}
        print(f"tau={tau:g}", json.dumps(results[f"tau_{tau:g}"]), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
