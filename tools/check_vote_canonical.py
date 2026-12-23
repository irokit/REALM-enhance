"""Compare multi-view vote quality with raw vs canonical 2D instance masks.

Builds a Scene twice from the same model with ``object_path`` pointing to the
original and canonical masks, recomputes ``compute_vote_labels`` and reports
vote coverage, confidence and the histogram of winning shares.
"""
import argparse
import json
import os
import shutil
import sys
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scene import GaussianModel, Scene  # noqa: E402
from utils.vote_labels import compute_vote_labels  # noqa: E402


def cfg_args(model):
    with open(os.path.join(model, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def vote_stats(model, cfg, object_path, iteration, device):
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
        vote_threshold=0.5, min_votes=3, device=device)
    s = {
        "object_path": object_path,
        "n_gaussians": int(g.get_xyz.shape[0]),
        "coverage": float((lab >= 0).float().mean()),
        "confidence_mean": float(conf.mean()),
        "confidence_median": float(torch.median(conf)),
        "share_above_0.8": float((conf >= 0.8).float().mean()),
        "share_between_0.5_0.8": float(((conf >= 0.5) & (conf < 0.8)).float().mean()),
        "share_below_0.5": float(((conf > 0) & (conf < 0.5)).float().mean()),
        "total_votes_mean": float(tot.float().mean()),
    }
    return s, lab, conf, scene, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="output/lerf/figurines_voteonly")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--raw", default="object_mask")
    ap.add_argument("--canonical", default="object_mask_canonical")
    ap.add_argument("--out", default="logs/3scene/vote_canonical_check.json")
    args = ap.parse_args()
    cfg = cfg_args(args.model)
    device = "cuda"
    raw, lab_r, conf_r, _, _ = vote_stats(
        args.model, cfg, args.raw, args.iteration, device)
    can, lab_c, conf_c, _, _ = vote_stats(
        args.model, cfg, args.canonical, args.iteration, device)
    # Agreement between the two label sets where both are valid.
    both = (lab_r >= 0) & (lab_c >= 0)
    agree = float((lab_r[both] == lab_c[both]).float().mean()) if bool(both.any()) else 0.0
    result = {"model": args.model, "iteration": args.iteration,
              "raw": raw, "canonical": can,
              "labels_both_valid": int(both.sum()),
              "label_agreement_given_both": agree,
              "gained_labels": int(((lab_r < 0) & (lab_c >= 0)).sum()),
              "lost_labels": int(((lab_r >= 0) & (lab_c < 0)).sum()),
              "changed_labels": int(((lab_r >= 0) & (lab_c >= 0) & (lab_r != lab_c)).sum())}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
