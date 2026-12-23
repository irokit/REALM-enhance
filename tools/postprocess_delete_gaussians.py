"""Model-level connected-component cleanup that DELETES Gaussians.

This mirrors the GLSpaG viewer: for a selected instance the viewer builds the
3D mask ``prob[class] > threshold`` and drops the detached fragments with
``utils.component_prune.prune_mask_components``.  Here the same procedure is
applied to the whole model -- once per predicted class -- and the dropped
Gaussians are physically removed from the point cloud instead of being
neutralised.

The source model is never modified: a new directory is written with
``cfg_args``, ``classifier.pth`` and ``point_cloud/iteration_<it>/point_cloud.ply``,
so the viewer can load it with ``-m <output>/<method>``.

Usage::

    /data/conda_envs/gaussian_grouping/bin/python -u \\
        tools/postprocess_delete_gaussians.py \\
        --model output/lerf/figurines --output output/postprocess_delete/figurines_orig \\
        --methods scale adaptive bridge --radius 0.03 --keep-ratio 0.02
"""
import argparse
import json
import os
import shutil
import sys
from argparse import Namespace

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scene import GaussianModel  # noqa: E402
from utils.component_prune import (PRUNE_MODES, component_stats,  # noqa: E402
                                   prune_mask_components)


def _cfg_args(model_path):
    with open(os.path.join(model_path, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def _classifier(num_objects, num_classes, ckpt):
    clf = torch.nn.Conv2d(num_objects, num_classes, kernel_size=1)
    clf.load_state_dict(torch.load(ckpt, map_location="cpu"))
    clf.eval()
    return clf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--iteration", type=int, default=None)
    p.add_argument("--methods", nargs="+", default=list(PRUNE_MODES[1:]),
                   choices=list(PRUNE_MODES[1:]))
    p.add_argument("--radius", type=float, default=0.03)
    p.add_argument("--keep-ratio", type=float, default=0.02)
    p.add_argument("--threshold", type=float, default=0.5,
                   help="class confidence cut, same as the viewer's mask threshold")
    args = p.parse_args()

    from utils.system_utils import searchForMaxIteration
    iteration = args.iteration or searchForMaxIteration(
        os.path.join(args.model, "point_cloud"))
    cfg = _cfg_args(args.model)
    nc = int(getattr(cfg, "num_classes", 256))
    ckpt_dir = os.path.join(args.model, "point_cloud", f"iteration_{iteration}")
    src_ply = os.path.join(ckpt_dir, "point_cloud.ply")
    src_clf = os.path.join(ckpt_dir, "classifier.pth")

    g = GaussianModel(0)
    g.load_ply(src_ply)
    n = int(g.get_xyz.shape[0])
    print(f"loaded {n} Gaussians from {src_ply}", flush=True)

    clf = _classifier(g.num_objects, nc, src_clf)
    obj_dc = g._objects_dc.detach().cpu().permute(2, 0, 1)   # (16, N, 1)
    with torch.no_grad():
        logits = clf(obj_dc)[:, :, 0]                        # (C, N)
        prob = torch.softmax(logits, dim=0)
        pred = prob.argmax(0).numpy()
        conf = prob.max(0).values.numpy()
    del logits, prob
    xyz_np = g.get_xyz.detach().cpu().numpy()
    scaling = g.get_scaling.detach().cpu().numpy()

    # Per-class masks are disjoint (argmax), so a Gaussian is dropped iff its
    # own predicted class' pruning drops it -- exactly the viewer's rule.
    for method in args.methods:
        out_dir = os.path.join(args.output, method)
        out_ckpt = os.path.join(out_dir, "point_cloud", f"iteration_{iteration}")
        os.makedirs(out_ckpt, exist_ok=True)
        shutil.copy(os.path.join(args.model, "cfg_args"),
                    os.path.join(out_dir, "cfg_args"))
        shutil.copy(src_clf, os.path.join(out_ckpt, "classifier.pth"))

        drop = np.zeros(n, dtype=bool)
        stats = {"model": args.model, "base_iteration": iteration,
                 "method": method, "radius": args.radius,
                 "keep_ratio": args.keep_ratio, "threshold": args.threshold,
                 "classes": {}, "total_dropped": 0}
        for c in range(nc):
            mask = pred == c
            if not mask.any():
                continue
            keep_mask = mask & (conf > args.threshold)
            pruned = prune_mask_components(
                torch.from_numpy(keep_mask.astype(np.float32)), xyz_np, scaling,
                radius=args.radius, keep_ratio=args.keep_ratio, method=method)
            pruned = pruned.numpy()
            cls_drop = keep_mask & (pruned <= 0.5)
            drop |= cls_drop
            if int(mask.sum()):
                stats["classes"][str(c)] = {
                    "n": int(mask.sum()),
                    "n_over_threshold": int(keep_mask.sum()),
                    "dropped": int(cls_drop.sum()),
                    "before": component_stats(keep_mask.astype(np.float32),
                                              xyz_np, args.radius),
                }
            del pruned, cls_drop
        stats["total_dropped"] = int(drop.sum())
        stats["kept"] = int(n - drop.sum())

        keep = torch.from_numpy(~drop).to(g._xyz.device)
        with torch.no_grad():
            g._xyz = torch.nn.Parameter(g._xyz[keep].contiguous())
            g._features_dc = torch.nn.Parameter(g._features_dc[keep].contiguous())
            g._features_rest = torch.nn.Parameter(g._features_rest[keep].contiguous())
            g._opacity = torch.nn.Parameter(g._opacity[keep].contiguous())
            g._scaling = torch.nn.Parameter(g._scaling[keep].contiguous())
            g._rotation = torch.nn.Parameter(g._rotation[keep].contiguous())
            g._objects_dc = torch.nn.Parameter(g._objects_dc[keep].contiguous())
        g.save_ply(os.path.join(out_ckpt, "point_cloud.ply"))
        with open(os.path.join(out_dir, "cleanup_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        print(f"{method}: dropped {stats['total_dropped']} / {n} "
              f"({stats['total_dropped'] / n:.2%}), saved {out_dir}", flush=True)

        # restore the full cloud for the next method
        g.load_ply(src_ply)


if __name__ == "__main__":
    main()
