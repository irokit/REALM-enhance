"""Model-level connected-component cleanup of the 3D identity field.

The three modes (``scale``/``adaptive``/``bridge``) are shared with the GLSpaG
viewer via ``utils/component_prune.py``.  For every predicted class we keep
only the dominant connected component(s) and neutralise detached fragments
by replacing their identity feature with the class-prototype direction that
minimises the fragment's logit (usually background).  This leaves RGB/geometry
untouched and only edits the classification field.

Usage::

    /data/conda_envs/gaussian_grouping/bin/python -u \\
        tools/postprocess_identity_field.py \\
        --model output/lerf/figurines --output output/postprocess/figurines_orig \\
        --methods scale adaptive bridge --radius 0.03 --keep-ratio 0.05
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
from argparse import Namespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scene import GaussianModel, Scene  # noqa: E402
from utils.component_prune import (PRUNE_MODES, component_stats,  # noqa: E402
                                   prune_mask_components)
from types import SimpleNamespace  # noqa: E402


def _cfg_args(model_path):
    with open(os.path.join(model_path, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def dataset_params(model_path, cfg):
    return SimpleNamespace(
        sh_degree=0, source_path=cfg.source_path, model_path=model_path,
        images=getattr(cfg, "images", "images"), resolution=-1,
        white_background=getattr(cfg, "white_background", False),
        data_device="cuda", eval=True, n_views=getattr(cfg, "n_views", 100),
        random_init=False, train_split=True,
        object_path=getattr(cfg, "object_path", "object_mask"),
        num_classes=getattr(cfg, "num_classes", 256))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--iteration", type=int, default=None)
    p.add_argument("--methods", nargs="+", default=list(PRUNE_MODES[1:]),
                   choices=list(PRUNE_MODES[1:]))
    p.add_argument("--radius", type=float, default=0.03)
    p.add_argument("--keep-ratio", type=float, default=0.05)
    p.add_argument("--neutralize", choices=("zero", "prototype"), default="prototype")
    args = p.parse_args()

    from utils.system_utils import searchForMaxIteration
    iteration = args.iteration or searchForMaxIteration(os.path.join(args.model, "point_cloud"))
    cfg = _cfg_args(args.model)
    ds = dataset_params(args.model, cfg)
    g = GaussianModel(ds.sh_degree)
    scene = Scene(ds, g, load_iteration=iteration, shuffle=False)
    nc = int(ds.num_classes)

    clf = torch.nn.Conv2d(g.num_objects, nc, kernel_size=1).cuda()
    clf.load_state_dict(torch.load(
        os.path.join(args.model, "point_cloud", f"iteration_{iteration}", "classifier.pth"),
        map_location="cuda"))
    clf.eval()
    xyz = g.get_xyz.detach()
    scaling = g.get_scaling.detach().cpu().numpy()
    xyz_np = xyz.cpu().numpy()
    with torch.no_grad():
        logits = clf(g._objects_dc.permute(2, 0, 1))[:, :, 0]
        prob = torch.softmax(logits, dim=0)
        pred = prob.argmax(0)
        conf = prob.max(0).values

    weights = clf.weight.detach().squeeze(-1).squeeze(-1)  # (C, 16)
    biases = clf.bias.detach()
    if args.neutralize == "zero":
        target_vectors = torch.zeros_like(weights[0])[None].expand(nc, -1)
        target_biases = torch.zeros_like(biases[:1]).expand(nc)
    else:
        target_vectors = weights
        target_biases = biases
    for method in args.methods:
        out_dir = os.path.join(args.output, method)
        ckpt_dir = os.path.join(out_dir, "point_cloud", f"iteration_{iteration}")
        os.makedirs(ckpt_dir, exist_ok=True)
        shutil.copy(os.path.join(args.model, "cfg_args"), os.path.join(out_dir, "cfg_args"))

        obj_new = g._objects_dc.detach().clone()
        stats = {"model": args.model, "base_iteration": iteration, "method": method,
                 "radius": args.radius, "keep_ratio": args.keep_ratio,
                 "neutralize": args.neutralize, "classes": {},
                 "total_dropped": 0}
        for c in range(nc):
            mask = (pred == c)
            if not bool(mask.any()):
                stats["classes"][str(c)] = {"n": 0}
                continue
            pruned = prune_mask_components(mask.float(), xyz_np, scaling,
                                           radius=args.radius,
                                           keep_ratio=args.keep_ratio,
                                           method=method)
            drop = mask & (pruned <= 0.5)
            n_drop = int(drop.sum())
            if n_drop:
                # Choose the class whose prototype minimises the dropped
                # points' current logit; for most fragments this is bg (0).
                with torch.no_grad():
                    scores = weights @ g._objects_dc.detach()[drop].reshape(-1, 16).t() + biases[:, None]
                    tgt = scores.mean(dim=1).argmin().item()
                    if args.neutralize == "zero":
                        obj_new[drop] = 0.0
                    else:
                        obj_new[drop] = weights[tgt].view(1, 1, 16)
            before = component_stats(mask.float(), xyz_np, args.radius)
            after = component_stats(pruned, xyz_np, args.radius)
            stats["classes"][str(c)] = {
                "n": int(mask.sum()), "dropped": n_drop,
                "target_class": int(tgt) if n_drop else None,
                "before": before, "after": after,
            }
            stats["total_dropped"] += n_drop

        with torch.no_grad():
            g._objects_dc.copy_(obj_new)
        g.save_ply(os.path.join(ckpt_dir, "point_cloud.ply"))
        torch.save(clf.state_dict(), os.path.join(ckpt_dir, "classifier.pth"))
        with open(os.path.join(out_dir, "cleanup_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        print(f"{method}: dropped {stats['total_dropped']} Gaussians, saved {out_dir}", flush=True)
        # Restore original identity features for the next method.
        g.load_ply(os.path.join(args.model, "point_cloud", f"iteration_{iteration}", "point_cloud.ply"))


if __name__ == "__main__":
    main()
