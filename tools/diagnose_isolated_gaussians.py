"""Trace the supervision origin of spatially isolated Gaussians.

For every Gaussian predicted as foreground but whose 10-NN majority label
differs from its own prediction (the ``isolated_fraction`` definition), this
tool records:

* number of training views that see it (frustum + front-most),
* per-instance vote counts (same depth-buffered multi-view voting as
  ``utils.vote_labels.compute_vote_labels``),
* an alpha-mass proxy (opacity * 2*pi*sqrt(det(Sigma_2D))) averaged over the
  views that see it,
* distance in 3D to the nearest high-confidence body point of its voted
  instance,
* Gaussian max scale and opacity.

Isolated Gaussians are then split into three groups:

1. ``multi_view_consistent`` - >=3 votes, winning share >= 0.8;
2. ``few_view``              - <=2 votes or winning share < 0.5;
3. ``inconsistent``          - >=3 votes but winning share in [0.5, 0.8).

Usage::

    /data/conda_envs/gaussian_grouping/bin/python -u \\
        tools/diagnose_isolated_gaussians.py \\
        --model output/lerf/figurines_voteonly --iteration 30000 \\
        --out logs/3scene/diagnose_isolated_figurines_voteonly.json
"""
import argparse
import json
import math
import os
import sys
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scene import GaussianModel, Scene  # noqa: E402
from utils.vote_labels import _project_chunk  # noqa: E402


def _cfg_args(model_path):
    with open(os.path.join(model_path, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def _dataset_params(model_path, cfg):
    return SimpleNamespace(
        sh_degree=0, source_path=cfg.source_path, model_path=model_path,
        images=getattr(cfg, "images", "images"), resolution=-1,
        white_background=getattr(cfg, "white_background", False),
        data_device="cuda", eval=True, n_views=getattr(cfg, "n_views", 100),
        random_init=False, train_split=True,
        object_path=getattr(cfg, "object_path", "object_mask"),
        num_classes=getattr(cfg, "num_classes", 256))


def quat_to_rot(q):
    q = q / q.norm(dim=1, keepdim=True).clamp(min=1e-12)
    w, x, y, z = q.unbind(1)
    r = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=1).reshape(-1, 3, 3)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--out", required=True)
    p.add_argument("--votes", type=int, default=3)
    p.add_argument("--share-high", type=float, default=0.8)
    p.add_argument("--body-conf", type=float, default=0.8)
    p.add_argument("--chunk", type=int, default=32768)
    p.add_argument("--front-tol", type=float, default=1.05)
    args = p.parse_args()

    cfg = _cfg_args(args.model)
    ds = _dataset_params(args.model, cfg)
    g = GaussianModel(ds.sh_degree)
    scene = Scene(ds, g, load_iteration=args.iteration, shuffle=False)
    nc = int(ds.num_classes)
    clf = torch.nn.Conv2d(g.num_objects, nc, kernel_size=1).cuda()
    clf.load_state_dict(torch.load(
        os.path.join(args.model, "point_cloud", f"iteration_{args.iteration}",
                     "classifier.pth"), map_location="cuda"))
    clf.eval()

    with torch.no_grad():
        logits = clf(g._objects_dc.permute(2, 0, 1))[:, :, 0]
        prob = torch.softmax(logits, 0)
        pred = prob.argmax(0)
        conf = prob.max(0).values

    xyz = g.get_xyz.detach()
    n = xyz.shape[0]
    print(f"gaussians: {n}", flush=True)

    # ---- 10-NN majority label -> isolated mask (same rule as eval_3scene) ----
    # CPU KD-tree keeps peak memory low; the GPU may already host other jobs.
    tree_xyz = cKDTree(xyz.cpu().numpy())
    _, knn_np = tree_xyz.query(xyz.cpu().numpy(), k=11)
    knn = torch.from_numpy(knn_np[:, 1:]).to(xyz.device)
    pred_np = pred.cpu()
    maj = torch.mode(pred_np[knn.cpu()], dim=1).values.to(xyz.device)
    del knn_np, knn
    iso = (pred > 0) & (maj != pred)
    ctrl = (pred > 0) & (maj == pred)
    iso_idx = torch.nonzero(iso).flatten()
    n_iso = iso_idx.numel()
    print(f"foreground isolated: {n_iso} ({n_iso / max(int((pred > 0).sum()), 1):.3%})",
          flush=True)

    # ---- multi-view votes for isolated points; depth buffer from ALL points ----
    cams = [c for c in scene.getTrainCameras() if getattr(c, "objects", None) is not None]
    dev = xyz.device
    n_iso_c = n_iso
    votes = torch.zeros((n_iso_c, nc), dtype=torch.long, device=dev)
    n_vis = torch.zeros(n_iso_c, dtype=torch.long, device=dev)
    alpha_mass = torch.zeros(n_iso_c, dtype=torch.float64, device=dev)
    bdist_sum = torch.zeros(n_iso_c, dtype=torch.float64, device=dev)
    bdist_cnt = torch.zeros(n_iso_c, dtype=torch.long, device=dev)
    near2_cnt = torch.zeros(n_iso_c, dtype=torch.long, device=dev)
    # Per-view sampled label (int16, -1 = did not vote in that view) for the
    # temporal-drift test: do votes from nearby views agree more than far ones?
    n_cams = len(cams)
    per_view = np.full((n_iso_c, n_cams), -1, dtype=np.int32)
    iso_xyz = xyz[iso_idx]
    iso_scale = g.get_scaling.detach()[iso_idx]
    iso_opac = g.get_opacity.detach()[iso_idx].squeeze(-1)
    iso_rot = quat_to_rot(g.get_rotation.detach()[iso_idx])
    rs = iso_rot * iso_scale.unsqueeze(1)          # (m,3,3) = R * diag(s)
    cov3d = rs @ rs.transpose(1, 2)                # (m,3,3)

    for vi, cam in enumerate(cams):
        lab_img = cam.objects.to(dev).long()
        if lab_img.ndim == 3:
            lab_img = lab_img[0]
        H, W = cam.image_height, cam.image_width
        npix = H * W
        # Distance (in pixels) from every pixel to the nearest instance boundary.
        b = torch.zeros((H, W), dtype=torch.bool, device=dev)
        b[1:, :] |= lab_img[1:, :] != lab_img[:-1, :]
        b[:-1, :] |= lab_img[1:, :] != lab_img[:-1, :]
        b[:, 1:] |= lab_img[:, 1:] != lab_img[:, :-1]
        b[:, :-1] |= lab_img[:, 1:] != lab_img[:, :-1]
        if bool(b.any()):
            byx = torch.nonzero(b)[:, [1, 0]].cpu().numpy()   # (y, x)
            btree = cKDTree(byx)
        else:
            btree = None
        # Pass 1: front-most depth over all Gaussians.
        depth_buf = torch.full((npix,), float("inf"), device=dev)
        for st in range(0, n, args.chunk):
            idx, px, py, dep = _project_chunk(xyz[st:st + args.chunk], cam)
            if idx.numel():
                depth_buf.scatter_reduce_(0, py * W + px, dep, reduce="amin",
                                          include_self=True)
        # Pass 2: isolated points only.
        for st in range(0, n_iso_c, args.chunk):
            en = min(st + args.chunk, n_iso_c)
            idx, px, py, dep = _project_chunk(iso_xyz[st:en], cam)
            if idx.numel() == 0:
                continue
            fidx = idx + st
            front = dep <= depth_buf[py * W + px] * args.front_tol + 1e-6
            if int(front.sum()) == 0:
                continue
            fidx = fidx[front]
            pxf, pyf = px[front], py[front]
            n_vis.index_put_((fidx,), torch.ones_like(fidx), accumulate=True)
            sampled = lab_img[pyf, pxf]
            ok = (sampled >= 0) & (sampled < nc)
            if int(ok.sum()):
                votes.index_put_((fidx[ok], sampled[ok]),
                                 torch.ones(int(ok.sum()), dtype=torch.long, device=dev),
                                 accumulate=True)
                sv = sampled[ok].cpu().numpy().astype(np.int64)
                per_view[fidx[ok].cpu().numpy(), vi] = np.where(sv < 32767, sv, -1)
            if btree is not None and fidx.numel():
                bd, _ = btree.query(torch.stack([pyf, pxf], 1).cpu().numpy(), k=1)
                bd = torch.from_numpy(bd).to(dev)
                bdist_sum.index_put_((fidx,), bd.double(), accumulate=True)
                bdist_cnt.index_put_((fidx,), torch.ones_like(fidx), accumulate=True)
                near2_cnt.index_put_((fidx[bd <= 2],),
                                     torch.ones(int((bd <= 2).sum()), dtype=torch.long, device=dev),
                                     accumulate=True)
            # Alpha-mass proxy for this view (points must be in front of camera).
            wvt = cam.world_view_transform.to(dev)
            pc = iso_xyz[fidx] @ wvt[:3, :3] + wvt[3, :3]
            okz = pc[:, 2] > 1e-4
            if int(okz.sum()):
                fi2, pc = fidx[okz], pc[okz]
                z = pc[:, 2]
                fx = W / (2 * math.tan(cam.FoVx / 2))
                fy = H / (2 * math.tan(cam.FoVy / 2))
                J = torch.zeros((fi2.numel(), 3, 3), device=dev)
                J[:, 0, 0] = fx / z
                J[:, 0, 2] = -fx * pc[:, 0] / z ** 2
                J[:, 1, 1] = fy / z
                J[:, 1, 2] = -fy * pc[:, 1] / z ** 2
                T = wvt[:3, :3].unsqueeze(0)
                cov_cam = T @ cov3d[fi2] @ T.transpose(1, 2)
                cov2d = J @ cov_cam @ J.transpose(1, 2)
                det = (cov2d[:, 0, 0] * cov2d[:, 1, 1]
                       - cov2d[:, 0, 1] * cov2d[:, 1, 0]).clamp(min=0)
                mass = iso_opac[fi2].double() * 2 * math.pi * det.sqrt()
                mass = torch.nan_to_num(mass, nan=0.0, posinf=0.0, neginf=0.0)
                alpha_mass.index_put_((fi2,), mass, accumulate=True)
        del depth_buf
    print("votes + alpha mass done", flush=True)

    win_val, win_lab = votes.max(dim=1)
    tot = votes.sum(dim=1)
    share = win_val.float() / tot.clamp(min=1).float()
    votes_sorted = votes.sort(dim=1, descending=True).values
    margin = (votes_sorted[:, 0] - votes_sorted[:, 1]).float() / tot.clamp(min=1).float()
    del votes_sorted
    mean_bdist = (bdist_sum / bdist_cnt.clamp(min=1).double()).float().cpu().numpy()
    near2_frac = (near2_cnt.double() / bdist_cnt.clamp(min=1).double()).cpu().numpy()
    margin_np = margin.cpu().numpy()
    pred_np_all = pred.cpu().numpy()
    agrees_pred = (win_lab.cpu().numpy() == pred_np_all[iso_idx.cpu().numpy()])

    # ---- 3D distance to the nearest confident body point of the voted class ----
    vlab_all = torch.full((n,), -1, dtype=torch.long, device=dev)
    # Recompute body points from a full vote pass is expensive; reuse the
    # model's own high-confidence predictions as the body reference instead.
    body_pred = (pred > 0) & (conf >= args.body_conf) & ~iso
    dist = torch.full((n_iso_c,), float("nan"), device=dev)
    for c in torch.unique(win_lab[tot > 0]).tolist():
        sel = (win_lab == c) & (tot > 0)
        ref = body_pred & (pred == c)
        if int(ref.sum()) < 4 or not bool(sel.any()):
            continue
        tree = cKDTree(xyz[ref].cpu().numpy())
        d, _ = tree.query(iso_xyz[sel].cpu().numpy(), k=1)
        dist[sel] = torch.from_numpy(d).float().to(dev)

    # ---- categorise ----
    cat = np.full(n_iso, "diffuse", dtype=object)
    tot_np, share_np = tot.cpu().numpy(), share.cpu().numpy()
    cat[(tot_np >= args.votes) & (share_np >= args.share_high)] = "multi_view_consistent"
    cat[(tot_np >= args.votes) & (share_np >= 0.5) & (share_np < args.share_high)] = "inconsistent"
    bg_share = (votes[:, 0].float() / tot.clamp(min=1).float()).cpu().numpy()
    bg_win = (win_lab == 0).cpu().numpy()

    # ---- temporal-drift test ----
    # Same Gaussian, votes from views within 10 frames vs views >=100 frames
    # apart: if DEVA instance ids drift over time, near pairs agree more.
    vv = np.arange(n_cams)
    near_pairs = (np.abs(vv[:, None] - vv[None, :]) <= 10)
    far_pairs = (np.abs(vv[:, None] - vv[None, :]) >= 100)
    np.fill_diagonal(near_pairs, False)
    np.fill_diagonal(far_pairs, False)

    def _pair_agree(mask_rows, pairs):
        rows = np.nonzero(mask_rows)[0]
        if rows.size == 0:
            return float("nan")
        pv = per_view[rows]
        agree = tot_cnt = 0
        for a, b in zip(*np.nonzero(np.triu(pairs))):
            va, vb = pv[:, a], pv[:, b]
            both = (va >= 0) & (vb >= 0)
            agree += int((va[both] == vb[both]).sum())
            tot_cnt += int(both.sum())
        return agree / tot_cnt if tot_cnt else float("nan")

    drift = {"near_agree": {}, "far_agree": {}}
    for name in ("multi_view_consistent", "inconsistent", "diffuse"):
        m = cat == name
        drift["near_agree"][name] = _pair_agree(m, near_pairs)
        drift["far_agree"][name] = _pair_agree(m, far_pairs)

    # control distribution (all non-isolated foreground points) for reference
    def _q(x, qs=(0.5, 0.9)):
        x = x[~torch.isnan(x)]
        if x.numel() == 0:
            return {str(q): None for q in qs}
        return {str(q): float(torch.quantile(x, q)) for q in qs}

    summary = {"model": args.model, "iteration": args.iteration,
               "n_gaussians": int(n), "n_isolated": int(n_iso),
               "n_control": int(ctrl.sum()),
               "isolated_fraction": float(n_iso / max(int((pred > 0).sum()), 1)),
               "categories": {}, "notes": {
                   "alpha_mass": "opacity * 2*pi*sqrt(det(Sigma_2D)) summed over views",
                   "distance": "3D NN distance to confident body points of the voted class",
                   "body_reference": "pred==class & conf>=body_conf & not isolated"}}
    for name in ("multi_view_consistent", "inconsistent", "diffuse"):
        m = cat == name
        if not m.any():
            summary["categories"][name] = {"count": 0}
            continue
        sub_dist = dist[m]
        summary["categories"][name] = {
            "count": int(m.sum()),
            "fraction_of_isolated": float(m.mean()),
            "median_visible_views": float(np.median(n_vis.cpu().numpy()[m])),
            "median_label_votes": float(np.median(tot_np[m])),
            "median_winning_share": float(np.median(share_np[m])),
            "background_vote_share": float(np.median(bg_share[m])),
            "background_is_winner_fraction": float(bg_win[m].mean()),
            "median_vote_margin": float(np.nanmedian(margin_np[m])),
            "median_px_to_mask_boundary": float(np.nanmedian(mean_bdist[m])),
            "fraction_votes_within_2px_of_boundary": float(np.nanmean(near2_frac[m])),
            "winning_instance_equals_prediction": float(agrees_pred[m].mean()),
            "median_alpha_mass_per_view": float(
                np.median((alpha_mass / n_vis.clamp(min=1)).cpu().numpy()[m])),
            "median_max_scale": float(np.median(iso_scale.max(1).values.cpu().numpy()[m])),
            "median_opacity": float(np.median(iso_opac.cpu().numpy()[m])),
            "distance_to_body": _q(sub_dist),
            "far_from_body_fraction": float(
                torch.nan_to_num(sub_dist, nan=1e9).gt(0.1).float().mean()),
            "top_instances": {},
        }
        labs, counts = np.unique(win_lab.cpu().numpy()[m], return_counts=True)
        order = counts.argsort()[::-1][:8]
        summary["categories"][name]["top_instances"] = {
            int(labs[i]): int(counts[i]) for i in order if labs[i] > 0}

    all_scales = iso_scale.max(1).values.cpu().numpy()
    summary["temporal_drift"] = drift
    summary["scale_anomaly"] = {
        "median_all_isolated": float(np.median(all_scales)),
        "p99_all_isolated": float(np.quantile(all_scales, 0.99)),
        "fraction_above_p99": float((all_scales >= np.quantile(all_scales, 0.99)).mean()),
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2)[:6000], flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
