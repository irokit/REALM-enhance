"""Validate 3D re-association of 2D instance ids for the vote labels.

Records, for every isolated Gaussian and every training view where it casts a
front-most vote, the tuple ``(gaussian_id, view, pixel, deva_label)``.  Two
pixels of different views that see the SAME Gaussian are assumed to lie on the
same 3D surface, so they are linked in a graph.  Connected components of that
graph are then relabelled with their dominant original DEVA label, and the
per-Gaussian vote share is recomputed.  If temporal id drift is the main cause
of the diffuse isolated points, relabelling should merge their scattered votes
into a clear winner.

Usage::

    /data/conda_envs/gaussian_grouping/bin/python -u \\
        tools/reassociate_votes.py --model output/lerf/figurines_voteonly \\
        --out logs/3scene/reassociate_figurines_voteonly.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from diagnose_isolated_gaussians import (  # noqa: E402
    _cfg_args, _dataset_params, quat_to_rot)
from scene import GaussianModel, Scene  # noqa: E402
from utils.vote_labels import _project_chunk  # noqa: E402

PIX_MAX = 2_000_000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--out", required=True)
    p.add_argument("--min-shared", type=int, default=2,
                   help="min Gaussians shared by two segments to link them")
    p.add_argument("--link-all-front", action="store_true", default=True,
                   help="also let every other front-most Gaussian at an "
                        "interesting pixel link that segment (default on)")
    p.add_argument("--no-link-all-front", dest="link_all_front",
                   action="store_false")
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
        prob = torch.softmax(clf(g._objects_dc.permute(2, 0, 1))[:, :, 0], 0)
        pred = prob.argmax(0)

    xyz = g.get_xyz.detach()
    n = xyz.shape[0]
    dev = xyz.device
    _, knn = cKDTree(xyz.cpu().numpy()).query(xyz.cpu().numpy(), k=11)
    maj = torch.mode(pred.cpu()[torch.from_numpy(knn[:, 1:])], dim=1).values.to(dev)
    iso_idx = torch.nonzero((pred > 0) & (maj != pred)).flatten()
    m = iso_idx.numel()
    iso_xyz = xyz[iso_idx]
    print(f"isolated: {m}", flush=True)

    cams = [c for c in scene.getTrainCameras() if getattr(c, "objects", None) is not None]
    rec_g, rec_v, rec_px, rec_lab = [], [], [], []
    link_g, link_v, link_px = [], [], []
    for vi, cam in enumerate(cams):
        lab_img = cam.objects.to(dev).long()
        if lab_img.ndim == 3:
            lab_img = lab_img[0]
        H, W = cam.image_height, cam.image_width
        depth_buf = torch.full((H * W,), float("inf"), device=dev)
        for st in range(0, n, args.chunk):
            idx, px, py, dep = _project_chunk(xyz[st:st + args.chunk], cam)
            if idx.numel():
                depth_buf.scatter_reduce_(0, py * W + px, dep, reduce="amin",
                                          include_self=True)
        # Isolated votes in this view.
        for st in range(0, m, args.chunk):
            en = min(st + args.chunk, m)
            idx, px, py, dep = _project_chunk(iso_xyz[st:en], cam)
            if idx.numel() == 0:
                continue
            front = dep <= depth_buf[py * W + px] * args.front_tol + 1e-6
            if int(front.sum()) == 0:
                continue
            fidx = (idx + st)[front]
            pxf, pyf = px[front], py[front]
            lab = lab_img[pyf, pxf]
            ok = (lab >= 0) & (lab < nc)
            if int(ok.sum()):
                rec_g.append(fidx[ok].cpu().numpy())
                rec_v.append(np.full(int(ok.sum()), vi, dtype=np.int32))
                rec_px.append((pyf[ok] * W + pxf[ok]).cpu().numpy())
                rec_lab.append(lab[ok].cpu().numpy())
            if args.link_all_front:
                # Every front-most Gaussian at an interesting pixel links to
                # that pixel's 3D surface (richer than isolated points alone).
                interesting = torch.zeros(H * W, dtype=torch.bool, device=dev)
                interesting[(pyf * W + pxf)[ok]] = True
                for st2 in range(0, n, args.chunk):
                    idx2, px2, py2, dep2 = _project_chunk(xyz[st2:st2 + args.chunk], cam)
                    if idx2.numel() == 0:
                        continue
                    p2 = py2 * W + px2
                    fr2 = dep2 <= depth_buf[p2] * args.front_tol + 1e-6
                    hit = fr2 & interesting[p2]
                    if int(hit.sum()) == 0:
                        continue
                    link_g.append((idx2[hit] + st2).cpu().numpy())
                    link_v.append(np.full(int(hit.sum()), vi, dtype=np.int32))
                    link_px.append(p2[hit].cpu().numpy())
                del interesting
        del depth_buf
        print(f"view {vi + 1}/{len(cams)}", flush=True)

    gid = np.concatenate(rec_g)
    view = np.concatenate(rec_v).astype(np.int64)
    pix = np.concatenate(rec_px).astype(np.int64)
    lab = np.concatenate(rec_lab).astype(np.int64)
    del rec_g, rec_v, rec_px, rec_lab
    print(f"vote records: {gid.size}", flush=True)

    # Segments = (view, pixel) pairs, each with its DEVA label.
    seg_key = view * PIX_MAX + pix
    uniq, seg_of_rec = np.unique(seg_key, return_inverse=True)
    seg_lab = np.zeros(uniq.size, dtype=np.int64)
    seg_lab[seg_of_rec] = lab
    print(f"segments: {uniq.size}", flush=True)

    # Optional: link segments that share front-most Gaussians (all front
    # Gaussians at interesting pixels, not only the isolated ones).
    if args.link_all_front and link_g:
        lg = np.concatenate(link_g)
        lk = (np.concatenate(link_v).astype(np.int64) * PIX_MAX
              + np.concatenate(link_px).astype(np.int64))
        # Map link segments into the SAME index space as ``uniq``.
        pos = np.searchsorted(uniq, lk)
        posc = np.clip(pos, 0, uniq.size - 1)
        valid = uniq[posc] == lk
        lg, lseg = lg[valid], posc[valid]
        order = np.argsort(lg, kind="stable")
        g_sorted, seg_sorted = lg[order], lseg[order]
        same = g_sorted[1:] == g_sorted[:-1]
        a, b = seg_sorted[:-1][same], seg_sorted[1:][same]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        pair = lo.astype(np.int64) * uniq.size + hi
        pu, cnt = np.unique(pair, return_counts=True)   # shared front-most Gaussians
        pu = pu[cnt >= args.min_shared]
        del lg, lk, lseg, order, g_sorted, seg_sorted, same, a, b, lo, hi, pair, cnt
    else:
        # Fallback: link segments sharing the isolated Gaussians only.
        order = np.argsort(gid, kind="stable")
        g_sorted, seg_sorted = gid[order], seg_of_rec[order]
        same = g_sorted[1:] == g_sorted[:-1]
        a, b = seg_sorted[:-1][same], seg_sorted[1:][same]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        pair = lo.astype(np.int64) * uniq.size + hi
        pu, cnt = np.unique(pair, return_counts=True)
        pu = pu[cnt >= args.min_shared]
    e_lo, e_hi = pu // uniq.size, pu % uniq.size
    graph = coo_matrix((np.ones(e_lo.size, dtype=np.int8), (e_lo, e_hi)),
                       shape=(uniq.size, uniq.size)).tocsr()
    ncomp, comp = connected_components(graph, directed=False)
    print(f"components: {ncomp}", flush=True)

    # Dominant original DEVA label per component (vectorised).
    order_lab = np.lexsort((seg_lab, comp))
    c_sorted, l_sorted = comp[order_lab], seg_lab[order_lab]
    boundaries = np.flatnonzero(np.diff(c_sorted)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [c_sorted.size]))
    comp_lab = np.zeros(ncomp, dtype=np.int64)
    for s, e in zip(starts, ends):
        vals, counts = np.unique(l_sorted[s:e], return_counts=True)
        comp_lab[c_sorted[s]] = vals[counts.argmax()]
    relab_rec = comp_lab[comp[seg_of_rec]]
    n_lab_per_comp = np.zeros(ncomp, dtype=np.int64)
    pair_lab = np.unique(np.stack([comp, seg_lab], 1), axis=0)
    np.add.at(n_lab_per_comp, pair_lab[:, 0], 1)
    comp_has_multi = n_lab_per_comp > 1
    comp_size = np.bincount(comp, minlength=ncomp)
    # Sanity: a single connected surface should not span many unrelated
    # instances; report the largest component's label count and size.
    big = int(comp_size.argmax())
    biggest = {"component_size": int(comp_size[big]),
               "distinct_deva_labels": int(n_lab_per_comp[big]),
               "dominant_label": int(comp_lab[big])}

    # Per-Gaussian vote shares before / after relabelling.
    def _share(labels):
        votes = np.zeros((m, nc), dtype=np.int64)
        np.add.at(votes, (gid, labels), 1)
        tot = votes.sum(1)
        win = votes.max(1)
        return win / np.maximum(tot, 1), votes.argmax(1), tot, votes

    sh0, win0, tot, votes0 = _share(lab)
    sh1, win1, _, votes1 = _share(relab_rec)

    def _cat(sh):
        c = np.full(m, "diffuse", dtype=object)
        c[(tot >= 3) & (sh >= 0.8)] = "multi_view_consistent"
        c[(tot >= 3) & (sh >= 0.5) & (sh < 0.8)] = "inconsistent"
        return c

    cat0 = _cat(sh0)
    summary = {"model": args.model, "min_shared": args.min_shared,
               "n_isolated": int(m), "n_segments": int(uniq.size),
               "n_components": int(ncomp),
               "components_with_multiple_deva_labels": int(comp_has_multi.sum()),
               "components_with_multiple_deva_labels_fraction":
                   float(comp_has_multi.mean()),
               "mean_component_size": float(comp_size.mean()),
               "largest_component": biggest,
               "median_winning_share_before": float(np.median(sh0)),
               "median_winning_share_after": float(np.median(sh1)),
               "categories": {}}
    for name in ("multi_view_consistent", "inconsistent", "diffuse"):
        sel = cat0 == name
        if not sel.any():
            continue
        summary["categories"][name] = {
            "count": int(sel.sum()),
            "share_before": float(np.median(sh0[sel])),
            "share_after": float(np.median(sh1[sel])),
            "fraction_now_above_0.5": float((sh1[sel] >= 0.5).mean()),
            "winner_changed_fraction": float((win0[sel] != win1[sel]).mean()),
        }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
