"""Unified scoring for REALM vs per-Gaussian vote supervision on a 3DGS scene.

The script reproduces the metric family used by the earlier four-way ablation
(2D pixel accuracy/mIoU/background FP, RGB PSNR/L1, 3D vote agreement/macro-F1,
and 10-NN isolated fraction).  Unlike the removed one-off evaluator, it reads
``source_path``/``num_classes`` from each model's ``cfg_args`` and therefore
works for several scenes without hard-coded paths.

Usage::

    /data/conda_envs/gaussian_grouping/bin/python -u tools/eval_3scene.py \
        --models teatime_orig=output/lerf/teatime_orig:30000 \
                teatime_voteonly=output/lerf/teatime_voteonly:30000 \
        --out logs/3scene/teatime_scores.json
"""
import argparse
from argparse import Namespace
import json
import os
import sys
from types import SimpleNamespace

import torch
from scipy.optimize import linear_sum_assignment

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scene import GaussianModel, Scene  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from utils.vote_labels import compute_vote_labels  # noqa: E402


def matched_view_stats(pred, gt):
    """ID-invariant per-view statistics.

    Instances are matched one-to-one between prediction and GT by IoU
    (Hungarian).  A drifting DEVA id is therefore not punished as long as the
    predicted region overlaps the right GT region.

    Returns matched IoU sums, pair count, matching intersection, the unmatched
    predicted / GT pixels, and a *strict* matched IoU where unmatched instances
    count as 0 in the denominator:  sum(matched IoU) / max(|P|, |G|).
    """
    pf = pred > 0
    gf = gt > 0
    p_ids = torch.unique(pred[pf])
    g_ids = torch.unique(gt[gf])
    if p_ids.numel() == 0 or g_ids.numel() == 0:
        return {
            "matched_iou_sum": 0.0, "matched_pairs": 0, "matched_intersection": 0,
            "unmatched_pred_px": int(pf.sum()), "unmatched_gt_px": int(gf.sum()),
            "strict_matched_iou": 0.0, "fg_recall": 0.0,
        }
    p_flat = (pred[None] == p_ids[:, None, None]).reshape(p_ids.numel(), -1)
    g_flat = (gt[None] == g_ids[:, None, None]).reshape(g_ids.numel(), -1)
    inter = (p_flat.float() @ g_flat.t().float()).cpu().numpy()
    p_area = p_flat.sum(1).cpu().numpy()[:, None]
    g_area = g_flat.sum(1).cpu().numpy()[None, :]
    iou = inter / (p_area + g_area - inter).clip(min=1)
    ri, ci = linear_sum_assignment(-iou)
    row = torch.zeros(p_ids.numel(), dtype=torch.bool)
    col = torch.zeros(g_ids.numel(), dtype=torch.bool)
    row[torch.from_numpy(ri)] = True
    col[torch.from_numpy(ci)] = True
    p_sum = torch.from_numpy(p_area[:, 0])
    g_sum = torch.from_numpy(g_area[0])
    m_inter = int(inter[ri, ci].sum())
    return {
        "matched_iou_sum": float(iou[ri, ci].sum()),
        "matched_pairs": int(len(ri)),
        "matched_intersection": m_inter,
        "unmatched_pred_px": int(p_sum[~row].sum()),
        "unmatched_gt_px": int(g_sum[~col].sum()),
        "strict_matched_iou": float(iou[ri, ci].sum()) / max(int(p_ids.numel()), int(g_ids.numel())),
        "fg_recall": m_inter / max(int(gf.sum()), 1),
    }


def _cfg_args(model_path):
    with open(os.path.join(model_path, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def _dataset_params(model_path, args):
    cfg = _cfg_args(model_path)
    object_path = getattr(args, "object_path", None) or getattr(cfg, "object_path", "object_mask")
    return SimpleNamespace(
        sh_degree=0,
        source_path=cfg.source_path,
        model_path=model_path,
        images=getattr(cfg, "images", "images"),
        resolution=-1,
        white_background=getattr(cfg, "white_background", False),
        data_device="cuda",
        eval=True,
        n_views=getattr(cfg, "n_views", 100),
        random_init=False,
        train_split=True,
        object_path=object_path,
        num_classes=getattr(cfg, "num_classes", 256),
    )


def evaluate(name, model_path, iteration, num_cams=-1, cam_step=1, object_path=None):
    cfg = _cfg_args(model_path)
    eval_args = SimpleNamespace(object_path=object_path)
    ds = _dataset_params(model_path, eval_args)
    pipe = SimpleNamespace(
        convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    nc = int(ds.num_classes)
    print(f"=== {name}: {model_path} @ iter {iteration} ({ds.source_path}) ===", flush=True)

    g = GaussianModel(ds.sh_degree)
    scene = Scene(ds, g, load_iteration=iteration, shuffle=False)
    clf = torch.nn.Conv2d(g.num_objects, nc + (1 if getattr(cfg, "use_void", False) else 0), kernel_size=1).cuda()
    clf.load_state_dict(torch.load(
        os.path.join(model_path, "point_cloud", f"iteration_{iteration}", "classifier.pth"),
        map_location="cuda"))
    clf.eval()

    bg = torch.tensor([1, 1, 1] if ds.white_background else [0, 0, 0],
                      dtype=torch.float32, device="cuda")
    cams = list(scene.getTrainCameras())
    cams = cams[::max(1, cam_step)]
    if num_cams > 0:
        step = max(1, len(cams) // num_cams)
        cams = cams[::step][:num_cams]
    print(f"evaluating {len(cams)} train cameras", flush=True)

    r = {"model": name, "model_path": model_path, "source_path": ds.source_path,
         "n_gaussians": int(g.get_xyz.shape[0]), "n_cams_eval": len(cams)}
    inter = torch.zeros(nc, device="cuda")
    union = torch.zeros(nc, device="cuda")
    correct = total = bg_total = bg_fp = 0
    psnr_sum = l1_sum = 0.0
    m_iou_sum = 0.0
    m_pairs = 0
    m_inter = 0
    m_un_pred = 0
    m_un_gt = 0
    m_strict = 0.0
    m_recall = 0.0

    with torch.no_grad():
        for cam in cams:
            pkg = render(cam, g, pipe, bg)
            pred = clf(pkg["render_object"].unsqueeze(0)).argmax(1)[0]
            gt = cam.objects.long()
            if gt.ndim == 3:
                gt = gt[0]
            for c in torch.unique(gt).tolist():
                c = int(c)
                if c < 0 or c >= nc:
                    continue
                pm, gm = pred == c, gt == c
                inter[c] += int((pm & gm).sum())
                union[c] += int((pm | gm).sum())
            ms = matched_view_stats(pred, gt)
            m_iou_sum += ms["matched_iou_sum"]
            m_pairs += ms["matched_pairs"]
            m_inter += ms["matched_intersection"]
            m_un_pred += ms["unmatched_pred_px"]
            m_un_gt += ms["unmatched_gt_px"]
            m_strict += ms["strict_matched_iou"]
            m_recall += ms["fg_recall"]
            correct += int((pred == gt).sum())
            total += int(gt.numel())
            bgm = gt == 0
            bg_total += int(bgm.sum())
            bg_fp += int(((pred > 0) & bgm).sum())
            img = pkg["render"].clamp(0, 1)
            tgt = cam.original_image.clamp(0, 1)
            mse = float(((img - tgt) ** 2).mean())
            psnr_sum += -10 * torch.log10(torch.tensor(max(mse, 1e-12))).item()
            l1_sum += float((img - tgt).abs().mean())

    present = union > 0
    iou = (inter[present] / union[present].clamp(min=1)).cpu().tolist()
    bg_correct = bg_total - bg_fp
    r.update({
        "2d_pixel_acc": correct / max(total, 1),
        "2d_mIoU_present": float(sum(iou) / len(iou)) if iou else 0.0,
        "2d_novel_classes_present": int(present.sum()),
        # ID-invariant (Hungarian-matched) metrics: unaffected by DEVA id drift.
        "2d_matched_mIoU": m_iou_sum / max(m_pairs, 1),
        "2d_matched_pixel_acc": (m_inter + bg_correct) / max(total, 1),
        "2d_matched_pairs_per_cam": m_pairs / max(len(cams), 1),
        "2d_unmatched_pred_rate": m_un_pred / max(m_inter + m_un_pred, 1),
        "2d_unmatched_gt_rate": m_un_gt / max(m_inter + m_un_gt, 1),
        "2d_strict_matched_mIoU": m_strict / max(len(cams), 1),
        "2d_fg_recall": m_recall / max(len(cams), 1),
        "2d_bg_fp_rate": bg_fp / max(bg_total, 1),
        "rgb_psnr": psnr_sum / max(len(cams), 1),
        "rgb_l1": l1_sum / max(len(cams), 1),
        "2d_per_class_iou": {int(c): float(inter[c] / union[c].clamp(min=1))
                             for c in torch.nonzero(present).flatten().tolist()},
    })

    with torch.no_grad():
        # Chunk over Gaussians: a single 256 x 1.6M softmax needs >1.5 GiB
        # contiguous memory and can OOM even when total free VRAM looks ample.
        obj = g._objects_dc  # (N, 1, 16)
        preds, confs = [], []
        for st in range(0, obj.shape[0], 131072):
            part = obj[st:st + 131072].permute(1, 2, 0).contiguous()[:, :, None]
            lp = clf(part)[:, :, 0, :][0]   # (nc or nc+1, B)
            if getattr(cfg, "use_void", False):
                # Void wins => no instance (label 0 = background) for 3D metrics.
                lp = torch.cat((lp[:nc], torch.full((1, lp.shape[1]), -1e9, device=lp.device)), dim=0)
            pr = torch.softmax(lp, dim=0)
            preds.append(pr.argmax(0))
            confs.append(pr.max(0).values)
        pred3d = torch.cat(preds, dim=0)
        conf3d = torch.cat(confs, dim=0)

    vlab, _vconf, _vtot = compute_vote_labels(
        g.get_xyz.detach(), scene.getTrainCameras(), nc,
        vote_threshold=0.5, min_votes=3)
    valid = vlab >= 0
    r["vote_coverage"] = float(valid.float().mean())
    r["3d_vote_accuracy"] = (float((pred3d[valid] == vlab[valid]).float().mean())
                             if bool(valid.any()) else 0.0)
    r["3d_mean_confidence"] = float(conf3d.mean())
    f1s = []
    for c in torch.unique(vlab[valid]).tolist():
        c = int(c)
        tp = int(((pred3d == c) & (vlab == c) & valid).sum())
        pp = int(((pred3d == c) & valid).sum())
        rr = int(((vlab == c) & valid).sum())
        prec = tp / max(pp, 1)
        rec = tp / max(rr, 1)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-9))
    r["3d_macro_f1"] = float(sum(f1s) / len(f1s)) if f1s else 0.0

    # Isolated-fraction structure metric (same 10-NN majority rule as before).
    xyz = g.get_xyz.detach()
    extent = float((xyz.max(0).values - xyz.min(0).values).norm())
    from scipy.spatial import cKDTree
    xyz_np = xyz.cpu().numpy()
    _, knn = cKDTree(xyz_np).query(xyz_np, k=11)
    knn_t = torch.from_numpy(knn[:, 1:])
    pred_np = pred3d.cpu()
    iso_num = iso_den = 0
    ch = 8192
    for st in range(0, pred_np.shape[0], ch):
        maj = torch.mode(pred_np[knn_t[st:st + ch]], dim=1).values
        m = pred_np[st:st + ch] > 0
        iso_num += int((m & (maj != pred_np[st:st + ch])).sum())
        iso_den += int(m.sum())
    r["isolated_fraction"] = iso_num / max(iso_den, 1)
    r["scene_extent"] = extent
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True,
                   help="name=MODEL_PATH:ITER entries")
    p.add_argument("--out", required=True)
    p.add_argument("--cams", type=int, default=-1,
                   help="cap number of evaluated train cameras (-1 = all)")
    p.add_argument("--cam-step", type=int, default=1)
    p.add_argument("--object-path", default=None,
                   help="Override GT mask directory for all models (e.g. object_mask).")
    args = p.parse_args()

    results = {}
    for entry in args.models:
        name, spec = entry.split("=", 1)
        mpath, it = spec.rsplit(":", 1)
        results[name] = evaluate(name, mpath, int(it), args.cams, args.cam_step,
                                 args.object_path)
        brief = {k: v for k, v in results[name].items()
                 if k not in ("2d_per_class_iou", "model", "model_path", "source_path")}
        print(json.dumps(brief, indent=2), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
