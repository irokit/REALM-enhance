"""Reliability weighting for per-Gaussian multi-view vote supervision.

The raw winning vote share is a weak confidence measure: for many Gaussians
the top-1 and top-2 classes differ by only ~0.09.  This module converts the
vote distribution and the sampled 2D masks into a soft target and a per-point
reliability weight used by train.py.

All quantities are computed once before training, so the runtime overhead is
limited to elementwise tensor operations in the loss.
"""
import torch


def vote_margin(dist):
    """top1 - top2 vote share for every Gaussian, shape (N,)."""
    if dist is None:
        return torch.zeros(0, dtype=torch.float32)
    top2 = torch.topk(dist, k=2, dim=1).values
    return (top2[:, 0] - top2[:, 1]).float()


def boundary_distance(labels_image, radius=3):
    """Distance (pixels, clipped to radius) from each foreground pixel to background.

    Uses iterative max-pooling dilation on a binary foreground mask.  A point
    deep inside an instance gets radius, a point on its boundary gets ~1.
    """
    import torch.nn.functional as F
    fg = (labels_image > 0).float().unsqueeze(0).unsqueeze(0)
    dist = torch.zeros_like(fg)
    grown = fg.clone()
    for k in range(1, radius + 1):
        grown = F.max_pool2d(grown, 3, stride=1, padding=1)
        dist = dist + (grown > 0.5).float()
    return dist.squeeze(0).squeeze(0)


def cross_frame_consistency(xyz, cams, labels, total, radius=0.02, chunk=32768):
    """Fraction of same-instance neighbours among this point's cross-view votes.

    A Gaussian stable in 3D should receive the same winning ID in nearby
    cameras.  We approximate this by measuring, per point, how many pixels in
    the sampled 2D neighbourhood (radius in NDC units) share the winning ID.
    Returns a tensor in [0, 1] with zero for points without votes.
    """
    from utils.vote_labels import _project_chunk
    device = xyz.device
    n = xyz.shape[0]
    agree = torch.zeros(n, dtype=torch.float32, device=device)
    seen = torch.zeros(n, dtype=torch.float32, device=device)
    if labels.numel() == 0:
        return agree
    cams = [c for c in cams if getattr(c, "objects", None) is not None]
    for cam in cams:
        lab = cam.objects.to(device).long()
        for start in range(0, n, chunk):
            idx, px, py, _ = _project_chunk(xyz[start:start + chunk], cam)
            if idx.numel() == 0:
                continue
            gid = idx + start
            valid = labels[gid] >= 0
            if not bool(valid.any()):
                continue
            gid, px, py = gid[valid], px[valid], py[valid]
            uid = labels[gid]
            h, w = lab.shape
            # 3x3 spatial agreement; cheap and robust to small viewpoint shifts.
            hits = torch.zeros(gid.numel(), dtype=torch.float32, device=device)
            cnt = torch.zeros_like(hits)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy = (py + dy).clamp(0, h - 1)
                    xx = (px + dx).clamp(0, w - 1)
                    hits += (lab[yy, xx] == uid).float()
                    cnt += 1
            agree.index_add_(0, gid, hits)
            seen.index_add_(0, gid, cnt)
    out = agree / seen.clamp(min=1)
    out[seen == 0] = 0
    return out


def multi_view_boundary_distance(xyz, cams, labels, radius=3,
                                 max_cams=32, chunk=65536):
    """Mean normalised 2D boundary distance over the point's voting views.

    Unlike the original single-camera approximation, this samples the eroded
    foreground distance in every (sampled) camera where the point casts a
    vote, and averages the clipped distances.  A Gaussian deep inside its
    instance in most views gets ~1; a boundary/floater point gets a low value.
    """
    from utils.vote_labels import _project_chunk
    device = xyz.device
    n = xyz.shape[0]
    acc = torch.zeros(n, dtype=torch.float32, device=device)
    cnt = torch.zeros(n, dtype=torch.float32, device=device)
    cams = [c for c in cams if getattr(c, "objects", None) is not None]
    if max_cams > 0 and len(cams) > max_cams:
        step = len(cams) / max_cams
        cams = [cams[int(i * step)] for i in range(max_cams)]
    for cam in cams:
        bd = boundary_distance(cam.objects.to(device).long(), radius=radius)
        for start in range(0, n, chunk):
            idx, px, py, _ = _project_chunk(xyz[start:start + chunk], cam)
            if idx.numel() == 0:
                continue
            gid = idx + start
            ok = labels[gid] >= 0
            if not bool(ok.any()):
                continue
            gid, px, py = gid[ok], px[ok], py[ok]
            val = bd[py, px] / max(radius, 1)
            # Only reward pixels whose local label agrees with the winner.
            val = val * (cam.objects.to(device).long()[py, px] == labels[gid]).float()
            acc.index_add_(0, gid, val)
            cnt.index_add_(0, gid, torch.ones_like(val))
    out = acc / cnt.clamp(min=1)
    out[cnt == 0] = 0.0
    return out


def body_geom_reliability(xyz, labels, conf, d_thresh=2.5, d_scale=3.0,
                          min_conf=0.7, min_cluster=4):
    """3D proximity to the confident body of the Gaussian's voted class.

    Uses the same per-class cKDTree logic as ``tools/diagnose_isolated_gaussians``
    (nearest confident point of the voted class), returning a factor in [0, 1]:
      1 for points close to the body, smoothly decaying to 0 for floaters.
    Crucially, classes without a confident body get a *moderate* value (0.35),
    NOT zero: this avoids the void experiment's failure mode where 63% of the
    cloud was discarded just because its track lacked enough confident votes.
    """
    import numpy as np
    from scipy.spatial import cKDTree
    from utils.void_supervision import body_prototypes
    device = xyz.device
    n = xyz.shape[0]
    body_xyz, body_cls = body_prototypes(
        xyz, labels, conf, min_conf=min_conf, min_cluster=min_cluster,
        device=device)
    d_body = torch.full((n,), float("inf"), dtype=torch.float32, device=device)
    if body_xyz.shape[0] > 0:
        xyz_np = xyz.detach().cpu().numpy()
        pts_np = body_xyz.detach().cpu().numpy()
        lab_np = labels.detach().cpu().numpy()
        cls_np = body_cls.detach().cpu().numpy()
        by_cls = {}
        for cid in np.unique(cls_np):
            by_cls[int(cid)] = pts_np[cls_np == cid]
        out = np.full(n, float("inf"), dtype=np.float32)
        for cid, refs in by_cls.items():
            if len(refs) < 4:
                continue
            sel = np.flatnonzero(lab_np == cid)
            if sel.size == 0:
                continue
            out[sel] = cKDTree(refs).query(xyz_np[sel], k=1)[0]
        d_body = torch.from_numpy(out).to(device)
    geom = (1.0 - ((d_body - d_thresh) / max(d_scale, 1e-6)).clamp(0, 1))
    # No confident body for this class: moderate penalty, not outright rejection.
    geom = torch.where(torch.isinf(d_body), torch.full_like(geom, 0.35), geom)
    geom = torch.where(labels < 0, torch.zeros_like(geom), geom)
    return geom, d_body


def compute_reliability(dist, labels, total, margin=None, boundary=None,
                        temporal=None, geometric=None,
                        min_votes=3, low_conf_policy="skip",
                        vote_threshold=0.5, weak_weight=0.3,
                        neutral_weight=0.2, w_share=1.0, w_margin=1.0,
                        w_boundary=1.0, w_temporal=1.0, w_geometric=0.0,
                        temperature=1.0):
    """Return (soft_target, weight) shaped (N, K) and (N,).

    ``geometric`` is an optional 3D body-proximity factor in [0, 1] (used by
    ``st_geom``).  It multiplies the reliability of confident points so that
    floaters receive little or no supervision without changing the output
    space (no void class, no 2D holes).
    """
    dist = dist.float()
    n, k = dist.shape
    share = dist.max(dim=1).values
    if margin is None:
        margin = vote_margin(dist)
    if boundary is None:
        boundary = torch.ones(n, dtype=torch.float32, device=dist.device)
    if temporal is None:
        temporal = torch.ones(n, dtype=torch.float32, device=dist.device)
    reliable = (total >= min_votes) & (share >= vote_threshold)

    denom = max(w_share + w_margin + w_boundary + w_temporal + w_geometric, 1e-6)
    rel = (w_share * share + w_margin * margin + w_boundary * boundary
           + w_temporal * temporal + w_geometric * (geometric if geometric is not None else 1.0)) / denom
    rel = rel.clamp(0, 1)
    if geometric is not None and w_geometric > 0:
        # Suppress floaters multiplicatively while keeping body points intact.
        rel = rel * (geometric.clamp(0, 1) ** (w_geometric / denom * 2.0))

    if low_conf_policy == "skip":
        weight = torch.where(reliable, rel, torch.zeros_like(rel))
        target = dist
    elif low_conf_policy == "weak":
        weight = torch.where(reliable, rel, torch.full_like(rel, weak_weight))
        if geometric is not None and w_geometric > 0:
            # Low-confidence floaters should not keep a weak vote target either.
            weight = weight * (0.2 + 0.8 * geometric.clamp(0, 1))
        target = dist
    elif low_conf_policy == "neutral":
        neutral = torch.full((n, k), 1.0 / k, dtype=dist.dtype, device=dist.device)
        target = torch.where(reliable.unsqueeze(1), dist, neutral)
        weight = torch.where(reliable, rel, torch.full_like(rel, neutral_weight))
    else:
        raise ValueError(f"unknown low_conf_policy: {low_conf_policy}")

    if temperature != 1.0:
        target = target.clamp(min=1e-8).pow(1.0 / float(temperature))
        target = target / target.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return target, weight
