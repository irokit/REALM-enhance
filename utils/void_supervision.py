"""Explicit void / abstain supervision for per-Gaussian identity fields.

Motivation
----------
The REALM classifier is a 256-way softmax: every Gaussian must pick one of
the 256 instance ids.  Our diagnosis showed that ~71% of the isolated floaters
are ``diffuse`` points whose vote share is ~0.34 and top1-top2 margin ~0.09:
they do not belong to any instance, yet the classifier is forced to assign
them one.  Down-weighting their supervision (``skip`` / ``weak`` / ``neutral``)
cannot fix this, because argmax of a softmax always returns some id.

This module adds an extra *void* logit (index ``num_classes``) to the identity
classifier.  Gaussians that are (a) untrustworthy in the multi-view vote or
(b) spatially detached from the confident body of any instance are supervised
towards void.  The void logit is **not** used in 2D rendering (which still has
``num_classes`` channels, so 2D GT / PSNR / mIoU conventions are unchanged);
it only affects the 3D identity field and the viewer's 3D mask selection, where
void is treated as background.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree


def body_prototypes(xyz, labels, conf, min_conf=0.7, min_cluster=12,
                    max_points=250000, device=None):
    """Compute a confident 3D skeleton per instance from high-confidence votes.

    Returns ``(points, class_ids)`` where ``points`` is the concatenated 3D
    coordinates of confident, body-consistent Gaussians and ``class_ids`` maps
    each point to its instance id.  Using the full confident point set (rather
    than a single centroid) handles elongated / multi-part objects.
    """
    device = device or xyz.device
    xyz = xyz.detach()
    labels = labels.detach()
    conf = conf.detach()
    valid = (labels > 0) & (conf >= min_conf)
    if valid.sum() < min_cluster:
        empty_f = torch.empty((0, 3), dtype=torch.float32, device=device)
        empty_l = torch.empty((0,), dtype=torch.long, device=device)
        return empty_f, empty_l

    idx = torch.nonzero(valid, as_tuple=False).flatten()
    if idx.numel() > max_points:
        idx = idx[torch.randperm(idx.numel(), device=device)[:max_points]]
    return xyz[idx].float(), labels[idx]


def distance_to_body(xyz, body_xyz, body_cls, labels):
    """Distance from every Gaussian to the nearest confident body point of its
    voted class (cKDTree per class, matching the diagnostic script).  Points
    whose voted class has no confident body get a large distance.
    """
    n = xyz.shape[0]
    far = 1e3
    if body_xyz.shape[0] == 0:
        return torch.full((n,), far, dtype=torch.float32, device=xyz.device)
    xyz_np = xyz.detach().cpu().numpy()
    pts_np = body_xyz.detach().cpu().numpy()
    lab_np = labels.detach().cpu().numpy()
    cls_np = body_cls.detach().cpu().numpy()
    by_cls = {}
    for cid in np.unique(cls_np):
        by_cls[int(cid)] = pts_np[cls_np == cid]
    out = np.full(n, far, dtype=np.float32)
    for cid, refs in by_cls.items():
        if len(refs) < 4:
            continue
        sel = np.flatnonzero(lab_np == cid)
        if sel.size == 0:
            continue
        tree = cKDTree(refs)
        d, _ = tree.query(xyz_np[sel], k=1)
        out[sel] = d
    return torch.from_numpy(out).to(xyz.device)


def build_void_targets(xyz, labels, conf, dist=None, total=None, weight=None,
                       vote_threshold=0.5, min_votes=3,
                       body_dist_thresh=0.35, body_dist_scale=0.25,
                       low_conf_void=True, detach_void=True,
                       min_conf=0.7, min_cluster=12):
    """Build a soft (num_classes+1) target and weight per Gaussian.

    ``target[:, :K]`` is the (reliable) vote distribution rescaled by
    ``1 - void_prob`` and ``target[:, K]`` is ``void_prob``.  ``void_prob`` is
    high when the point is spatially detached from its class's confident body
    or when its multi-view vote is unreliable.  ``weight`` keeps the existing
    reliability weighting, with a small floor on void points so they actually
    get pushed into the void logit.
    """
    device = xyz.device
    n = xyz.shape[0]
    k = 256
    share = conf.float()
    if dist is not None:
        share = dist.float().max(dim=1).values
    reliable = (share >= vote_threshold) & ((total >= min_votes) if total is not None else (conf >= vote_threshold))

    body_xyz, body_cls = body_prototypes(xyz, labels, conf,
                                         min_conf=min_conf, min_cluster=min_cluster,
                                         device=device)
    d_body = distance_to_body(xyz, body_xyz, body_cls, labels)
    # Smooth ramp: close to body -> 0, far from body -> 1.
    geom_void = ((d_body - body_dist_thresh) / max(body_dist_scale, 1e-6)).clamp(0, 1)
    # A voted class without any confident body prototype is a fragmented /
    # drifting track: treat its votes as untrustworthy rather than as ground
    # truth for an arbitrary instance.
    geom_void = torch.where(d_body >= 999.0, torch.ones_like(geom_void), geom_void)

    if low_conf_void:
        conf_void = (1.0 - share).clamp(0, 1)
        void = 1.0 - (1.0 - geom_void) * (1.0 - conf_void)
    else:
        void = geom_void
    # Un voted points get full void probability.
    void = torch.where(labels >= 0, void, torch.ones_like(void))
    # Detached points should not be reinforced into an arbitrary class id.
    void = torch.where(reliable, void, torch.clamp(void, min=0.8))

    target = torch.zeros((n, k + 1), dtype=torch.float32, device=device)
    if dist is not None:
        target[:, :k] = dist.float()
    else:
        valid = labels >= 0
        target[valid, labels[valid]] = 1.0
    target[:, :k] *= (1.0 - void).unsqueeze(1)
    target[:, k] = void

    if weight is None:
        weight = torch.ones(n, dtype=torch.float32, device=device)
    else:
        weight = weight.float().clone()
    # Give untrusted / detached points enough weight to be pushed into void.
    w_void = torch.where(void > 0.5, torch.clamp(weight, min=0.35), weight)
    return target, w_void, d_body, void


def void_weighted_ce(logits_ext, target, weight, void_ce_scale=1.0):
    """Weighted cross-entropy over K instance classes plus the void logit.

    ``logits_ext`` has shape (N, K+1).  ``void_ce_scale`` upweights the void
    channel's contribution without changing the target distribution.
    """
    logp = torch.log_softmax(logits_ext.float(), dim=1)
    ce = -(target * logp).sum(dim=1)
    if void_ce_scale != 1.0:
        # Extra penalty specifically on the void logit for high-void points.
        ce = ce + (void_ce_scale - 1.0) * target[:, -1] * (-logp[:, -1])
    return (weight * ce).sum() / weight.sum().clamp(min=1) / torch.log(torch.tensor(float(target.shape[1])))
