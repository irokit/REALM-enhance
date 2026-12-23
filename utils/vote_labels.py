"""Per-Gaussian vote labels for REALM training.

Idea (borrowed from SAGS's multi-view voting): project every Gaussian centre
into the training cameras, sample the DEVA instance id at that pixel, and let
the views vote.  The winning class becomes a *direct* per-Gaussian target --
unlike the rendered-image CE, where a Gaussian contributes only through its
alpha compositing weight, so occluded / low-opacity floaters received almost
no gradient and could be classified into any object at inference time.

Conventions (verified against the trained figurines model by comparing, for
the four flip combinations, per-Gaussian predictions of the trained identity
field with sampled DEVA labels: no flip wins 0.37-0.50 vs <=0.13 flipped):
  * NDC from ``geom_transform_points(xyz, cam.full_proj_transform)``;
  * in front of the camera  <=>  view-space z > 0;
  * pixel = ((ndc + 1) / 2 * (size - 1)) -- NO axis flip.

Only Gaussians that are (nearly) front-most at their pixel vote in a view:
a Gaussian hidden behind a surface would otherwise collect the occluder's
label in every view that sees through it, which is exactly the "unrelated
Gaussian gets selected" failure this supervision is meant to fix.
"""
import torch

from utils.graphics_utils import geom_transform_points


def _project_chunk(xyz, cam):
    """NDC / view-space projection of a point chunk (no label sampling)."""
    ndc = geom_transform_points(xyz, cam.full_proj_transform)
    view = geom_transform_points(xyz, cam.world_view_transform)
    valid = ((ndc[:, 0].abs() <= 1) & (ndc[:, 1].abs() <= 1)
             & (ndc[:, 2] >= -1) & (ndc[:, 2] <= 1) & (view[:, 2] > 0))
    idx = torch.nonzero(valid, as_tuple=False).flatten()
    if idx.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=xyz.device)
        return idx, empty, empty, empty
    px = ((ndc[idx, 0] + 1) / 2 * (cam.image_width - 1)).long().clamp(0, cam.image_width - 1)
    py = ((ndc[idx, 1] + 1) / 2 * (cam.image_height - 1)).long().clamp(0, cam.image_height - 1)
    return idx, px, py, view[idx, 2]


def project_and_sample(xyz, cam, labels):
    """Sample the instance-id image at the projection of ``xyz``.

    Returns ``(valid_idx, sampled_labels)`` for the Gaussians that land
    inside this camera's frustum and in front of it.
    """
    idx, px, py, _ = _project_chunk(xyz, cam)
    if idx.numel() == 0:
        return idx, idx.long()
    return idx, labels[py, px].long()


def compute_vote_labels(xyz, cams, num_classes, vote_threshold=0.5,
                        min_votes=3, chunk=32768, device=None,
                        front_tol=1.05, return_dist=False):
    """Multi-view vote -> per-Gaussian (label, confidence, n_votes).

    Per view, only (near-)front-most Gaussians at each pixel cast a vote, so
    occluded Gaussians do not inherit their occluder's label.  Points whose
    winning share is below ``vote_threshold`` or that were seen by fewer
    than ``min_votes`` cameras get label ``-1`` (ignored by the loss).
    ``confidence`` is the winning vote share (0 when unseen).
    """
    xyz = xyz.detach()
    device = device or xyz.device
    n = xyz.shape[0]
    labels = torch.full((n,), -1, dtype=torch.long, device=device)
    conf = torch.zeros(n, dtype=torch.float32, device=device)
    total = torch.zeros(n, dtype=torch.long, device=device)
    votes = torch.zeros(n, num_classes, dtype=torch.int32, device=device)

    cam_list = [c for c in cams if getattr(c, "objects", None) is not None]
    for cam in cam_list:
        lab_img = cam.objects.to(device).long()
        npix = cam.image_height * cam.image_width
        # Pass 1: front-most (min) depth per pixel over ALL points.
        depth_buf = torch.full((npix,), float("inf"), device=device)
        for start in range(0, n, chunk):
            idx, px, py, dep = _project_chunk(xyz[start:start + chunk], cam)
            if idx.numel():
                depth_buf.scatter_reduce_(
                    0, py * cam.image_width + px, dep,
                    reduce="amin", include_self=True)
        # Pass 2: only front-most points vote.
        for start in range(0, n, chunk):
            idx, px, py, dep = _project_chunk(xyz[start:start + chunk], cam)
            if idx.numel() == 0:
                continue
            front = dep <= depth_buf[py * cam.image_width + px] * front_tol + 1e-6
            fidx = idx[front] + start
            sampled = lab_img[py[front], px[front]]
            ok = (sampled >= 0) & (sampled < num_classes)
            if int(ok.sum()) == 0:
                continue
            votes.index_put_(
                (fidx[ok], sampled[ok]),
                torch.ones(int(ok.sum()), dtype=torch.int32, device=device),
                accumulate=True)

    win_val, win_lab = votes.max(dim=1)
    tot = votes.sum(dim=1)
    total = tot
    share = win_val.float() / tot.clamp(min=1).float()
    conf = share
    keep = (tot >= min_votes) & (share >= vote_threshold)
    labels = torch.where(keep, win_lab, torch.full_like(win_lab, -1))
    if return_dist:
        # Normalised per-Gaussian vote distribution (rows with no votes are 0).
        dist = votes.float() / tot.clamp(min=1).float().unsqueeze(1)
        return labels, conf, total, dist
    return labels, conf, total


def smooth_vote_labels(labels, conf, xyz, k=8, alpha=0.5, radius=0.1):
    """Propagate high-confidence votes to nearby unlabelled Gaussians.

    VS (distance-aware smoothing): only vote *labels* are smoothed, before
    training.  High-confidence original votes are left untouched; nearby
    points with a confident vote cast a distance-weighted vote for their
    label.  A smoothed point must collect at least ``min_votes`` effective
    votes (three neighbours) and win by ``0.5`` to receive a hard label.
    """
    if labels is None or not bool((labels < 0).any()):
        return labels, conf
    from scipy.spatial import cKDTree
    xyz_np = xyz.detach().cpu().numpy()
    lab_np = labels.detach().cpu().numpy()
    conf_np = conf.detach().cpu().numpy()
    valid = lab_np >= 0
    all_tree = cKDTree(xyz_np)
    kk = min(int(k), len(xyz_np))
    ds, nbrs = all_tree.query(xyz_np, k=kk)
    if kk == 1:
        return labels, conf
    ds = np.atleast_2d(ds)[:, 1:]
    nbrs = np.atleast_2d(nbrs)[:, 1:]
    sigma = np.median(ds, axis=1, keepdims=True)
    sigma = np.clip(sigma, 1e-6, radius)
    w = np.exp(-(ds ** 2) / (2 * sigma ** 2))
    out = lab_np.copy()
    out_conf = conf_np.copy()
    max_class = int(max(lab_np.max(), 0))
    for i in np.nonzero(~valid)[0].tolist():
        near = nbrs[i][ds[i] <= radius]
        near_w = w[i][ds[i] <= radius]
        near = near[valid[near]]
        near_w = near_w[valid[nbrs[i][ds[i] <= radius]]]
        if near.size < 3:
            continue
        counts = np.bincount(near, weights=near_w, minlength=max_class + 1)
        argmax = int(counts.argmax())
        share = counts[argmax] / float(max(counts.sum(), 1e-9))
        if share >= 0.5:
            out[i] = argmax
            out_conf[i] = float(alpha) * share
    return torch.as_tensor(out, device=labels.device, dtype=labels.dtype), torch.as_tensor(out_conf, device=conf.device, dtype=conf.dtype)
