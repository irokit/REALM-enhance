"""Spatial connected-component pruning shared by the viewer and batch tools.

This is the model-level implementation of the three Viewer fragment-cleanup
modes.  It is deliberately parameterised by ``xyz``/``scaling`` instead of a
``GaussianModel`` so that both the interactive viewer and offline post-
processing scripts use exactly the same algorithm.

Modes:
    scale    - centre distance compared with the sum of the two Gaussians'
               effective radii (``2 * max(scaling)``), with a fixed floor.
    adaptive - one radius derived from the mask's own kNN distances.
    bridge   - fixed radius plus rescue of components connected through at
               most two non-mask bridge Gaussians.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree

PRUNE_MODES = ("off", "scale", "adaptive", "bridge")


def _as_numpy(value):
    """Convert numpy arrays or (possibly CUDA) torch tensors to host numpy."""
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _find(x, parent):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _components_from_pairs(n, pairs, union_find=None):
    parent = np.arange(n) if union_find is None else union_find

    def find(x):
        return _find(int(x), parent)

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels, np.bincount(labels), parent


def prune_mask_components(mask, xyz, scaling=None, radius=0.03,
                          keep_ratio=0.02, method="scale"):
    """Drop spatially detached fragments of a boolean/float 3D mask.

    ``mask`` is a 1-D tensor with one entry per Gaussian.  The returned
    tensor has the same device/dtype, with detached fragments set to zero.
    """
    if method == "off":
        return mask

    m = mask.detach().cpu().numpy() > 0.5
    idx = np.nonzero(m)[0]
    if len(idx) < 2:
        return mask

    xyz = _as_numpy(xyz)
    pts = xyz[idx]
    n = len(pts)
    tree = cKDTree(pts)

    rescued = np.zeros(n, dtype=bool)

    if method == "scale":
        if scaling is None:
            eff_r = np.full(n, radius)
        else:
            scales = _as_numpy(scaling)[idx]
            eff_r = 2.0 * scales.max(axis=1)
        k = int(min(16, n - 1))
        dists, nbrs = tree.query(pts, k=k + 1)
        pairs = []
        for i in range(n):
            ds = np.atleast_1d(dists[i])[1:]
            js = np.atleast_1d(nbrs[i])[1:]
            for d, j in zip(ds, js):
                thr = max(radius, eff_r[i] + eff_r[j])
                if d <= thr:
                    pairs.append((i, int(j)))
        labels, sizes, _ = _components_from_pairs(n, pairs)
    elif method == "adaptive":
        kk = int(min(6, n))
        dists, _ = tree.query(pts, k=kk)
        d_k = np.atleast_2d(dists)[:, -1] if kk > 1 else np.full(n, radius)
        r_eff = float(np.clip(2.0 * np.median(d_k), 0.5 * radius, 6.0 * radius))
        labels, sizes, _ = _components_from_pairs(
            n, tree.query_pairs(r_eff, output_type="ndarray"))
    elif method == "bridge":
        labels, sizes, _ = _components_from_pairs(
            n, tree.query_pairs(radius, output_type="ndarray"))
        main_label = int(sizes.argmax())
        all_tree = cKDTree(xyz)
        neigh_lists = all_tree.query_ball_point(pts, r=radius)
        is_masked = np.zeros(len(xyz), dtype=bool)
        is_masked[idx] = True
        cand = [np.asarray(v, dtype=int) for v in neigh_lists if len(v)]
        bridge_idx = (np.unique(np.concatenate(cand)) if cand
                      else np.empty(0, dtype=int))
        if bridge_idx.size:
            bridge_idx = bridge_idx[~is_masked[bridge_idx]]
        if bridge_idx.size:
            local_pts = np.concatenate([pts, xyz[bridge_idx]], axis=0)
            local_tree = cKDTree(local_pts)
            lpairs = local_tree.query_pairs(radius, output_type="ndarray")
            adj = [[] for _ in range(len(local_pts))]
            for a, b in lpairs:
                adj[int(a)].append(int(b))
                adj[int(b)].append(int(a))
            from collections import deque
            reached = set(np.nonzero(labels == main_label)[0].tolist())
            dq = deque((int(v), 0) for v in reached)
            seen = {(int(v), 0) for v in reached}
            while dq:
                node, streak = dq.popleft()
                for nb in adj[node]:
                    if nb < n:
                        reached.add(nb)
                        state = (nb, 0)
                    else:
                        if streak + 1 > 2:
                            continue
                        state = (nb, streak + 1)
                    if state not in seen:
                        seen.add(state)
                        dq.append(state)
            rescued[list(reached)] = True
    else:
        raise ValueError(f"unknown prune method: {method}")

    largest = int(sizes.max())
    min_size = max(1, int(round(keep_ratio * largest)))
    keep_labels = np.nonzero(sizes >= min_size)[0]
    keep = np.isin(labels, keep_labels) | rescued

    out = mask.detach().clone()
    drop = idx[~keep]
    if len(drop):
        out[torch.from_numpy(drop).to(out.device)] = 0.0
    return out


def component_stats(mask, xyz, radius=0.03):
    """Per-mask connected-component statistics used by the benchmark."""
    m = np.asarray(mask.detach().cpu().numpy() if torch.is_tensor(mask) else mask) > 0.5
    idx = np.nonzero(m)[0]
    result = {
        "n": int(len(idx)), "n_components": 0, "largest": 0,
        "largest_fraction": 0.0, "n_outside_largest": 0,
        "outside_dist_q50": 0.0, "outside_dist_q90": 0.0,
    }
    if len(idx) < 2:
        result["n_components"] = len(idx)
        result["largest"] = len(idx)
        result["largest_fraction"] = 1.0 if len(idx) else 0.0
        return result
    pts = _as_numpy(xyz)[idx]
    tree = cKDTree(pts)
    labels, sizes, _ = _components_from_pairs(
        len(idx), tree.query_pairs(radius, output_type="ndarray"))
    main = int(sizes.argmax())
    outside = labels != main
    dists = np.zeros(len(idx), dtype=np.float32)
    if bool(outside.any()):
        dists[outside], _ = tree.query(pts[outside], k=1)
    outside_dists = dists[outside]
    result.update({
        "n_components": int(len(sizes)),
        "largest": int(sizes[main]),
        "largest_fraction": float(sizes[main] / len(idx)),
        "n_outside_largest": int(outside.sum()),
        "outside_dist_q50": float(np.quantile(outside_dists, 0.5)) if outside_dists.size else 0.0,
        "outside_dist_q90": float(np.quantile(outside_dists, 0.9)) if outside_dists.size else 0.0,
    })
    return result
