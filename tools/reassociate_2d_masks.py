"""2D cross-frame instance-ID canonicalisation for LERF-Mask object masks.

DEVA provides temporal tracking, but its IDs can split when an instance is
occluded/reappears or when the viewpoint changes.  This tool links tracklets
across frames with adjacent-frame IoU + Hungarian matching and union-find,
then writes a new `object_mask` folder with canonical IDs.  The original
folder is never modified.

Usage::

    /data/conda_envs/gaussian_grouping/bin/python -u \\
        tools/reassociate_2d_masks.py \\
        --input data/lerf/figurines/object_mask \\
        --output data/lerf/figurines/object_mask_canonical \\
        --iou-threshold 0.2
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment


def _load(path):
    return np.array(Image.open(path))


def _region_map(mask):
    ids = np.unique(mask)
    ids = ids[ids > 0]
    if ids.size == 0:
        return {}, 0
    # One bool plane per id; uint8 keep the memory small (728x986x~30).
    planes = {int(i): (mask == i) for i in ids}
    return planes, int(mask.shape[0] * mask.shape[1])


def _iou_matrix(a, b):
    ids_a, ids_b = sorted(a), sorted(b)
    if not ids_a or not ids_b:
        return np.zeros((len(ids_a), len(ids_b)), dtype=np.float32), ids_a, ids_b
    A = np.stack([a[i].ravel() for i in ids_a])
    B = np.stack([b[i].ravel() for i in ids_b])
    inter = A.astype(np.int32) @ B.astype(np.int32).T
    area_a = A.sum(1)[:, None]
    area_b = B.sum(1)[None, :]
    union = area_a + area_b - inter
    return inter / np.maximum(union, 1).astype(np.float32), ids_a, ids_b


class UF:
    def __init__(self):
        self.p = {}

    def add(self, x):
        self.p.setdefault(int(x), int(x))

    def find(self, x):
        x = int(x)
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--iou-threshold", type=float, default=0.2)
    ap.add_argument("--max-frames", type=int, default=-1)
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.input) if f.lower().endswith(".png"))
    if args.max_frames > 0:
        files = files[:args.max_frames]
    print(f"frames: {len(files)}", flush=True)

    uf = UF()
    all_masks = []
    all_regions = []
    raw_id_frames = defaultdict(list)
    stats = {"iou_threshold": args.iou_threshold, "frames": len(files),
             "matches": [], "merges": 0}

    for ti, name in enumerate(files):
        mask = _load(os.path.join(args.input, name))
        if mask.ndim == 3:
            mask = mask[..., 0]
        all_masks.append(mask)
        regions, _ = _region_map(mask)
        all_regions.append(regions)
        for i in regions:
            uf.add(i)
            raw_id_frames[i].append(ti)
        if ti > 0:
            M, ia, ib = _iou_matrix(all_regions[ti - 1], regions)
            if M.size:
                rows, cols = linear_sum_assignment(-M)
                cnt = 0
                for r, c in zip(rows, cols):
                    iou = float(M[r, c])
                    if iou >= args.iou_threshold:
                        a, b = ia[r], ib[c]
                        if uf.find(a) != uf.find(b):
                            uf.union(a, b)
                            stats["merges"] += 1
                        cnt += 1
                stats["matches"].append({"frame": ti, "matches": cnt,
                                         "mean_iou": float(M[rows, cols].mean())})
        if (ti + 1) % 50 == 0:
            print(f"  linked {ti + 1}/{len(files)} frames, merges={stats['merges']}", flush=True)

    # Assign compact canonical ids, preserving 0 = background.
    roots = sorted({uf.find(i) for i in uf.p})
    canon = {r: k + 1 for k, r in enumerate(roots)}
    stats["raw_ids"] = len(uf.p)
    stats["canonical_ids"] = len(canon)
    stats["merged_raw_ids"] = len(uf.p) - len(canon)
    stats["longest_raw_track"] = max(len(v) for v in raw_id_frames.values()) if raw_id_frames else 0

    os.makedirs(args.output, exist_ok=True)
    for name, mask in zip(files, all_masks):
        out = np.zeros_like(mask)
        for raw in np.unique(mask):
            raw = int(raw)
            if raw > 0:
                out[mask == raw] = canon[uf.find(raw)]
        Image.fromarray(out).save(os.path.join(args.output, name))

    # Diagnostics on the written sequence.
    prev = None
    agree = []
    new_ids = []
    lost_ids = []
    appear = defaultdict(list)
    for ti, name in enumerate(files):
        mask = _load(os.path.join(args.output, name))
        ids = set(np.unique(mask).tolist())
        for i in ids:
            appear[i].append(ti)
        if prev is not None:
            pa, pids = prev
            both = (mask > 0) & (pa > 0)
            agree.append(float((mask[both] == pa[both]).mean()) if both.any() else np.nan)
            new_ids.append(len(ids - pids))
            lost_ids.append(len(pids - ids))
        prev = (mask, ids)
    agree = np.array(agree)
    stats["after"] = {
        "adjacent_agreement_median": float(np.nanmedian(agree)),
        "adjacent_agreement_mean": float(np.nanmean(agree)),
        "frames_below_0.9": int((agree < 0.9).sum()),
        "new_ids_per_frame_median": int(np.median(new_ids)),
        "lost_ids_per_frame_median": int(np.median(lost_ids)),
        "ids_vanish_and_reappear": sum(
            1 for i, fr in appear.items()
            if i > 0 and len(fr) > 1 and any(np.diff(fr) > 1)),
    }
    with open(os.path.join(os.path.dirname(args.output.rstrip("/")),
                           "reassociate_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "matches"}, indent=2), flush=True)
    print("saved", args.output, flush=True)


if __name__ == "__main__":
    main()
