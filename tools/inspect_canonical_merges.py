"""Sanity-check merged DEVA IDs produced by 2D mask canonicalisation.

For every canonical ID this script lists the raw IDs it absorbed and compares
their pixel-level spatial overlap on frames where more than one raw ID is
present.  Correct identity drift produces complementary, non-overlapping
fragments with matching appearance; false merges usually show simultaneous,
overlapping masks that belong to different objects.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tools.reassociate_2d_masks import _load, _region_map  # noqa: E402


def load_mapping(mask_dir):
    raw = sorted(f for f in os.listdir(mask_dir) if f.lower().endswith(".png"))
    parent = None
    canon = None
    for f in raw:
        r = _load(os.path.join(mask_dir, f)).astype(np.int32)
        c = _load(os.path.join(mask_dir, f)).astype(np.int32)
        parent = {int(i): int(i) for i in np.unique(r) if i > 0}
        # Use canonicalisation to obtain roots (same algorithm, threshold).
        break
    return raw


def inspect(raw_dir, canon_dir, iou_threshold, top=20):
    raw_files = sorted(f for f in os.listdir(raw_dir)
                       if f.lower().endswith(".png"))
    can_files = sorted(f for f in os.listdir(canon_dir)
                       if f.lower().endswith(".png"))
    assert raw_files == can_files, "raw/canonical mask file names differ"

    # Build canonical mapping using the same union-find as the main tool.
    from scipy.optimize import linear_sum_assignment
    from tools.reassociate_2d_masks import UF
    uf = UF()
    prev = None
    for f in raw_files:
        mask = _load(os.path.join(raw_dir, f))
        if mask.ndim == 3:
            mask = mask[..., 0]
        regions, _ = _region_map(mask)
        ids = sorted(regions)
        for i in ids:
            uf.add(int(i))
        if prev is not None:
            pr, pi = prev
            M = np.zeros((len(pi), len(ids)), dtype=np.float64)
            for a, ia in enumerate(pi):
                ra = pr[ia]
                for b, ib in enumerate(ids):
                    rb = regions[ib]
                    inter = np.logical_and(ra, rb).sum()
                    union = np.logical_or(ra, rb).sum()
                    if union:
                        M[a, b] = inter / union
            rows, cols = linear_sum_assignment(-M)
            for r, c in zip(rows, cols):
                if M[r, c] >= iou_threshold:
                    uf.union(int(pi[r]), int(ids[c]))
        prev = (regions, ids)

    members = defaultdict(set)
    for i in uf.p:
        members[uf.find(i)].add(i)
    merged = {r: sorted(ids) for r, ids in members.items() if len(ids) > 1}
    merged = dict(sorted(merged.items(), key=lambda kv: -len(kv[1])))

    # For each merged group, measure how often component raw IDs coexist in
    # the same frame, and their average IoU in those frames.
    details = []
    for root, ids in list(merged.items())[:top]:
        idset = set(ids)
        coexist = 0
        overlap = []
        separated = 0
        for f in raw_files:
            mask = _load(os.path.join(raw_dir, f))
            if mask.ndim == 3:
                mask = mask[..., 0]
            present = [i for i in ids if (mask == i).any()]
            if len(present) > 1:
                coexist += 1
                regs, _ = _region_map(mask)
                for a in range(len(present)):
                    for b in range(a + 1, len(present)):
                        ra, rb = regs[present[a]], regs[present[b]]
                        inter = np.logical_and(ra, rb).sum()
                        union = np.logical_or(ra, rb).sum()
                        overlap.append(inter / max(union, 1))
            else:
                separated += 1
        details.append({
            "root": root, "raw_ids": ids,
            "frames_with_multiple_raw_ids": coexist,
            "frames_with_single_raw_id": separated,
            "mean_coexistence_iou": float(np.mean(overlap)) if overlap else None,
            "max_coexistence_iou": float(np.max(overlap)) if overlap else None,
            "verdict_hint": ("likely_false_merge"
                             if overlap and np.mean(overlap) > 0.1
                             else "likely_true_drift"),
        })
    return {"n_raw_ids": len(uf.p), "n_canonical_ids": len(members),
            "n_merged_groups": len(merged), "top_groups": details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/lerf/figurines/object_mask")
    ap.add_argument("--canonical", default="data/lerf/figurines/object_mask_canonical")
    ap.add_argument("--iou-threshold", type=float, default=0.2)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default="logs/3scene/canonical_merge_inspection.json")
    args = ap.parse_args()
    result = inspect(args.raw, args.canonical, args.iou_threshold, args.top)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print("saved", args.out, file=sys.stderr)


if __name__ == "__main__":
    main()
