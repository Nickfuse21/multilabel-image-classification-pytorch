"""Label audit: the problems that make a catalog's tags untrustworthy.

1. Near-duplicate images (same photo re-uploaded, mirrored, re-cropped) whose
   labels disagree. One of them is wrong by definition.
2. Labels the model, trained without that image, confidently contradicts.
3. Unknown labels the model can fill confidently.

Everything is ranked so a person can work down a short list.
"""

from __future__ import annotations

import numpy as np


def duplicate_groups(emb: np.ndarray, threshold: float = 0.97) -> np.ndarray:
    """Group id per image; images in the same group are near-duplicates."""
    x = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    parent = np.arange(len(x))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, len(x), 512):  # blockwise to keep memory flat on big catalogs
        sims = x[start : start + 512] @ x.T
        rows, cols = np.where(sims >= threshold)
        for r, c in zip(rows + start, cols, strict=True):
            if r < c:
                parent[find(r)] = find(c)
    return np.array([find(i) for i in range(len(x))])


def duplicate_conflicts(groups: np.ndarray, y: np.ndarray, images: list[str], attributes: list[str]) -> list[dict]:
    out = []
    for g in np.unique(groups):
        members = np.where(groups == g)[0]
        if len(members) < 2:
            continue
        disagree = []
        for j, a in enumerate(attributes):
            vals = {float(v) for v in y[members, j] if not np.isnan(v)}
            if len(vals) > 1:
                disagree.append(a)
        out.append(
            {
                "images": [images[i] for i in members],
                "labels": {images[i]: _row(y[i], attributes) for i in members},
                "conflicts": disagree,
            }
        )
    out.sort(key=lambda d: -len(d["conflicts"]))
    return out


def _row(v: np.ndarray, attributes: list[str]) -> dict:
    return {a: (None if np.isnan(x) else int(x)) for a, x in zip(attributes, v, strict=True)}


def suspect_labels(oof: np.ndarray, y: np.ndarray, images: list[str], attributes: list[str]) -> list[dict]:
    """Labels that out-of-fold predictions contradict (confident learning).

    For each attribute, the bar for "the model is sure it is present" is the
    average probability it gives to images labelled present; likewise for
    absent. A label of 0 on an image that clears the "present" bar (or the
    reverse) is a suspect. Ranked by how far past the bar it is.
    """
    out = []
    for j, a in enumerate(attributes):
        known = ~np.isnan(y[:, j])
        p, given = oof[known, j], y[known, j]
        if given.min() == given.max():
            continue
        bar_yes = float(p[given == 1].mean())
        bar_no = float((1 - p[given == 0]).mean())
        idx = np.where(known)[0]
        for i, pi, g in zip(idx, p, given, strict=True):
            if g == 0 and pi >= bar_yes:
                margin = pi - bar_yes
            elif g == 1 and 1 - pi >= bar_no:
                margin = (1 - pi) - bar_no
            else:
                continue
            out.append(
                {
                    "image": images[i],
                    "attribute": a,
                    "given": int(g),
                    "p": round(float(pi), 3),
                    "margin": round(float(margin), 3),
                }
            )
    out.sort(key=lambda d: (-abs(d["p"] - d["given"]), -d["margin"]))
    return out


def fill_unknown(
    oof: np.ndarray, y: np.ndarray, images: list[str], attributes: list[str], cutoffs: dict[str, dict]
) -> list[dict]:
    out = []
    for j, a in enumerate(attributes):
        c = cutoffs[a]
        for i in np.where(np.isnan(y[:, j]))[0]:
            p = float(oof[i, j])
            value = 1 if p >= c["accept_yes"] else 0 if p <= c["accept_no"] else None
            out.append({"image": images[i], "attribute": a, "p": round(p, 3), "suggested": value})
    return out


def learnable(metrics: dict, min_lift: float = 0.05) -> list[str]:
    """Attributes the model predicts clearly better than chance (AP above the positive rate).

    On the others, the model disagreeing with a label says nothing about the label.
    """
    return [a for a, m in metrics["attributes"].items() if m["ap"] - m["baseline_ap"] >= min_lift]


def run_audit(emb, y, images, attributes, oof, cutoffs, metrics: dict, dup_threshold: float = 0.97) -> dict:
    groups = duplicate_groups(emb, dup_threshold)
    dups = duplicate_conflicts(groups, y, images, attributes)
    ok = learnable(metrics)
    fills = fill_unknown(oof, y, images, attributes, cutoffs)
    for f in fills:
        if f["attribute"] not in ok:
            f["suggested"] = None
    keep = [j for j, a in enumerate(attributes) if a in ok]
    suspects = suspect_labels(oof[:, keep], y[:, keep], images, [attributes[j] for j in keep]) if keep else []
    return {
        "learnable": ok,
        "not_learnable": [a for a in attributes if a not in ok],
        "duplicate_groups": len(dups),
        "conflicting_groups": sum(1 for d in dups if d["conflicts"]),
        "duplicates": dups,
        "suspects": suspects,
        "fills": fills,
        "fillable": sum(1 for f in fills if f["suggested"] is not None),
        "unknown": len(fills),
    }
