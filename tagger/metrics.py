from __future__ import annotations

import numpy as np


def average_precision(p: np.ndarray, y: np.ndarray) -> float:
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    return float((precision * ys).sum() / ys.sum())


def evaluate(p: np.ndarray, y: np.ndarray, attributes: list[str], cutoffs: dict[str, dict]) -> dict:
    """Per-attribute quality on held-out predictions.

    ``baseline_ap`` is the positive rate: what average precision random scores
    get. An attribute is only worth automating when ``ap`` is well above it.
    """
    per = {}
    for j, a in enumerate(attributes):
        m = ~np.isnan(y[:, j])
        pj, yj = p[m, j], y[m, j]
        c = cutoffs[a]
        guess = pj >= c["decision"]
        tp = float((guess & (yj == 1)).sum())
        f1 = 2 * tp / (guess.sum() + yj.sum()) if (guess.sum() + yj.sum()) else 0.0
        yes = pj >= c["accept_yes"]
        no = pj <= c["accept_no"]
        auto = yes | no
        correct = (yes & (yj == 1)) | (no & (yj == 0))
        per[a] = {
            "known": int(m.sum()),
            "positive_rate": round(float(yj.mean()), 3),
            "ap": round(average_precision(pj, yj), 3),
            "baseline_ap": round(float(yj.mean()), 3),
            "f1": round(float(f1), 3),
            "auto_share": round(float(auto.mean()), 3),
            "auto_accuracy": round(float(correct.sum() / auto.sum()), 3) if auto.sum() else None,
        }
    lift = [v["ap"] - v["baseline_ap"] for v in per.values()]
    return {
        "attributes": per,
        "mean_ap": round(float(np.nanmean([v["ap"] for v in per.values()])), 3),
        "mean_ap_lift": round(float(np.nanmean(lift)), 3),
        "auto_share": round(float(np.mean([v["auto_share"] for v in per.values()])), 3),
    }
