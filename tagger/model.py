"""Attribute head on frozen embeddings, trained with unknown labels masked out.

Decisions per attribute come in three kinds, the way catalog teams work:

* ``yes`` when the probability is above ``accept_yes`` (precision >= target),
* ``no`` when it is below ``accept_no`` (negative predictive value >= target),
* ``review`` in between, for a person to decide.

Both cut-offs are chosen on out-of-fold predictions, so they reflect data the
head did not train on.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn


@dataclass
class HeadConfig:
    hidden: int = 256
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-3
    epochs: int = 300
    seed: int = 0


@dataclass
class Cutoffs:
    decision: float = 0.5  # best F1, used when a plain yes/no is needed
    accept_yes: float = 1.01  # above this: confident yes (1.01 = never)
    accept_no: float = -0.01  # below this: confident no (-0.01 = never)


@dataclass
class TaggerMeta:
    backbone: str
    attributes: list[str]
    mean: list[float]
    std: list[float]
    config: dict
    cutoffs: dict[str, dict]
    target_precision: float
    metrics: dict = field(default_factory=dict)


def _net(dim: int, k: int, cfg: HeadConfig) -> nn.Module:
    if cfg.hidden:
        return nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(dim, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, k),
        )
    return nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(dim, k))


def masked_bce(logits: torch.Tensor, y: torch.Tensor, known: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    """BCE over known labels only, averaged over the known count.

    Version 1 multiplied by the mask and then took the mean over every cell, so
    each batch's loss shrank with the number of unknowns in it.
    """
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
    return (loss * known).sum() / known.sum().clamp(min=1)


def fit_head(x: np.ndarray, y: np.ndarray, cfg: HeadConfig) -> nn.Module:
    """x is already standardised; y has NaN for unknown."""
    torch.manual_seed(cfg.seed)
    known = ~np.isnan(y)
    yz = np.nan_to_num(y)
    pos = (yz * known).sum(0)
    neg = ((1 - yz) * known).sum(0)
    # sqrt of the class ratio: lifts rare attributes without flooding them with false positives
    pos_weight = torch.tensor(np.sqrt(np.maximum(neg, 1) / np.maximum(pos, 1)), dtype=torch.float32)
    net = _net(x.shape[1], y.shape[1], cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    xt, yt, kt = (torch.tensor(a, dtype=torch.float32) for a in (x, yz, known))
    net.train()
    for _ in range(cfg.epochs):
        loss = masked_bce(net(xt), yt, kt, pos_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def predict_head(net: nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(x, dtype=torch.float32))).numpy()


def folds(n: int, k: int, seed: int = 0) -> list[np.ndarray]:
    idx = np.random.default_rng(seed).permutation(n)
    return [idx[i::k] for i in range(k)]


def out_of_fold(
    x: np.ndarray, y: np.ndarray, cfg: HeadConfig, k: int = 5, groups: np.ndarray | None = None
) -> np.ndarray:
    """Every image gets a prediction from a head that never saw it.

    ``groups`` keeps near-duplicates in the same fold; otherwise an image's twin
    in the training folds leaks the answer and the scores look better than they are.
    """
    n = len(x)
    if groups is None:
        groups = np.arange(n)
    uniq = np.unique(groups)
    oof = np.zeros(y.shape, dtype=np.float32)
    for f in folds(len(uniq), k, cfg.seed):
        test = np.isin(groups, uniq[f])
        mu, sd = x[~test].mean(0), x[~test].std(0) + 1e-6
        net = fit_head((x[~test] - mu) / sd, y[~test], cfg)
        oof[test] = predict_head(net, (x[test] - mu) / sd)
    return oof


def choose_cutoffs(p: np.ndarray, y: np.ndarray, target: float) -> Cutoffs:
    """p, y for one attribute over known labels."""
    order = np.argsort(-p)
    ps, ys = p[order], y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    pos = ys.sum()
    f1 = 2 * tp / (tp + fp + pos + 1e-9)
    best = int(np.argmax(f1))
    decision = float(ps[best])
    # highest-coverage cut where precision stays at target (need a handful of examples)
    precision = tp / (tp + fp)
    ok = np.where((precision >= target) & (np.arange(1, len(ps) + 1) >= 5))[0]
    accept_yes = float(ps[ok.max()]) if len(ok) else 1.01
    # Confident "no": scores below the cut must be negatives at the target rate, and
    # the cut may hide at most (1 - target) of all positives. Without the second
    # rule a rare attribute gets marked "no" everywhere, because almost everything
    # is a negative.
    asc = np.argsort(p)
    pa, ya = p[asc], y[asc]
    tn = np.cumsum(1 - ya)
    fn = np.cumsum(ya)
    npv = tn / (tn + fn)
    ok = np.where((npv >= target) & (fn <= (1 - target) * max(pos, 1)) & (np.arange(1, len(pa) + 1) >= 5))[0]
    accept_no = float(pa[ok.max()]) if len(ok) else -0.01
    # keep the bands ordered: no <= decision <= yes
    accept_no = min(accept_no, decision)
    accept_yes = max(accept_yes, decision)
    return Cutoffs(decision, accept_yes, accept_no)


class Tagger:
    def __init__(self, net: nn.Module, meta: TaggerMeta) -> None:
        self.net = net
        self.meta = meta
        self.mean = np.array(meta.mean, dtype=np.float32)
        self.std = np.array(meta.std, dtype=np.float32)

    @property
    def attributes(self) -> list[str]:
        return self.meta.attributes

    def probabilities(self, emb: np.ndarray) -> np.ndarray:
        return predict_head(self.net, (emb - self.mean) / self.std)

    def decide(self, probs: np.ndarray) -> list[dict]:
        out = []
        for row in probs:
            tags = {}
            for a, p in zip(self.attributes, row, strict=True):
                c = self.meta.cutoffs[a]
                status = "yes" if p >= c["accept_yes"] else "no" if p <= c["accept_no"] else "review"
                tags[a] = {"p": round(float(p), 4), "status": status, "guess": bool(p >= c["decision"])}
            out.append(tags)
        return out

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "head.pt")
        (folder / "tagger.json").write_text(json.dumps(asdict(self.meta), indent=2))

    @classmethod
    def load(cls, folder: Path) -> Tagger:
        meta = TaggerMeta(**json.loads((folder / "tagger.json").read_text()))
        cfg = HeadConfig(**meta.config)
        net = _net(len(meta.mean), len(meta.attributes), cfg)
        net.load_state_dict(torch.load(folder / "head.pt", map_location="cpu", weights_only=True))
        return cls(net.eval(), meta)


def train_tagger(
    emb: np.ndarray,
    y: np.ndarray,
    attributes: list[str],
    backbone: str,
    cfg: HeadConfig | None = None,
    target_precision: float = 0.95,
    groups: np.ndarray | None = None,
    k: int = 5,
) -> tuple[Tagger, np.ndarray]:
    """Cross-validates for cut-offs and metrics, then fits the final head on everything."""
    from tagger.metrics import evaluate

    cfg = cfg or HeadConfig()
    oof = out_of_fold(emb, y, cfg, k=k, groups=groups)
    cutoffs = {}
    for j, a in enumerate(attributes):
        m = ~np.isnan(y[:, j])
        cutoffs[a] = asdict(choose_cutoffs(oof[m, j], y[m, j], target_precision))
    metrics = evaluate(oof, y, attributes, cutoffs)
    mu, sd = emb.mean(0), emb.std(0) + 1e-6
    net = fit_head((emb - mu) / sd, y, cfg)
    meta = TaggerMeta(backbone, attributes, mu.tolist(), sd.tolist(), asdict(cfg), cutoffs, target_precision, metrics)
    return Tagger(net, meta), oof
