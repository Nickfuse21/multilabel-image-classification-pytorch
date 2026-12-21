"""Tag by description: attributes written in words, no labels needed.

Each attribute has a prompt for "present" and, optionally, one for "absent".
The score is how much closer the image sits to the first than to the second,
which works far better than a single prompt with a fixed cut-off. Once a few
dozen labels exist, ``calibrate`` turns scores into probabilities and the
trained head takes over (see ``model.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Attribute:
    name: str
    prompt: str = ""
    negative: str = ""

    def texts(self) -> tuple[str, str]:
        pos = self.prompt or self.name.replace("_", " ")
        neg = self.negative or "a product photo"
        return f"a product photo of {pos}", f"a product photo of {neg}" if self.negative else neg


def zero_shot_scores(img: np.ndarray, attrs: list[Attribute], embedder) -> np.ndarray:
    """(n_images, n_attributes) contrast scores; higher means more likely present."""
    texts = [t for a in attrs for t in a.texts()]
    txt = embedder.embed_texts(texts)
    sims = img @ txt.T
    return (sims[:, 0::2] - sims[:, 1::2]) * embedder.logit_scale


def to_probability(scores: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-scores))


def calibrate(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Platt scaling a, b on known labels so that sigmoid(a * s + b) is a probability."""
    import torch

    s = torch.tensor(scores, dtype=torch.float32)
    t = torch.tensor(y, dtype=torch.float32)
    a = torch.ones(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], max_iter=100)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a * s + b, t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(a), float(b)
