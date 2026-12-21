"""Tagging for new images: trained head where labels existed, descriptions otherwise."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from tagger.model import Tagger
from tagger.zeroshot import Attribute, to_probability, zero_shot_scores


class TaggingService:
    def __init__(self, model_dir: Path, embedder) -> None:
        self.model_dir = model_dir
        self.embedder = embedder
        self.tagger = Tagger.load(model_dir)
        schema = model_dir / "attributes.json"
        items = json.loads(schema.read_text()) if schema.exists() else []
        self.described = [Attribute(**i) for i in items if i["name"] not in self.tagger.attributes and i.get("prompt")]
        self.audit_path = model_dir / "audit.json"

    def info(self) -> dict:
        m = self.tagger.meta
        return {
            "backbone": m.backbone,
            "trained": [
                {"name": a, **m.metrics.get("attributes", {}).get(a, {}), "cutoffs": m.cutoffs[a]} for a in m.attributes
            ],
            "described": [{"name": a.name, "prompt": a.prompt, "negative": a.negative} for a in self.described],
            "target_precision": m.target_precision,
        }

    def tag(self, images: list[Image.Image], extra: list[Attribute] | None = None) -> list[dict]:
        emb = self.embedder.embed_images(images)
        results = self.tagger.decide(self.tagger.probabilities(emb))
        described = self.described + (extra or [])
        if described:
            probs = to_probability(zero_shot_scores(emb, described, self.embedder))
            for row, ps in zip(results, probs, strict=True):
                for a, p in zip(described, ps, strict=True):
                    # Uncalibrated: shown as a guess, never auto-accepted.
                    row[a.name] = {
                        "p": round(float(p), 4),
                        "status": "review",
                        "guess": bool(p >= 0.5),
                        "described": True,
                    }
        return results
