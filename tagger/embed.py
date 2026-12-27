"""Image and text embeddings from SigLIP 2, cached on disk.

One model gives both sides: image vectors for the trained head, and text vectors
so an attribute can be described in words and tagged before anyone labels it.
Training a head on frozen vectors takes seconds on a CPU, so it can be retrained
every time labels are corrected.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_BACKBONE = os.getenv("TAGGER_BACKBONE", "google/siglip2-base-patch16-224")


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def on_white(im: Image.Image) -> Image.Image:
    """RGB with transparent areas white. A plain convert shows the hidden colour, usually black."""
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
    return im.convert("RGB")


class Embedder:
    def __init__(self, backbone: str = DEFAULT_BACKBONE, device: str = "cpu", batch_size: int = 32) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        self.torch = torch
        self.backbone = backbone
        self.device = device
        self.batch_size = batch_size
        self.model = AutoModel.from_pretrained(backbone).eval().to(device)
        self.processor = AutoProcessor.from_pretrained(backbone)
        self.logit_scale = float(self.model.logit_scale.detach().exp())
        self.logit_bias = float(self.model.logit_bias.detach())

    def _features(self, out):
        return out if isinstance(out, self.torch.Tensor) else out.pooler_output

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        vecs = []
        with self.torch.no_grad():
            for i in range(0, len(images), self.batch_size):
                batch = [on_white(im) for im in images[i : i + self.batch_size]]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                vecs.append(self._features(self.model.get_image_features(**inputs)).float().cpu().numpy())
        return _unit(np.concatenate(vecs)) if vecs else np.zeros((0, 768), np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            inputs = self.processor(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(
                self.device
            )
            return _unit(self._features(self.model.get_text_features(**inputs)).float().cpu().numpy())

    def embed_files(self, paths: list[Path], cache: Path | None = None, progress=None) -> np.ndarray:
        """Embeds files, reusing cached vectors for files whose bytes have not changed."""
        keys = [hashlib.sha1(p.read_bytes()).hexdigest() for p in paths]
        store: dict[str, np.ndarray] = {}
        if cache and cache.exists():
            data = np.load(cache, allow_pickle=False)
            if str(data["backbone"]) == self.backbone:
                store = dict(zip(data["keys"].tolist(), data["emb"], strict=True))
        todo = [i for i, k in enumerate(keys) if k not in store]
        for start in range(0, len(todo), self.batch_size):
            chunk = todo[start : start + self.batch_size]
            vecs = self.embed_images([Image.open(paths[i]) for i in chunk])
            for i, v in zip(chunk, vecs, strict=True):
                store[keys[i]] = v
            if progress:
                progress(min(start + self.batch_size, len(todo)), len(todo))
        if cache and todo:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, backbone=self.backbone, keys=np.array(list(store)), emb=np.stack(list(store.values())))
        return np.stack([store[k] for k in keys]).astype(np.float32)
