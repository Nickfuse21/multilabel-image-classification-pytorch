"""Benchmark on a public product catalog and build the bundled fashion model.

Uses 3,000 products from the Fashion Product Images (small) dataset on Hugging
Face (ashraq/fashion-product-images-small). Its category, gender, usage and
colour columns become 13 yes/no attributes. Images are downloaded, not stored
in this repository.

Measures:
  * tagging from a description alone (no labels),
  * the trained head, with cut-offs for automatic yes/no at 95 % precision,
  * 40 % of labels unknown: masked loss versus treating unknown as "absent",
  * 8 % of labels flipped: how many the audit finds, and how precisely.

    python scripts/fashion_benchmark.py --out models/fashion --report docs/benchmark.json
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tagger.audit import suspect_labels  # noqa: E402
from tagger.embed import Embedder  # noqa: E402
from tagger.metrics import average_precision  # noqa: E402
from tagger.model import HeadConfig, out_of_fold, train_tagger  # noqa: E402
from tagger.schema import dump_schema  # noqa: E402
from tagger.zeroshot import Attribute, zero_shot_scores  # noqa: E402

PARQUET = (
    "https://huggingface.co/datasets/ashraq/fashion-product-images-small/resolve/main/"
    "data/train-00000-of-00002-6cff4c59f91661c3.parquet"
)

# name, description, contrast description, rule on the catalog columns
ATTRIBUTES = [
    ("footwear", "shoes, sandals or flip flops", "clothing or accessories", lambda d: d.masterCategory == "Footwear"),
    (
        "topwear",
        "a shirt, t-shirt, top or kurta",
        "shoes, trousers or accessories",
        lambda d: d.subCategory == "Topwear",
    ),
    (
        "bottomwear",
        "trousers, jeans, shorts or a skirt",
        "a shirt, shoes or accessories",
        lambda d: d.subCategory == "Bottomwear",
    ),
    ("bag", "a handbag, backpack or wallet", "clothing or shoes", lambda d: d.subCategory == "Bags"),
    ("watch", "a wrist watch", "clothing or shoes", lambda d: d.subCategory == "Watches"),
    ("eyewear", "sunglasses", "clothing or shoes", lambda d: d.subCategory == "Eyewear"),
    ("for_women", "an item for women", "an item for men", lambda d: d.gender.isin(["Women", "Girls"])),
    ("sportswear", "sportswear", "everyday or formal wear", lambda d: d.usage == "Sports"),
    ("ethnic", "traditional Indian ethnic wear", "western wear", lambda d: d.usage == "Ethnic"),
    ("formal", "formal wear", "casual wear", lambda d: d.usage == "Formal"),
    ("black", "a black item", "a colourful item", lambda d: d.baseColour == "Black"),
    ("white", "a white item", "a dark or colourful item", lambda d: d.baseColour == "White"),
    ("blue", "a blue item", "an item that is not blue", lambda d: d.baseColour.isin(["Blue", "Navy Blue"])),
]


def load(n: int, cache: Path, embedder: Embedder):
    import pandas as pd
    from PIL import Image

    cache.mkdir(parents=True, exist_ok=True)
    parquet = cache / "products.parquet"
    if not parquet.exists():
        print("downloading catalog sample...", file=sys.stderr)
        urllib.request.urlretrieve(PARQUET, parquet)
    d = pd.read_parquet(parquet).sample(n, random_state=0).reset_index(drop=True)
    emb_file = cache / f"emb-{n}.npy"
    if emb_file.exists():
        emb = np.load(emb_file)
    else:
        print(f"embedding {n} images...", file=sys.stderr)
        emb = embedder.embed_images([Image.open(io.BytesIO(b["bytes"])) for b in d["image"]])
        np.save(emb_file, emb)
    y = np.stack([rule(d).values for *_, rule in ATTRIBUTES], 1).astype(np.float32)
    return emb, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--cache", default=".cache/fashion")
    ap.add_argument("--out", default="models/fashion")
    ap.add_argument("--report", default="docs/benchmark.json")
    a = ap.parse_args()

    embedder = Embedder()
    emb, y = load(a.n, Path(a.cache), embedder)
    names = [n for n, *_ in ATTRIBUTES]
    attrs = [Attribute(n, p, q) for n, p, q, _ in ATTRIBUTES]
    rng = np.random.default_rng(0)
    cfg = HeadConfig()

    zero = zero_shot_scores(emb, attrs, embedder)
    tagger, _ = train_tagger(emb, y, names, embedder.backbone, cfg)

    y_missing = y.copy()
    y_missing[rng.random(y.shape) < 0.4] = np.nan
    oof_masked = out_of_fold(emb, y_missing, cfg)
    oof_absent = out_of_fold(emb, np.nan_to_num(y_missing), cfg)

    flipped = rng.random(y.shape) < 0.08
    y_noisy = np.where(flipped, 1 - y, y)
    _, oof_noisy = train_tagger(emb, y_noisy, names, embedder.backbone, cfg)
    suspects = suspect_labels(oof_noisy, y_noisy, [str(i) for i in range(len(y))], names)

    def caught(items):
        return int(sum(flipped[int(s["image"]), names.index(s["attribute"])] for s in items))

    per = {}
    for j, n in enumerate(names):
        mt = tagger.meta.metrics["attributes"][n]
        per[n] = {
            "positive_rate": round(float(y[:, j].mean()), 3),
            "described_ap": round(average_precision(zero[:, j], y[:, j]), 3),
            "trained_ap": mt["ap"],
            "auto_share": mt["auto_share"],
            "auto_accuracy": mt["auto_accuracy"],
            "unknown40_masked_ap": round(average_precision(oof_masked[:, j], y[:, j]), 3),
            "unknown40_as_absent_ap": round(average_precision(oof_absent[:, j], y[:, j]), 3),
        }

    def mean(key):
        vals = [v[key] for v in per.values() if v[key] is not None]
        return round(float(np.mean(vals)), 3)

    report = {
        "dataset": "ashraq/fashion-product-images-small, 3,000 random products",
        "backbone": embedder.backbone,
        "mean": {k: mean(k) for k in next(iter(per.values()))},
        "audit": {
            "flipped_labels": int(flipped.sum()),
            "flagged": len(suspects),
            "precision_top_100": round(caught(suspects[:100]) / 100, 3),
            "precision_top_1000": round(caught(suspects[:1000]) / 1000, 3),
            "precision_all": round(caught(suspects) / max(len(suspects), 1), 3),
            "recall_all": round(caught(suspects) / int(flipped.sum()), 3),
        },
        "attributes": per,
    }
    tagger.save(Path(a.out))
    Path(a.out, "attributes.json").write_text(json.dumps(dump_schema(attrs), indent=2))
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("mean", "audit")}, indent=2))


if __name__ == "__main__":
    main()
