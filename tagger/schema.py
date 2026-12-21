"""Attribute schema: names and, optionally, how to describe each in words.

``attributes.json``::

    [{"name": "sleeveless", "prompt": "a sleeveless top or dress", "negative": "a top or dress with sleeves"}]

Attributes with a prompt can be tagged before any labels exist; attributes with
labels get a trained head. Both can live in the same schema.
"""

from __future__ import annotations

import json
from pathlib import Path

from tagger.zeroshot import Attribute


def load_schema(path: str | Path | None, names: list[str]) -> list[Attribute]:
    described: dict[str, Attribute] = {}
    if path and Path(path).exists():
        for item in json.loads(Path(path).read_text()):
            described[item["name"]] = Attribute(item["name"], item.get("prompt", ""), item.get("negative", ""))
    attrs = [described.get(n, Attribute(n)) for n in names]
    attrs += [a for n, a in described.items() if n not in names]
    return attrs


def dump_schema(attrs: list[Attribute]) -> list[dict]:
    return [{"name": a.name, "prompt": a.prompt, "negative": a.negative} for a in attrs]
