"""Train-and-audit in one step: embeddings, cross-validated head, label audit."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from tagger.audit import duplicate_groups, run_audit
from tagger.data import read_labels
from tagger.embed import Embedder
from tagger.model import HeadConfig, train_tagger
from tagger.schema import dump_schema, load_schema

log = logging.getLogger(__name__)


def build(
    labels: Path,
    images: Path,
    out: Path,
    schema: Path | None = None,
    embedder: Embedder | None = None,
    target_precision: float = 0.95,
    dup_threshold: float = 0.97,
    cfg: HeadConfig | None = None,
) -> dict:
    ls = read_labels(labels, images)
    embedder = embedder or Embedder()
    emb = embedder.embed_files([images / n for n in ls.images], cache=out / "embeddings.npz")
    groups = duplicate_groups(emb, dup_threshold)
    tagger, oof = train_tagger(
        emb, ls.y, ls.attributes, embedder.backbone, cfg, target_precision=target_precision, groups=groups
    )
    tagger.save(out)
    audit = run_audit(emb, ls.y, ls.images, ls.attributes, oof, tagger.meta.cutoffs, tagger.meta.metrics, dup_threshold)
    audit["summary"] = ls.summary()
    audit["metrics"] = tagger.meta.metrics
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    attrs = load_schema(schema, ls.attributes)
    (out / "attributes.json").write_text(json.dumps(dump_schema(attrs), indent=2))
    np.save(out / "oof.npy", oof)
    return audit
