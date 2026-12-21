"""Label files with gaps.

Accepted formats:

* whitespace table without header: ``image_0.jpg 1 NA 0 1`` (attributes are
  named Attr1..AttrN unless you pass names),
* CSV with a header row: ``image,sleeveless,printed,...``.

Unknown values (``NA``, empty, ``-1``, ``?``) are kept as unknown, never turned
into "absent". Rows whose image file is missing are reported and left out;
version 1 silently replaced them with the next row's image, which trained on
duplicated samples.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
UNKNOWN = {"na", "nan", "", "-1", "?", "none", "null"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class LabelSet:
    images: list[str]  # file names relative to the image folder
    attributes: list[str]
    y: np.ndarray  # float32, shape (n, k), NaN where unknown
    missing_files: list[str]

    @property
    def known(self) -> np.ndarray:
        return ~np.isnan(self.y)

    def summary(self) -> dict:
        k = self.known
        pos = np.nansum(self.y, axis=0)
        return {
            "images": len(self.images),
            "missing_files": len(self.missing_files),
            "attributes": {
                a: {
                    "known": int(k[:, j].sum()),
                    "unknown": int((~k[:, j]).sum()),
                    "positive_rate": round(float(pos[j] / max(k[:, j].sum(), 1)), 3),
                }
                for j, a in enumerate(self.attributes)
            },
        }


def _value(token: str, where: str) -> float:
    t = token.strip().lower()
    if t in UNKNOWN:
        return np.nan
    if t in ("1", "1.0", "true", "yes", "y"):
        return 1.0
    if t in ("0", "0.0", "false", "no", "n"):
        return 0.0
    raise ValueError(f"{where}: expected 0, 1 or NA, got {token!r}")


def read_labels(path: str | Path, image_dir: str | Path, attributes: list[str] | None = None) -> LabelSet:
    path, image_dir = Path(path), Path(image_dir)
    text = path.read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path} is empty")
    rows: list[list[str]]
    if "," in lines[0]:
        rows = list(csv.reader(lines))
        header, rows = rows[0], rows[1:]
        names = attributes or [h.strip() for h in header[1:]]
    else:
        rows = [ln.split() for ln in lines]
        names = attributes or [f"Attr{i + 1}" for i in range(len(rows[0]) - 1)]
    images, ys, missing = [], [], []
    for i, row in enumerate(rows, start=1):
        if len(row) != len(names) + 1:
            raise ValueError(f"{path}:{i}: expected {len(names) + 1} columns, got {len(row)}")
        name = row[0].strip()
        if not (image_dir / name).exists():
            missing.append(name)
            continue
        images.append(name)
        ys.append([_value(v, f"{path}:{i}") for v in row[1:]])
    if missing:
        log.warning("%d labelled images are missing from %s: %s", len(missing), image_dir, ", ".join(missing[:5]))
    return LabelSet(images, names, np.array(ys, dtype=np.float32).reshape(-1, len(names)), missing)


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXT)
