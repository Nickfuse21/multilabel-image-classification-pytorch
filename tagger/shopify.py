"""Tags a Shopify product export and writes a file the store can import.

Shopify overwrites every column that an import file contains, and a blank cell
blanks the field. So the import file holds only Title, handle and Tags, keeps the
tags a product already has, and leaves out products whose tags do not change.

Only tags the model is sure of go into the import file. The doubtful ones, and
existing tags the photo contradicts, go to a review file. A person fills in its
``decision`` column and ``apply_review`` turns that into a second import file.
"""

from __future__ import annotations

import csv
import io
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from tagger import __version__

# Shopify renamed its CSV columns; exports with either set of names are in use.
HANDLE = ("Handle", "URL handle")
IMAGE = ("Image Src", "Product image URL")
POSITION = ("Image Position", "Image position")
MAX_TAGS = 250  # per product, Shopify's limit
MAX_BYTES = 20 * 1024 * 1024
REVIEW_COLUMNS = ["Attribute", "Why", "Probability", "Suggestion", "Decision", "Image", "Tags"]


@dataclass
class Product:
    handle: str
    title: str = ""
    tags: list[str] = field(default_factory=list)
    image: str = ""
    position: float = float("inf")


@dataclass
class Result:
    products: int = 0
    changed: int = 0
    added: int = 0
    review: int = 0
    no_image: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)  # (handle, what went wrong)


def split_tags(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def _column(names: list[str], options: tuple[str, ...], path: Path) -> str:
    for o in options:
        if o in names:
            return o
    raise ValueError(f"{path} has no {' or '.join(repr(o) for o in options)} column; is it a Shopify product export?")


def read_export(path: str | Path) -> tuple[list[Product], str]:
    """Products in file order with their first image, and the name of the handle column.

    A product spans several rows (variants, extra images). Title and Tags are on
    its first row.
    """
    path = Path(path)
    products: dict[str, Product] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = list(reader.fieldnames or [])
        handle_col, image_col = _column(names, HANDLE, path), _column(names, IMAGE, path)
        _column(names, ("Title",), path)
        # Without the current tags the import would replace them with ours.
        _column(names, ("Tags",), path)
        position_col = next((c for c in POSITION if c in names), None)
        for row in reader:
            handle = (row[handle_col] or "").strip()
            if not handle:
                continue
            p = products.setdefault(handle, Product(handle))
            p.title = p.title or (row["Title"] or "").strip()
            p.tags = p.tags or split_tags(row["Tags"] or "")
            url = (row[image_col] or "").strip()
            if url:
                try:
                    position = float(row[position_col]) if position_col else 0.0
                except (TypeError, ValueError):
                    position = 1e9
                if not p.image or position < p.position:
                    p.image, p.position = url, position
    return list(products.values()), handle_col


def small_url(url: str, width: int = 512) -> str:
    """Shopify's image server resizes on request, which saves most of the download."""
    parts = urllib.parse.urlsplit(url)
    if parts.hostname != "cdn.shopify.com":
        return url
    query = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query) if k != "width"]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode([*query, ("width", width)])))


def fetch_image(url: str, timeout: float = 20, tries: int = 3, pause: float = 1.0) -> Image.Image:
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise ValueError("not an http or https address")
    request = urllib.request.Request(small_url(url), headers={"User-Agent": f"catalog-tagger/{__version__}"})
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as r:
                data = r.read(MAX_BYTES + 1)
            break
        except urllib.error.HTTPError as e:
            if attempt == tries or (e.code != 429 and e.code < 500):
                raise
        except OSError:  # timeouts and dropped connections
            if attempt == tries:
                raise
        time.sleep(pause * attempt)
    if len(data) > MAX_BYTES:
        raise ValueError(f"image is over {MAX_BYTES // 2**20} MB")
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


def tag_name(attribute: str, rename: dict[str, str]) -> str:
    return rename.get(attribute, attribute.replace("_", " "))


def _import_writer(f, handle_col: str):
    w = csv.writer(f)
    w.writerow(["Title", handle_col, "Tags"])
    return w


def tag_export(
    export: str | Path,
    out: str | Path,
    review: str | Path,
    service,
    rename: dict[str, str] | None = None,
    fetch=fetch_image,
    batch: int = 32,
    workers: int = 8,
    progress=None,
) -> Result:
    """Writes ``out`` (ready to import) and ``review`` (for a person)."""
    rename = rename or {}
    products, handle_col = read_export(export)
    res = Result(products=len(products), no_image=sum(not p.image for p in products))
    todo = [p for p in products if p.image]

    def load(p: Product):
        try:
            return p, fetch(p.image), ""
        except Exception as e:  # one bad image must not stop a catalog of thousands
            return p, None, str(e) or type(e).__name__

    with (
        open(out, "w", newline="", encoding="utf-8") as f_out,
        open(review, "w", newline="", encoding="utf-8-sig") as f_review,  # the mark makes Excel read UTF-8
        ThreadPoolExecutor(workers) as pool,
    ):
        w_out, w_review = _import_writer(f_out, handle_col), csv.writer(f_review)
        w_review.writerow(["Title", handle_col, *REVIEW_COLUMNS])
        for start in range(0, len(todo), batch):
            loaded = list(pool.map(load, todo[start : start + batch]))
            res.failed += [(p.handle, error) for p, im, error in loaded if im is None]
            ready = [(p, im) for p, im, _ in loaded if im is not None]
            for (p, _), decided in zip(ready, service.tag([im for _, im in ready]) if ready else [], strict=True):
                have = {t.lower() for t in p.tags}
                add, ask = [], []
                for attribute, t in decided.items():
                    name = tag_name(attribute, rename)
                    present = name.lower() in have
                    if t["status"] == "yes" and not present:
                        add.append(name)
                        have.add(name.lower())
                    elif t["status"] == "no" and present:
                        ask.append((name, "tagged in the store, not in the photo", t["p"], "no"))
                    elif t["status"] == "review" and not present and t["guess"]:
                        ask.append((name, "not sure", t["p"], "yes"))
                add = add[: max(0, MAX_TAGS - len(p.tags))]
                tags = ", ".join([*p.tags, *add])
                if add:
                    w_out.writerow([p.title, p.handle, tags])
                    res.changed += 1
                    res.added += len(add)
                for name, why, prob, guess in ask:
                    w_review.writerow([p.title, p.handle, name, why, prob, guess, "", p.image, tags])
                res.review += len(ask)
            if progress:
                progress(min(start + batch, len(todo)), len(todo))
    return res


def _decisions(rows: Iterable[dict]) -> Iterator[tuple[dict, bool]]:
    for n, r in enumerate(rows, start=2):
        d = (r["Decision"] or "").strip().lower()
        if d in ("yes", "y", "1", "true"):
            yield r, True
        elif d in ("no", "n", "0", "false"):
            yield r, False
        elif d:
            raise ValueError(f"line {n}: Decision should be yes, no or empty, got {r['Decision']!r}")


def apply_review(review: str | Path, out: str | Path) -> int:
    """Import file from a filled-in review file. Returns how many products change."""
    review = Path(review)
    with review.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = list(reader.fieldnames or [])
        handle_col = _column(names, HANDLE, review)
        if missing := {"Title", "Attribute", "Decision", "Tags"} - set(names):
            raise ValueError(f"{review} has no {', '.join(sorted(missing))} column; is it a review file?")
        before: dict[str, tuple[str, list[str]]] = {}
        after: dict[str, list[str]] = {}
        for r, yes in _decisions(reader):
            handle, name = r[handle_col], r["Attribute"]
            before.setdefault(handle, (r["Title"], split_tags(r["Tags"])))
            tags = after.setdefault(handle, list(before[handle][1]))
            present = name.lower() in {t.lower() for t in tags}
            if yes and not present and len(tags) < MAX_TAGS:
                tags.append(name)
            elif not yes and present:
                after[handle] = [t for t in tags if t.lower() != name.lower()]
    changed = [h for h in after if after[h] != before[h][1]]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = _import_writer(f, handle_col)
        for h in changed:
            w.writerow([before[h][0], h, ", ".join(after[h])])
    return len(changed)
