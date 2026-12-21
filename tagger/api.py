"""HTTP API and web app.

POST /api/tag            images (multipart, up to 50) -> tags per image
                         optional ``describe``: lines of "name: description"
GET  /api/model          attributes, held-out quality, cut-offs
GET  /api/audit          label audit of the training catalog
POST /api/corrections    record a reviewer's decision (appended to corrections.csv)
"""

from __future__ import annotations

import csv
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from tagger import __version__
from tagger.zeroshot import Attribute

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("TAGGER_MODEL", ROOT / "models" / "fashion"))
AUDIT_DIR = Path(os.getenv("TAGGER_AUDIT", ROOT / "models" / "catalog"))
IMAGE_DIR = Path(os.getenv("TAGGER_IMAGES", ROOT / "images"))
CORRECTIONS = Path(os.getenv("TAGGER_CORRECTIONS", ROOT / "corrections.csv"))
MAX_IMAGES = 50
MAX_BYTES = 15 * 1024 * 1024


class Correction(BaseModel):
    image: str = Field(min_length=1, max_length=300)
    attribute: str = Field(min_length=1, max_length=100)
    value: int | None = Field(description="1, 0, or null to mark as unknown")
    note: str = Field(default="", max_length=500)


def parse_described(text: str | None) -> list[Attribute]:
    out = []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        name, _, desc = line.partition(":")
        name, desc = name.strip(), desc.strip()
        if not name or not desc:
            raise HTTPException(422, f"describe lines look like 'name: description', got {line!r}")
        neg = ""
        if " vs " in desc:
            desc, neg = (s.strip() for s in desc.split(" vs ", 1))
        out.append(Attribute(name[:60], desc[:200], neg[:200]))
    if len(out) > 20:
        raise HTTPException(422, "at most 20 described attributes")
    return out


def create_app(service=None) -> FastAPI:
    app = FastAPI(title="Catalog tagger", version=__version__)
    lock = threading.Lock()
    state = {"service": service}

    def svc():
        if state["service"] is None:
            with lock:
                if state["service"] is None:
                    from tagger.embed import Embedder
                    from tagger.service import TaggingService

                    state["service"] = TaggingService(MODEL_DIR, Embedder())
        return state["service"]

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "version": __version__, "model": MODEL_DIR.name, "loaded": state["service"] is not None}

    @app.get("/api/model")
    def model() -> dict:
        return svc().info()

    @app.post("/api/tag")
    async def tag(
        files: Annotated[list[UploadFile], File()],
        describe: Annotated[str | None, Form()] = None,
    ) -> dict:
        if len(files) > MAX_IMAGES:
            raise HTTPException(413, f"at most {MAX_IMAGES} images per request")
        extra = parse_described(describe)
        images, names = [], []
        for f in files:
            data = await f.read()
            if len(data) > MAX_BYTES:
                raise HTTPException(413, f"{f.filename} is over 15 MB")
            try:
                im = Image.open(io.BytesIO(data))
                im.load()
            except (UnidentifiedImageError, OSError) as e:
                raise HTTPException(422, f"{f.filename} is not an image") from e
            images.append(im)
            names.append(f.filename or f"image-{len(names) + 1}")
        started = time.perf_counter()
        tags = svc().tag(images, extra)
        return {
            "results": [{"file": n, "tags": t} for n, t in zip(names, tags, strict=True)],
            "seconds": round(time.perf_counter() - started, 2),
        }

    @app.get("/api/audit")
    def audit() -> dict:
        path = AUDIT_DIR / "audit.json"
        if not path.exists():
            raise HTTPException(404, "no audit yet: run `python -m tagger train` on a labels file")
        report = json.loads(path.read_text())
        report["decided"] = read_corrections()
        return report

    @app.post("/api/corrections", status_code=201)
    def correct(c: Correction) -> dict:
        new = not CORRECTIONS.exists()
        with lock, CORRECTIONS.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["image", "attribute", "value", "note", "at"])
            w.writerow([c.image, c.attribute, "NA" if c.value is None else c.value, c.note, int(time.time())])
        return {"ok": True}

    def read_corrections() -> dict[str, str]:
        if not CORRECTIONS.exists():
            return {}
        with CORRECTIONS.open() as f:
            return {f"{r['image']}|{r['attribute']}": r["value"] for r in csv.DictReader(f)}

    if IMAGE_DIR.exists():
        app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")
    web = ROOT / "web"
    if web.exists():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app


app = create_app()
