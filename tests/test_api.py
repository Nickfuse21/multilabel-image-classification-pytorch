import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tagger import api as api_mod
from tagger.model import HeadConfig, train_tagger
from tagger.service import TaggingService
from tagger.zeroshot import Attribute, zero_shot_scores


class FakeEmbedder:
    """Colour of the image as the embedding: red images are 'red'."""

    backbone = "fake"
    logit_scale = 10.0

    def embed_images(self, images):
        v = np.array([np.asarray(im.convert("RGB").resize((4, 4)), np.float32).mean((0, 1)) / 255 for im in images])
        v = np.concatenate([v, np.ones((len(v), 1), np.float32)], 1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def embed_texts(self, texts):
        table = {"red": [1, 0, 0, 0.3], "green": [0, 1, 0, 0.3], "blue": [0, 0, 1, 0.3]}
        v = np.array([next((table[k] for k in table if k in t), [0.3, 0.3, 0.3, 1]) for t in texts], np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def png(color):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture()
def model_dir(tmp_path):
    rng = np.random.default_rng(0)
    colours = rng.random((300, 3)).astype(np.float32)
    ims = [Image.new("RGB", (8, 8), tuple(int(c * 255) for c in row)) for row in colours]
    emb = FakeEmbedder().embed_images(ims)
    y = (colours[:, :1] > 0.6).astype(np.float32)
    tagger, _ = train_tagger(emb, y, ["reddish"], "fake", HeadConfig(hidden=0, epochs=300, lr=1e-2))
    out = tmp_path / "model"
    tagger.save(out)
    (out / "attributes.json").write_text(json.dumps([{"name": "greenish", "prompt": "green", "negative": "red"}]))
    (out / "audit.json").write_text(json.dumps({"duplicates": [], "suspects": []}))
    return out


@pytest.fixture()
def client(model_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(api_mod, "AUDIT_DIR", model_dir)
    monkeypatch.setattr(api_mod, "CORRECTIONS", tmp_path / "corrections.csv")
    service = TaggingService(model_dir, FakeEmbedder())
    with TestClient(api_mod.create_app(service)) as c:
        yield c


def test_tag_trained_and_described_attributes(client):
    files = [
        ("files", ("red.png", png((230, 20, 20)), "image/png")),
        ("files", ("green.png", png((20, 230, 20)), "image/png")),
    ]
    r = client.post("/api/tag", files=files, data={"describe": "bluish: blue vs red"})
    assert r.status_code == 200, r.text
    red, green = r.json()["results"]
    assert red["tags"]["reddish"]["guess"] and not green["tags"]["reddish"]["guess"]
    assert green["tags"]["greenish"]["guess"] and green["tags"]["greenish"]["status"] == "review"
    assert "bluish" in red["tags"]


def test_rejects_non_images_and_bad_descriptions(client):
    r = client.post("/api/tag", files=[("files", ("x.png", b"not an image", "image/png"))])
    assert r.status_code == 422
    r = client.post(
        "/api/tag", files=[("files", ("a.png", png("red"), "image/png"))], data={"describe": "no colon here"}
    )
    assert r.status_code == 422


def test_model_info_and_audit(client):
    info = client.get("/api/model").json()
    assert info["trained"][0]["name"] == "reddish" and info["described"][0]["name"] == "greenish"
    assert client.get("/api/audit").json()["decided"] == {}


def test_corrections_are_recorded(client):
    r = client.post("/api/corrections", json={"image": "a.jpg", "attribute": "Attr1", "value": 1})
    assert r.status_code == 201
    client.post("/api/corrections", json={"image": "b.jpg", "attribute": "Attr2", "value": None})
    assert client.get("/api/audit").json()["decided"] == {"a.jpg|Attr1": "1", "b.jpg|Attr2": "NA"}
    assert client.post("/api/corrections", json={"image": "", "attribute": "x", "value": 1}).status_code == 422


def test_zero_shot_contrast_prefers_the_described_colour():
    emb = FakeEmbedder()
    img = emb.embed_images([Image.new("RGB", (4, 4), (250, 10, 10)), Image.new("RGB", (4, 4), (10, 10, 250))])
    s = zero_shot_scores(img, [Attribute("red", "red", "blue")], emb)
    assert s[0, 0] > 0 > s[1, 0]
