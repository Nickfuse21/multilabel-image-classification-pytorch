import csv
import io
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from tagger import shopify
from tagger.__main__ import main
from tagger.embed import on_white
from tagger.shopify import apply_review, fetch_image, read_export, small_url, tag_export

EXPORT = """\
Handle,Title,Body (HTML),Tags,Option1 Value,Variant Price,Image Src,Image Position
shoe,"Shoe, red","<p>Nice</p>","sale, New In",S,10,http://x/back.jpg,2
shoe,,,,M,10,http://x/front.jpg,1
bag,Bag,,"Bag, leather",,20,http://x/bag.jpg,1
hat,Hat,,,,5,,
sari,साड़ी,,,,50,http://x/sari.jpg,1
gone,Gone,,x,,5,http://x/gone.jpg,1
"""


def tag(p, status):
    return {"p": p, "status": status, "guess": p >= 0.5}


class FakeService:
    """Decides by the image's file name, which the fake download returns instead of an image."""

    answers = {
        "http://x/front.jpg": {"footwear": tag(0.99, "yes"), "bag": tag(0.01, "no"), "for_women": tag(0.7, "review")},
        "http://x/bag.jpg": {"footwear": tag(0.01, "no"), "bag": tag(0.99, "yes"), "for_women": tag(0.3, "review")},
        "http://x/sari.jpg": {"footwear": tag(0.01, "no"), "bag": tag(0.01, "no"), "for_women": tag(0.99, "yes")},
    }

    def tag(self, images):
        return [self.answers[u] for u in images]


def fake_fetch(url):
    if "gone" in url:
        raise OSError("HTTP Error 404: Not Found")
    return url


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture()
def run(tmp_path):
    def go(text=EXPORT, **kw):
        (tmp_path / "e.csv").write_text(text, encoding="utf-8")
        out, review = tmp_path / "out.csv", tmp_path / "review.csv"
        r = tag_export(tmp_path / "e.csv", out, review, FakeService(), fetch=fake_fetch, **kw)
        return r, rows(out), rows(review)

    return go


def test_export_rows_become_products_with_their_first_image(tmp_path):
    (tmp_path / "e.csv").write_text(EXPORT, encoding="utf-8-sig")
    products, handle_col = read_export(tmp_path / "e.csv")
    assert handle_col == "Handle"
    assert [p.handle for p in products] == ["shoe", "bag", "hat", "sari", "gone"]
    assert products[0].title == "Shoe, red" and products[0].tags == ["sale", "New In"]
    assert products[0].image == "http://x/front.jpg"


def test_import_file_keeps_tags_and_holds_only_changed_products(run):
    r, out, _ = run(batch=2, rename={"for_women": "Women"})
    assert out == [
        {"Title": "Shoe, red", "Handle": "shoe", "Tags": "sale, New In, footwear"},
        {"Title": "साड़ी", "Handle": "sari", "Tags": "Women"},
    ]  # bag already has "Bag": the case differs, the tag does not
    assert (r.products, r.changed, r.added, r.no_image) == (5, 2, 2, 1)
    assert r.failed == [("gone", "HTTP Error 404: Not Found")]


def test_new_column_names(run):
    text = EXPORT.replace("Handle,", "URL handle,").replace("Image Src", "Product image URL")
    _, out, review = run(text)
    assert out[0]["URL handle"] == "shoe" and review[0]["URL handle"] == "shoe"


def test_doubtful_and_contradicted_tags_go_to_review(run):
    _, _, review = run(EXPORT.replace("sale, New In", "sale, Bag"))
    got = [(r["Handle"], r["Attribute"], r["Suggestion"], r["Decision"]) for r in review]
    assert got == [("shoe", "bag", "no", ""), ("shoe", "for women", "yes", "")]


def test_reviewed_decisions_build_on_the_first_import(run, tmp_path):
    _, _, review = run(EXPORT.replace("sale, New In", "sale, Bag"))
    review[0]["Decision"], review[1]["Decision"] = "no", " Yes "
    path, out = tmp_path / "done.csv", tmp_path / "second.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, review[0])
        w.writeheader()
        w.writerows(review)
    assert apply_review(path, out) == 1
    assert rows(out) == [{"Title": "Shoe, red", "Handle": "shoe", "Tags": "sale, footwear, for women"}]


def test_undecided_and_unchanged_products_are_left_out_and_typos_refused(run, tmp_path):
    run()
    text = (tmp_path / "review.csv").read_text(encoding="utf-8-sig")
    assert apply_review(tmp_path / "review.csv", tmp_path / "o.csv") == 0
    (tmp_path / "bad.csv").write_text(text.replace(",yes,,", ",yes,maybe,"), encoding="utf-8")
    with pytest.raises(ValueError, match="line 2.*maybe"):
        apply_review(tmp_path / "bad.csv", tmp_path / "o.csv")


def test_tag_limit(run):
    many = ", ".join(f"t{i}" for i in range(250))
    r, out, _ = run(EXPORT.replace("sale, New In", many))
    assert "shoe" not in [o["Handle"] for o in out]


@pytest.mark.parametrize("column", ["Handle", "Title", "Tags", "Image Src"])
def test_missing_columns_are_refused(tmp_path, capsys, column):
    f = tmp_path / "e.csv"
    f.write_text(EXPORT.replace(column, "Other", 1), encoding="utf-8")
    assert main(["shopify", str(f), "--out", str(tmp_path / "o.csv")]) == 2
    assert column in capsys.readouterr().err
    assert not (tmp_path / "o.csv").exists()


def test_the_export_is_never_overwritten(tmp_path):
    f = tmp_path / "e.csv"
    f.write_text(EXPORT, encoding="utf-8")
    assert main(["shopify", str(f), "--out", str(f)]) == 2
    assert f.read_text(encoding="utf-8") == EXPORT


# ---------- images ----------


@pytest.fixture()
def server(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            ok = self.path == "/ok" or (self.path == "/flaky" and hits.count("/flaky") > 1)
            self.send_response(200 if ok or self.path == "/text" else 503 if self.path == "/flaky" else 404)
            self.end_headers()
            if ok:
                buf = io.BytesIO()
                Image.new("RGB", (8, 8), "red").save(buf, "PNG")
                self.wfile.write(buf.getvalue())

        def log_message(self, *a):
            pass

    s = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", hits
    s.shutdown()
    s.server_close()


def test_download_retries_only_what_can_recover(server, monkeypatch):
    url, hits = server
    assert fetch_image(url + "/ok").size == (8, 8)
    assert fetch_image(url + "/flaky", pause=0).size == (8, 8)
    with pytest.raises(OSError):
        fetch_image(url + "/missing", pause=0)
    assert hits.count("/missing") == 1
    with pytest.raises(OSError):
        fetch_image(url + "/text")
    monkeypatch.setattr(shopify, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="over"):
        fetch_image(url + "/ok")
    with pytest.raises(ValueError, match="http"):
        fetch_image("file:///etc/hostname")


def test_shopify_images_are_asked_for_small():
    assert small_url("https://cdn.shopify.com/a.jpg?v=1&width=4000") == "https://cdn.shopify.com/a.jpg?v=1&width=512"
    assert small_url("https://example.com/a.jpg?v=1") == "https://example.com/a.jpg?v=1"


def test_transparent_background_becomes_white():
    im = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
    im.putpixel((1, 0), (0, 0, 255, 255))
    assert [on_white(im).getpixel((x, 0)) for x in (0, 1)] == [(255, 255, 255), (0, 0, 255)]
    p = im.convert("RGB").convert("P")
    p.info["transparency"] = p.getpixel((0, 0))
    assert on_white(p).getpixel((0, 0)) == (255, 255, 255)
    assert on_white(Image.new("L", (1, 1), 7)).getpixel((0, 0)) == (7, 7, 7)
