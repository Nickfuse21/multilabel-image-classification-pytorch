"""Command line.

python -m tagger train labels.txt images/ --out models/catalog [--schema attributes.json]
python -m tagger tag photos/ --model models/fashion --csv tags.csv
python -m tagger apply-corrections labels.txt corrections.csv --out labels.fixed.txt
python -m tagger serve
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def cmd_train(a) -> int:
    from tagger.pipeline import build

    audit = build(
        Path(a.labels), Path(a.images), Path(a.out), Path(a.schema) if a.schema else None, target_precision=a.precision
    )
    m = audit["metrics"]
    print(f"{'attribute':<16}{'known':>7}{'pos.rate':>10}{'AP':>7}{'chance':>8}{'auto':>7}")
    for name, v in m["attributes"].items():
        print(
            f"{name:<16}{v['known']:>7}{v['positive_rate']:>10.3f}{v['ap']:>7.3f}{v['baseline_ap']:>8.3f}"
            f"{v['auto_share']:>7.0%}"
        )
    print(
        f"\nnear-duplicate groups: {audit['duplicate_groups']}, with contradicting labels: {audit['conflicting_groups']}"
    )
    print(f"suspect labels: {len(audit['suspects'])}, unknowns fillable: {audit['fillable']} of {audit['unknown']}")
    if audit["not_learnable"]:
        print(f"no better than chance (check these labels): {', '.join(audit['not_learnable'])}")
    print(f"model and audit.json written to {a.out}/")
    return 0


def cmd_tag(a) -> int:
    from PIL import Image

    from tagger.data import list_images
    from tagger.embed import Embedder
    from tagger.service import TaggingService

    paths = list_images(a.folder) if Path(a.folder).is_dir() else [Path(a.folder)]
    svc = TaggingService(Path(a.model), Embedder())
    rows = []
    for start in range(0, len(paths), 64):
        chunk = paths[start : start + 64]
        for p, tags in zip(chunk, svc.tag([Image.open(p) for p in chunk]), strict=True):
            rows.append((p, tags))
    if a.csv:
        names = list(rows[0][1]) if rows else []
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image"] + [h for n in names for h in (n, f"{n}_p", f"{n}_status")])
            for p, tags in rows:
                w.writerow(
                    [p.name] + [x for n in names for x in (int(tags[n]["guess"]), tags[n]["p"], tags[n]["status"])]
                )
        print(f"{len(rows)} images -> {a.csv}")
    else:
        for p, tags in rows:
            yes = [n for n, t in tags.items() if t["status"] == "yes"]
            review = [n for n, t in tags.items() if t["status"] == "review" and t["guess"]]
            print(f"{p.name}: {', '.join(yes) or '-'}" + (f"  (check: {', '.join(review)})" if review else ""))
    return 0


def cmd_fix(a) -> int:
    from tagger.data import read_labels

    fixes = {}
    with open(a.corrections) as f:
        for r in csv.DictReader(f):
            fixes[(r["image"], r["attribute"])] = r["value"]
    ls = read_labels(a.labels, a.images)
    changed = 0
    with open(a.out, "w") as f:
        for i, name in enumerate(ls.images):
            vals = []
            for j, attr in enumerate(ls.attributes):
                v = ls.y[i, j]
                cur = "NA" if v != v else str(int(v))
                new = fixes.get((name, attr), cur)
                changed += new != cur
                vals.append(new)
            f.write(" ".join([name, *vals]) + "\n")
    print(f"{changed} labels changed -> {a.out}")
    return 0


def cmd_serve(a) -> int:
    import uvicorn

    uvicorn.run("tagger.api:app", host=a.host, port=a.port)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="tagger", description="Product attribute tagging and label audit.")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train a head and audit the labels")
    t.add_argument("labels")
    t.add_argument("images")
    t.add_argument("--out", default="models/catalog")
    t.add_argument("--schema", help="attributes.json with descriptions")
    t.add_argument("--precision", type=float, default=0.95, help="precision required to auto-accept a tag")
    t.set_defaults(fn=cmd_train)
    g = sub.add_parser("tag", help="tag an image or a folder")
    g.add_argument("folder")
    g.add_argument("--model", default="models/fashion")
    g.add_argument("--csv")
    g.set_defaults(fn=cmd_tag)
    c = sub.add_parser("apply-corrections", help="write a labels file with reviewer decisions applied")
    c.add_argument("labels")
    c.add_argument("corrections")
    c.add_argument("--images", default="images")
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_fix)
    s = sub.add_parser("serve", help="web app and API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
