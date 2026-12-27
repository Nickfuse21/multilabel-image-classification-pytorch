# Catalog tagger

Tags product photos with attributes (category, colour, occasion, anything you can
describe) and is honest about which tags it is sure of. Built for catalogs where
the labels you would train on are incomplete and partly wrong, which is most of them.

![Tagging product photos](docs/tag.jpg)

Marketplaces and retailers spend real money on attribute tagging. Filters,
search and ads all depend on it, and supplier data arrives with gaps and
contradictions. Most tagging tools give one probability per tag and leave the
cut-off to you. This one gives three answers per tag:

- **yes** and **no** when held-out data shows the call is right at least 95 % of
  the time (configurable),
- **review** in between, for a person.

So you can switch on automation for the tags that earn it and send the rest to a
queue, instead of one global threshold that is either too timid or too sloppy.

## What it does

- **Learns from incomplete labels.** Unknown values are masked out of the loss,
  not treated as "absent". With 40 % of labels unknown, treating them as absent
  costs 3 points of average precision; masking costs 0.5.
- **Tags by description.** Write `floral: a floral print garment vs a plain garment`
  and get suggestions immediately, before anyone labels anything (SigLIP 2
  image-text embeddings).
- **Works on a Shopify export.** Reads the product CSV, tags each product's first
  photo, and writes a file to import back that keeps the tags already there.
- **Audits the labels.** Finds near-duplicate photos with contradicting labels, and
  labels that a model which never saw the image confidently disagrees with.
  Ranked, so a reviewer works down a short list, and every decision is recorded
  and can be written back to the labels file.
- **Says when an attribute cannot be learned.** If the model does no better than
  chance on an attribute, the audit says so and refuses to use the model as a
  judge of those labels.
- **Cheap to retrain.** The backbone is frozen; the head trains on cached vectors
  in seconds on a CPU, so you can retrain after every round of corrections.

## Results

### Public catalog, 3,000 products, 13 attributes

[Fashion Product Images (small)](https://huggingface.co/datasets/ashraq/fashion-product-images-small),
3,000 random products. Its category, gender, usage and colour columns become 13
yes/no attributes. All numbers are on products the model did not train on
(5-fold, near-duplicates kept in the same fold). Mean over attributes:

| | Average precision |
| --- | --- |
| Chance (positive rate) | 0.15 |
| From a description only, no labels | 0.78 |
| Trained head | **0.92** |
| Trained, 40 % of labels unknown, masked | 0.91 |
| Trained, 40 % unknown treated as "absent" | 0.88 |

At a 95 % precision target, **89 % of tags are decided automatically, and 99.1 %
of those are right**. The rest go to review. Category attributes (footwear, bag,
watch, ...) are fully automatic; colour and occasion are about 70 % automatic,
because the catalog's own colour labels disagree with the photos often enough
that the model cannot reach the target on more.

Label audit with 8 % of labels deliberately flipped (3,080 wrong labels): of the
100 labels it ranks most suspicious, 91 are flipped ones; of the top 1,000, 94 %.

Reproduce: `python scripts/fashion_benchmark.py` (downloads the catalog sample,
about 10 minutes on a laptop CPU). Full results:
[docs/benchmark.json](docs/benchmark.json).

### This repository's own catalog

`images/` and `labels.txt` (972 fashion photos, four unnamed attributes, 9 % of
labels unknown) are the dataset version 1 was trained on. The audit shows why
version 1 could not have learned much from it:

![Label audit](docs/audit.jpg)

- **13 of 22 groups of identical photos carry contradicting labels.** Some pairs
  disagree on three of the four attributes.
- With duplicates kept in the same fold, no backbone (ResNet-18, DINOv2, SigLIP,
  SigLIP 2) predicts any of the four attributes meaningfully better than chance.
  Mean average precision is 0.58 against 0.57 for random scores.

A random train/validation split with the duplicates spread across both sides makes
the same model look better than it is; that leak is now closed by grouping
near-duplicates. The right next step for this catalog is to fix the labels, which
the audit view is built for, not to try a bigger model.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m tagger serve      # http://127.0.0.1:8000
```

The first request downloads the SigLIP 2 backbone (about 400 MB) from Hugging Face.

### Your own catalog

```bash
# labels: "image.jpg 1 NA 0" per line, or a CSV with a header row (empty / NA = unknown)
python -m tagger train labels.csv photos/ --out models/mine --schema attributes.json

# tag new photos
python -m tagger tag new-photos/ --model models/mine --csv tags.csv

# review in the browser, then write the decisions back
TAGGER_MODEL=models/mine TAGGER_AUDIT=models/mine TAGGER_IMAGES=photos python -m tagger serve
python -m tagger apply-corrections labels.csv corrections.csv --images photos --out labels.fixed.txt
```

### A Shopify catalog

```bash
# Products > Export in the Shopify admin gives products_export.csv
python -m tagger shopify products_export.csv --out tags_import.csv --review review.csv \
    --rename for_women=Women --rename ethnic="Ethnic wear"

# fill in the Decision column of review.csv (yes / no), then
python -m tagger shopify-review review.csv --out reviewed_import.csv
```

Import each file under Products > Import with "Overwrite products with matching
handles" ticked, the reviewed file after the first one. Shopify overwrites every column
an import file contains, so these hold only title, handle and tags. Tags a product
already has are kept, and products whose tags do not change are left out.

`review.csv` lists the tags the model is not sure of, and tags the store has but the
photo contradicts; answering "no" to one of those removes it. Import soon after
exporting: a tag added in the admin in between would be overwritten. Products without
an image, or whose image cannot be downloaded, are left alone and listed.

### Attribute descriptions

`attributes.json` is optional; it describes attributes in words so they can be
tagged without labels:

```json
[{"name": "sleeveless", "prompt": "a sleeveless top or dress", "negative": "a top or dress with sleeves"}]
```

## API

| Method | Path | |
| --- | --- | --- |
| POST | `/api/tag` | multipart `files` (up to 50 images), optional `describe` ("name: description" per line) |
| GET | `/api/model` | attributes, held-out quality and cut-offs |
| GET | `/api/audit` | duplicate conflicts, suspect labels, fill suggestions, recorded decisions |
| POST | `/api/corrections` | `{"image", "attribute", "value": 1 / 0 / null, "note"}` |

Each tag comes back as `{"p": 0.97, "status": "yes" | "no" | "review", "guess": true}`.
Described attributes are always `review`: they are not calibrated until labelled.

| Variable | Default | |
| --- | --- | --- |
| `TAGGER_MODEL` | `models/fashion` | model used for tagging |
| `TAGGER_AUDIT` | `models/catalog` | model folder whose `audit.json` the audit view shows |
| `TAGGER_IMAGES` | `images` | images shown in the audit view |
| `TAGGER_CORRECTIONS` | `corrections.csv` | where reviewer decisions are appended |
| `TAGGER_BACKBONE` | `google/siglip2-base-patch16-224` | Hugging Face model id |

## How it works

```
photo -> SigLIP 2 image vector (frozen, cached by file hash)
      -> small MLP head, masked BCE with per-attribute positive weights
      -> per-attribute cut-offs chosen on out-of-fold predictions:
           yes  if p >= cut where precision >= target
           no   if p <= cut where negatives are right >= target
                 and at most (1 - target) of positives fall below it
           else review
description -> SigLIP 2 text vectors -> image is closer to "present" than "absent" text
audit -> near-duplicates by cosine >= 0.97 (also used to group CV folds)
      -> confident-learning style suspects on attributes the model can learn
```

```
tagger/
  data.py       label files with unknowns, missing-file report
  embed.py      SigLIP 2 image and text vectors, cache
  model.py      head, masked loss, grouped cross-validation, cut-offs
  zeroshot.py   tagging by description
  audit.py      duplicates, suspects, fills
  pipeline.py   train + audit in one step
  service.py    tagging for new images
  shopify.py    product export in, import file and review file out
  api.py        HTTP API and web app
scripts/fashion_benchmark.py
web/            the web app (no build step)
models/fashion  head trained on the public catalog (the backbone downloads on first use)
models/catalog  head and audit for this repository's catalog
```

## Docker

```bash
docker build -t catalog-tagger .
docker run -p 8000:8000 catalog-tagger
```

## Development

```bash
pip install -r requirements-dev.txt
pytest -q          # no model downloads: tests use a stand-in embedder
ruff check . && ruff format --check .
```
