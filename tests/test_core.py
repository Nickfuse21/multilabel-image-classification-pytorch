import numpy as np
import pytest
import torch

from tagger.audit import duplicate_conflicts, duplicate_groups, learnable, run_audit, suspect_labels
from tagger.data import read_labels
from tagger.model import HeadConfig, Tagger, choose_cutoffs, masked_bce, out_of_fold, train_tagger

FAST = HeadConfig(hidden=0, epochs=200, lr=1e-2)


def synthetic(n=400, dim=16, seed=0):
    """Embeddings where attribute j is present when dimension j is positive."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)).astype(np.float32)
    y = (x[:, :3] > 0).astype(np.float32)
    return x, y


# ---------- labels ----------


def test_whitespace_labels_keep_unknowns_and_report_missing_files(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.jpg").write_bytes(b"x")
    f = tmp_path / "labels.txt"
    f.write_text("a.jpg 1 NA 0\nb.jpg 0 1 NA\ngone.jpg 1 1 1\n")
    ls = read_labels(f, tmp_path)
    assert ls.images == ["a.jpg", "b.jpg"]
    assert ls.attributes == ["Attr1", "Attr2", "Attr3"]
    assert ls.missing_files == ["gone.jpg"]
    assert np.isnan(ls.y[0, 1]) and ls.y[1, 1] == 1
    assert ls.summary()["attributes"]["Attr3"] == {"known": 1, "unknown": 1, "positive_rate": 0.0}


def test_csv_labels_with_header(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    f = tmp_path / "labels.csv"
    f.write_text("image,sleeveless,printed\na.jpg,yes,\n")
    ls = read_labels(f, tmp_path)
    assert ls.attributes == ["sleeveless", "printed"]
    assert ls.y[0, 0] == 1 and np.isnan(ls.y[0, 1])


def test_bad_value_names_the_line(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    f = tmp_path / "labels.txt"
    f.write_text("a.jpg 1 2\n")
    with pytest.raises(ValueError, match="labels.txt:1"):
        read_labels(f, tmp_path)


# ---------- training ----------


def test_unknown_labels_do_not_change_the_loss():
    logits = torch.tensor([[2.0, -1.0], [0.5, 3.0]])
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    known = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    pw = torch.ones(2)
    base = masked_bce(logits, y, known, pw)
    flipped = masked_bce(logits, torch.tensor([[1.0, 0.0], [0.0, 0.0]]), known, pw)
    assert torch.isclose(base, flipped)  # the unknown cell's value is irrelevant
    full = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    assert torch.isclose(base, full[known.bool()].mean())  # averaged over known cells only


def test_cutoffs_are_ordered_and_rare_attributes_are_not_all_no():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.05).astype(np.float32)
    p = np.clip(y * 0.4 + rng.random(2000) * 0.6, 0, 1)  # weak signal
    c = choose_cutoffs(p, y, 0.95)
    assert c.accept_no <= c.decision <= c.accept_yes
    hidden = ((p <= c.accept_no) & (y == 1)).sum()
    assert hidden <= 0.05 * y.sum()  # the "no" band hides at most 5% of positives


def test_trained_tagger_learns_and_round_trips(tmp_path):
    x, y = synthetic()
    y_missing = y.copy()
    y_missing[np.random.default_rng(2).random(y.shape) < 0.3] = np.nan
    tagger, oof = train_tagger(x, y_missing, ["a", "b", "c"], "test", FAST)
    assert tagger.meta.metrics["mean_ap"] > 0.95
    assert tagger.meta.metrics["auto_share"] > 0.5
    tagger.save(tmp_path)
    again = Tagger.load(tmp_path)
    assert np.allclose(tagger.probabilities(x[:5]), again.probabilities(x[:5]), atol=1e-6)
    tags = again.decide(again.probabilities(x[:1]))[0]
    assert set(tags) == {"a", "b", "c"} and tags["a"]["status"] in {"yes", "no", "review"}


def test_out_of_fold_keeps_duplicates_together():
    x, y = synthetic(n=200)
    rng = np.random.default_rng(3)
    y_rand = (rng.random((200, 1)) < 0.5).astype(np.float32)
    x2 = np.concatenate([x, x])  # every image twice, same random label
    y2 = np.concatenate([y_rand, y_rand])
    groups = np.concatenate([np.arange(200), np.arange(200)])
    cfg = HeadConfig(hidden=256, epochs=300)
    from tagger.metrics import average_precision

    leaky = average_precision(out_of_fold(x2, y2, cfg)[:, 0], y2[:, 0])
    grouped = average_precision(out_of_fold(x2, y2, cfg, groups=groups)[:, 0], y2[:, 0])
    assert leaky > grouped + 0.1  # the twin in the training fold gives the answer away
    assert grouped < 0.65  # random labels score near chance once leakage is removed


# ---------- audit ----------


def test_duplicates_with_conflicting_labels():
    x, _ = synthetic(n=6)
    x[3] = x[0] * 1.001
    y = np.array([[1, 0], [1, 1], [0, 0], [0, 0], [1, 1], [0, 1]], dtype=np.float32)
    groups = duplicate_groups(x)
    assert groups[0] == groups[3] and len(set(groups)) == 5
    conflicts = duplicate_conflicts(groups, y, [f"i{i}" for i in range(6)], ["p", "q"])
    assert conflicts == [
        {"images": ["i0", "i3"], "labels": {"i0": {"p": 1, "q": 0}, "i3": {"p": 0, "q": 0}}, "conflicts": ["p"]}
    ]


def test_audit_finds_flipped_labels():
    x, y = synthetic(n=600)
    rng = np.random.default_rng(4)
    flip = rng.random(y.shape) < 0.05
    noisy = np.where(flip, 1 - y, y)
    _, oof = train_tagger(x, noisy, ["a", "b", "c"], "test", FAST)
    sus = suspect_labels(oof, noisy, [str(i) for i in range(600)], ["a", "b", "c"])
    top = sus[: int(flip.sum())]
    hit = sum(flip[int(s["image"]), "abc".index(s["attribute"])] for s in top)
    assert hit / len(top) > 0.8


def test_audit_does_not_judge_attributes_the_model_cannot_learn():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(300, 8)).astype(np.float32)
    y = (rng.random((300, 2)) < 0.5).astype(np.float32)
    tagger, oof = train_tagger(x, y, ["r1", "r2"], "test", FAST)
    assert learnable(tagger.meta.metrics) == []
    report = run_audit(x, y, [str(i) for i in range(300)], ["r1", "r2"], oof, tagger.meta.cutoffs, tagger.meta.metrics)
    assert report["suspects"] == [] and report["fillable"] == 0
