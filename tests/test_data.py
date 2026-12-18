import pytest

from absa import IGNORE_INDEX, ROOT, load_config
from absa.data import (bio_labels, encode_asc, encode_ate, prepare_record, prepare_split,
                       read_jsonl, segment, surface)
from absa.models import load_tokenizer

CONFIG = load_config()


def row(text, *aspects):
    return {"pool_id": "t", "domain": "ecommerce", "flags": [], "text": text,
            "aspects": [{"span": s, "polarity": p} for s, p in aspects]}


def prepare(text, *aspects):
    record, problems, _ = prepare_record(row(text, *aspects))
    assert not problems
    return record


def targets(record):
    return [(surface(record, s, e), p) for s, e, p in record["gold"]]


def test_two_targets_with_different_polarity():
    record = prepare("Kargo hızlı ama ürün kalitesiz", ("Kargo", "positive"), ("ürün", "negative"))
    assert targets(record) == [("Kargo", "positive"), ("ürün", "negative")]
    assert bio_labels(record) == [1, 0, 0, 1, 0]


def test_multiword_target_and_suffix_snapping():
    record = prepare("Boya kalitesinin yanı sıra", ("Boya kalitesi", "positive"))
    assert targets(record) == [("Boya kalitesinin", "positive")]
    assert bio_labels(record)[:2] == [1, 2]


def test_full_word_match_preferred_over_suffixed_one():
    record = prepare("ürünü beğendim, ürün iyi", ("ürün", "positive"))
    assert record["gold"] == [[3, 4, "positive"]]
    assert record["ignore"] == []


def test_ambiguous_repeat_takes_first_and_masks_the_rest():
    record = prepare("ürün geldi ama ürün bozuk", ("ürün", "negative"))
    assert record["gold"] == [[0, 1, "negative"]]
    assert record["ignore"] == [3]
    assert bio_labels(record)[3] == IGNORE_INDEX


def test_repeated_annotations_take_successive_occurrences():
    record = prepare("film güzel, film uzun", ("film", "positive"), ("film", "positive"))
    assert record["gold"] == [[0, 1, "positive"], [3, 4, "positive"]]
    assert record["ignore"] == []


@pytest.mark.parametrize("order", [1, -1])
def test_nested_target_moves_to_its_own_occurrence(order):
    aspects = [("kulaklık pedleri", "negative"), ("kulaklık", "positive")][::order]
    record = prepare("kulaklık pedleri terletiyor kulaklık iyi", *aspects)
    assert record["gold"] == [[0, 2, "negative"], [3, 4, "positive"]]
    assert record["ignore"] == []


def test_conflicting_labels_stay_in_ate_but_have_no_polarity():
    record = prepare("Trikosu ince ama tatlı", ("Trikosu", "negative"), ("Trikosu", "positive"))
    assert record["gold"] == [[0, 1, None]]
    assert bio_labels(record) == [1, 0, 0, 0]


def test_same_target_text_with_opposite_labels_has_no_polarity():
    record = prepare("film güzel, kurgu iyi, film uzun",
                     ("film", "positive"), ("kurgu", "positive"), ("film", "negative"))
    assert record["gold"] == [[0, 1, None], [3, 4, "positive"], [6, 7, None]]


def test_unresolvable_overlap_is_excluded():
    record, problems, _ = prepare_record(
        row("çay haznesi", ("çay haznesi", "positive"), ("haznesi", "positive")))
    assert record is None and problems == ["overlapping_targets"]


@pytest.mark.parametrize("split, rows, targets, neutral, conflicting", [
    ("train", 11993, 13405, 460, 51), ("dev", 688, 1039, 62, 0), ("test", 3350, 4994, 318, 0)])
def test_frozen_split_counts(split, rows, targets, neutral, conflicting):
    """Plan §4 tablosu: veri donduruldu, sayılar değişmemeli."""
    _, summary = prepare_split(read_jsonl(ROOT / CONFIG["data"]["raw_dir"] / f"{split}.jsonl"))
    assert summary["rows_in"] == summary["rows_kept"] == rows
    assert (summary["gold_targets"], summary["neutral_targets"],
            summary["conflicting_targets"]) == (targets, neutral, conflicting)


def test_implicit_only_row_has_empty_gold():
    assert prepare("Uzak durun", (None, "negative"))["gold"] == []


def test_invisible_format_characters_are_not_words():
    text = "harika ‍ ürün"
    assert [text[s:e] for s, e in segment(text)] == ["harika", "ürün"]


@pytest.mark.parametrize("name", list(CONFIG["models"]))
def test_encoding_with_real_tokenizers(name):
    record = prepare("Kamerası İYİ 👍‍ ama ışık sönük", ("Kamerası", "positive"), ("ışık", "negative"))
    tokenizer = load_tokenizer(name, "ate", CONFIG)
    encoded = encode_ate(record, tokenizer, max_length=256)
    visible = [label for label in encoded["labels"] if label != IGNORE_INDEX]
    assert visible == bio_labels(record)          # her sözcük için tam bir etiket
    assert len(encoded["labels"]) == len(encoded["input_ids"])

    asc = encode_asc(record, *record["gold"][0], load_tokenizer(name, "asc", CONFIG), max_length=256)
    assert asc["labels"] == 2

    with pytest.raises(ValueError):
        encode_ate(record, tokenizer, max_length=5)
