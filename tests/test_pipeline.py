import pytest

from absa import evaluate, load_config
from absa.data import prepare_record
from absa.evaluate import score
from absa.pipeline import Pipeline


def record(text, *aspects):
    row = {"pool_id": text, "domain": "ecommerce", "flags": [], "text": text,
           "aspects": [{"span": s, "polarity": p} for s, p in aspects]}
    return prepare_record(row)[0]


def test_wrong_polarity_counts_as_both_error_types():
    r = record("Kargo hızlı ama ürün kötü", ("Kargo", "positive"), ("ürün", "negative"))
    predictions = [[[0, 1, "positive", 0.9], [3, 4, "positive", 0.8]]]
    scores = score([r], predictions, [("positive", 0.9), ("negative", 0.8)])
    assert scores["ate"]["f1"] == 1.0
    assert (scores["e2e"]["tp"], scores["e2e"]["fp"], scores["e2e"]["fn"]) == (1, 1, 1)
    assert scores["asc"]["accuracy"] == 1.0


def test_error_types_and_text_pairs():
    r = record("Çay haznesi iyi ama çay makinesi ve kargo kötü ve ürün güzel",
               ("Çay haznesi", "positive"), ("çay makinesi", "negative"),
               ("kargo", "negative"), ("ürün", "positive"))
    # doğru, yanlış duygu, sınır kayması (çay ↔ çay makinesi), kaçan (ürün), fazla (iyi)
    pred = [(0, 2, "positive"), (4, 5, "negative"), (7, 8, "positive"), (2, 3, "positive")]
    run = {r["pool_id"]: {"pred": pred, "gold_asc": ["positive"] * 4}}
    counts, missed, extra = evaluate.error_counts([r], run)
    assert dict(counts) == {"correct": 1, "boundary_gold": 1, "boundary_pred": 1,
                            "wrong_polarity": 1, "missed": 1, "extra": 1}
    assert missed == {"ürün": 1} and extra == {"iyi": 1}
    # Metin tabanlı çift: Türkçe küçük harf, aynı metin tek sayılır
    assert evaluate.text_pairs([r], {r["pool_id"]: [(0, 2, "positive")]})[r["pool_id"]] == [
        ("çay haznesi", "positive")]
    scores = evaluate.main_scores([r], run)
    assert scores["e2e_f1"] == pytest.approx(2 * 1 / (2 * 1 + 3 + 3))


@pytest.fixture(scope="module")
def ytu():
    return Pipeline("ytu", config=load_config())


def test_pipeline_finds_targets_with_character_positions(ytu):
    text = "Kargo çok hızlı geldi ama ürünün kumaşı berbat."
    result = ytu.predict([text, "Teşekkürler."])
    assert {t["target"] for t in result[0]} >= {"Kargo", "kumaşı"}
    assert all(text[t["start"]:t["end"]] == t["target"] for t in result[0])
    polarity = {t["target"]: t["polarity"] for t in result[0]}
    assert polarity["Kargo"] == "positive" and polarity["kumaşı"] == "negative"
    assert result[1] == []


def test_overlong_input_is_rejected_not_truncated(ytu):
    with pytest.raises(ValueError):
        ytu.predict(["çok " * 400])
