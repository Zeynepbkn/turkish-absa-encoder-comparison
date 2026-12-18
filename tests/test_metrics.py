import pytest

from absa.metrics import (bootstrap_difference, classification_scores, exact_match_rate,
                          set_scores, spans_only, turkish_lower)

GOLD = {"a": [(0, 1, "positive"), (2, 3, "negative"), (4, 5, "neutral")]}


def test_wrong_polarity_is_both_fp_and_fn():
    pred = {"a": [(0, 1, "positive"), (2, 3, "positive")]}
    scores = set_scores(GOLD, pred)
    assert (scores["tp"], scores["fp"], scores["fn"]) == (1, 1, 2)
    assert scores["f1"] == pytest.approx(0.4)
    assert set_scores(spans_only(GOLD), spans_only(pred))["tp"] == 2


def test_empty_gold_and_prediction():
    gold, pred = {"a": [], "b": []}, {"a": [], "b": [(0, 1, "positive")]}
    assert set_scores(gold, pred)["fp"] == 1
    assert exact_match_rate(gold, pred) == 0.5


def test_missing_sentence_is_an_error():
    with pytest.raises(ValueError):
        set_scores(GOLD, {})


def test_macro_f1_uses_all_three_classes():
    assert classification_scores([2, 2, 0], [2, 2, 0])["macro_f1"] == pytest.approx(2 / 3)


def test_turkish_lower():
    assert turkish_lower("IŞIK İyi") == "ışık iyi"


def test_bootstrap_difference():
    gold = {str(i): [(0, 1, "positive")] for i in range(200)}
    good = gold
    bad = {k: (v if int(k) % 2 else []) for k, v in gold.items()}
    better = bootstrap_difference(gold, [good], [bad], samples=1000)
    assert better["significant"] and better["low"] > 0
    assert better["difference"] == pytest.approx(1 - 2 / 3)
    assert not bootstrap_difference(gold, [bad], [bad], samples=1000)["significant"]
