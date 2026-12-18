import json

import pytest
from streamlit.testing.v1 import AppTest

from absa import ROOT, human, load_config
from absa.data import load_split, read_jsonl, segment, write_jsonl

APP = str(ROOT / "app" / "annotate.py")


def task(pool_id, text):
    return {"pool_id": pool_id, "text": text, "offsets": [list(o) for o in segment(text)]}


TASKS = [task("a", "Kargo 👍 hızlı, *ürün* kötü $5 <b>"), task("b", "Beğenmedim")]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(human, "HUMAN_DIR", tmp_path)
    write_jsonl(tmp_path / "tasks.jsonl", TASKS)
    write_jsonl(tmp_path / "practice_tasks.jsonl", TASKS)
    return tmp_path


def open_app():
    app = AppTest.from_file(APP, default_timeout=30).run()
    return app.radio[0].set_value(app.radio[0].options[1]).run()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def choose(app, *words):
    app.get("button_group")[0].set_value(list(words)).run()
    assert not app.exception
    return app


def test_selection_is_repeatable_and_respects_quotas():
    settings = load_config()["evaluation"]
    arguments = (settings["human_quotas"], settings["human_subset_seed"], settings["human_excluded_ids"])
    records = load_split("test")
    selected = human.select(records, *arguments)
    ids = [r["pool_id"] for r in selected]
    assert ids == [r["pool_id"] for r in human.select(records[::-1], *arguments)]
    assert len(set(ids)) == 100 and not set(ids) & set(settings["human_excluded_ids"])
    strata = [human.stratum(r) for r in selected]
    assert {s: strata.count(s) for s in set(strata)} == settings["human_quotas"]


def test_blind_task_has_no_labels():
    record = load_split("dev")[0]
    assert set(human.blind_task(record)) == {"pool_id", "text", "offsets"}


def test_overlapping_target_is_rejected():
    targets = human.add_target([], 1, 3, "positive")
    with pytest.raises(ValueError):
        human.add_target(targets, 2, 4, "negative")


def test_full_annotation_flow(folder):
    app = open_app()
    assert button(app, "Olumlu").disabled
    choose(app, 0)
    assert button(app, "Açık hedef yok, ilerle").disabled      # yarım seçim kaybolmaz
    button(app, "Olumlu").click().run()
    choose(app, 5)
    button(app, "Olumsuz").click().run()
    assert not app.exception

    reopened = open_app()                                       # kayıt diskten geri gelir
    button(reopened, "Kaydet ve ilerle").click().run()
    assert any("Yorum 2 / 2" in s.value for s in reopened.subheader)
    button(reopened, "Açık hedef yok, ilerle").click().run()
    reopened.checkbox[0].check().run()
    button(reopened, "Etiketleri dondur").click().run()
    assert not reopened.exception

    rows = read_jsonl(folder / "labels.jsonl")
    assert rows[0]["targets"] == [["Kargo", "positive"], ["ürün", "negative"]]
    assert rows[1]["gold"] == []
    assert not any(b.label in ("Olumlu", "Etiketleri dondur") for b in reopened.button)


def test_deleting_a_target_requires_confirmation_again(folder):
    app = open_app()
    choose(app, 0)
    button(app, "Nötr").click().run()
    button(app, "Kaydet ve ilerle").click().run()
    button(app, "Önceki").click().run()
    button(app, "Sil").click().run()
    saved = json.loads((folder / "annotations.json").read_text(encoding="utf-8"))
    assert saved["a"]["targets"] == [] and not saved["a"]["done"]


def test_overlap_is_shown_and_note_is_saved(folder):
    app = open_app()
    choose(app, 0)
    button(app, "Olumlu").click().run()
    choose(app, 0)
    button(app, "Olumsuz").click().run()
    assert len(app.error) == 1
    app.text_input[0].set_value("kararsızım").run()
    saved = json.loads((folder / "annotations.json").read_text(encoding="utf-8"))["a"]
    assert saved["targets"] == [[0, 1, "positive"]] and saved["note"] == "kararsızım"


def test_every_occurrence_of_a_repeated_word_can_be_chosen(folder):
    """st.pills seçenekleri yazısıyla tanır; aynı yazılı iki kelime karışmamalı."""
    write_jsonl(folder / "tasks.jsonl", [task("a", "renk iyi, 3 renk aldım 3 renk lekeli")])
    app = open_app()
    options = app.get("button_group")[0].options
    assert len(set(options)) == len(options)


def test_only_the_first_tasks_are_labelled(folder, monkeypatch):
    monkeypatch.setattr(human, "size", lambda: 1)
    app = open_app()
    assert any("Yorum 1 / 1" in s.value for s in app.subheader)
    button(app, "Açık hedef yok, ilerle").click().run()
    app.checkbox[0].check().run()
    button(app, "Etiketleri dondur").click().run()
    assert [r["pool_id"] for r in read_jsonl(folder / "labels.jsonl")] == ["a"]


def test_practice_does_not_touch_real_annotations(folder):
    app = AppTest.from_file(APP, default_timeout=30).run()
    button(app, "Açık hedef yok, ilerle").click().run()
    assert (folder / "practice_annotations.json").exists()
    assert not (folder / "annotations.json").exists()


def test_incomplete_labels_cannot_be_frozen(folder):
    with pytest.raises(ValueError):
        human.freeze(TASKS, {}, folder / "labels.jsonl")


def test_benchmark_scores_against_each_reference():
    labels = [{"pool_id": f"p{i}", "gold": [[0, 1, "positive"]]} for i in range(40)]
    dataset = {f"p{i}": [(0, 1, "positive" if i < 20 else "negative")] for i in range(40)}
    perfect = {k: [(0, 1, "positive")] for k in dataset}
    result = human.benchmark(labels, dataset, {"m": [perfect, dataset]})
    assert result["sizes"] == {"dataset": 40, "human": 40, "human_unseen": 23}
    # İnsan = hep olumlu; veri setinde 20 olumsuz → 20/40 çift uyumu, hedef konumu hep aynı.
    assert result["human_vs_dataset"]["all"] == {"e2e_f1": 0.5, "ate_f1": 1.0}
    # Görülmemiş 23 yorum: konum 16–35 (hepsi ≥20 değil) ve 37–39.
    unseen = [i for i in range(40) if i not in human.SEEN_POSITIONS]
    assert result["human_vs_dataset"]["unseen"]["e2e_f1"] == pytest.approx(
        sum(i < 20 for i in unseen) / 23)
    row = result["systems"]["m"]["dataset"]["e2e_f1"]
    assert row["mean"] == pytest.approx(0.75) and row["sd"] > 0
