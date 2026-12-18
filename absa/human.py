"""İnsan benchmark'ı (plan §7.3): 100 test yorumunun seçimi, kör etiketlerin kaydı ve puanlama.

  python -m absa.human           seçimi bir kez yapar, var olanın üzerine yazmaz
  python -m absa.human --score   donmuş etiketleri test tahminleriyle karşılaştırır
"""
import hashlib
import json
import os
import random
import statistics
import sys

from . import POLARITIES, ROOT, load_config
from .data import load_split, read_jsonl, surface, write_jsonl
from .metrics import set_scores, spans_only

HUMAN_DIR = ROOT / "data" / "human"
PRACTICE_SIZE = 10
# Etiketleme sırasında kaydettikten sonra veri seti cevabı görülen yorumlar
# (labels.jsonl sırasında 1–16. ve 37. yorum, 0 tabanlı konum).
SEEN_POSITIONS = frozenset([*range(16), 36])


def size():
    """Etiketlenecek gerçek yorum sayısı (seçilen 100'ün ilk kısmı)."""
    return load_config()["evaluation"]["human_size"]


def stratum(record):
    """Açık hedeflere göre tabaka; hedefsiz cümlede None."""
    gold = record["gold"]
    if len(gold) < 2:
        return "single" if gold else None
    return "multi_same" if len({polarity for _, _, polarity in gold}) == 1 else "multi_mixed"


def select(records, quotas, seed, excluded_ids):
    """Her tabakadan rastgele seçer ve sırayı karıştırır."""
    rng = random.Random(seed)
    excluded_ids = set(excluded_ids)
    rows = sorted((r for r in records if r["pool_id"] not in excluded_ids),
                  key=lambda r: r["pool_id"])
    selected = []
    for name, size in quotas.items():
        selected.extend(rng.sample([r for r in rows if stratum(r) == name], size))
    rng.shuffle(selected)
    return selected


def blind_task(record):
    """Etiketleme ekranının gördüğü her şey: etiket, tabaka ve işaretler yoktur."""
    return {key: record[key] for key in ("pool_id", "text", "offsets")}


def add_target(targets, start, end, polarity):
    """Yeni hedef listesini döndürür; başka hedefle örtüşürse ValueError."""
    if polarity not in POLARITIES:
        raise ValueError(f"Geçersiz duygu: {polarity}")
    if any(start < e and s < end for s, e, _ in targets):
        raise ValueError("Bu kelime zaten işaretli bir hedefin içinde. Önce eski hedefi silin.")
    return sorted([*targets, [start, end, polarity]])


def load_annotations(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_annotations(path, annotations):
    """Önce geçici dosyaya yazar; yarıda kesilirse eski kayıt bozulmaz."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(annotations, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def freeze(tasks, annotations, path):
    """Tamamlanan etiketleri değerlendirme biçiminde tek seferlik yazar."""
    if path.exists():
        raise FileExistsError(f"{path} zaten dondurulmuş")
    missing = [t["pool_id"] for t in tasks if not annotations.get(t["pool_id"], {}).get("done")]
    if missing:
        raise ValueError(f"{len(missing)} yorum tamamlanmadı")
    rows = []
    for task in tasks:
        entry = annotations[task["pool_id"]]
        rows.append({
            "pool_id": task["pool_id"],
            "text": task["text"],
            "offsets": task["offsets"],
            "gold": entry["targets"],
            "targets": [[surface(task, s, e), p] for s, e, p in entry["targets"]],
            "note": entry["note"],
        })
    write_jsonl(path, rows)


def agreement(reference, other):
    """İki etiket kümesi arasında çift ve hedef (ATE) F1; {pool_id: [(s, e, p)]}."""
    return {"e2e_f1": set_scores(reference, other)["f1"],
            "ate_f1": set_scores(spans_only(reference), spans_only(other))["f1"]}


def benchmark(labels, dataset, systems):
    """Plan §7.3 tabloları. systems: {ad: [{pool_id: tahmin}, ...]} (seed başına bir sözlük).

    Referanslar: veri seti (LLM) etiketi, insan etiketi ve cevabı görülmemiş yorumlarda insan.
    """
    human = {r["pool_id"]: [tuple(g) for g in r["gold"]] for r in labels}
    unseen = [r["pool_id"] for i, r in enumerate(labels) if i not in SEEN_POSITIONS]
    references = {
        "dataset": {k: dataset[k] for k in human},
        "human": human,
        "human_unseen": {k: human[k] for k in unseen},
    }
    result = {"sizes": {name: len(ref) for name, ref in references.items()},
              "human_vs_dataset": {
                  "all": agreement(references["dataset"], human),
                  "unseen": agreement({k: dataset[k] for k in unseen},
                                      references["human_unseen"])},
              "systems": {}}
    for name, runs in systems.items():
        rows = {}
        for ref_name, reference in references.items():
            scores = [agreement(reference, {k: run[k] for k in reference}) for run in runs]
            rows[ref_name] = {metric: {"mean": statistics.mean(s[metric] for s in scores),
                                       "sd": statistics.stdev(s[metric] for s in scores)
                                       if len(scores) > 1 else 0.0}
                              for metric in ("e2e_f1", "ate_f1")}
        result["systems"][name] = rows
    return result


def score_main():
    """Test tahmin dosyalarından insan benchmark'ını hesaplar (eğitim veya model gerekmez)."""
    config = load_config()
    labels = read_jsonl(HUMAN_DIR / "labels.jsonl")
    if len(labels) != size():
        raise SystemExit(f"labels.jsonl {len(labels)} yorum içeriyor, {size()} bekleniyordu")
    dataset = {r["pool_id"]: [tuple(g) for g in r["gold"]] for r in load_split("test", config)}
    tags = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))["tags"]
    folder = ROOT / "results" / "predictions"

    def load(name):
        return {r["pool_id"]: [tuple(p[:3]) for p in r["pred"]]
                for r in read_jsonl(folder / f"{name}.jsonl")}

    systems = {"ytu": [load("test_ytu")]}
    for model in ("berturk", "xlmr", "mmbert", "modernbert"):  # modernbert: ek deney (§12)
        if f"{model}/ate" not in tags:
            continue
        names = [f"test_{model}_{tags[f'{model}/ate']}_{tags[f'{model}/asc']}_seed{seed}"
                 for seed in config["training"]["seeds"]]
        if all((folder / f"{name}.jsonl").exists() for name in names):
            systems[model] = [load(name) for name in names]
    result = benchmark(labels, dataset, systems)
    out = ROOT / "results" / "human_benchmark.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["human_vs_dataset"], indent=1))
    for name, rows in result["systems"].items():
        print(name, {ref: round(v["e2e_f1"]["mean"], 4) for ref, v in rows.items()})


def main():
    config = load_config()
    settings = config["evaluation"]
    manifest_path = HUMAN_DIR / "manifest.json"
    if manifest_path.exists():
        raise SystemExit("Seçim zaten yapılmış ve dondurulmuş; değiştirilmedi.")
    HUMAN_DIR.mkdir(parents=True, exist_ok=True)

    selected = select(load_split("test", config), settings["human_quotas"],
                      settings["human_subset_seed"], settings["human_excluded_ids"])
    practice = random.Random(settings["human_subset_seed"]).sample(
        load_split("dev", config), PRACTICE_SIZE)
    tasks_path = HUMAN_DIR / "tasks.jsonl"
    write_jsonl(tasks_path, [blind_task(r) for r in selected])
    write_jsonl(HUMAN_DIR / "practice_tasks.jsonl", [blind_task(r) for r in practice])
    manifest = {
        "revision": config["data"]["revision"],
        "seed": settings["human_subset_seed"],
        "quotas": settings["human_quotas"],
        "excluded_ids": settings["human_excluded_ids"],
        "tasks_sha256": hashlib.sha256(tasks_path.read_bytes()).hexdigest(),
        "strata": {r["pool_id"]: stratum(r) for r in selected},
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(selected)} test yorumu ve {len(practice)} deneme yorumu seçildi.")


if __name__ == "__main__":
    score_main() if "--score" in sys.argv[1:] else main()
