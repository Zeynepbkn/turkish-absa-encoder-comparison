"""Bir pipeline'ın tahminlerini kaydeder ve metrikleri hesaplar (plan §7).

  python -m absa.evaluate --model berturk --seed 42 --ate-tag lr2e-05 --asc-tag lr2e-05 --split dev
  python -m absa.evaluate --model ytu --split dev
  python -m absa.evaluate --report     kayıtlı test tahminlerinden tablolar ve grafikler

Test seti yalnız bütün ayarlar dondurulduktan sonra değerlendirilir (plan §7.2).
"""
import argparse
import json
import statistics
from pathlib import Path
from collections import Counter

from . import POLARITIES, ROOT, load_config
from .data import load_split, read_jsonl, surface, write_jsonl
from .human import stratum
from .metrics import (bootstrap_difference, classification_scores, exact_match_rate, set_scores,
                      spans_only, turkish_lower)
from .pipeline import Pipeline

PREDICTIONS = ROOT / "results" / "predictions"
MAIN_TRAINED = ("berturk", "xlmr", "mmbert")
EXTRA_TRAINED = ("modernbert",)  # ek deney, plan §12; ana sonucu değiştirmez
TRAINED = MAIN_TRAINED + EXTRA_TRAINED
SYSTEMS = (*TRAINED, "ytu")
NAMES = {"berturk": "BERTurk", "xlmr": "XLM-RoBERTa", "mmbert": "mmBERT",
         "modernbert": "ModernBERT-TR (ek)", "ytu": "YTÜ (referans)"}
COMPARISONS = [("berturk", "xlmr"), ("berturk", "mmbert"), ("xlmr", "mmbert")]
EXTRA_COMPARISONS = [("modernbert", "berturk"), ("modernbert", "xlmr"), ("modernbert", "mmbert")]


def score(records, predictions, gold_asc):
    gold = {r["pool_id"]: [tuple(g) for g in r["gold"]] for r in records}
    pred = {r["pool_id"]: [tuple(p[:3]) for p in found] for r, found in zip(records, predictions)}
    asc_true = [POLARITIES.index(g[2]) for r in records for g in r["gold"]]
    asc = classification_scores(asc_true, [POLARITIES.index(p) for p, _ in gold_asc])
    return {
        "e2e": set_scores(gold, pred),
        "ate": set_scores(spans_only(gold), spans_only(pred)),
        "asc": asc,
        "exact_match": exact_match_rate(gold, pred),
    }


# --- Rapor (plan §7.1–7.2): yalnız kayıtlı tahmin dosyalarını okur ---------------------------

def prediction_files(config, tags):
    """{sistem: [dosya adı, ...]}; eğitilen modellerde seed başına bir dosya.

    Yalnız bütün dosyaları diskte olan sistemler döner (ek deney henüz değerlendirilmediyse yok).
    """
    files = {model: [f"test_{model}_{tags[model + '/ate']}_{tags[model + '/asc']}_seed{seed}"
                     for seed in config["training"]["seeds"]]
             for model in TRAINED if f"{model}/ate" in tags and f"{model}/asc" in tags}
    files["ytu"] = ["test_ytu"]
    return {system: names for system, names in files.items()
            if all((PREDICTIONS / f"{name}.jsonl").exists() for name in names)}


def load_run(name):
    """{pool_id: {"pred": [(s, e, p)], "gold_asc": [p, ...]}}"""
    return {r["pool_id"]: {"pred": [tuple(p[:3]) for p in r["pred"]],
                           "gold_asc": [p for p, _ in r["gold_asc"]]}
            for r in read_jsonl(PREDICTIONS / f"{name}.jsonl")}


def gold_of(records):
    return {r["pool_id"]: [tuple(g) for g in r["gold"]] for r in records}


def pred_of(records, run):
    return {r["pool_id"]: run[r["pool_id"]]["pred"] for r in records}


def asc_scores(records, run, keep=lambda record, target: True):
    """Gold hedeflerle ASC; keep ile hedef alt kümesi seçilir."""
    true, pred = [], []
    for r in records:
        for target, label in zip(r["gold"], run[r["pool_id"]]["gold_asc"]):
            if keep(r, target):
                true.append(POLARITIES.index(target[2]))
                pred.append(POLARITIES.index(label))
    return classification_scores(true, pred)


def text_pairs(records, items):
    """Metin tabanlı çiftler: (Türkçe küçük harfli hedef metni, polarite); tekrarlar birleşir."""
    return {r["pool_id"]: [(turkish_lower(surface(r, s, e)), p) for s, e, p in items[r["pool_id"]]]
            for r in records}


def main_scores(records, run):
    gold, pred = gold_of(records), pred_of(records, run)
    asc = asc_scores(records, run)
    e2e = set_scores(gold, pred)
    return {
        "e2e_precision": e2e["precision"],
        "e2e_recall": e2e["recall"],
        "e2e_f1": e2e["f1"],
        "ate_f1": set_scores(spans_only(gold), spans_only(pred))["f1"],
        "asc_macro_f1": asc["macro_f1"],
        "asc_accuracy": asc["accuracy"],
        **{f"asc_{name}_f1": asc["per_class"][name]["f1"] for name in POLARITIES},
        "text_pair_f1": set_scores(text_pairs(records, gold), text_pairs(records, pred))["f1"],
        "exact_match": exact_match_rate(gold, pred),
    }


def recall(items, found):
    return sum(x in found for x in items) / len(items)


def subgroup_scores(records, run, train_targets):
    """Plan §7.2 alt grupları (önceden sabit)."""
    groups = {name: [r for r in records if stratum(r) == name]
              for name in ("single", "multi_same", "multi_mixed")}
    groups["negation"] = [r for r in records if "negation" in r["flags"]]
    for domain in sorted({r["domain"] for r in records}):
        groups[f"domain_{domain}"] = [r for r in records if r["domain"] == domain]
    result = {name: {"sentences": len(rows),
                     "e2e_f1": set_scores(gold_of(rows), pred_of(rows, run))["f1"]}
              for name, rows in groups.items()}
    result["negation"]["asc_macro_f1"] = asc_scores(groups["negation"], run)["macro_f1"]

    empty = [r for r in records if not r["gold"]]
    false_counts = [len(run[r["pool_id"]]["pred"]) for r in empty]
    result["no_target"] = {"sentences": len(empty),
                           "false_targets_per_sentence": statistics.mean(false_counts),
                           "sentences_with_false_target": sum(c > 0 for c in false_counts) / len(empty)}

    for name, unseen in (("unseen", True), ("seen", False)):
        def keep(r, target, unseen=unseen):
            return (turkish_lower(surface(r, *target[:2])) not in train_targets) == unseen
        spans, pairs = [], []
        for r in records:
            found = set(run[r["pool_id"]]["pred"])
            found_spans = {p[:2] for p in found}
            for target in map(tuple, r["gold"]):
                if keep(r, target):
                    spans.append(target[:2] in found_spans)
                    pairs.append(target in found)
        result[name] = {"targets": len(spans), "ate_recall": sum(spans) / len(spans),
                        "e2e_recall": sum(pairs) / len(pairs),
                        "asc_macro_f1": asc_scores(records, run, keep)["macro_f1"]}
    return result


def error_counts(records, run):
    """Hedef düzeyinde hata türleri: doğru, yanlış duygu, sınır hatası, kaçan, fazla."""
    counts = Counter()
    missed, extra = Counter(), Counter()
    for r in records:
        gold = [tuple(g) for g in r["gold"]]
        pred = run[r["pool_id"]]["pred"]
        gold_spans = {g[:2]: g[2] for g in gold}
        pred_spans = {p[:2]: p[2] for p in pred}

        def overlaps(span, others):
            return any(span[0] < e and s < span[1] for s, e in others)

        for span, polarity in gold_spans.items():
            if span in pred_spans:
                counts["correct" if pred_spans[span] == polarity else "wrong_polarity"] += 1
            elif overlaps(span, pred_spans):
                counts["boundary_gold"] += 1
            else:
                counts["missed"] += 1
                missed[turkish_lower(surface(r, *span))] += 1
        for span in pred_spans:
            if span in gold_spans:
                continue
            if overlaps(span, gold_spans):
                counts["boundary_pred"] += 1
            else:
                counts["extra"] += 1
                extra[turkish_lower(surface(r, *span))] += 1
    return counts, missed, extra


def mean_sd(values):
    values = list(values)
    return {"mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None}


def summarize(per_run):
    """[{anahtar: sayı veya iç içe sözlük}] -> aynı yapı, her sayı için ort ± SD."""
    first = per_run[0]
    if isinstance(first, dict):
        return {k: summarize([run[k] for run in per_run]) for k in first}
    return mean_sd(per_run)


# --- Mimari (kaydedilmiş config.json ve ağırlık başlıklarından; model çalıştırmaz) ----------------

def checkpoint_dir(system, task, tags, config):
    """Eğitilen modelde seed 42 checkpoint'i; YTÜ'de sabitlenmiş Hub sürümü (önbellekten)."""
    if config["models"][system]["trainable"]:
        from .pipeline import run_path
        return run_path(system, task, config["training"]["seeds"][0], tags[f"{system}/{task}"])
    from huggingface_hub import snapshot_download
    spec = config["models"][system][task]
    return Path(snapshot_download(spec["repo"], revision=spec["revision"],
                                  allow_patterns=["config.json", "tokenizer.json", "*.safetensors"]))


def parameter_counts(folder):
    """(encoder, head) parametre sayısı; yalnız safetensors başlığı okunur."""
    from safetensors import safe_open
    encoder = head = 0
    with safe_open(str(folder / "model.safetensors"), "pt") as weights:
        for key in weights.keys():
            size = 1
            for dim in weights.get_slice(key).get_shape():
                size *= dim
            if "pooler" in key or key.startswith(("classifier", "head.")):
                head += size
            else:
                encoder += size
    return encoder, head


def describe_heads(c):
    """transformers sınıflandırma head'leri (bu sürümün kaynak koduna göre)."""
    width, labels = c["hidden_size"], len(c.get("id2label", {})) or "k"
    if c["model_type"] == "modernbert":
        block = f"linear({width}→{width}) + {c.get('classifier_activation', 'gelu')} + LayerNorm"
        return (f"her token: {block} → dropout → linear({width}→3)",
                f"{c.get('classifier_pooling', 'cls')} pooling → {block} → dropout → linear({width}→3)")
    ate = f"her token: dropout → linear({width}→3)"
    if c["model_type"] == "bert":
        return ate, f"[CLS] → pooler: linear({width}→{width}) + tanh → dropout → linear({width}→3)"
    return ate, f"<s> → dropout → linear({width}→{width}) + tanh → dropout → linear({width}→3)"


def describe_backbone(c):
    if c["model_type"] == "modernbert":
        return (f"ModernBERT: pre-norm, RoPE, {c.get('local_attention')} token yerel + her "
                f"{c.get('global_attn_every_n_layers')}. katmanda global attention, GLU FFN")
    family = {"bert": "BERT", "xlm-roberta": "XLM-RoBERTa"}.get(c["model_type"], c["model_type"])
    return f"{family}: post-norm, öğrenilen mutlak konum gömmesi, tam attention"


def architecture_markdown(selection, config, level=1):
    h = "#" * level
    tags = selection["tags"]
    systems = [m for m in TRAINED if f"{m}/ate" in tags and f"{m}/asc" in tags] + ["ytu"]
    parts = [f"{h} Mimari",
             "Her sistem **iki ayrı fine-tune edilmiş modelden** oluşur. İkisi aynı ön eğitimli "
             "encoder'dan başlar; ağırlıkları ayrıdır ve ayrı eğitilir. Tahminde önce ATE modeli "
             "hedefleri bulur, sonra ASC modeli her hedef için bir kez çalışır.",
             "- **ATE (hedef bulma):** girdi sözcüklere bölünmüş yorumdur. Her token için "
             "`O` / `B-ASP` / `I-ASP` tahmin edilir. Bir sözcüğün etiketi ilk alt-sözcüğünden okunur; "
             "diğer alt-sözcükler ve özel tokenlar loss'a girmez (-100).",
             "- **ASC (duygu):** girdi cümle çiftidir: (yorum, hedef metni), yani "
             "`[CLS] yorum [SEP] hedef [SEP]` (tokenizer'ın kendi özel tokenlarıyla). Çıktı "
             "olumsuz / nötr / olumlu'dur.",
             f"- Ortak: en fazla {config['training']['max_length']} token, kesme yok; ağırlıklar "
             "float32, eğitimde BF16 autocast, tahmin float32.",
             f"{h}# Encoder gövdesi"]
    rows, heads = [], []
    for system in systems:
        ate, asc = (checkpoint_dir(system, task, tags, config) for task in ("ate", "asc"))
        c = json.loads((asc / "config.json").read_text(encoding="utf-8"))
        tokenizer = json.loads((asc / "tokenizer.json").read_text(encoding="utf-8"))["model"]["type"]
        encoder, ate_head = parameter_counts(ate)
        _, asc_head = parameter_counts(asc)
        rows.append([NAMES[system], describe_backbone(c), f"{tokenizer}, {c['vocab_size']:,}",
                     c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"],
                     c["intermediate_size"], f"{c['max_position_embeddings']:,}",
                     f"{encoder / 1e6:.0f} M"])
        ate_text, asc_text = describe_heads(c)
        heads.append([NAMES[system], ate_text, f"{ate_head:,}", asc_text, f"{asc_head:,}",
                      f"{(2 * encoder + ate_head + asc_head) / 1e6:.0f} M"])
    parts.append(_table(["Model", "Mimari", "Tokenizer, sözlük", "Katman", "Gizli boyut", "Attention head",
                         "FFN boyutu", "En uzun konum", "Encoder parametresi"], rows))
    parts += ["Encoder parametresinin büyük kısmı sözlük gömmesidir: XLM-RoBERTa ve mmBERT'in "
              "250 bin+ token'lık çok dilli sözlükleri bu yüzden parametreyi artırır.",
              f"{h}# Görev head'leri",
              _table(["Model", "ATE head", "ATE head parametresi", "ASC head", "ASC head parametresi",
                      "Pipeline toplamı (2 model)"], heads)]
    return "\n\n".join(parts) + "\n"


# --- Eğitim süresi ve epoch (run.json kayıtlarından; test verisi kullanmaz) ---------------------

def training_runs():
    """runs/ altındaki bütün eğitim kayıtları (overfit kontrolleri hariç)."""
    runs = []
    for path in sorted((ROOT / "runs").glob("*/*/*/seed*/run.json")):
        if path.parts[-5] == "_overfit":
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        run["tag"] = path.parts[-3]
        runs.append(run)
    return runs


def training_markdown(selection, config, level=1):
    """level: başlık seviyesi (ayrı dosyada 1, report.md içinde 2)."""
    h = "#" * level
    runs = training_runs()
    tags = selection["tags"]
    models = [m for m in TRAINED if f"{m}/ate" in tags and f"{m}/asc" in tags]
    seeds = config["training"]["seeds"]
    final = {(r["model"], r["task"], r["seed"]): r for r in runs
             if r["model"] in models and r["tag"] == tags[f"{r['model']}/{r['task']}"]}
    settings = config["training"]
    device = next((r["versions"].get("gpu") for r in runs if r.get("versions", {}).get("gpu")), None)
    parts = [f"{h} Eğitim süresi ve epoch",
             f"Kural: en fazla {settings['max_epochs']} epoch; her epoch sonunda dev ölçülür, dev skoru "
             f"{settings['early_stopping_patience']} epoch üst üste iyileşmezse eğitim durur ve dev'de en iyi "
             "epoch'un ağırlığı saklanır. Bu yüzden çalışan epoch = en iyi epoch + "
             f"{settings['early_stopping_patience']} olur (üst sınıra ulaşılmadıysa). "
             "Süreler tek GPU'da, sıralı koşulardan; her epoch'a dev değerlendirmesi dahildir."
             + (f" GPU: {device}." if device else ""),
             f"{h}# Final koşular (seçilen öğrenme oranı)",
             "Hücre: çalışan epoch (en iyi epoch) · süre."]
    rows = []
    for m in models:
        for task, label in (("ate", "Hedef bulma"), ("asc", "Duygu")):
            cells = []
            for seed in seeds:
                r = final.get((m, task, seed))
                cells.append(f"{r['epochs_run']:.0f} ({r['best_epoch']:.0f}) · {r['seconds'] / 60:.1f} dk"
                             if r else "–")
            rows.append([NAMES[m], label, tags[f"{m}/{task}"]] + cells)
    parts.append(_table(["Model", "Görev", "LR"] + [f"Seed {s}" for s in seeds], rows))

    parts += [f"{h}# Model başına özet"]
    rows = []
    for m in models:
        done = [s for s in seeds if (m, "ate", s) in final and (m, "asc", s) in final]
        per_seed = [(final[(m, "ate", s)]["seconds"] + final[(m, "asc", s)]["seconds"]) / 60
                    for s in done]
        per_epoch = [r["seconds"] / r["epochs_run"] for k, r in final.items() if k[0] == m]
        epochs = [r["epochs_run"] for k, r in final.items() if k[0] == m]
        everything = [r["seconds"] for r in runs if r["model"] == m]
        rows.append([NAMES[m],
                     f"{statistics.mean(per_seed):.1f} dk" if per_seed else "–",
                     f"{statistics.mean(per_epoch):.0f} sn" if per_epoch else "–",
                     f"{min(epochs):.0f}–{max(epochs):.0f}" if epochs else "–",
                     f"{max((r['peak_vram_gib'] for k, r in final.items() if k[0] == m), default=0):.2f} GiB",
                     len([r for r in runs if r["model"] == m]),
                     f"{sum(everything) / 3600:.2f} sa"])
    parts.append(_table(["Model", "Bir seed (ATE+ASC, ort.)", "Epoch başına (ort.)",
                         "Çalışan epoch aralığı", "Tepe eğitim VRAM", "Koşu sayısı (arama dahil)",
                         "Toplam GPU süresi"], rows))

    parts += [f"{h}# Öğrenme oranı araması (seed 42, dev)",
              "Hücre: dev skoru · çalışan epoch (en iyi epoch). Seçilen oran kalın."]
    search = {(r["model"], r["task"], r["lr"]): r for r in runs
              if r["seed"] == seeds[0] and r["class_weights"] == "none"}
    rates = settings["learning_rates"]
    rows = []
    for m in models:
        for task, label in (("ate", "Hedef bulma"), ("asc", "Duygu")):
            cells = []
            for lr in rates:
                r = search.get((m, task, lr))
                text = (f"{r['best_dev']:.4f} · {r['epochs_run']:.0f} ({r['best_epoch']:.0f})"
                        if r else "–")
                cells.append(f"**{text}**" if r and f"lr{lr:g}" == tags[f"{m}/{task}"] else text)
            rows.append([NAMES[m], label] + cells)
    parts.append(_table(["Model", "Görev"] + [f"LR {lr:g}" for lr in rates], rows))

    main_runs = [r for r in runs if r["model"] in MAIN_TRAINED]
    parts.append(f"Ana deney toplamı (BERTurk, XLM-RoBERTa, mmBERT; sınıf ağırlığı kararı ve LR araması "
                 f"dahil): {len(main_runs)} koşu, {sum(r['seconds'] for r in main_runs) / 3600:.1f} saat "
                 "GPU süresi.")
    extra_runs = [r for r in runs if r["model"] in EXTRA_TRAINED]
    if extra_runs:
        parts.append(f"Ek deney (ModernBERT-TR): {len(extra_runs)} koşu, "
                     f"{sum(r['seconds'] for r in extra_runs) / 3600:.1f} saat GPU süresi.")
    return "\n\n".join(parts) + "\n"


def report():
    config = load_config()
    selection = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))
    records = load_split("test", config)
    train_targets = {turkish_lower(surface(r, s, e)) for r in load_split("train", config)
                     for s, e, _ in r["gold"]}
    files = prediction_files(config, selection["tags"])
    runs = {system: [load_run(name) for name in names] for system, names in files.items()}

    result = {"test_sentences": len(records), "selection": selection, "files": files,
              "main": {}, "subgroups": {}, "errors": {}, "confusion_matrix": {}, "top_errors": {}}
    for system, system_runs in runs.items():
        result["main"][system] = summarize([main_scores(records, run) for run in system_runs])
        result["subgroups"][system] = summarize(
            [subgroup_scores(records, run, train_targets) for run in system_runs])
        errors = [error_counts(records, run) for run in system_runs]
        kinds = ("correct", "wrong_polarity", "boundary_gold", "missed", "boundary_pred", "extra")
        result["errors"][system] = {k: mean_sd(c[k] for c, _, _ in errors) for k in kinds}
        result["top_errors"][system] = {
            "missed": sum((m for _, m, _ in errors), Counter()).most_common(15),
            "extra": sum((e for _, _, e in errors), Counter()).most_common(15)}
        matrices = [asc_scores(records, run)["confusion_matrix"] for run in system_runs]
        result["confusion_matrix"][system] = [[sum(m[i][j] for m in matrices) / len(matrices)
                                               for j in range(3)] for i in range(3)]

    settings = config["evaluation"]
    gold = gold_of(records)
    preds = {m: [pred_of(records, run) for run in runs[m]] for m in TRAINED if m in runs}

    def compare_all(pairs):
        """Bonferroni her kıyas ailesi içinde (3 kıyas → %98,3 aralık)."""
        return {f"{a}-{b}": bootstrap_difference(gold, preds[a], preds[b],
                                                 samples=settings["bootstrap_samples"],
                                                 alpha=0.05 / len(pairs),
                                                 seed=settings["bootstrap_seed"])
                for a, b in pairs}
    result["bootstrap"] = compare_all(COMPARISONS)
    extra = [(a, b) for a, b in EXTRA_COMPARISONS if a in preds and b in preds]
    result["bootstrap_extra"] = compare_all(extra) if extra else {}

    out = ROOT / "results"
    cost = out / "benchmark.json"  # python -m absa.benchmark çıktısı (GPU gerekir)
    result["benchmark"] = json.loads(cost.read_text(encoding="utf-8")) if cost.exists() else None
    (out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    (out / "training.md").write_text(training_markdown(selection, config), encoding="utf-8")
    (out / "architecture.md").write_text(architecture_markdown(selection, config), encoding="utf-8")
    (out / "report.md").write_text(
        report_markdown(result) + "\n" + architecture_markdown(selection, config, level=2)
        + "\n" + training_markdown(selection, config, level=2), encoding="utf-8")
    from .figures import draw_all
    draw_all(result, out / "figures")
    print((out / "report.md").read_text(encoding="utf-8"))


def _cell(value, digits=3):
    if value["sd"] is None:
        return f"{value['mean']:.{digits}f}"
    return f"{value['mean']:.{digits}f} ± {value['sd']:.{digits}f}"


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def report_markdown(result):
    main, sub, errors = result["main"], result["subgroups"], result["errors"]
    order = (sorted(MAIN_TRAINED, key=lambda m: -main[m]["e2e_f1"]["mean"])
             + [m for m in EXTRA_TRAINED if m in main] + ["ytu"])
    parts = [f"# Test sonuçları ({result['test_sentences']} cümle)",
             "Eğitilen modellerde 3 seed ortalaması ± örneklem SD. YTÜ hazır modeldir (tek koşu, "
             "ek veriyle eğitilmiş); sıralamaya girmez. Gold etiketler LLM kaynaklıdır.",
             "## Ana tablo",
             _table(["Model", "Uçtan uca F1", "Kesinlik", "Duyarlılık", "ATE F1", "ASC macro-F1",
                     "ASC doğruluk", "Metin tabanlı çift F1", "Tam eşleşen cümle"],
                    [[NAMES[m]] + [_cell(main[m][k]) for k in (
                        "e2e_f1", "e2e_precision", "e2e_recall", "ate_f1", "asc_macro_f1",
                        "asc_accuracy", "text_pair_f1", "exact_match")] for m in order]),
             "## ASC sınıf bazında F1 (gold hedeflerle)",
             _table(["Model", "Olumsuz", "Nötr", "Olumlu"],
                    [[NAMES[m]] + [_cell(main[m][f"asc_{p}_f1"]) for p in POLARITIES]
                     for m in order]),
             "## İkili kıyas: uçtan uca F1 farkı (eşleştirilmiş bootstrap, 10.000 tekrar, "
             "Bonferroni %98,3 aralık)",
             _table(["Kıyas", "Fark", "%98,3 aralık", "Karar"],
                    [[f"{NAMES[a]} − {NAMES[b]}", f"{v['difference']:+.4f}",
                      f"[{v['low']:+.4f}, {v['high']:+.4f}]",
                      ("üstün: " + NAMES[a if v["difference"] > 0 else b]) if v["significant"]
                      else "belirgin fark yok"]
                     for (a, b), v in zip(COMPARISONS, result["bootstrap"].values())])]
    if result.get("bootstrap_extra"):
        parts += ["## Ek deney (plan §12): ModernBERT-TR, yalnız ABSA-TR ile aynı protokol",
                  "Ana kıyas ve sonuç değişmez. Aynı bootstrap, ayrı Bonferroni ailesi (%98,3).",
                  _table(["Kıyas", "Fark", "%98,3 aralık", "Karar"],
                         [[f"{NAMES[a]} − {NAMES[b]}", f"{v['difference']:+.4f}",
                           f"[{v['low']:+.4f}, {v['high']:+.4f}]",
                           ("üstün: " + NAMES[a if v["difference"] > 0 else b]) if v["significant"]
                           else "belirgin fark yok"]
                          for name, v in result["bootstrap_extra"].items()
                          for a, b in [name.split("-")]])]

    first = next(iter(sub.values()))
    group_rows = [("Tek hedef", "single"), ("Çoklu aynı", "multi_same"),
                  ("Çoklu karışık", "multi_mixed"), ("Olumsuzluk", "negation")]
    group_rows += [(f"Domain: {k[7:]}", k) for k in first if k.startswith("domain_")]
    parts += ["## Alt gruplar (betimsel; sıralamayı değiştirmez)",
              "Uçtan uca çift F1:",
              _table(["Alt grup", "Cümle"] + [NAMES[m] for m in order],
                     [[label, int(first[k]["sentences"]["mean"])]
                      + [_cell(sub[m][k]["e2e_f1"]) for m in order] for label, k in group_rows]),
              "Olumsuzluk cümlelerinde ASC macro-F1: " + ", ".join(
                  f"{NAMES[m]} {_cell(sub[m]['negation']['asc_macro_f1'])}" for m in order),
              f"Hedefsiz cümleler ({int(first['no_target']['sentences']['mean'])}):",
              _table(["Model", "Cümle başına yanlış hedef", "Yanlış hedef bulunan cümle oranı"],
                     [[NAMES[m], _cell(sub[m]["no_target"]["false_targets_per_sentence"]),
                       _cell(sub[m]["no_target"]["sentences_with_false_target"])] for m in order]),
              f"Görülmemiş / görülmüş hedef ({int(first['unseen']['targets']['mean'])} / "
              f"{int(first['seen']['targets']['mean'])} hedef):",
              _table(["Model", "ATE recall görülmemiş", "ATE recall görülmüş",
                      "Çift recall görülmemiş", "Çift recall görülmüş",
                      "ASC macro-F1 görülmemiş", "ASC macro-F1 görülmüş"],
                     [[NAMES[m]] + [_cell(sub[m][g][k]) for k in
                                    ("ate_recall", "e2e_recall", "asc_macro_f1")
                                    for g in ("unseen", "seen")] for m in order])]
    labels = [("correct", "Doğru"), ("wrong_polarity", "Yanlış duygu"),
              ("boundary_gold", "Sınır hatası (gold)"), ("missed", "Kaçan"),
              ("boundary_pred", "Sınır hatası (tahmin)"), ("extra", "Fazla")]
    parts += ["## Hata analizi (hedef sayısı, seed ortalaması)",
              "Gold hedefler: doğru / yanlış duygu / sınırı kayan / tamamen kaçan. "
              "Tahminler: sınırı kayan / tamamen fazla.",
              _table(["Model"] + [t for _, t in labels],
                     [[NAMES[m]] + [f"{errors[m][k]['mean']:.0f}" for k, _ in labels]
                      for m in order])]
    for m in order[:1]:
        top = result["top_errors"][m]
        parts += [f"En çok kaçırılan / fazla bulunan hedefler ({NAMES[m]}, 3 seed toplamı):",
                  _table(["Kaçan", "Sayı", "Fazla", "Sayı"],
                         [[a[0], a[1], b[0], b[1]] for a, b in zip(top["missed"], top["extra"])])]
    cost = result.get("benchmark")
    if cost:
        rows = []
        for m in [m for m in order if m in cost["systems"]]:
            row = cost["systems"][m]
            train = row.get("training")
            rows.append([NAMES[m], f"{sum(row['parameters_m'].values()):.0f}",
                         f"{row['p50_ms']:.1f}", f"{row['p95_ms']:.1f}",
                         f"{row['inference_peak_vram_gib']:.2f}",
                         f"{train['ate']['minutes'] + train['asc']['minutes']:.1f}" if train else "–",
                         f"{max(t['peak_vram_gib'] for t in train.values()):.2f}" if train else "–"])
        parts += [f"## Maliyet ({cost['device']}; gecikme: batch 1, {cost['sentences']} cümle, "
                  f"{cost['warmup']} ısınma, seed 42 modelleri, float32)",
                  _table(["Model", "Parametre (M, ATE+ASC)", "Gecikme p50 (ms)", "Gecikme p95 (ms)",
                          "Tahmin tepe VRAM (GiB)", "Eğitim süresi ATE+ASC (dk, seed ort.)",
                          "Eğitim tepe VRAM (GiB)"], rows)]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--ate-tag")
    parser.add_argument("--asc-tag")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        return report()
    if not args.model:
        parser.error("--model veya --report gerekli")

    records = load_split(args.split)
    if any(g[2] is None for r in records for g in r["gold"]):
        raise ValueError("Değerlendirme verisinde polaritesiz hedef olmamalı")
    pipeline = Pipeline(args.model, args.seed, {"ate": args.ate_tag, "asc": args.asc_tag})
    predictions = pipeline.predict_records(records)
    gold_asc = pipeline.classify([(r, s, e) for r in records for s, e, _ in r["gold"]])
    scores = score(records, predictions, gold_asc)

    name = f"{args.split}_{args.model}" + (
        f"_{args.ate_tag}_{args.asc_tag}_seed{args.seed}" if args.seed is not None else "")
    out = ROOT / "results" / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    gold_iter = iter(gold_asc)
    write_jsonl(out / f"{name}.jsonl", [
        {"pool_id": r["pool_id"], "pred": found,
         "gold_asc": [list(next(gold_iter)) for _ in r["gold"]]}
        for r, found in zip(records, predictions)])
    (out / f"{name}.scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(name, json.dumps({"e2e_f1": round(scores["e2e"]["f1"], 4),
                            "ate_f1": round(scores["ate"]["f1"], 4),
                            "asc_macro_f1": round(scores["asc"]["macro_f1"], 4),
                            "neutral_f1": round(scores["asc"]["per_class"]["neutral"]["f1"], 4)}))


if __name__ == "__main__":
    main()
