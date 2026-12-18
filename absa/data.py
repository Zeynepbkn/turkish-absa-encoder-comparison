"""Veri ön işleme (plan §4) ve model girdileri.

Hedefler sözcük indeksiyle tutulur: (start, end, polarity), end hariç.
polarity=None: aynı hedef metni için etiketler çelişiyor; hedef ATE'de kalır, ASC'de kullanılmaz.
Çalıştırma: python -m absa.data
"""
import hashlib
import json
import re
import unicodedata

from . import BIO_LABELS, IGNORE_INDEX, POLARITIES, ROOT, load_config

WORD_PATTERN = re.compile(r"\w+|[^\w\s]")


def segment(text):
    """Sözcük ve noktalama karakter aralıkları. Metin değiştirilmez."""
    return [
        (m.start(), m.end())
        for m in WORD_PATTERN.finditer(text)
        # U+200D gibi görünmez biçim karakterleri bazı tokenizer'larda token üretmez.
        if not all(unicodedata.category(c) == "Cf" for c in m.group())
    ]


def surface(record, start, end):
    """Sözcük aralığının orijinal metindeki karşılığı."""
    return record["text"][record["offsets"][start][0]:record["offsets"][end - 1][1]]


def prepare_record(row):
    """Ham satırı onarır. Dönüş: (kayıt | None, sorunlar, sayaçlar)."""
    text = row["text"]
    offsets = segment(text)
    starts = {s for s, _ in offsets}
    ends = {e for _, e in offsets}
    explicit = [a for a in row["aspects"] if a["span"] is not None]
    annotation_count = {}
    for a in explicit:
        annotation_count[a["span"]] = annotation_count.get(a["span"], 0) + 1

    gold = {}          # (start_word, end_word) -> polarite kümesi
    repeats = []       # belirsiz tekrarların sözcükleri
    problems = []
    stats = {"snapped": 0, "ambiguous": 0}

    # Uzun hedef önce yerleşir: "kulaklık", "kulaklık pedleri"nin içine düşmez.
    for a in sorted(explicit, key=lambda a: -len(a["span"])):
        span, polarity = a["span"], a["polarity"]
        occurrences = [m.start() for m in re.finditer(f"(?={re.escape(span)})", text)]
        if not span.strip() or polarity not in POLARITIES or not occurrences:
            problems.append(f"invalid_annotation: {span!r} {polarity!r}")
            continue

        full = [s for s in occurrences if s in starts and s + len(span) in ends]
        left = [s for s in occurrences if s in starts]
        candidates = full or left or occurrences
        if not full:
            stats["snapped"] += 1
        if len(candidates) > 1 and annotation_count[span] != len(candidates):
            stats["ambiguous"] += 1
            repeats.extend(i for s in candidates for i in _covering_words(offsets, s, s + len(span)))

        # Önce asıl adaylar, hepsi doluysa span'ın diğer geçişleri denenir.
        places = []
        for s in dict.fromkeys(candidates + left + occurrences):
            words = _covering_words(offsets, s, s + len(span))
            places.append((words[0], words[-1] + 1))
        place = next((p for p in places if not _overlaps(p, gold)), places[0])
        gold.setdefault(place, set()).add(polarity)

    keys = sorted(gold)
    if any(a[1] > b[0] for a, b in zip(keys, keys[1:])):
        problems.append("overlapping_targets")
    if problems:
        return None, problems, stats

    # ASC girdisi (yorum, hedef metni) olduğundan çelişki hedef metnine göre aranır.
    polarities = {}
    for start, end in keys:
        target = text[offsets[start][0]:offsets[end - 1][1]]
        polarities.setdefault(target, set()).update(gold[start, end])
    targets = []
    for start, end in keys:
        found = polarities[text[offsets[start][0]:offsets[end - 1][1]]]
        targets.append([start, end, next(iter(found)) if len(found) == 1 else None])

    in_gold = {i for start, end in keys for i in range(start, end)}
    record = {
        "pool_id": row["pool_id"],
        "domain": row["domain"],
        "flags": row["flags"],
        "text": text,
        "words": [text[s:e] for s, e in offsets],
        "offsets": [list(o) for o in offsets],
        "gold": targets,
        "ignore": sorted(set(repeats) - in_gold),
    }
    return record, [], stats


def _covering_words(offsets, start, end):
    return [i for i, (s, e) in enumerate(offsets) if e > start and s < end]


def _overlaps(place, others):
    return any(place[0] < end and start < place[1] for start, end in others)


def prepare_split(rows):
    records, excluded = [], []
    totals = {"snapped": 0, "ambiguous": 0}
    for row in rows:
        record, problems, stats = prepare_record(row)
        for key in totals:
            totals[key] += stats[key]
        if record is None:
            excluded.append({"pool_id": row["pool_id"], "problems": problems})
        else:
            records.append(record)
    summary = {
        "rows_in": len(rows),
        "rows_kept": len(records),
        "gold_targets": sum(len(r["gold"]) for r in records),
        "neutral_targets": sum(g[2] == "neutral" for r in records for g in r["gold"]),
        "conflicting_targets": sum(g[2] is None for r in records for g in r["gold"]),
        "conflicting_rows": [r["pool_id"] for r in records if any(g[2] is None for g in r["gold"])],
        "snapped_annotations": totals["snapped"],
        "ambiguous_annotations": totals["ambiguous"],
        "excluded": excluded,
    }
    return records, summary


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_split(split, config=None):
    """İşlenmiş split'i okur (önce `python -m absa.data`)."""
    config = config or load_config()
    return read_jsonl(ROOT / config["data"]["processed_dir"] / f"{split}.jsonl")


def bio_labels(record):
    """Sözcük düzeyinde ATE etiketleri."""
    labels = [BIO_LABELS.index("O")] * len(record["words"])
    for i in record["ignore"]:
        labels[i] = IGNORE_INDEX
    for start, end, _ in record["gold"]:
        labels[start] = BIO_LABELS.index("B-ASP")
        labels[start + 1:end] = [BIO_LABELS.index("I-ASP")] * (end - start - 1)
    return labels


def encode_ate(record, tokenizer, max_length):
    """Etiket her sözcüğün ilk alt token'ına verilir; diğerleri -100."""
    encoding = tokenizer(record["words"], is_split_into_words=True)
    word_ids = encoding.word_ids()
    _check_length(encoding, max_length, record["pool_id"])
    if {w for w in word_ids if w is not None} != set(range(len(record["words"]))):
        raise ValueError(f"{record['pool_id']}: token üretmeyen sözcük var")
    word_labels = bio_labels(record)
    labels, previous = [], None
    for w in word_ids:
        labels.append(IGNORE_INDEX if w is None or w == previous else word_labels[w])
        previous = w
    return {**encoding, "labels": labels}


def encode_asc(record, start, end, polarity, tokenizer, max_length):
    """(yorum, hedef) cümle çifti."""
    encoding = tokenizer(record["text"], text_pair=surface(record, start, end))
    _check_length(encoding, max_length, record["pool_id"])
    return {**encoding, "labels": POLARITIES.index(polarity)}


def _check_length(encoding, max_length, pool_id):
    if len(encoding["input_ids"]) > max_length:
        raise ValueError(f"{pool_id}: {len(encoding['input_ids'])} token > max_length={max_length}")


def main():
    config = load_config()
    data = config["data"]
    out_dir = ROOT / data["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = {"revision": data["revision"], "splits": {}}
    for split, name in data["files"].items():
        path = ROOT / data["raw_dir"] / name
        if not path.exists():
            from huggingface_hub import hf_hub_download
            hf_hub_download(data["repo"], name, repo_type="dataset", revision=data["revision"],
                            local_dir=ROOT / data["raw_dir"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != data["sha256"][split]:
            raise ValueError(f"{path} sabitlenen veri sürümüyle aynı değil")
        records, summary = prepare_split(read_jsonl(path))
        if split != "train" and (summary["excluded"] or summary["conflicting_rows"]):
            raise ValueError(f"{split}: değerlendirme verisinde elenen veya çelişkili satır var")
        write_jsonl(out_dir / f"{split}.jsonl", records)
        audit["splits"][split] = summary
        print(split, {k: len(v) if isinstance(v, list) else v for k, v in summary.items()})
    (out_dir / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
