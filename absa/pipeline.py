"""Uçtan uca tahmin: ATE hedefleri bulur, ASC her hedefin duygusunu verir (plan §5).

Değerlendirme ve arayüz aynı sınıfı kullanır. Tahminler float32 ile yapılır.
"""
import torch

from . import POLARITIES, ROOT, load_config
from .data import segment, surface
from .decode import bio_to_spans, first_subword_tags
from .models import load_model, load_tokenizer


def run_path(model, task, seed, tag):
    return ROOT / "runs" / model / task / tag / f"seed{seed}" / "model"


class Pipeline:
    def __init__(self, model, seed=None, tags=None, config=None, batch_size=32):
        """Eğitilen modellerde tags = {"ate": "lr2e-05", "asc": ...}; YTÜ için gerekmez."""
        self.config = config or load_config()
        self.max_length = self.config["training"]["max_length"]
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        trainable = self.config["models"][model]["trainable"]
        self.tokenizers, self.models = {}, {}
        for task in ("ate", "asc"):
            checkpoint = run_path(model, task, seed, tags[task]) if trainable else None
            if checkpoint is not None and not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            self.tokenizers[task] = load_tokenizer(model, task, self.config)
            self.models[task] = load_model(model, task, self.config,
                                           checkpoint and str(checkpoint)).to(self.device).eval()

    def _batches(self, items):
        for i in range(0, len(items), self.batch_size):
            yield items[i:i + self.batch_size]

    def _encode(self, task, *inputs, **kwargs):
        encoding = self.tokenizers[task](*inputs, padding=True, return_tensors="pt", **kwargs)
        if encoding["input_ids"].shape[1] > self.max_length:
            raise ValueError(f"Girdi {self.max_length} token sınırını aşıyor")
        return encoding

    @torch.inference_mode()
    def find_targets(self, records):
        """Her kayıt için [(start, end)] sözcük aralıkları."""
        spans = []
        for batch in self._batches(records):
            encoding = self._encode("ate", [r["words"] for r in batch], is_split_into_words=True)
            tags = self.models["ate"](**encoding.to(self.device)).logits.argmax(-1).tolist()
            for i in range(len(batch)):
                spans.append(bio_to_spans(first_subword_tags(encoding.word_ids(i), tags[i])))
        return spans

    @torch.inference_mode()
    def classify(self, pairs):
        """pairs: [(kayıt, start, end)] -> [(polarite, model skoru)]."""
        results = []
        for batch in self._batches(pairs):
            encoding = self._encode("asc", [r["text"] for r, _, _ in batch],
                                    [surface(r, s, e) for r, s, e in batch])
            scores = self.models["asc"](**encoding.to(self.device)).logits.float().softmax(-1)
            best = scores.max(-1)
            results.extend((POLARITIES[i], round(p, 4))
                           for i, p in zip(best.indices.tolist(), best.values.tolist()))
        return results

    def predict_records(self, records):
        """Her kayıt için [[start, end, polarite, skor], ...]."""
        spans = self.find_targets(records)
        pairs = [(r, s, e) for r, found in zip(records, spans) for s, e in found]
        labels = iter(self.classify(pairs))
        return [[[s, e, *next(labels)] for s, e in found] for found in spans]

    def predict(self, texts):
        """Serbest metin -> [{"target", "start", "end", "polarity", "score"}] (karakter konumu)."""
        records = []
        for text in texts:
            offsets = segment(text)
            records.append({"text": text, "offsets": offsets,
                            "words": [text[s:e] for s, e in offsets]})
        output = []
        for record, found in zip(records, self.predict_records(records)):
            output.append([{"target": surface(record, s, e),
                            "start": record["offsets"][s][0], "end": record["offsets"][e - 1][1],
                            "polarity": p, "score": score} for s, e, p, score in found])
        return output
