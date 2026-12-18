"""Model kaydı: config.yaml'daki her encoder için tokenizer ve model yükleme.

Çalıştırma (tüm checkpoint'leri doğrular): python -m absa.models
"""
import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoModelForTokenClassification, AutoTokenizer)

from . import BIO_LABELS, POLARITIES, load_config

TASKS = {
    "ate": (AutoModelForTokenClassification, BIO_LABELS),
    "asc": (AutoModelForSequenceClassification, POLARITIES),
}


def load_tokenizer(name, task, config):
    spec = config["models"][name][task]
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
    if not tokenizer.is_fast:
        raise ValueError(f"{name}: word_ids() için fast tokenizer gerekli")
    return tokenizer


def load_model(name, task, config, checkpoint=None):
    """checkpoint verilmezse: eğitilecek modeller için ön eğitimli ağırlık
    (yeni head), YTÜ referansı için yayımlanmış hazır model."""
    cls, labels = TASKS[task]
    spec = config["models"][name][task]
    source = {"pretrained_model_name_or_path": checkpoint or spec["repo"]}
    if checkpoint is None:
        source["revision"] = spec["revision"]
    kwargs = {"dtype": torch.float32}
    if checkpoint is None and config["models"][name]["trainable"]:
        kwargs.update(num_labels=len(labels),
                      id2label=dict(enumerate(labels)),
                      label2id={label: i for i, label in enumerate(labels)})
    model, info = cls.from_pretrained(**source, **kwargs, output_loading_info=True)

    found = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    if found != [label.lower() for label in labels]:
        raise ValueError(f"{name}/{task}: beklenmeyen etiket sırası {found}")
    is_ready = checkpoint is not None or not config["models"][name]["trainable"]
    if is_ready and info["missing_keys"]:
        raise ValueError(f"{name}/{task}: eksik ağırlıklar {sorted(info['missing_keys'])}")
    return model


def main():
    config = load_config()
    for name in config["models"]:
        for task in TASKS:
            tokenizer = load_tokenizer(name, task, config)
            model = load_model(name, task, config)
            parameters = sum(p.numel() for p in model.parameters()) / 1e6
            print(f"OK {name}/{task}: {type(tokenizer).__name__}, {parameters:.0f}M, "
                  f"{next(model.parameters()).dtype}")


if __name__ == "__main__":
    main()
