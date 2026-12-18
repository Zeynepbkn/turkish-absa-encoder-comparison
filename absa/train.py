"""ATE veya ASC eğitimi (plan §6). Seçim dev setiyle yapılır; test kullanılmaz.

Örnekler:
  python -m absa.train --model berturk --task ate --seed 42
  python -m absa.train --model berturk --task asc --seed 42 --class-weights sqrt
  python -m absa.train --model berturk --task ate --overfit 32 --lr 5e-5   # kod kontrolü
"""
import argparse
import json
import platform
import shutil
import time
from collections import Counter

import numpy as np
import torch
import transformers
from transformers import (DataCollatorForTokenClassification, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

from . import POLARITIES, ROOT, load_config
from .data import encode_asc, encode_ate, load_split
from .decode import bio_to_spans
from .metrics import classification_scores, set_scores
from .models import load_model, load_tokenizer

OVERFIT_EPOCHS = 30


def ate_features(records, tokenizer, max_length, mask_repeats):
    """Değerlendirmede maske yoktur: her sözcüğün etiketi görünür (plan §4.5)."""
    return [dict(encode_ate(r if mask_repeats else {**r, "ignore": []}, tokenizer, max_length))
            for r in records]


def asc_features(records, tokenizer, max_length):
    """Polaritesi çelişkili (None) hedefler ASC'ye girmez (plan §4.6)."""
    return [dict(encode_asc(r, s, e, p, tokenizer, max_length))
            for r in records for s, e, p in r["gold"] if p is not None]


def ate_metric(records):
    gold = {i: [tuple(g[:2]) for g in r["gold"]] for i, r in enumerate(records)}

    def compute(prediction):
        tags, labels = prediction.predictions.argmax(-1), prediction.label_ids
        found = {i: bio_to_spans(tags[i][labels[i] != -100].tolist()) for i in gold}
        return {"span_f1": set_scores(gold, found)["f1"]}
    return compute, "span_f1"


def asc_metric():
    def compute(prediction):
        scores = classification_scores(prediction.label_ids, prediction.predictions.argmax(-1))
        return {"macro_f1": scores["macro_f1"], "neutral_f1": scores["per_class"]["neutral"]["f1"]}
    return compute, "macro_f1"


def sqrt_inverse_weights(features):
    """Ters frekansın karekökü, ortalaması 1 olacak biçimde."""
    counts = Counter(f["labels"] for f in features)
    weights = np.array([1 / np.sqrt(counts[i]) for i in range(len(POLARITIES))])
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def weighted_loss(weights):
    def loss(outputs, labels, num_items_in_batch=None):
        return torch.nn.functional.cross_entropy(
            outputs.logits.float(), labels, weight=weights.to(outputs.logits.device))
    return loss


def run_dir(args):
    if args.overfit:
        return ROOT / "runs" / "_overfit" / args.model / args.task
    tag = f"lr{args.lr:g}" + ("-sqrtw" if args.class_weights == "sqrt" else "")
    return ROOT / "runs" / args.model / args.task / tag / f"seed{args.seed}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", required=True, choices=["ate", "asc"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--class-weights", choices=["none", "sqrt"], default="none")
    parser.add_argument("--overfit", type=int, metavar="N",
                        help="yalnız ilk N train cümlesiyle eğitip aynı cümlelerde ölç")
    args = parser.parse_args()

    config = load_config()
    settings = config["training"]
    if not config["models"][args.model]["trainable"]:
        raise SystemExit(f"{args.model} eğitilmez (dış referans)")
    args.lr = args.lr or settings["default_learning_rate"]
    if args.task == "ate" and args.class_weights != "none":
        raise SystemExit("ATE ağırlıksız eğitilir (plan §6)")
    out = run_dir(args)
    if (out / "run.json").exists() and not args.overfit:
        raise SystemExit(f"{out} zaten tamamlanmış")

    set_seed(args.seed)
    max_length = settings["max_length"]
    tokenizer = load_tokenizer(args.model, args.task, config)
    train_records, dev_records = load_split("train", config), load_split("dev", config)
    if args.overfit:
        train_records = dev_records = train_records[:args.overfit]

    if args.task == "ate":
        train = ate_features(train_records, tokenizer, max_length, mask_repeats=True)
        dev = ate_features(dev_records, tokenizer, max_length, mask_repeats=False)
        collator = DataCollatorForTokenClassification(tokenizer)
        compute_metrics, metric = ate_metric(dev_records)
    else:
        train = asc_features(train_records, tokenizer, max_length)
        dev = asc_features(dev_records, tokenizer, max_length)
        collator = DataCollatorWithPadding(tokenizer)
        compute_metrics, metric = asc_metric()
    loss = weighted_loss(sqrt_inverse_weights(train)) if args.class_weights == "sqrt" else None

    training_args = TrainingArguments(
        output_dir=str(out),
        seed=args.seed,
        data_seed=args.seed,
        learning_rate=args.lr,
        per_device_train_batch_size=settings["batch_size"],
        per_device_eval_batch_size=64,
        num_train_epochs=OVERFIT_EPOCHS if args.overfit else settings["max_epochs"],
        weight_decay=settings["weight_decay"],
        lr_scheduler_type="linear",
        warmup_steps=settings["warmup_ratio"],     # 1'den küçük değer oran olarak yorumlanır
        bf16=True,
        eval_strategy="epoch",
        save_strategy="no" if args.overfit else "epoch",
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=not args.overfit,
        metric_for_best_model=metric,
        greater_is_better=True,
        logging_strategy="epoch",
        report_to="none",
        dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=load_model(args.model, args.task, config),
        args=training_args,
        train_dataset=train,
        eval_dataset=dev,
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        compute_loss_func=loss,
        callbacks=[] if args.overfit else
        [EarlyStoppingCallback(early_stopping_patience=settings["early_stopping_patience"])],
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    duration = time.time() - start
    final = trainer.evaluate()

    if not args.overfit:
        trainer.save_model(str(out / "model"))
        for checkpoint in out.glob("checkpoint-*"):
            shutil.rmtree(checkpoint)
    evals = [h for h in trainer.state.log_history if f"eval_{metric}" in h]
    summary = {
        "model": args.model, "task": args.task, "seed": args.seed, "lr": args.lr,
        "class_weights": args.class_weights, "overfit": args.overfit,
        "metric": metric,
        "best_dev": final[f"eval_{metric}"],
        "best_epoch": max(evals, key=lambda h: h[f"eval_{metric}"])["epoch"],
        "epochs_run": trainer.state.epoch,
        "train_examples": len(train), "dev_examples": len(dev),
        "seconds": round(duration),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "model_spec": config["models"][args.model][args.task],
        "data_revision": config["data"]["revision"],
        "training": settings,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__,
                     "gpu": torch.cuda.get_device_name()},
        "log_history": trainer.state.log_history,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("model", "task", "best_dev", "best_epoch", "epochs_run", "seconds",
                       "peak_vram_gib")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
