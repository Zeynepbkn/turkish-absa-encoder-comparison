"""Plan §6 sırasını uygular; biten koşuları atlar, yarıda kalırsa kaldığı yerden sürer.

1. Sınıf ağırlığı: BERTurk ASC, seed 42, LR 2e-5; ağırlıksız ve sqrt ağırlıklı karşılaştırılır.
2. LR araması: her model ve görev için {1e-5, 2e-5, 4e-5}, seed 42; eşitlikte 2e-5.
3. Final: seçilen ayarlarla kalan seed'ler (seed 42 koşusu final sayılır).

Kararlar results/selection.json dosyasına yazılır. Test seti kullanılmaz.
  python -m absa.experiment            # çalıştır
  python -m absa.experiment --dry-run  # yalnız sırayı göster
"""
import argparse
import json
import subprocess
import sys
import time

from . import ROOT, load_config

SELECTION = ROOT / "results" / "selection.json"
LOGS = ROOT / "runs" / "_logs"


def tag(lr, weights="none"):
    return f"lr{lr:g}" + ("-sqrtw" if weights == "sqrt" else "")


def result(model, task, lr, seed, weights="none"):
    path = ROOT / "runs" / model / task / tag(lr, weights) / f"seed{seed}" / "run.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def train(model, task, lr, seed, weights, dry_run):
    """Koşu yoksa eğitir. Başarısız koşu aynı seed ile bir kez tekrarlanır (plan §6)."""
    if result(model, task, lr, seed, weights):
        return result(model, task, lr, seed, weights)
    name = f"{model}_{task}_{tag(lr, weights)}_seed{seed}"
    print(time.strftime("%H:%M"), "eğitim:", name, flush=True)
    if dry_run:
        return None
    command = [sys.executable, "-m", "absa.train", "--model", model, "--task", task,
               "--lr", str(lr), "--seed", str(seed), "--class-weights", weights]
    for attempt in (1, 2):
        with open(LOGS / f"{name}_try{attempt}.log", "w", encoding="utf-8") as log:
            code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        if code == 0:
            found = result(model, task, lr, seed, weights)
            print(time.strftime("%H:%M"), "bitti:", name, "dev:", round(found["best_dev"], 4),
                  "süre:", found["seconds"], "sn", flush=True)
            return found
        print(time.strftime("%H:%M"), f"HATA (deneme {attempt}):", name, flush=True)
    raise SystemExit(f"{name} iki kez başarısız oldu; günlük: {LOGS}")


def best_lr(scores, default):
    """En yüksek dev skoru; eşitlikte varsayılan LR."""
    top = max(scores.values())
    return default if scores[default] == top else min(lr for lr, s in scores.items() if s == top)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    settings = load_config()["training"]
    models = [m for m, spec in load_config()["models"].items() if spec["trainable"]]
    default, seeds = settings["default_learning_rate"], settings["seeds"]
    LOGS.mkdir(parents=True, exist_ok=True)
    selection = json.loads(SELECTION.read_text(encoding="utf-8")) if SELECTION.exists() else {}

    if "class_weights" not in selection:
        plain = train("berturk", "asc", default, seeds[0], "none", args.dry_run)
        weighted = train("berturk", "asc", default, seeds[0], "sqrt", args.dry_run)
        if args.dry_run:
            return
        # Eşitlikte daha basit seçenek: ağırlıksız.
        selection["class_weights"] = "sqrt" if weighted["best_dev"] > plain["best_dev"] else "none"
        selection["class_weight_dev"] = {"none": plain["best_dev"], "sqrt": weighted["best_dev"]}
        SELECTION.parent.mkdir(parents=True, exist_ok=True)
        SELECTION.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    weights = {"ate": "none", "asc": selection.get("class_weights", "none")}

    for model in models:
        for task in ("ate", "asc"):
            key = f"{model}/{task}"
            if key not in selection.get("tags", {}):
                scores = {lr: train(model, task, lr, seeds[0], weights[task], args.dry_run)
                          for lr in settings["learning_rates"]}
                if args.dry_run:
                    continue
                lr = best_lr({lr: r["best_dev"] for lr, r in scores.items()}, default)
                selection.setdefault("tags", {})[key] = tag(lr, weights[task])
                selection.setdefault("search_dev", {})[key] = {
                    f"{lr:g}": r["best_dev"] for lr, r in scores.items()}
                SELECTION.write_text(json.dumps(selection, indent=2), encoding="utf-8")
            lr = float(selection["tags"][key].removeprefix("lr").removesuffix("-sqrtw"))
            for seed in seeds[1:]:
                train(model, task, lr, seed, weights[task], args.dry_run)
    if not args.dry_run:
        print(time.strftime("%H:%M"), "Tüm koşular tamam:", json.dumps(selection["tags"]))


if __name__ == "__main__":
    main()
