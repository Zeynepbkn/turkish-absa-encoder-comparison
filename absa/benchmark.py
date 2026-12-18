"""Gecikme ve VRAM (plan §7.2): batch 1, seed 42 ile seçilmiş sabit 200 test cümlesi,
20 ısınma koşusu, model yükleme süresi hariç. Eğitim maliyeti run.json dosyalarından okunur.

  python -m absa.benchmark
"""
import json
import random
import statistics
import time

import numpy as np
import torch

from . import ROOT, load_config
from .data import load_split
from .pipeline import Pipeline, run_path

SENTENCES = 200
WARMUP = 20
SYSTEMS = ("berturk", "xlmr", "mmbert", "modernbert", "ytu")


def measure(pipeline, records):
    for record in records[:WARMUP]:
        pipeline.predict_records([record])
    torch.cuda.synchronize()
    times = []
    for record in records:
        start = time.perf_counter()
        pipeline.predict_records([record])
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "mean_ms": statistics.mean(times)}


def training_cost(model, tags, seeds):
    """ATE + ASC final koşularının seed ortalaması: süre (dk) ve tepe VRAM (GiB)."""
    result = {}
    for task in ("ate", "asc"):
        runs = [json.loads((run_path(model, task, seed, tags[f"{model}/{task}"]).parent
                            / "run.json").read_text(encoding="utf-8")) for seed in seeds]
        result[task] = {"minutes": statistics.mean(r["seconds"] for r in runs) / 60,
                        "peak_vram_gib": max(r["peak_vram_gib"] for r in runs),
                        "epochs": statistics.mean(r["epochs_run"] for r in runs)}
    return result


def main():
    config = load_config()
    if not torch.cuda.is_available():
        raise SystemExit("Gecikme ölçümü GPU ister")
    tags = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))["tags"]
    seeds = config["training"]["seeds"]
    records = random.Random(42).sample(load_split("test", config), SENTENCES)
    result = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "sentences": SENTENCES, "warmup": WARMUP, "systems": {}}
    for system in SYSTEMS:
        if config["models"][system]["trainable"] and f"{system}/ate" not in tags:
            continue
        trainable = config["models"][system]["trainable"]
        system_tags = ({"ate": tags[f"{system}/ate"], "asc": tags[f"{system}/asc"]}
                       if trainable else None)
        pipeline = Pipeline(system, seeds[0] if trainable else None, system_tags, config)
        parameters = {task: sum(p.numel() for p in m.parameters())
                      for task, m in pipeline.models.items()}
        torch.cuda.reset_peak_memory_stats()
        row = measure(pipeline, records)
        row["inference_peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
        row["parameters_m"] = {task: n / 1e6 for task, n in parameters.items()}
        if trainable:
            row["training"] = training_cost(system, tags, seeds)
        result["systems"][system] = row
        print(system, {k: round(v, 2) for k, v in row.items() if isinstance(v, float)})
        del pipeline
        torch.cuda.empty_cache()
    out = ROOT / "results" / "benchmark.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
