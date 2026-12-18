# Turkish ABSA: Encoder Comparison

A controlled comparison of pre-trained encoders for **Turkish aspect-based sentiment analysis (ABSA)**:

- [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased): a Turkish monolingual model;
- [XLM-RoBERTa-base](https://huggingface.co/FacebookAI/xlm-roberta-base): a multilingual model;
- [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base): a newer multilingual model;
- [ModernBERT-TR-base](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-base): a Turkish ModernBERT, added as a follow-up experiment.

All of them are trained under one frozen protocol on [ABSA-TR](https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr). The ready-made YTÜ models are used as an external reference, without retraining:

- [modernbert-tr-absa-extraction](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-absa-extraction) for ATE;
- [modernbert-tr-absa-polarity](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-absa-polarity) for ASC.

Both are fine-tuned from [ModernBERT-TR-base](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-base), a Turkish ModernBERT encoder with about 150M parameters per model.

The YTÜ models were trained on the ABSA-TR training data plus extra sources: translated M-ABSA for both models, and also 11,470 Turkish clothing-review rows for ASC. They therefore saw extra data, so they are not a like-for-like baseline (see [YTÜ reference model](#ytü-reference-model)). The [`-encoderfile` repository](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-absa-extraction-encoderfile) holds the same extraction weights packaged as standalone binaries, not a different model.

The task is a two-stage pipeline:

1. **ATE**: find the explicit aspect terms in a review (BIO token classification).
2. **ASC**: give each term a polarity (sentence-pair classification: review + term → negative / neutral / positive).

**Results:**

- **Main comparison:** BERTurk and XLM-RoBERTa are statistically tied on the main metric, and both beat mmBERT. Among these three, BERTurk is the practical choice: it is 2.5× smaller, uses less than half the memory and has the best neutral-class F1.
- **Follow-up:** ModernBERT-TR-base, trained the same way on ABSA-TR only, is **significantly better than all three** (end-to-end F1 0.605 vs. 0.590 for BERTurk). It also edges out the YTÜ reference model (0.591), which was trained on extra data.

The BERTurk pipeline is on the Hub: **[zeynepbkn01/berturk-absa-tr](https://huggingface.co/zeynepbkn01/berturk-absa-tr)**.

![Test results of the four encoders and the YTÜ reference](results/figures/main_scores.png)

## Dataset

All models are trained and evaluated on **[ABSA-TR](https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr)**, published by YTÜ COSMOS on the Hugging Face Hub.

- **Version:** pinned to revision [`530528c`](https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr/tree/530528cc10b8c73161516254aa1ccf44f8981691). The SHA-256 hashes of each split are checked in `config.yaml`.
- **Download:** `python -m absa.data` downloads this exact version and prepares it. The raw data is not copied into this repository.
- **License:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

| Split | Sentences | Explicit targets used here |
|---|---:|---:|
| Train | 11,993 | 13,405 (ATE) / 13,354 (ASC) |
| Validation | 688 | 1,039 |
| Test | 3,350 | 4,994 |

**Sources.** The review sentences come from three collections by Altinok (2023):
- [e-commerce reviews](https://huggingface.co/datasets/turkish-nlp-suite/MusteriYorumlari);
- [vitamin and supplement reviews](https://huggingface.co/datasets/turkish-nlp-suite/vitamins-supplements-reviews);
- [movie reviews](https://huggingface.co/datasets/turkish-nlp-suite/beyazperde-top-300-movie-reviews).

**Labels.** According to the dataset card, [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) labelled train. Validation and test were labelled by consensus among GLM-5.1, MiniMax-M3 and Kimi-K2.6.

**What this project uses.** Only explicit aspects (spans that appear verbatim in the text) are used. Implicit aspects are left out. How spans are mapped to words is described in [ABSA_Nihai_Plan.md](ABSA_Nihai_Plan.md) §4.

## What the project does

Every system in this comparison is a **pipeline of two separately fine-tuned models**. Both models start from the same pre-trained encoder (for example BERTurk) and are trained independently, each with its own task head, data and learning rate:

| Stage | Model | Input → output | Head |
|---|---|---|---|
| 1. ATE (aspect term extraction) | encoder + token-classification head | review → which words are opinion targets (`O` / `B-ASP` / `I-ASP` per word) | per-token linear layer; each word's label is read from its first sub-word |
| 2. ASC (aspect sentiment classification) | encoder + sequence-classification head | (review, one target) → negative / neutral / positive | standard sentence-pair classifier |

At prediction time the ATE model runs first. The ASC model then runs once for every target it found.

```text
"Ürün kalite olarak çok iyi ancak oynanabilirlik zayıf."
        │
        ▼  Model 1 — ATE: which words are opinion targets?
   [kalite]                [oynanabilirlik]
        │                          │
        ▼  Model 2 — ASC: sentiment toward each target (review + target as a pair)
   kalite → positive       oynanabilirlik → negative
```

For each encoder this means 2 models × 3 seeds = **6 fine-tuned models** in the final comparison, plus the learning-rate search runs. The ATE and ASC models of a system share the encoder architecture but not their weights. Parameter counts, VRAM and training times below therefore cover both models together.

The YTÜ reference has the same two-model structure (`modernbert-tr-absa-extraction` + `modernbert-tr-absa-polarity`). The published BERTurk pipeline on the Hub contains both models, in the `ate/` and `asc/` folders.

The included Streamlit app (`python -m streamlit run app/demo.py`) has four tabs:

- **Test explorer:** browse all 3,350 test sentences. The dataset answer is shown next to each model's prediction. Every target is marked as correct, wrong sentiment, missed or extra. You can filter by domain, subgroup or text, or show only the sentences where one model failed.
- **Live demo:** type any Turkish review.
- **Results:** tables and figures.
- **Training architecture:** the two-model design drawn step by step for the chosen encoder. It uses a real training sentence to show the word-level BIO labels, how that encoder's tokenizer splits the words (with `-100` on non-first sub-words), the ASC input pairs, the learning-rate search with its dev scores, and how the two models run one after the other at prediction time.

The example sentence below (test id `b1636`) was chosen because the models disagree on it; it is not a typical case. XLM-RoBERTa, ModernBERT-TR and YTÜ tag the whole phrase "Ürün kalite" instead of "kalite".

![Test explorer: dataset answer and the models side by side](docs/images/explorer.png)

| Live demo | Results tab |
|---|---|
| ![Live prediction for a typed review](docs/images/live.png) | ![Summary cards and main results table](docs/images/results.png) |

<details>
<summary><b>Training architecture tab</b> (click to expand)</summary>

![Training architecture tab: overview, BIO labels, sub-word tokens, ASC pairs, training protocol and inference flow](docs/images/architecture.png)

</details>

## Results

Test set: 3,350 sentences and 4,994 explicit targets. The trained models show the mean ± sample SD over 3 seeds (42, 123, 2026). YTÜ is a single published model trained with extra data; it is shown for reference and is not ranked.

| Model | **End-to-end F1** | ATE F1 | ASC macro-F1 | Neutral F1 | Text-based pair F1 |
|---|---:|---:|---:|---:|---:|
| BERTurk | 0.590 ± 0.004 | 0.659 ± 0.001 | 0.724 ± 0.005 | 0.355 ± 0.014 | 0.598 ± 0.005 |
| XLM-RoBERTa | 0.587 ± 0.005 | 0.657 ± 0.008 | 0.680 ± 0.001 | 0.250 ± 0.009 | 0.593 ± 0.004 |
| mmBERT | 0.573 ± 0.004 | 0.637 ± 0.005 | 0.690 ± 0.022 | 0.261 ± 0.060 | 0.579 ± 0.005 |
| **ModernBERT-TR** (follow-up) | **0.605 ± 0.008** | **0.661 ± 0.009** | 0.724 ± 0.003 | 0.333 ± 0.009 | **0.612 ± 0.009** |
| *YTÜ ModernBERT-TR (reference)* | *0.591* | *0.643* | *0.744* | *0.386* | *0.596* |

**Pairwise tests.** The paired sentence-level bootstrap used 10,000 resamples, averaged over seeds. With Bonferroni correction the intervals are 98.3%.

| Comparison | Δ end-to-end F1 | 98.3% interval | Verdict |
|---|---:|---|---|
| BERTurk − XLM-RoBERTa | +0.003 | [−0.007, +0.013] | no clear difference |
| BERTurk − mmBERT | +0.017 | [+0.008, +0.027] | BERTurk better |
| XLM-RoBERTa − mmBERT | +0.014 | [+0.005, +0.023] | XLM-RoBERTa better |

**Follow-up experiment: ModernBERT-TR** (plan §12). It uses the same protocol; its three comparisons form a separate Bonferroni family:

| Comparison | Δ end-to-end F1 | 98.3% interval | Verdict |
|---|---:|---|---|
| ModernBERT-TR − BERTurk | +0.015 | [+0.006, +0.024] | ModernBERT-TR better |
| ModernBERT-TR − XLM-RoBERTa | +0.018 | [+0.009, +0.028] | ModernBERT-TR better |
| ModernBERT-TR − mmBERT | +0.032 | [+0.023, +0.041] | ModernBERT-TR better |

<img src="results/figures/bootstrap.png" alt="Bootstrap intervals for the main and follow-up pairwise comparisons" width="640">

**Cost.** Measured on an RTX 5060 Ti. Latency is for the full pipeline at batch 1 in float32.

| Model | Parameters (ATE+ASC) | Latency p50 / p95 | Inference VRAM | Training time per seed (ATE+ASC) | Time per epoch |
|---|---:|---:|---:|---:|---:|
| BERTurk | 221 M | 16.9 / 22.8 ms | 0.85 GiB | 8.6 min | 41 s |
| XLM-RoBERTa | 556 M | 16.5 / 23.2 ms | 2.10 GiB | 14.6 min | 58 s |
| mmBERT | 615 M | 32.9 / 42.0 ms | 2.36 GiB | 17.4 min | 80 s |
| ModernBERT-TR | 299 M | 31.8 / 39.2 ms | 1.18 GiB | 11.6 min | 63 s |
| YTÜ ModernBERT-TR | 299 M | 32.0 / 40.7 ms | 1.18 GiB | – | – |

ModernBERT-TR is the most accurate, but it has about twice BERTurk's latency because of its 22 layers.

Every run stopped early, after 4–9 epochs (limit 10, patience 2). The main experiment took 31 runs and 3.2 GPU hours, and the follow-up took 10 runs and 1.0 GPU hour. Per-run epochs, times and the learning-rate search are in [results/training.md](results/training.md). Layer counts, tokenizers and the exact task heads are in [results/architecture.md](results/architecture.md).

**Where the errors are.** For BERTurk, 3 seeds averaged:

| Gold targets | Count |
|---|---:|
| Correct | 2,980 |
| Wrong polarity | 353 |
| Boundary shifted | 417 |
| Missed | 1,243 |

The model also predicted 1,343 targets that do not overlap any gold target. Most errors are therefore in **extraction, not sentiment**.

- Targets never seen in training are recalled at 0.47, against 0.79 for seen ones.
- ModernBERT-TR makes the fewest sentiment errors on found targets (277, against 353 for BERTurk). It misses more targets than BERTurk (1,360 vs. 1,243), but predicts fewer extra ones (1,185 vs. 1,343).
- Sentences with negation are the hardest subgroup (end-to-end F1 0.50).

![Sentiment confusion matrices on gold targets](results/figures/confusion.png)

Neutral is the weak class for every model. Most gold neutrals are predicted as positive or negative.

![End-to-end F1 by subgroup](results/figures/subgroups.png)

Full tables are in [results/report.md](results/report.md): per-class scores, subgroups (single / multi-same / multi-mixed / no-target / negation / domain / unseen targets), error analysis and confusion matrices. The figures are in [results/figures/](results/figures/).

### Human benchmark (40 reviews)

One annotator labelled 40 stratified test reviews blind, through [app/annotate.py](app/annotate.py). The result is descriptive only. The table shows end-to-end F1:

| | vs. dataset labels | vs. human labels |
|---|---:|---:|
| Human | 0.588 | – |
| BERTurk (3 seeds) | 0.583 | 0.527 |
| XLM-RoBERTa | 0.605 | 0.538 |
| mmBERT | 0.604 | 0.536 |
| ModernBERT-TR (follow-up) | 0.600 | 0.555 |
| YTÜ ModernBERT-TR | 0.570 | 0.494 |

The human agrees with the LLM-generated gold labels about as well as the models do. This suggests that label ambiguity, not model capacity, sets the ceiling on this dataset.

## Protocol

[ABSA_Nihai_Plan.md](ABSA_Nihai_Plan.md) is the full protocol, in Turkish. It was frozen before training and the test set was evaluated once, after all choices were fixed.

**Data**
- ABSA-TR is pinned to a fixed revision with SHA-256 checks.
- No sentences are dropped. Spans are mapped to word boundaries, with longest spans placed first.
- A target text that has contradictory polarities in one sentence is kept for ATE and excluded from ASC training.
- Only explicit aspects are used.

**Training**
- Full fine-tuning; AdamW (weight decay 0.01), linear schedule with 10% warm-up.
- Batch 16, max length 256 (no truncation occurs), BF16 autocast.
- At most 10 epochs, early stopping on dev with patience 2.

**Selection**
- Class weighting (none vs. sqrt-inverse) was decided once on BERTurk ASC: none.
- The learning rate was chosen per model and task on dev from {1e-5, 2e-5, 4e-5} with seed 42. Final runs then used seeds 123 and 2026.

**Metrics**
- Main metric: end-to-end micro-F1 over (span, polarity) pairs. A wrong polarity counts as both a false positive and a false negative.
- Also reported: ATE exact-span F1, ASC macro-F1 on gold targets, and a text-based pair F1.

## Reproduce

Python 3.12 and a CUDA GPU are needed. A 16 GB card is enough; peak training VRAM is 5.6 GiB.

```bash
git clone https://github.com/Zeynepbkn/turkish-absa-encoder-comparison
cd turkish-absa-encoder-comparison
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt                     # install the CUDA build of torch first if needed

python -m absa.data            # download pinned ABSA-TR, repair spans → data/processed/
python -m pytest tests         # 48 tests
python -m absa.experiment      # class weights → LR search → final seeds (~4 h on an RTX 5060 Ti, all four encoders)

# test evaluation (once), for each model and seed; the chosen tags are in results/selection.json
python -m absa.evaluate --model berturk --seed 42 --ate-tag lr1e-05 --asc-tag lr2e-05 --split test
python -m absa.evaluate --model ytu --split test

python -m absa.evaluate --report    # tables, bootstrap, subgroups, error analysis, figures
python -m absa.benchmark            # latency and VRAM
python -m absa.human --score        # human benchmark
```

To use only the recommended model without training:

```bash
python -m absa.hub download                 # BERTurk ATE + ASC from the Hub into runs/
python -m streamlit run app/demo.py         # test explorer, live demo, results
```

```python
from absa.pipeline import Pipeline
pipe = Pipeline("berturk", seed=42, tags={"ate": "lr1e-05", "asc": "lr2e-05"})
pipe.predict(["Kargo hızlı geldi ama ürünün kumaşı çok ince."])
# → Kargo: positive, kumaşı: negative (with character offsets and model scores)
```

## Repository layout

```text
config.yaml          single source of settings: data revision, model revisions, training, seeds
absa/
  data.py            loading, word segmentation, span repair, ATE/ASC features
  models.py          model registry (pinned revisions)
  decode.py          BIO → spans
  metrics.py         span / pair F1, macro-F1, paired bootstrap
  train.py           one trainer for ATE and ASC (Hugging Face Trainer)
  experiment.py      runs the whole training plan, records choices in results/selection.json
  pipeline.py        end-to-end inference used by evaluation and the UI
  evaluate.py        predictions; --report: tables, bootstrap, subgroups, errors, architecture, training
  figures.py         report figures
  benchmark.py       latency and VRAM
  human.py           human benchmark selection, freezing and scoring
  hub.py             Hugging Face Hub download/upload of the recommended model
app/
  demo.py            Streamlit: test explorer, live demo, results, training architecture
  architecture.py    the training-architecture tab (diagrams from saved configs and run records)
  annotate.py        Streamlit: blind annotation tool (guideline: kilavuz.md)
data/human/          selection manifest, blind tasks, frozen human labels (labels.jsonl)
results/             predictions/*.jsonl, report.md / report.json, architecture.md, training.md,
                     figures/, benchmark.json, human_benchmark.json
runs/                run.json for every training run (weights are not in git)
tests/               data, decoding, metrics, human benchmark, pipeline, UI
```

## Limitations

- The gold labels are LLM-generated: DeepSeek-V4-Pro labelled train, and a three-LLM consensus labelled dev and test. Frequent generic targets such as "ürün" and "film" are labelled inconsistently. They are both the most-missed and the most-over-predicted targets.
- The human benchmark has a single annotator and 40 reviews. During annotation, the annotator saw the dataset labels for 17 of the 40 reviews after saving their own labels; agreement is also reported for the 23 unseen ones in `results/human_benchmark.json`.
- Implicit aspects, joint models and LLM fine-tuning are out of scope for this comparison.
- YTÜ ModernBERT-TR was trained with additional data, so it is not a like-for-like baseline (see below).
- Only the BERTurk pipeline is published on the Hub so far.

## YTÜ reference model

| | This project (BERTurk, XLM-R, mmBERT) | YTÜ ModernBERT-TR |
|---|---|---|
| Base encoder | the three encoders above | [ytu-ce-cosmos/modernbert-tr-base](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-base) (~150M per model) |
| ATE training data | ABSA-TR train (11,993 sentences) | ABSA-TR train **plus ~8.7k translated M-ABSA records** |
| ASC training data | ABSA-TR train, explicit targets (13,354 pairs) | 17,186 ABSA-TR pairs **plus translated M-ABSA and 11,470 Turkish clothing-review rows** |
| ATE settings | LR from {1e-5, 2e-5, 4e-5} on dev, batch 16, ≤10 epochs, early stopping | LR 4e-5, batch 32, 15 epochs, no weight decay |
| ASC settings | same as ATE; standard `AutoModelForSequenceClassification` head | LR 3e-5, batch 32, 15 epochs, mean pooling, label smoothing 0.1 |
| Used here as | trained by this project, 3 seeds | downloaded at pinned revisions and evaluated through the same pipeline, 1 checkpoint |

**Check.** YTÜ reports 64.09 ± 0.30% exact-span ATE F1 on the ABSA-TR test set. Our pipeline measures 0.643 for the same checkpoint, which confirms that the reference model is loaded and scored correctly.

For ASC, YTÜ reports 72.87% macro-F1 for the released checkpoint, and we measure 0.744. The numbers are not directly comparable. Our score uses only explicit targets, while the dataset's polarity task also includes implicit aspects; YTÜ's 17,186 ABSA-TR pairs, against our 13,354, suggest that their figure does too.

**Same encoder, different data.** The follow-up trains the same base encoder on ABSA-TR only under this protocol, which separates the effect of the encoder from that of YTÜ's extra data and settings. One checkpoint against three seeds, so the comparison is descriptive:

| | ModernBERT-TR (this project, ABSA-TR only) | YTÜ (ABSA-TR + extra data) |
|---|---:|---:|
| End-to-end F1 | **0.605 ± 0.008** | 0.591 |
| ATE F1 | **0.661 ± 0.009** | 0.643 |
| ASC macro-F1 | 0.724 ± 0.003 | **0.744** |
| Neutral F1 | 0.333 ± 0.009 | **0.386** |

The encoder itself is strong: on ABSA-TR alone it beats every other encoder here. YTÜ's extra data and settings help sentiment, especially the neutral class, but not extraction.

## License

- Code: [MIT](LICENSE).
- The human labels in `data/human/` contain review text from ABSA-TR and are released under **CC BY-SA 4.0**, as the dataset is.
- ABSA-TR builds on the review collections of Altinok (2023, turkish-nlp-suite).
