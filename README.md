# Turkish ABSA: Encoder Comparison

A controlled comparison of three pre-trained encoders for **Turkish aspect-based sentiment analysis (ABSA)**:

- [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased): a Turkish monolingual model;
- [XLM-RoBERTa-base](https://huggingface.co/FacebookAI/xlm-roberta-base): a multilingual model;
- [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base): a newer multilingual model.

All three are trained under one frozen protocol on [ABSA-TR](https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr). The ready-made YTÜ models are used as an external reference, without retraining:

- [modernbert-tr-absa-extraction](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-absa-extraction) for ATE;
- [modernbert-tr-absa-polarity](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-absa-polarity) for ASC.

Both are fine-tuned from [ModernBERT-TR-base](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-base), a Turkish ModernBERT encoder with about 150M parameters per model.

The YTÜ models were trained on the ABSA-TR training data plus extra sources: translated M-ABSA for both models, and also 11,470 Turkish clothing-review rows for ASC. They therefore saw extra data, so they are not a like-for-like baseline (see [YTÜ reference model](#ytü-reference-model)). The [`-encoderfile` repository](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-absa-extraction-encoderfile) holds the same extraction weights packaged as standalone binaries, not a different model.

The task is a two-stage pipeline:

1. **ATE**: find the explicit aspect terms in a review (BIO token classification).
2. **ASC**: give each term a polarity (sentence-pair classification: review + term → negative / neutral / positive).

**Result:** BERTurk and XLM-RoBERTa are statistically tied on the main metric, and both beat mmBERT. BERTurk is recommended because it is 2.5× smaller, uses less than half the memory and has the best neutral-class F1.

The recommended model is on the Hub: **[zeynepbkn01/berturk-absa-tr](https://huggingface.co/zeynepbkn01/berturk-absa-tr)**.

![Test results of the three encoders and the YTÜ reference](results/figures/main_scores.png)

## What the project does

```text
"Ürün kalite olarak çok iyi ancak oynanabilirlik zayıf."
        │
        ▼  ATE: which words are opinion targets?        (BIO tagging)
   [kalite]                [oynanabilirlik]
        │                          │
        ▼  ASC: what is the sentiment toward each?     (review + target → class)
   kalite → positive       oynanabilirlik → negative
```

The included Streamlit app (`python -m streamlit run app/demo.py`) has three tabs:

- **Test explorer:** browse all 3,350 test sentences. The dataset answer is shown next to each model's prediction. Every target is marked as correct, wrong sentiment, missed or extra. You can filter by domain, subgroup or text, or show only the sentences where one model failed.
- **Live demo:** type any Turkish review.
- **Results:** tables and figures.

The example sentence below (test id `b1636`) was chosen because the models disagree on it; it is not a typical case. XLM-RoBERTa and YTÜ tag the whole phrase "Ürün kalite" instead of "kalite".

![Test explorer: dataset answer and four models side by side](docs/images/explorer.png)

| Live demo | Results tab |
|---|---|
| ![Live prediction for a typed review](docs/images/live.png) | ![Summary cards and main results table](docs/images/results.png) |

## Results

Test set: 3,350 sentences and 4,994 explicit targets. The trained models show the mean ± sample SD over 3 seeds (42, 123, 2026). YTÜ is a single published model trained with extra data; it is shown for reference and is not ranked.

| Model | **End-to-end F1** | ATE F1 | ASC macro-F1 | Neutral F1 | Text-based pair F1 |
|---|---:|---:|---:|---:|---:|
| **BERTurk** | **0.590 ± 0.004** | **0.659 ± 0.001** | **0.724 ± 0.005** | **0.355 ± 0.014** | 0.598 ± 0.005 |
| XLM-RoBERTa | 0.587 ± 0.005 | 0.657 ± 0.008 | 0.680 ± 0.001 | 0.250 ± 0.009 | 0.593 ± 0.004 |
| mmBERT | 0.573 ± 0.004 | 0.637 ± 0.005 | 0.690 ± 0.022 | 0.261 ± 0.060 | 0.579 ± 0.005 |
| *YTÜ ModernBERT-TR (reference)* | *0.591* | *0.643* | *0.744* | *0.386* | *0.596* |

**Pairwise tests.** The paired sentence-level bootstrap used 10,000 resamples, averaged over seeds. With Bonferroni correction the intervals are 98.3%.

| Comparison | Δ end-to-end F1 | 98.3% interval | Verdict |
|---|---:|---|---|
| BERTurk − XLM-RoBERTa | +0.003 | [−0.007, +0.013] | no clear difference |
| BERTurk − mmBERT | +0.017 | [+0.008, +0.027] | BERTurk better |
| XLM-RoBERTa − mmBERT | +0.014 | [+0.005, +0.023] | XLM-RoBERTa better |

<img src="results/figures/bootstrap.png" alt="Bootstrap intervals for the three pairwise comparisons" width="640">

**Cost.** Measured on an RTX 5060 Ti. Latency is for the full pipeline at batch 1 in float32.

| Model | Parameters (ATE+ASC) | Latency p50 / p95 | Inference VRAM | Training time (ATE+ASC) |
|---|---:|---:|---:|---:|
| BERTurk | 221 M | 15.9 / 21.5 ms | 0.85 GiB | 8.6 min |
| XLM-RoBERTa | 556 M | 16.2 / 21.7 ms | 2.10 GiB | 14.6 min |
| mmBERT | 615 M | 31.7 / 40.4 ms | 2.36 GiB | 17.4 min |
| YTÜ ModernBERT-TR | 299 M | 30.1 / 38.2 ms | 1.18 GiB | – |

**Where the errors are.** For BERTurk, 3 seeds averaged:

| Gold targets | Count |
|---|---:|
| Correct | 2,980 |
| Wrong polarity | 353 |
| Boundary shifted | 417 |
| Missed | 1,243 |

The model also predicted 1,343 targets that do not overlap any gold target. Most errors are therefore in **extraction, not sentiment**.

- Targets never seen in training are recalled at 0.47, against 0.79 for seen ones.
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
python -m pytest tests         # 46 tests
python -m absa.experiment      # class weights → LR search → final seeds (~3 h on an RTX 5060 Ti)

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
  evaluate.py        predictions, report tables
  figures.py         report figures
  benchmark.py       latency and VRAM
  human.py           human benchmark selection, freezing and scoring
  hub.py             Hugging Face Hub download/upload of the recommended model
app/
  demo.py            Streamlit: test explorer, live demo, results
  annotate.py        Streamlit: blind annotation tool (guideline: kilavuz.md)
data/human/          selection manifest, blind tasks, frozen human labels (labels.jsonl)
results/             predictions/*.jsonl, report.md / report.json, figures/, benchmark.json
runs/                run.json for every training run (weights are not in git)
tests/               data, decoding, metrics, human benchmark, pipeline, UI
```

## Limitations

- The gold labels are LLM-generated: DeepSeek-V4-Pro labelled train, and a three-LLM consensus labelled dev and test. Frequent generic targets such as "ürün" and "film" are labelled inconsistently. They are both the most-missed and the most-over-predicted targets.
- The human benchmark has a single annotator and 40 reviews. During annotation, the annotator saw the dataset labels for 17 of the 40 reviews after saving their own labels; agreement is also reported for the 23 unseen ones in `results/human_benchmark.json`.
- Implicit aspects, joint models and LLM fine-tuning are out of scope for this comparison.
- YTÜ ModernBERT-TR was trained with additional data, so it is not a like-for-like baseline (see below).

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

YTÜ's advantage in sentiment (ASC macro-F1 0.744 vs. 0.724) may come from the extra data rather than the encoder. Training ModernBERT-TR-base under this protocol, on ABSA-TR only, would separate the two; that is left as a follow-up experiment.

## License

- Code: [MIT](LICENSE).
- The human labels in `data/human/` contain review text from ABSA-TR and are released under **CC BY-SA 4.0**, as the dataset is.
- ABSA-TR builds on the review collections of Altinok (2023, turkish-nlp-suite).
