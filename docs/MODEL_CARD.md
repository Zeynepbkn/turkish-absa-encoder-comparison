---
language: tr
license: mit
base_model: dbmdz/bert-base-turkish-cased
datasets:
- ytu-ce-cosmos/absa-tr
pipeline_tag: token-classification
tags:
- aspect-based-sentiment-analysis
- absa
- turkish
- bert
---

# BERTurk for Turkish Aspect-Based Sentiment Analysis

Two fine-tuned [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased) models that form a two-stage ABSA pipeline for Turkish reviews:

| Folder | Task | Head | Labels |
|---|---|---|---|
| `ate/` | Aspect term extraction | token classification (first sub-word of each word) | `O`, `B-ASP`, `I-ASP` |
| `asc/` | Aspect sentiment classification | sentence-pair classification: (review, target text) | `negative`, `neutral`, `positive` |

They come from a controlled comparison of BERTurk, XLM-RoBERTa-base and mmBERT-base on [ABSA-TR](https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr). In that comparison BERTurk and XLM-RoBERTa were statistically tied on the main metric and both beat mmBERT. BERTurk is the recommended model because it is 2.5× smaller and has the best neutral-class F1. Code, protocol and full results: **https://github.com/Zeynepbkn/turkish-absa-encoder-comparison**

## Test results (ABSA-TR test, 3,350 sentences)

This checkpoint is seed 42. The mean ± SD over three seeds is in brackets.

| Metric | Seed 42 | 3 seeds |
|---|---:|---:|
| End-to-end (target span + polarity) micro-F1 | 0.585 | 0.590 ± 0.004 |
| Aspect extraction exact-span F1 | 0.660 | 0.659 ± 0.001 |
| Sentiment macro-F1 on gold targets | 0.726 | 0.724 ± 0.005 |
| Neutral F1 | 0.366 | 0.355 ± 0.014 |

The gold labels of ABSA-TR are LLM-generated: DeepSeek-V4-Pro labelled train, and a consensus of three LLMs labelled dev and test. On 40 test reviews, one human annotator agreed with them at an end-to-end F1 of 0.59, so scores near 0.6 are close to the agreement level of the labels themselves.

## Usage

The simplest way is the project pipeline, which does the word splitting, BIO decoding and pairing exactly as in training:

```bash
git clone https://github.com/Zeynepbkn/turkish-absa-encoder-comparison
cd turkish-absa-encoder-comparison
pip install -r requirements.txt
python -m absa.hub download
```

```python
from absa.pipeline import Pipeline
pipe = Pipeline("berturk", seed=42, tags={"ate": "lr1e-05", "asc": "lr2e-05"})
pipe.predict(["Kargo hızlı geldi ama ürünün kumaşı çok ince."])
# [[{'target': 'Kargo', 'start': 0, 'end': 5, 'polarity': 'positive', 'score': 0.9998},
#   {'target': 'kumaşı', 'start': 29, 'end': 35, 'polarity': 'negative', 'score': 0.9992}]]
```

The sentiment model alone, with plain `transformers`:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
repo = "zeynepbkn01/berturk-absa-tr"
tok = AutoTokenizer.from_pretrained(repo, subfolder="asc")
model = AutoModelForSequenceClassification.from_pretrained(repo, subfolder="asc")
inputs = tok("Kargo hızlı geldi ama ürünün kumaşı çok ince.", "kumaşı", return_tensors="pt")
print(model.config.id2label[model(**inputs).logits.argmax(-1).item()])  # negative
```

## Training

- Full fine-tuning; AdamW (weight decay 0.01), linear schedule with 10% warm-up.
- Batch 16, max length 256, BF16 autocast with float32 weights.
- At most 10 epochs, early stopping with patience 2 on dev.
- Learning rate chosen on dev from {1e-5, 2e-5, 4e-5}: ATE 1e-5, ASC 2e-5. Class weights were not used (sqrt-inverse weighting was worse on dev).
- Only explicit aspects are used.

## Limitations

- **Labels are LLM-generated** and inconsistent for frequent generic targets ("ürün", "film"). Adjectives are sometimes labelled as targets.
- **Implicit aspects are not covered.**
- **Neutral is weak:** about one third of gold neutrals are predicted as neutral.
- **Unseen targets are harder:** recall is 0.47 for targets that never appear in training, against 0.79 for seen ones.
- Domains are e-commerce, supplements and movies only.
