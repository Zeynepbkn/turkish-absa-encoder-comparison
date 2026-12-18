"""Değerlendirme metrikleri (plan §7).

gold / pred: {pool_id: [(start, end, polarity), ...]} (ATE için polarite atılır).
"""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from . import POLARITIES


def _counts(gold, pred):
    """Cümle başına (tp, fp, fn); satır sırası gold anahtarlarının sırasıdır."""
    if set(gold) != set(pred):
        raise ValueError("gold ve tahmin aynı cümle ID'lerini içermeli")
    rows = []
    for key in gold:
        g = {tuple(x) for x in gold[key]}
        p = {tuple(x) for x in pred[key]}
        rows.append((len(g & p), len(p - g), len(g - p)))
    return np.array(rows, dtype=np.int64).reshape(-1, 3)


def _f1(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(denominator, dtype=float),
                     where=denominator > 0)


def set_scores(gold, pred):
    """Micro precision / recall / F1. Yanlış polarite hem FP hem FN sayılır."""
    tp, fp, fn = (int(x) for x in _counts(gold, pred).sum(axis=0))
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": float(_f1(np.array(tp), np.array(fp), np.array(fn))),
        "tp": tp, "fp": fp, "fn": fn,
    }


def spans_only(items):
    """Polariteyi atar (ATE değerlendirmesi)."""
    return {k: [(s, e) for s, e, *_ in v] for k, v in items.items()}


def turkish_lower(text):
    return text.replace("I", "ı").replace("İ", "i").lower()


def exact_match_rate(gold, pred):
    """Tahmin kümesi gold ile birebir aynı olan cümlelerin oranı."""
    counts = _counts(gold, pred)
    return float(((counts[:, 1] == 0) & (counts[:, 2] == 0)).mean())


def classification_scores(y_true, y_pred):
    """ASC: macro-F1 (üç sabit sınıf), sınıf bazında P/R/F1, confusion matrix."""
    labels = list(range(len(POLARITIES)))
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return {
        "macro_f1": float(f.mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                   "support": int(support[i])}
            for i, name in enumerate(POLARITIES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def bootstrap_difference(gold, preds_a, preds_b, samples=10000, alpha=0.05 / 3, seed=42):
    """F1(A) - F1(B) için eşleştirilmiş, cümle düzeyinde bootstrap güven aralığı.

    preds_a / preds_b: seed başına bir tahmin sözlüğü. Her tekrarda aynı cümle
    örneklemi bütün sistemlere uygulanır ve seed F1'lerinin ortalaması alınır.
    """
    counts_a = [_counts(gold, p) for p in preds_a]
    counts_b = [_counts(gold, p) for p in preds_b]
    rng = np.random.default_rng(seed)
    n = len(gold)

    def mean_f1(counts, weights):
        return np.mean([_f1(*(weights @ c).T) for c in counts], axis=0)

    differences = []
    for offset in range(0, samples, 500):
        size = min(500, samples - offset)
        # weights[t, i]: t. tekrarda i. cümlenin kaç kez seçildiği
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size)
        differences.append(mean_f1(counts_a, weights) - mean_f1(counts_b, weights))
    differences = np.concatenate(differences)

    every = np.ones((1, n), dtype=np.int64)
    low, high = np.quantile(differences, [alpha / 2, 1 - alpha / 2])
    return {
        "difference": float((mean_f1(counts_a, every) - mean_f1(counts_b, every))[0]),
        "low": float(low),
        "high": float(high),
        "significant": bool(low > 0 or high < 0),
    }
