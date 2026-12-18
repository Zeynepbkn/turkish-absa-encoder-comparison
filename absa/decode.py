"""BIO etiketlerinden hedef aralıkları. Dev, test ve arayüz aynı kodu kullanır."""
from . import BIO_LABELS

B, I = BIO_LABELS.index("B-ASP"), BIO_LABELS.index("I-ASP")


def bio_to_spans(tags):
    """Sözcük etiketleri -> [(start, end)], end hariç. B ile başlamayan I yok sayılır."""
    spans, start = [], None
    for i, tag in enumerate(tags):
        if start is not None and tag != I:
            spans.append((start, i))
            start = None
        if tag == B:
            start = i
    if start is not None:
        spans.append((start, len(tags)))
    return spans


def first_subword_tags(word_ids, token_tags):
    """Token tahminlerini her sözcüğün ilk alt token'ından sözcük etiketine indirger."""
    tags, previous = [], None
    for w, tag in zip(word_ids, token_tags):
        if w is not None and w != previous:
            tags.append(int(tag))
        previous = w
    return tags
