from absa.decode import bio_to_spans, first_subword_tags


def test_bio_to_spans():
    assert bio_to_spans([0, 1, 2, 2, 0, 1]) == [(1, 4), (5, 6)]
    assert bio_to_spans([1, 1]) == [(0, 1), (1, 2)]


def test_inside_without_begin_is_ignored():
    assert bio_to_spans([2, 2, 0, 2]) == []
    assert bio_to_spans([1, 0, 2]) == [(0, 1)]


def test_first_subword_tags():
    assert first_subword_tags([None, 0, 0, 1, None], [9, 1, 2, 0, 9]) == [1, 0]
